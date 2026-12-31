"""2026-12-31 跨夜长跑复盘与老模块底座补齐回归测试。"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from sanmou_assistant.game import Game, StaminaInsufficient, TileTruce
from sanmou_assistant.journal import Journal
from sanmou_assistant.models import Observation, PaveRoute, Point, Profile
from sanmou_assistant.vision import Text, Vision
from sanmou_assistant.worker import Worker


def test_deployment_stamina_info_parses_zero_cost_night_cost_and_overlapping_spans():
    v = Vision.__new__(Vision)
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)

    # 1. 正常铺路空地：体力 120(不消耗) -> (120, 0)
    v.read = lambda _img, _rect, minimum=.60: [
        Text("体力", 0.99, 1662, 723, (1631, 705, 1694, 741)),
        Text("120(不消耗)", 0.98, 1785, 723, (1725, 705, 1855, 741)),
    ]
    assert v.deployment_stamina_info(blank) == (120, 0)
    assert v.deployment_stamina(blank) == 120

    # 2. 夜战毛地：体力 19(-20) -> (19, 20)
    v.read = lambda _img, _rect, minimum=.60: [
        Text("体力", 1.0, 1662, 723, (1631, 705, 1694, 741)),
        Text("19", 0.999, 1746, 723, (1728, 709, 1764, 738)),
        Text("(-20)", 0.992, 1795, 723, (1756, 704, 1835, 743)),
    ]
    assert v.deployment_stamina_info(blank) == (19, 20)

    # 3. 检测框首尾重叠粘连：['体力', '21', '1(-20)'] -> (21, 20)，不把粘连的 '1' 当体力
    v.read = lambda _img, _rect, minimum=.60: [
        Text("体力", 1.0, 1662, 723, (1631, 705, 1694, 741)),
        Text("21", 1.0, 1743, 724, (1726, 710, 1761, 738)),
        Text("1(-20)", 0.964, 1794, 723, (1753, 704, 1835, 743)),
    ]
    assert v.deployment_stamina_info(blank) == (21, 20)


def test_pave_allows_zero_cost_with_low_stamina_and_sleeps_exact_deficit_without_blind_taps(tmp_path):
    profile = Profile(
        account="测试角色",
        main_city=Point(name="主城", x=100, y=100, expected_name="测试角色"),
        pave_routes=[PaveRoute(name="路线A", team="main:2", points=[[200, 200, "高级地"]], enabled=True)],
    )
    policy = profile.teams[1]
    policy.role = "pave"
    policy.route = "路线A"
    policy.stamina = 40  # 即使表格默认填了 40，铺路/毛地也只认出征页实际消耗

    journal = Journal(tmp_path / "rt.sqlite", "scope-pave")
    taps = []
    device = SimpleNamespace(
        tap=lambda x, y, delay=0: taps.append((round(x), round(y))),
        control=SimpleNamespace(sleep=lambda _s: None, checkpoint=lambda: None),
    )

    dep_img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    sb_img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    stamina_box = [(4, 20)]  # 当前 4，夜战需 20 -> 差 16 点 = 48 分钟 (2880s)

    vision = MagicMock()
    vision.action_buttons.return_value = {"occupy": (1350, 420, 0.95)}
    vision.tile_truce.return_value = None
    vision.page.side_effect = lambda img, verify=True: "sandbox" if img is sb_img else "deployment"
    vision.joined.side_effect = lambda _im, rect: "攻占" if rect[1] < 100 else ""
    vision.deploy_button_enabled.return_value = True
    vision.deployment_stamina_info.side_effect = lambda _im: stamina_box[0]
    vision.navigation_close_point.return_value = (1840, 545)
    vision.labeled_checkbox.return_value = (1300, 830)
    vision.checked.return_value = False
    vision.deployment_status.return_value = "outside"

    events = []
    game = Game(device, vision, profile, journal, tmp_path, lambda k, v: events.append((k, v)))
    game.account_checked = True
    game.active_slots = {1, 2, 3, 4}
    game.guard_slots = set()
    game.save_image = lambda *a, **kw: None
    game.ensure_avatar_page = lambda *a, **kw: sb_img
    game.go_to = lambda _pt: sb_img
    game._tap_action_to_deployment = lambda *a, **kw: dep_img
    game._select_deployment_card = lambda img, pol, **kw: (dep_img, 518, 518)
    game.capture = lambda *a, **kw: sb_img
    game.capture_clear = lambda *a, **kw: sb_img
    game.ensure_sandbox = lambda *a, **kw: sb_img

    sess_dir = tmp_path / "sess"
    sess_dir.mkdir(parents=True, exist_ok=True)
    worker = Worker(profile, sess_dir, command="run", dry_run=False)
    worker.journal = journal
    worker.active_slots = {1, 2, 3, 4}
    worker.guard_slots = set()
    obs = Observation(
        "main:2", state="outside", strength=15000, maximum=23400, stamina=4,
        wounded=False, location=(198, 200), marker_state="stationary", marker_label="停留",
    )
    worker.observe_pave_team = lambda _g, _p, full=False: obs
    worker.observe_team = lambda _g, _p: obs

    try:
        worker.process_pave(game)
        # 1) 一下出征按钮 (SUBMIT_POINT) 都没点，只点了右侧叉号 (1840, 545) 退出
        assert game.SUBMIT_POINT not in taps
        assert (1840, 545) in taps
        # 2) 没有遗留 uncertain 待核对烂账单
        assert journal.pending("main:2") == []
        # 3) 冷却精确设为 16 * 180 = 2880 秒（约 48 分钟）
        rem = worker.retry_at["pave:路线A:main:2"] - __import__("time").time()
        assert 2870 <= rem <= 2885

        # 4) 正常铺路 (不消耗 -> required=0)：哪怕当前体力只有 4 且低于 policy.stamina=40，也直接放行发出！
        worker.retry_at.clear()
        taps.clear()
        stamina_box[0] = (4, 0)
        game.marker_for = lambda img, pol: {"state": "march" if img is sb_img else "stationary"}
        worker.process_pave(game)
        assert game.SUBMIT_POINT in taps
        assert journal.pave_progress("路线A")["status"] == "running"
    finally:
        journal.close()


def test_dispatch_checks_tile_truce_only_for_occupy_and_never_for_march(tmp_path):
    profile = Profile(
        account="测试角色",
        main_city=Point(name="主城", x=100, y=100, expected_name="测试角色"),
    )
    policy = profile.teams[0]
    policy.role = "line"
    journal = Journal(tmp_path / "line.sqlite", "scope-truce")

    sb_img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    dep_img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    device = SimpleNamespace(
        tap=lambda *a, **kw: None,
        control=SimpleNamespace(sleep=lambda _s: None, checkpoint=lambda: None),
    )
    vision = MagicMock()
    vision.tile_truce.return_value = {"seconds": 900, "text": "00:15:00"}
    vision.page.side_effect = lambda img, verify=True: "deployment" if img is dep_img else "sandbox"
    vision.deploy_button_enabled.return_value = True
    vision.deployment_stamina_info.return_value = (100, 0)
    vision.deployment_strength.return_value = 30000
    vision.refill_button.return_value = None
    vision.joined.return_value = ""
    vision.deployment_status.return_value = "outside"

    game = Game(device, vision, profile, journal, tmp_path, lambda *a: None)
    game.account_checked = True
    game.active_slots = {1}
    game.guard_slots = set()
    game.save_image = lambda *a, **kw: None
    game.ensure_avatar_page = lambda *a, **kw: sb_img
    game.reopen_target = lambda _pt: sb_img
    game._tap_action_to_deployment = lambda *a, **kw: dep_img
    game._select_deployment_card = lambda img, pol, **kw: (dep_img, 642, 642)
    game.capture_clear = lambda *a, **kw: sb_img
    game.marker_for = lambda _im, _pol: {"state": "march"}

    obs = Observation("main:1", state="outside", strength=30000, maximum=30000,
                      wounded=False, marker_state="stationary")
    try:
        # 1) 攻占 (occupy) 遇到免战地：必须抛出 TileTruce 按剩余秒数退避
        vision.action_buttons.return_value = {"occupy": (1350, 420, 0.95)}
        with pytest.raises(TileTruce) as exc_info:
            game.dispatch(policy, obs, Point("免战地", 300, 300, actions=["occupy"]), "line")
        assert exc_info.value.seconds == 900

        # 2) 行军 (march) 到同一块免战地：完全无视免战倒计时，照常提交行军！
        vision.action_buttons.return_value = {"march": (1350, 350, 0.95)}
        game.dispatch(policy, obs, Point("冰面", 300, 300, actions=["march"]), "line")
        assert journal.phase("main:1") == "line"
    finally:
        journal.close()


def test_completed_dailies_emit_once_per_cycle_without_polluting_logs(tmp_path):
    profile = Profile()
    profile.dailies = dict(monthly=True, signin=True, drill=False, alliance_rewards=False)
    worker = Worker(profile, tmp_path / "daily", command="run", dry_run=False)
    worker.journal = Journal(tmp_path / "daily.sqlite", "scope-daily")
    worker.journal.record_daily("monthly", "done", cycle="2026-12-31")
    worker.journal.record_daily("signin", "done", cycle="2026-12-31")

    emitted = []
    worker.publish = lambda kind, val: emitted.append((kind, val))
    game = SimpleNamespace(
        monthly=lambda _c: pytest.fail("已完成月卡不应再次点击"),
        signin=lambda _c: pytest.fail("已完成签到不应再次点击"),
        drill=lambda _c: False,
        event_signin=lambda _c: False,
        visit=lambda _c: False,
    )
    import sanmou_assistant.journal as jmod
    orig_cycle = jmod.cycle_key
    jmod.cycle_key = lambda _t, now=None: "2026-12-31"
    try:
        for _ in range(10):
            worker.do_dailies(game, max_tasks=1)
        daily_evs = [v for k, v in emitted if k == "daily"]
        # 连续轮询 10 轮，月卡与签到各只发 1 次完成事件，绝不每分钟刷屏
        assert len(daily_evs) == 2

        # 跨零点进入新一天后重新检查并记录
        worker.journal.record_daily("monthly", "done", cycle="2027-01-01")
        worker.journal.record_daily("signin", "done", cycle="2027-01-01")
        jmod.cycle_key = lambda _t, now=None: "2027-01-01"
        worker.do_dailies(game, max_tasks=1)
        assert len([v for k, v in emitted if k == "daily"]) == 4
    finally:
        jmod.cycle_key = orig_cycle
        worker.journal.close()


def test_ensure_hide_on_taps_eye_directly_without_long_press_and_retries_if_needed():
    game = Game.__new__(Game)
    taps = []
    long_presses = []
    panel_calls = [False, True, False]  # 首次点击未弹出，补点一次即弹出，最后滑动收起后关闭
    modes = ["open", "open", "hidden"]

    game.d = SimpleNamespace(
        tap=lambda x, y, delay=0: taps.append((x, y)),
        long_press=lambda *a, **kw: long_presses.append(a),
        swipe=lambda *a, **kw: None,
        control=SimpleNamespace(sleep=lambda _s: None),
    )
    game.v = SimpleNamespace(
        hide_mode=lambda _im: (modes.pop(0) if len(modes) > 1 else modes[0], {}),
        hide_panel_visible=lambda _im: panel_calls.pop(0) if panel_calls else False,
    )
    game.capture = lambda *a, **kw: np.zeros((1080, 1920, 3), dtype=np.uint8)
    game.save_image = lambda *a, **kw: None
    game.log = lambda *a, **kw: None
    game._ensure_hide_options = lambda img: (img, 7, 7)

    assert game.ensure_hide_on() == "hidden"
    assert long_presses == [], "小眼睛应直接轻点展开，不再发送 1.5s 长按"
    assert len(taps) == 2


def test_grain_reads_dim_grey_capacity_over_one_million():
    """模拟顶栏库存亮白字 '118万' (V≈195) + 容量暗灰字 '/500万' (V≈146) 的百万级粮仓画面。"""
    img = np.full((1080, 1920, 3), 35, dtype=np.uint8)
    cv2.putText(img, "118", (1099, 73), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (195, 195, 195), 2, cv2.LINE_AA)
    cv2.putText(img, "/500", (1195, 73), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (146, 146, 146), 2, cv2.LINE_AA)
    v = Vision.__new__(Vision)
    v.ocr = None

    # 1) 验证两路 HSV 滤色 ((65,132), (88,142)) 均保留了 V=146 的右侧暗灰容量字迹（旧阈值 150/170 下为 0）
    right_ink_counts = []

    def fake_read_filtered(im, rect=None, minimum=0.5):
        if rect and rect[0] == 0 and rect[1] == 0:
            right_ink_counts.append(int((im[:, 100:] < 128).sum()))
        return [Text("118万/500万", 0.96, 106, 37, (10, 15, 200, 60))]

    v.read = fake_read_filtered
    assert v.grain(img) == 1180000
    assert len(right_ink_counts) == 2 and all(c > 50 for c in right_ink_counts)

    # 2) 验证当滤色层被拆碎时，原图双框回退使用放宽后的 (1096, 32, 1290, 93) 完整框住首位 '1'
    seen_rects = []

    def fake_read_fallback(_im, rect=None, minimum=0.5):
        seen_rects.append(rect)
        if rect and rect[0] == 0 and rect[1] == 0:
            return [Text("118万", 0.90, 55, 37, (10, 15, 95, 60))]
        return [Text("118万/500万", 0.96, 1180, 60, (1099, 42, 1263, 77))]

    v.read = fake_read_fallback
    assert v.grain(img) == 1180000
    assert (1096, 32, 1290, 93) in seen_rects
    assert (1050, 32, 1290, 93) in seen_rects


def test_pave_skips_truce_tile_and_immediately_dispatches_next_point(tmp_path):
    """铺路与毛地遇到处于免战期的目标点时，不再傻等，直接跳过并在同轮推进下一块。"""
    profile = Profile(
        account="测试角色",
        main_city=Point("主城", 100, 100, expected_name="测试角色"),
        pave_routes=[
            PaveRoute(
                name="路线B",
                team="main:2",
                points=[[205, 200, "免战点"], [210, 200, "下一块地"]],
                enabled=True,
            )
        ],
    )
    profile.teams[1].role = "pave"
    profile.teams[1].route = "路线B"
    sess = tmp_path / "s_truce"
    sess.mkdir()
    worker = Worker(profile, sess, command="run", dry_run=False)
    worker.journal = Journal(tmp_path / "truce_skip.sqlite", "scope-skip")
    worker.active_slots = {1, 2}
    worker.guard_slots = set()

    obs = Observation(
        "main:2", state="outside", strength=21000, maximum=21000,
        wounded=False, location=(200, 200), marker_state="stationary", marker_label="停留",
    )
    worker.observe_pave_team = lambda _g, _p, full=False: obs
    worker.observe_team = lambda _g, _p: obs

    dispatched_targets = []

    class StubGame:
        account_checked = True
        reserved_teams = set()

        def read_all_marker_states(self, **kw):
            return {"main:2": {"state": "stationary", "label": "停留", "confidence": 0.96}}

        def pave_dispatch(self, _pol, _obs, target, _ident, check_strength=True):
            dispatched_targets.append(target)
            if target == (205, 200):
                raise TileTruce("目标处于免战期", seconds=1200, remaining="00:20:00")

        def ensure_sandbox(self, *a, **kw):
            pass

        def log(self, *a, **kw):
            pass

    try:
        worker.process_pave(StubGame())
        # 第 1 点 (205,200) 免战被直接跳过，同轮立即成功派出了第 2 点 (210,200)
        assert dispatched_targets == [(205, 200), (210, 200)]
        prog = worker.journal.pave_progress("路线B")
        assert prog["idx"] == 1 and prog["status"] == "running"
        assert "pave:路线B" not in worker.retry_at
    finally:
        worker.journal.close()


def test_forage_mode_retreats_low_strength_field_team_to_rally_or_home_before_next_tile(tmp_path):
    """开启毛地模式后：野外战后残兵低于出击下限先回调动点（或主城）补兵，绝不残兵硬撞白送体力。"""
    rally = Point("前线城池", 490, 120, expected_name="前线城池")
    profile = Profile(
        account="测试角色",
        main_city=Point("主城", 100, 100, expected_name="测试角色"),
        pave_routes=[
            PaveRoute(
                name="毛地1",
                team="main:2",
                points=[[433, 105, "11级木材"], [430, 112, "11级石料"]],
                forage_mode=True,
                rally_point=rally,
            )
        ],
    )
    pol = profile.teams[1]
    pol.role = "pave"
    pol.route = "毛地1"
    pol.min_mode = "percent"
    pol.minimum = 95
    pol.refill_enabled = True

    sess = tmp_path / "s_forage"
    sess.mkdir()
    worker = Worker(profile, sess, command="run", dry_run=False)
    worker.journal = Journal(tmp_path / "forage.sqlite", "scope-forage")
    worker.active_slots = {1, 2}
    worker.guard_slots = set()
    # 模拟第 1 块肥地刚打完，队伍停在 (433, 105)，战前旧缓存是满兵 23700，但战后实剩 8307 (35%)
    fp = worker.pave_fingerprint(profile.pave_routes[0])
    worker.journal.set_pave("毛地1", 0, "running", "(433,105)", fingerprint=fp)
    worker.pave_strength["main:2"] = (23700, 23700, False)

    snap_obs = Observation(
        "main:2", state="outside", strength=23700, maximum=23700,
        wounded=False, location=(433, 105), note="铺路快照",
        marker_state="stationary", marker_label="停留",
    )
    real_low_obs = Observation(
        "main:2", state="outside", strength=8307, maximum=23700,
        wounded=False, location=(433, 105), note="",
        marker_state="stationary", marker_label="停留",
    )
    worker.observe_pave_team = lambda _g, _p, full=False: real_low_obs if full else snap_obs
    worker.observe_team = lambda _g, _p: real_low_obs

    actions = []

    class StubForageGame:
        account_checked = True
        reserved_teams = set()

        def read_all_marker_states(self, **kw):
            return {"main:2": {"state": "stationary", "label": "停留", "confidence": 0.95}}

        def dispatch(self, d_pol, _obs, pt, kind):
            # 野外调动回城池时，必须临时关闭出征页强制补兵断言（野外没有一键补兵按钮）
            actions.append(("transfer", (pt.x, pt.y), kind, d_pol.refill_enabled))

        def pave_dispatch(self, _pol, _obs, target, _ident, check_strength=True):
            actions.append(("pave", target, check_strength))

        def recall(self, _pol, _obs, line=False, **kw):
            actions.append(("recall", line))

        def ensure_sandbox(self, *a, **kw):
            pass

        def log(self, *a, **kw):
            pass

    game = StubForageGame()
    try:
        worker.process_pave(game)
        # 1) 已确认第 1 块完成 (idx -> 1)，检测到 8307 < 95% 下限，立刻调动回 (490,120) 而非硬撞 (430,112)
        assert worker.journal.pave_progress("毛地1")["idx"] == 1
        assert actions == [("transfer", (490, 120), "pave_transfer", False)]

        # 2) 若路线未设调动点，毛地模式残兵自动调用 recall 回主城补兵
        actions.clear()
        profile.pave_routes[0].rally_point = None
        worker.process_pave(game)
        assert actions == [("recall", True)]

        # 3) 若未开启毛地模式（默认正常铺路），野外残兵保持站在原地继续铺下一格，不回城
        actions.clear()
        profile.pave_routes[0].forage_mode = False
        worker.process_pave(game)
        assert actions == [("pave", (430, 112), False)]
    finally:
        worker.journal.close()


def test_pave_route_dialog_and_profile_persist_forage_mode(tmp_path):
    """界面勾选毛地模式后主表展示 [毛地] 标签，存盘重读完整保留且不改变路线坐标指纹。"""
    import json
    from PySide6.QtWidgets import QApplication
    from sanmou_assistant.ui import PaveRouteDialog, Window

    app = QApplication.instance() or QApplication([])
    r_normal = PaveRoute(name="路线1", points=[[300, 300]], forage_mode=False)
    r_forage = PaveRoute(name="路线1", points=[[300, 300]], forage_mode=True)
    assert Worker.pave_fingerprint(r_normal) == Worker.pave_fingerprint(r_forage)

    dlg = PaveRouteDialog([[433, 105, "11级木材"]], options={"forage_mode": False})
    assert not dlg.forage_mode.isChecked()
    dlg.forage_mode.setChecked(True)
    dlg.accept()
    opts = dlg.options()
    assert opts["forage_mode"] is True
    dlg.close()

    win = Window(tmp_path)
    win.add_pave_route()
    editor = win.pave_table.cellWidget(0, 4)
    editor._points = [[433, 105, "11级木材"]]
    editor._options = {"rally_point": None, "forage_mode": True}
    win.pave_table.item(0, 2).setText(win._pave_route_text(editor._points, None, True))
    win.sync_routes_from_table()
    assert "[毛地]" in win.pave_table.item(0, 2).text()
    assert win.save()

    loaded = Profile.from_dict(json.loads((tmp_path / "active-profile.json").read_text("utf-8")))
    assert loaded.pave_routes[0].forage_mode is True
    win2 = Window(tmp_path)
    assert win2.pave_table.cellWidget(0, 4)._options["forage_mode"] is True
    assert "[毛地]" in win2.pave_table.item(0, 2).text()
    win.close()
    win2.close()
    app.processEvents()
