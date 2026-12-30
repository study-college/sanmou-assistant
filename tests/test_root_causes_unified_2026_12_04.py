from __future__ import annotations

import json
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from sanmou_assistant.game import DispatchUnconfirmed, Game, PaveUnknown, RecognitionUnavailable
from sanmou_assistant.journal import Journal
from sanmou_assistant.models import Observation, Point, Profile, TeamPolicy, decide
from sanmou_assistant.vision import Text, Vision
from sanmou_assistant.worker import Worker


def test_vision_team_page_group_distinguishes_tabs_and_split_headers(monkeypatch):
    ocr = SimpleNamespace(text_det=SimpleNamespace(limit_side_len=736, limit_type="min"))
    monkeypatch.setattr("rapidocr_onnxruntime.RapidOCR", lambda **kwargs: ocr)
    v = Vision()

    # 1) 左上双图标页签金色底板直接区分 main 与 guard
    main_img = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    main_img[96:150, 26:130] = (90, 190, 230)  # BGR 金色 -> HSV ~(21, 155, 230)
    assert v.team_page_group(main_img) == "main"

    guard_img = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    guard_img[96:150, 136:240] = (90, 190, 230)
    assert v.team_page_group(guard_img) == "guard"

    # 2) 无双页签时，即便「亲卫部队」被拆成 ['亲', '卫', '部队'] 也不会误判为 main
    no_tab = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    v.read = lambda image, rect, minimum=.62, scale=1: [
        Text("亲", 0.99, 220.0, 35.0, (195.0, 13.0, 246.0, 58.0)),
        Text("卫", 0.95, 269.0, 33.0, (239.0, 10.0, 299.0, 56.0)),
        Text("部队", 0.99, 336.0, 34.0, (278.0, 8.0, 395.0, 60.0)),
    ]
    assert v.team_page_group(no_tab) == "guard"


def test_vision_refill_checkbox_anchors_both_main_and_guard_layouts(monkeypatch):
    ocr = SimpleNamespace(text_det=SimpleNamespace(limit_side_len=736, limit_type="min"))
    monkeypatch.setattr("rapidocr_onnxruntime.RapidOCR", lambda **kwargs: ocr)
    v = Vision()

    # 亲卫「建筑内自动补兵」偏左 (1473..1700)，绿色对勾位于 ~1736
    guard_frame = np.full((1080, 1920, 3), 35, dtype=np.uint8)
    cv2.rectangle(guard_frame, (1720, 924), (1752, 956), (160, 160, 160), 2)
    guard_frame[930:950, 1726:1746] = (60, 200, 60)  # 绿色对勾
    v.find = lambda image, labels, rect=(0, 0, 1920, 1080), exact=False: (
        Text("建筑内自动补兵", 0.99, 1586.5, 939.5, (1473.0, 919.0, 1700.0, 960.0))
        if rect[0] <= 1473 else None
    )
    box = v.refill_checkbox(guard_frame)
    assert box is not None and 1725 <= box[0] <= 1748
    assert v.checked(guard_frame, *box) is True


def test_ensure_team_group_and_select_slot_prevent_cross_group_misread(tmp_path):
    taps = []
    frames = iter(["main_team", "main_selected"])

    class FakeDevice:
        control = SimpleNamespace(sleep=lambda s: None)

        def tap(self, x, y, delay=0.0):
            taps.append((round(x), round(y)))

        def capture(self):
            return next(frames, "main_selected")

    vision = SimpleNamespace(
        page=lambda img, verify=True: "team",
        team_page_group=lambda img: "guard" if img == "guard_team" else "main",
        team_rows=lambda img: (
            {"main": {}, "guard": {1: Text("亲卫一", 0.99, 126, 222, (40, 200, 200, 244))}}
            if img == "guard_team"
            else {"main": {1: Text("部队一", 0.99, 126, 222, (40, 200, 200, 244))}, "guard": {}}
        ),
        full_team_rows=lambda img, group="main": {1: Text("部队一", 0.99, 126, 222, (40, 200, 200, 244))},
    )
    game = Game(FakeDevice(), vision, Profile(), None, tmp_path, lambda *a: None)
    game.guard_slots = {1, 2, 3}
    game.capture_stable = lambda tries=4: next(frames, "main_selected")
    game.selected_full_slot = lambda img, slot, y=None: img == "main_selected"
    game.save_image = lambda *a, **kw: None

    # 初始误入 guard_team 时，必须先点 (78, 123) 切回主城组，再点 (126, 222) 选部队一
    selected = game.select_full_team_slot("guard_team", 1, "main")
    assert selected == "main_selected"
    assert taps[0] == (78, 123)
    assert taps[1] == (126, 222)

    # 若切换未生效仍停留在对侧分组行，拒绝盲点固定几何 (126, 222)
    bad_vision = SimpleNamespace(
        page=lambda img, verify=True: "team",
        team_rows=lambda img: {"main": {}, "guard": {1: Text("亲卫一", 0.99, 126, 222, (40, 200, 200, 244))}},
    )
    bad_game = Game(FakeDevice(), bad_vision, Profile(), None, tmp_path, lambda *a: None)
    bad_game.save_image = lambda *a, **kw: None
    with pytest.raises(RecognitionUnavailable, match="拒绝跨组盲选"):
        bad_game.select_full_team_slot("guard_team", 1, "main")


def test_scan_team_short_circuits_cached_home_team_and_reuses_detail_for_outside(tmp_path):
    profile = Profile(account="测试", main_city=Point("主城", 784, 563))
    p2, p3 = TeamPolicy(slot=2, role="merit"), TeamPolicy(slot=3, role="merit")
    sandbox_img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    locate_calls = []
    overview_taps = []

    class FakeDevice:
        control = SimpleNamespace(sleep=lambda s: None)

        def tap(self, x, y, delay=0.0):
            overview_taps.append((x, y))

        def capture(self):
            return sandbox_img

    vision = SimpleNamespace(
        page=lambda img, verify=True: "sandbox",
        map_coordinates=lambda img, *a: (796, 549),
        home_team_visible=lambda img, slot: False,
        returning_team_visible=lambda img, slot: False,
        stationary_return_visible=lambda img, slot: True,
        joined=lambda *a: "",
        active_task_visible=lambda img: False,
    )
    journal = Journal(tmp_path / "runtime.sqlite", "pkg|测试|784|563")
    try:
        game = Game(FakeDevice(), vision, profile, journal, tmp_path, lambda *a: None)
        game.account_checked = True
        game.active_slots = {1, 2, 3}
        game.guard_slots = set()
        game.ensure_avatar_page = lambda group="main": sandbox_img
        game.locate_policy_team = lambda pol: (locate_calls.append(pol.key), sandbox_img)[1]
        game.save_image = lambda *a, **kw: None
        game.marker_for = lambda img, pol: (
            {"state": "idle", "label": "空闲", "confidence": 0.45, "wounded": False}
            if pol.key == "main:2"
            else {"state": "transfer_stay", "label": "调动停留", "confidence": 0.96, "wounded": False}
        )

        with game.team_reading_batch([p2, p3]):
            now = time.time()
            game._team_detail_cache["main:2"] = (
                Observation("main:2", strength=33000, maximum=33000, wounded=False, auto_refill=True, identity="姜维/诸葛亮/钟会"),
                now,
            )
            game._team_detail_cache["main:3"] = (
                Observation("main:3", strength=32144, maximum=33000, wounded=False, identity="周泰/甘宁/太史慈"),
                now,
            )
            obs2 = game.scan_team(p2)
            obs3 = game.scan_team(p3)

        # main:2 角标为 idle 且已有同批详情：0 次飞镜头定位直接返回主城观测
        assert obs2.state == "home" and obs2.location == (784, 563) and obs2.strength == 33000
        # main:3 在城外：定位一次读坐标，但直接复用 _team_detail_cache 兵力，不再敲头像重开总览
        assert locate_calls == ["main:3"]
        assert overview_taps == []
        assert obs3.state == "outside" and obs3.location == (796, 549) and obs3.strength == 32144
    finally:
        journal.close()


def test_unified_dispatch_retries_slow_frame_and_blocks_unselected_card(tmp_path):
    sandbox_frame = np.full((1080, 1920, 3), 50, dtype=np.uint8)
    deploy_frame = np.full((1080, 1920, 3), 60, dtype=np.uint8)
    taps = []
    # 第 1 帧(0.5s)仍为沙盘，第 2 帧(等0.65s复看)仍为沙盘按钮在位确认漏点 -> 补点第 2 次后进入 deployment
    captured = iter([sandbox_frame, sandbox_frame, deploy_frame, deploy_frame, deploy_frame])

    class FakeDevice:
        control = SimpleNamespace(sleep=lambda s: None)

        def tap(self, x, y, delay=0.0):
            taps.append((round(x), round(y)))

        def capture(self):
            return next(captured, deploy_frame)

    vision = SimpleNamespace(
        page=lambda img, verify=True: "sandbox" if img is sandbox_frame else "deployment",
        frame_clear=lambda img: True,
        action_buttons=lambda img, rect=None: {"march": (1420, 520, 0.95)} if img is sandbox_frame else {},
        deploy_button_enabled=lambda img: True,
        deployment_card_selected=lambda img, cx: False,
        deployment_status=lambda img, slot, cx=None: "recruiting",
    )
    profile = Profile(account="测试", main_city=Point("主城", 100, 100))
    journal = Journal(tmp_path / "runtime.sqlite", "pkg|测试|100|100")
    try:
        game = Game(FakeDevice(), vision, profile, journal, tmp_path, lambda *a: None)
        game.account_checked = True
        game.active_slots = {1, 2, 3, 4, 5}
        game.guard_slots = set()
        game.ensure_avatar_page = lambda group="main": sandbox_frame
        game.reopen_target = lambda pt: sandbox_frame
        game.pick_action = lambda img, pt, kind: ("行军", "march", (1420, 520))
        game.save_image = lambda *a, **kw: None

        policy = profile.teams[0]
        obs = Observation("main:1", state="home", marker_state="idle", strength=33000, maximum=33000, wounded=False)
        target = Point("冰面", 768, 609, actions=["march"])

        with pytest.raises(DispatchUnconfirmed, match="未能选中本队卡片"):
            game._dispatch(policy, obs, target, "merit")

        # 1) 慢帧未离开沙盘且按钮仍在位时自动补点 (1420, 520) 一次；
        # 2) 第 1 槽左边缘自动偏移 +35 避浮球；
        # 3) 金框未确认时严禁点击出征按钮 SUBMIT_POINT。
        assert taps.count((1420, 520)) == 2
        assert Game.SUBMIT_POINT not in taps
    finally:
        journal.close()


def test_pave_dispatch_preserves_sandbox_before_state_over_deployment_unknown(tmp_path):
    deploy_blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    deploy_blank[947:1020, 1580:1860] = (0, 200, 255)
    taps = []

    class FakeDevice:
        control = SimpleNamespace(sleep=lambda s: None)

        def tap(self, x, y, delay=0.0):
            taps.append((round(x), round(y)))

        def capture(self):
            return deploy_blank

    vision = SimpleNamespace(
        page=lambda img, verify=True: "sandbox" if isinstance(img, str) and img == "after" else "deployment",
        frame_clear=lambda img: True,
        action_buttons=lambda img, rect=None: {"occupy": (1400, 500, 0.95)},
        tile_truce=lambda img: None,
        joined=lambda img, rect=None: "攻占" if rect == (750, 20, 1190, 125) else "",
        deploy_button_enabled=lambda img: True,
        labeled_checkbox=lambda img, labels, rect: (1335, 842),
        checked=lambda img, x, y: False,
        deployment_status=lambda img, slot, cx=None: "outside",
    )
    profile = Profile(account="测试", main_city=Point("主城", 100, 100))
    journal = Journal(tmp_path / "runtime.sqlite", "pkg|测试|100|100")
    try:
        game = Game(FakeDevice(), vision, profile, journal, tmp_path, lambda *a: None)
        game.account_checked = True
        game.active_slots = {1, 2, 3, 4, 5}
        game.guard_slots = set()
        game.ensure_avatar_page = lambda group="main": None
        game.go_to = lambda pt: deploy_blank
        game.save_image = lambda *a, **kw: None
        game._settle_dispatch_prompts = lambda img, pol, name: "after"
        # 出征页无头像返回 unknown，退回沙盘后仍是 stationary —— 绝不能因 stationary != unknown 假确认！
        markers = iter([{"state": "unknown"}, {"state": "stationary"}])
        game.marker_for = lambda img, pol: next(markers, {"state": "stationary"})

        policy = profile.teams[1]
        obs = Observation("main:2", state="outside", marker_state="stationary",
                          strength=33000, maximum=33000, wounded=False)
        ident = journal.begin_pave("main:2", "路线1", 0, "攻占 (200,200)", "199,200", "fp")
        with pytest.raises(PaveUnknown):
            game.pave_dispatch(policy, obs, (200, 200), ident, check_strength=False)
    finally:
        journal.close()


def test_decide_allows_backup_return_under_busy_marker_and_explains_low_grain():
    profile = Profile(
        account="测试",
        main_city=Point("主城", 784, 563),
        targets=[Point("冰面", 768, 609, enabled=True)],
        merit_backup=Point("云梦泽", 796, 549, enabled=True),
        backup_enabled=True,
        food_enabled=False,
        food_low=100000,
    )
    policy = profile.teams[1]
    policy.role = "merit"
    policy.minimum = 95

    # 1) 在备用点征兵中（marker_state == "busy"），但兵力 32144/33000 已达 95% (31350) -> 立即回主城
    obs_backup = Observation(
        "main:2", state="outside", marker_state="busy",
        strength=32144, maximum=33000, wounded=False, location=(796, 549),
    )
    d_ret = decide(profile, policy, obs_backup, 56213, phase="backup")
    assert d_ret.action == "return"

    # 2) 未达出击下限时（25000 < 31350），保持等待不提前回城
    obs_backup.strength = 25000
    assert decide(profile, policy, obs_backup, 56213, phase="backup").action == "wait"

    # 3) 主城低兵力且当前粮草低于 food_low 时，明确说明是因粮草不足暂不调动备用点
    obs_home_low = Observation(
        "main:1", state="home", marker_state="idle",
        strength=11382, maximum=33000, wounded=False, auto_refill=True, location=(784, 563),
    )
    d_low = decide(profile, policy, obs_home_low, 56213, phase="")
    assert d_low.action == "wait"
    assert "低于阈值 100000" in d_low.reason and "暂不调动备用点" in d_low.reason


def test_worker_backup_recheck_interval_and_auto_refill_persistence(tmp_path):
    account_dir = tmp_path / "account-test"
    sessions_dir = account_dir / "sessions"
    session_folder = sessions_dir / "20261204-130000"
    session_folder.mkdir(parents=True)

    profile = Profile(account="测试", main_city=Point("主城", 100, 100))
    profile.teams[0].auto_refill_pending = True
    profile_path = account_dir / "profile.json"
    profile_path.write_text(json.dumps(profile.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    journal = Journal(sessions_dir / "runtime.sqlite", "pkg|测试|100|100")
    try:
        worker = Worker(profile, session_folder, command="run", dry_run=False)
        worker.journal = journal

        # 1) auto_refill_synced 自动落盘清零 auto_refill_pending
        worker.publish("auto_refill_synced", {"team": "main:1", "auto_refill": True})
        saved = json.loads(profile_path.read_text(encoding="utf-8"))
        t1 = next(t for t in saved["teams"] if t["group"] == "main" and t["slot"] == 1)
        assert t1["auto_refill"] is True and t1["auto_refill_pending"] is None

        # 2) phase == "backup" 且角标为 busy 时，满 180s 即触发抽查，无需傻等 1200s
        journal.set_phase("main:2", "backup")
        worker.started_at = time.time() - 200
        worker.last_progress["main:2"] = time.time() - 200
        assert worker.recheck_due("main:2", {"state": "busy"}) is True
    finally:
        journal.close()


def test_vision_unknown_page_caps_wide_strip_upscaling(monkeypatch):
    seen_limits = []

    class FakeOCR:
        def __init__(self):
            self.text_det = SimpleNamespace(limit_side_len=736, limit_type="min")

        def __call__(self, crop, use_cls=False, use_det=True):
            seen_limits.append((crop.shape[:2], self.text_det.limit_side_len))
            return [], None

    fake = FakeOCR()
    monkeypatch.setattr("rapidocr_onnxruntime.RapidOCR", lambda **kwargs: fake)
    v = Vision()
    fake.text_det.limit_side_len = 480
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # 2026-12-07 真帧：完全压回原生高度会让 175px 高的月卡条把「一键领取」读成「键领取」，
    # 复核改为允许最多 2× 原生放大；750x90 扁长条因此取 180（1500 宽仍在 1920 预算内），
    # 既不放任 480 的全量插值，也不退回读不清的 128。调用后恢复 480。
    v._scan_region(img, (600, 990, 1350, 1080))
    assert seen_limits == [((90, 750), 180)]
    assert fake.text_det.limit_side_len == 480
