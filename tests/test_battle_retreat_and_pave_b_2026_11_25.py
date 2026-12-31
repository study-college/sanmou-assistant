from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from sanmou_assistant.game import Game, LineRefillUnavailable
from sanmou_assistant.journal import Journal
from sanmou_assistant.models import Observation, PaveRoute, Point, Profile, TeamPolicy
from sanmou_assistant.vision import Text, Vision
from sanmou_assistant.worker import Worker


class _FakeControl:
    def checkpoint(self):
        pass

    def sleep(self, seconds):
        pass


class _FakeDevice:
    def __init__(self, frames):
        self._frames = list(frames)
        self.taps = []
        self.swipes = []
        self.control = _FakeControl()

    def capture(self):
        return self._frames.pop(0) if len(self._frames) > 1 else self._frames[0]

    def tap(self, x, y, delay=0):
        self.taps.append((round(x), round(y)))

    def swipe(self, x0, y0, x1, y1, ms=250):
        self.swipes.append((x0, y0, x1, y1))


def _make_stub_vision(spans_by_region):
    """不加载 OCR 模型的轻量化 Vision，按矩形返回预设文字 span。"""
    v = Vision.__new__(Vision)
    v.control = _FakeControl()
    v.page_cache = {}
    v._page_ctx = None
    v.saw_text = False
    v.ocr = None

    def read(image, rect=(0, 0, 1920, 1080), minimum=0.62, scale=1):
        out = []
        x0, y0, x1, y1 = rect
        for t in spans_by_region:
            if x0 <= t.x <= x1 and y0 <= t.y <= y1 and t.score >= minimum:
                out.append(t)
        return out

    v.read = read
    v.joined = lambda image, rect=(0, 0, 1920, 1080): " | ".join(t.text for t in read(image, rect))
    v.connection_prompt = lambda image: (None, None)
    v.bandit_assist_prompt = lambda image: None
    v.chat_close_point = lambda image: None
    v.channel_menu_panel = lambda image: None
    v.sandbox_badge = lambda image, minimum=0.75: False
    v.deploy_button_enabled = lambda image: False
    v._page_headers = lambda image: []
    v.enemy_warning = lambda image: None
    v.war_summary_button = lambda image: None
    v.navigation_back_point = lambda image, require_title=True: None
    return v


def test_battle_retreat_prompt_detection_and_missing_button_guard():
    img = np.zeros((1080, 1920, 3), np.uint8)
    full_spans = [
        Text("提示", 1.0, 960.0, 388.5, (905, 364, 1015, 413)),
        Text("本场战斗后部队将会撤退，确认吗？", 0.99, 954.0, 539.0, (688, 523, 1220, 555)),
        Text("取消", 1.0, 731.5, 657.0, (694, 637, 769, 677)),
        Text("确定", 0.999, 1189.0, 657.0, (1152, 637, 1226, 677)),
    ]
    v = _make_stub_vision(full_spans)
    info = v.battle_retreat_prompt(img)
    assert info is not None
    assert info["cancel_point"] == (732, 657)
    assert info["confirm_point"] == (1189, 657)
    assert v._page(img) == "battle_retreat_confirm"

    # 旧版战斗撤退文案同样识别
    legacy = _make_stub_vision([
        Text("提示", 1.0, 960.0, 388.5, (905, 364, 1015, 413)),
        Text("部队处于战斗状态，是否确认撤退？", 0.98, 954.0, 539.0, (688, 523, 1220, 555)),
        Text("取消", 1.0, 731.5, 657.0, (694, 637, 769, 677)),
        Text("确定", 0.999, 1189.0, 657.0, (1152, 637, 1226, 677)),
    ])
    assert legacy._page(img) == "battle_retreat_confirm"

    # 缺少取消按钮或标题不符时保守返回 None，绝不盲点
    missing_cancel = _make_stub_vision(full_spans[:2] + [full_spans[3]])
    assert missing_cancel.battle_retreat_prompt(img) is None
    assert missing_cancel._page(img) == "unknown"


def test_global_battle_retreat_prompt_clicks_cancel_in_sandbox_transition_and_dispatch(tmp_path):
    popup = np.full((1080, 1920, 3), 10, np.uint8)
    sandbox = np.full((1080, 1920, 3), 20, np.uint8)
    info = {"body": "本场战斗后部队将会撤退，确认吗？", "cancel_point": (732, 657), "confirm_point": (1189, 657)}

    class V:
        def page(self, image, verify=True):
            return "battle_retreat_confirm" if int(image[0, 0, 0]) == 10 else "sandbox"

        def battle_retreat_prompt(self, image):
            return info if int(image[0, 0, 0]) == 10 else None

        def frame_clear(self, image):
            return True

    profile = Profile(account="测试", main_city=Point("主城", 600, 280))
    journal = Journal(tmp_path / "runtime.sqlite", "scope")
    events = []
    # 1) ensure_sandbox 全局恢复
    dev = _FakeDevice([popup, sandbox])
    game = Game(dev, V(), profile, journal, tmp_path, lambda k, v: events.append((k, v)))
    res = game.ensure_sandbox(refresh_grain=False)
    assert int(res[0, 0, 0]) == 20
    assert dev.taps == [(732, 657)]
    assert (1189, 657) not in dev.taps

    # 2) wait_transition 切页等待中弹出
    dev2 = _FakeDevice([sandbox])
    game2 = Game(dev2, V(), profile, journal, tmp_path, lambda k, v: None)
    res2 = game2.wait_transition(popup, expected=("sandbox",))
    assert int(res2[0, 0, 0]) == 20
    assert dev2.taps == [(732, 657)]

    # 3) clear_dispatch_prompt 出征确认链中兜底
    dev3 = _FakeDevice([sandbox])
    game3 = Game(dev3, V(), profile, journal, tmp_path, lambda k, v: None)
    assert game3.clear_dispatch_prompt(popup) == "battle_retreat_confirm"
    assert dev3.taps == [(732, 657)]
    journal.close()


def test_locate_team_skips_center_tap_when_fighting_or_active_task_visible(tmp_path):
    frame = np.zeros((1080, 1920, 3), np.uint8)
    profile = Profile(account="测试", main_city=Point("主城", 600, 280))
    journal = Journal(tmp_path / "runtime.sqlite", "scope")

    for marker_state, active_task, should_tap_center in [
        ("fighting", False, False),
        ("march", False, False),
        ("stationary", True, False),
        ("stationary", False, True),
    ]:
        class V:
            def page(self, image, verify=True):
                return "sandbox"

            def frame_clear(self, image):
                return True

            def home_team_visible(self, image, slot):
                return False

            def map_coordinates(self, image):
                return None

            def active_task_visible(self, image):
                return active_task

        dev = _FakeDevice([frame])
        game = Game(dev, V(), profile, journal, tmp_path, lambda k, v: None)
        game.read_team_marker = lambda img, slot, s=marker_state: {"state": s, "label": s, "confidence": 0.99, "wounded": False}
        game.locate_team(4)
        assert ((960, 539) in dev.taps) is should_tap_center
    journal.close()


def test_pave_option_b_outside_tile_low_strength_continues_without_stopping(tmp_path):
    """方案 B：城外普通土地铺路掉兵低于出击下限时不停队、不要求一键补兵，直接继续铺下一段。"""
    profile = Profile(account="测试", main_city=Point("主城", 600, 280))
    profile.pave_routes = [
        PaveRoute(name="路线A", team="main:1", points=[[400, 400], [300, 300]],
                  enabled=True, rally_point=Point("营帐A", 520, 310, enabled=True)),
    ]
    profile.teams[0].role = "pave"
    profile.teams[0].route = "路线A"
    profile.teams[0].min_mode = "percent"
    profile.teams[0].minimum = 90
    profile.teams[0].refill_enabled = False  # 未开启一键补兵也不应在城外拦截
    profile.normalize()

    (tmp_path / "s").mkdir()
    worker = Worker(profile, tmp_path / "s", command="run", dry_run=False)
    worker.journal = Journal(tmp_path / "runtime.sqlite", worker._scope())
    worker.present_slots = {1, 2, 3, 4, 5}
    fp = worker.pave_fingerprint(profile.pave_routes[0])
    worker.journal.set_pave("路线A", 0, "running", "", fingerprint=fp)

    calls = []
    # 停在城外铺路点 (400,400)，兵力掉到 18000/33000 (54.5% < 90%)
    at_tile = Observation("main:1", state="outside", location=(400, 400),
                          strength=18000, maximum=33000, wounded=False,
                          marker_state="stationary", marker_label="停留")

    class FakeGame:
        account_checked = True
        reserved_teams = set()

        def read_all_marker_states(self):
            return {1: {"state": "stationary", "label": "停留", "confidence": 0.97}}

        def scan_pave_team(self, policy):
            return Observation(policy.key, state="outside", location=(400, 400),
                               wounded=False, note="铺路快照", marker_state="stationary", marker_label="停留")

        def scan_team(self, policy):
            return at_tile

        def pave_dispatch(self, policy, obs, target, ident, *, check_strength=True):
            calls.append((tuple(target), check_strength))

        def ensure_sandbox(self, *a, **kw):
            pass

        def log(self, *a, **kw):
            pass

    worker.pave_strength["main:1"] = (18000, 33000, False)
    worker.process_pave(FakeGame())
    assert "路线A" not in worker.pave_finished
    assert calls == [((300, 300), False)]
    worker.journal.close()


def test_pave_dispatch_skips_refill_when_check_strength_is_false(tmp_path):
    """Game.pave_dispatch(..., check_strength=False) 在城外无一键补兵按钮且兵力低于下限时直接出征。"""
    from tests.test_pave import RefillPaveVision, observation, stub_game

    image = np.zeros((1080, 1920, 3), np.uint8)
    image[947:1020, 1580:1860] = (0, 200, 255)
    vision = RefillPaveVision([15000], card_status="outside", has_button=False)
    game = stub_game(tmp_path, vision, image)
    policy = next(t for t in game.p.teams if t.key == "main:2")
    policy.refill_enabled = True
    policy.min_mode, policy.minimum = "percent", 90
    obs = observation("main:2", "outside", (400, 400), strength=15000)
    states = iter([{"state": "stationary"}, {"state": "march"}])
    game.read_team_marker = lambda img, slot: next(states)
    ident = game.j.begin_pave("main:2", "路线A", 1, "攻占 (300, 300)", "400,400", "fp")
    game.pave_dispatch(policy, obs, (300, 300), ident, check_strength=False)
    assert (1717, 984) in game.d.taps
    game.j.close()


def test_overview_logs_split_by_working_team_and_click_live_row(tmp_path):
    import json
    from PySide6.QtWidgets import QApplication
    from sanmou_assistant.ui import Window

    app = QApplication.instance() or QApplication([])
    p = Profile(account="测试", main_city=Point("主城", 600, 280))
    p.pave_routes = [PaveRoute(name="铺路 1", team="main:1", points=[[400, 400]], enabled=True)]
    p.teams[0].role, p.teams[0].route = "pave", "铺路 1"
    p.teams[1].role = "line"
    p.normalize()
    (tmp_path / "active-profile.json").write_text(json.dumps(p.to_dict(), ensure_ascii=False), encoding="utf-8")

    window = Window(tmp_path)
    tab_keys = [window.overview_log_tabs.tabData(i) for i in range(window.overview_log_tabs.count())]
    assert tab_keys == ["main:1", "main:2", "system", "all"]
    # 默认展示第一支工作队伍的专属日志
    assert window._current_overview_log_key() == "main:1"

    window.append_log({"time": "20:00:01", "level": "INFO", "message": "已校验主城 (600, 280)"})
    window.handle_event("decision", {"team": "main:1", "action": "pave", "reason": "铺路第 1 段"})
    window.handle_event("decision", {"team": "main:2", "action": "line", "reason": "拉线驻守"})
    window.append_log({"time": "20:00:04", "level": "WARN", "message": "主城 1 队 正在重读坐标"})

    # 1 队标签只看 1 队日志，不混入 2 队与系统日志
    texts_1 = [window.recent_events.item(i).text() for i in range(window.recent_events.count())]
    assert len(texts_1) == 2
    assert all("主城 1 队" in t for t in texts_1)

    # 点击上方队伍表第 2 行联动切到 2 队日志
    window._on_live_row_clicked(1, 1)
    assert window._current_overview_log_key() == "main:2"
    texts_2 = [window.recent_events.item(i).text() for i in range(window.recent_events.count())]
    assert len(texts_2) == 1 and "拉线驻守" in texts_2[0]

    # 切到系统标签只看全局日志
    window.overview_log_tabs.setCurrentIndex(tab_keys.index("system"))
    texts_sys = [window.recent_events.item(i).text() for i in range(window.recent_events.count())]
    assert len(texts_sys) == 1 and "已校验主城" in texts_sys[0]

    # 清空显示同时清空各分队与全量显示
    window.clear_log_button.click()
    assert window.recent_events.count() == 0
    assert not window.team_event_histories
    window.close()
    app.processEvents()


def test_tile_truce_detection_and_pave_clear_logging(tmp_path):
    from sanmou_assistant.game import TileTruce

    img = np.zeros((1080, 1920, 3), np.uint8)
    # 1) Vision.tile_truce：有免战 + 同行倒计时 -> 识别；无免战或仅名字含免战无倒计时 -> None
    v_truce = _make_stub_vision([
        Text("主公", 1.0, 418.0, 412.0, (385, 395, 452, 430)),
        Text("免战", 0.99, 410.5, 466.5, (380, 452, 441, 481)),
        Text("00:07:18", 0.98, 665.0, 467.5, (607, 455, 723, 480)),
    ])
    res = v_truce.tile_truce(img)
    assert res == {"seconds": 438, "text": "00:07:18"}

    v_plain = _make_stub_vision([
        Text("主公", 1.0, 418.0, 412.0, (385, 395, 452, 430)),
        Text("粮食", 0.99, 411.0, 466.0, (380, 450, 442, 482)),
        Text("3700/小时", 0.99, 655.5, 467.0, (588, 453, 723, 481)),
    ])
    assert v_plain.tile_truce(img) is None

    # 2) Game.pave_dispatch 在免战期直接抛 TileTruce，绝不点击攻占进出征页
    from tests.test_pave import MarkerVision, observation, stub_game
    class TruceVision(MarkerVision):
        def tile_truce(self, image):
            return {"seconds": 438, "text": "00:07:18"}

    (tmp_path / "g").mkdir()
    game = stub_game(tmp_path / "g", TruceVision(), img)
    policy = game.p.teams[0]
    obs = observation(policy.key, "outside", (948, 712))
    ident = game.j.begin_pave(policy.key, "铺路 2", 0, "攻占 (951,713)", "948,712", "fp")
    with pytest.raises(TileTruce) as exc_info:
        game.pave_dispatch(policy, obs, (951, 713), ident)
    assert exc_info.value.seconds == 438
    assert exc_info.value.remaining == "00:07:18"
    assert (1350, 350) not in game.d.taps  # 未点攻占
    game.j.close()

    # 3) Worker.process_pave 遇到免战地块直接跳过推进下一段，不傻等、不留 pending
    profile = Profile(account="测试", main_city=Point("主城", 790, 563))
    profile.pave_routes = [PaveRoute(name="铺路 2", team="main:3", points=[[951, 713]], enabled=True)]
    profile.teams[2].role, profile.teams[2].route = "pave", "铺路 2"
    profile.normalize()
    sdir = tmp_path / "s"
    sdir.mkdir()
    worker = Worker(profile, sdir, command="run", dry_run=False)
    worker.journal = Journal(tmp_path / "w.sqlite", worker._scope())
    worker.active_slots = {1, 2, 3, 4, 5}
    logs = []
    at_tile = Observation("main:3", state="outside", location=(948, 712),
                          strength=30000, maximum=33000, wounded=False,
                          marker_state="stationary", marker_label="停留")

    class FakeTruceGame:
        account_checked = True
        reserved_teams = set()
        def read_all_marker_states(self):
            return {3: {"state": "stationary", "label": "停留", "confidence": 0.97}}
        def scan_team(self, policy):
            return at_tile
        def pave_dispatch(self, policy, obs, target, ident, *, check_strength=True):
            raise TileTruce("目标地块 (951,713) 当前处于免战期（剩余 00:07:18），暂不可攻占",
                            seconds=438, remaining="00:07:18")
        def ensure_sandbox(self, *a, **kw):
            pass
        def log(self, message, level="INFO"):
            logs.append((level, message))

    worker.process_pave(FakeTruceGame())
    assert any("免战期" in msg and "00:07:18" in msg and "直接跳过" in msg for _lvl, msg in logs)
    assert not worker.journal.pending("main:3")
    assert worker.journal.pave_progress("铺路 2")["status"] == "done"
    assert "pave:铺路 2" not in worker.retry_at
    worker.journal.close()
