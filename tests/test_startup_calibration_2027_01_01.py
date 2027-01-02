from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import sanmou_assistant.transport as transport_mod
import sanmou_assistant.worker as worker_mod
from sanmou_assistant.game import Game
from sanmou_assistant.models import Point, Profile
from sanmou_assistant.transport import Control, Device
from sanmou_assistant.vision import Text
from sanmou_assistant.worker import Worker


def _span(text: str, score: float, x0: float, y0: float, x1: float, y1: float) -> Text:
    return Text(text=text, score=score, x=(x0 + x1) / 2, y=(y0 + y1) / 2, box=(x0, y0, x1, y1))


def test_calibrate_home_uses_only_return_badge_and_coord_without_reading_nickname(tmp_path):
    """主城校准只认正中央金色回城圆章与纯数字坐标，不读也不比对任何玩家昵称。"""
    frame = np.full((1080, 1920, 3), 80, dtype=np.uint8)

    class FakeVision:
        def page(self, image, verify=True):
            return "sandbox"

        def map_coordinates(self, image):
            return (776, 578)

        def read(self, image, rect=(0, 0, 1920, 1080)):
            raise AssertionError("主城校准不应再去 OCR 读取玩家昵称区域")

        def find(self, image, labels, rect=(0, 0, 1920, 1080), exact=False):
            if "回城" in labels and rect == (880, 440, 1040, 585):
                return _span("回城", 0.998, 925, 535, 1000, 567)
            return None

    taps = []
    device = SimpleNamespace(tap=lambda x, y, delay=0: taps.append((x, y)), capture=lambda: frame, control=Control())
    profile = Profile(account="配置标签甲", main_city=Point(name="我的主城", x=634, y=124, expected_name="配置标签甲"))
    game = Game(device, FakeVision(), profile, None, tmp_path, lambda *args: None)

    game.calibrate_home(frame)

    assert game.account_checked is True
    assert profile.account == "配置标签甲"
    assert (profile.main_city.x, profile.main_city.y) == (776, 578)
    assert taps == [], "当前帧已展开本人主城详情时不应再发任何点击"


def test_calibrate_home_taps_center_when_bottom_left_is_return_and_never_enters_city(tmp_path):
    """左下角为回城且镜头居中时，原地轻点中心命中主城，绝不点左下角 (90,1000) 进内城。"""
    blank = np.full((1080, 1920, 3), 80, dtype=np.uint8)
    selected = np.full((1080, 1920, 3), 90, dtype=np.uint8)
    taps = []

    class FakeVision:
        def page(self, image, verify=True):
            return "sandbox"

        def active_task_visible(self, image):
            return False

        def map_coordinates(self, image):
            return (776, 578) if image is selected else None

        def find(self, image, labels, rect=(0, 0, 1920, 1080), exact=False):
            if "回城" in labels and rect == (15, 920, 180, 1075):
                return _span("回城", 0.999, 70, 1008, 144, 1039)
            if image is selected and "回城" in labels and rect == (880, 440, 1040, 585):
                return _span("回城", 0.998, 925, 535, 1000, 567)
            return None

    device = SimpleNamespace(
        tap=lambda x, y, delay=0: taps.append((x, y)),
        capture=lambda: selected,
        control=SimpleNamespace(sleep=lambda _: None),
    )
    profile = Profile(account="测试甲", main_city=Point(name="我的主城", x=100, y=200))
    game = Game(device, FakeVision(), profile, None, tmp_path, lambda *args: None)

    game.calibrate_home(blank)

    assert taps == [(960, 512)]
    assert (profile.main_city.x, profile.main_city.y) == (776, 578)


def test_calibrate_home_flings_to_compass_when_home_off_center_in_viewport(tmp_path):
    """主城偏在视口边角时：左下角仍是回城且点中心未中主城，应先滑出视口切为罗盘再点左下角居中。"""
    off_center = np.full((1080, 1920, 3), 80, dtype=np.uint8)
    other_tile = np.full((1080, 1920, 3), 82, dtype=np.uint8)
    compass_view = np.full((1080, 1920, 3), 84, dtype=np.uint8)
    centered = np.full((1080, 1920, 3), 86, dtype=np.uint8)
    home_selected = np.full((1080, 1920, 3), 88, dtype=np.uint8)
    state = {"img": off_center}
    actions = []

    class FakeVision:
        def page(self, image, verify=True):
            return "sandbox"

        def active_task_visible(self, image):
            return False

        def map_coordinates(self, image):
            if image is other_tile:
                return (777, 580)
            if image is home_selected:
                return (776, 578)
            return None

        def find(self, image, labels, rect=(0, 0, 1920, 1080), exact=False):
            if "回城" in labels and rect == (15, 920, 180, 1075):
                return None if image is compass_view else _span("回城", 0.999, 70, 1008, 144, 1039)
            if "回城" in labels and rect == (880, 440, 1040, 585):
                return _span("回城", 0.998, 925, 535, 1000, 567) if image is home_selected else None
            return None

    def tap(x, y, delay=0):
        actions.append(("tap", x, y))
        if (x, y) == (960, 512) and state["img"] is off_center:
            state["img"] = other_tile
        elif (x, y) == (90, 1000):
            assert state["img"] is compass_view, "只允许在左下角切为罗盘后再点 (90,1000)，绝不进内城"
            state["img"] = centered
        elif (x, y) == (960, 512) and state["img"] is centered:
            state["img"] = home_selected

    def swipe(x1, y1, x2, y2, dur=250):
        actions.append(("swipe", x1, x2))
        state["img"] = compass_view

    device = SimpleNamespace(
        tap=tap,
        swipe=swipe,
        capture=lambda: state["img"],
        control=SimpleNamespace(sleep=lambda _: None),
    )
    profile = Profile(account="测试甲", main_city=Point(name="我的主城", x=100, y=200))
    game = Game(device, FakeVision(), profile, None, tmp_path, lambda *args: None)

    game.calibrate_home(off_center)

    assert actions == [("tap", 960, 512), ("swipe", 1550, 350), ("tap", 90, 1000), ("tap", 960, 512)]
    assert (profile.main_city.x, profile.main_city.y) == (776, 578)


def test_device_is_package_foreground_parses_dumpsys_window():
    d = Device("C:/MuMu/mumu-cli.exe", "1", Control())
    d.shell = lambda *args, **kw: (
        "  mCurrentFocus=Window{26e2be1 u0 com.bilibili.nslg/com.bilibili.nslg.MainActivity}\n"
        "  mFocusedApp=ActivityRecord{4b6aacc u0 com.bilibili.nslg/.MainActivity t56}\n"
    )
    assert d.is_package_foreground("com.bilibili.nslg") is True
    assert d.is_package_foreground("com.bilibili.nslg.mi") is False


def test_worker_skips_launch_game_when_package_already_foreground(tmp_path, monkeypatch):
    calls = {"launch": 0, "fg": 0}
    events = []

    class FakeDevice:
        serial, width, height = "test", 1920, 1080
        last_capture = "sandbox"

        def __init__(self, *args, **kwargs):
            self.info = {}

        def connect(self, **kwargs):
            return self.last_capture

        def capture(self):
            return "sandbox"

        def is_package_foreground(self, package):
            calls["fg"] += 1
            return True

        def launch_game(self, package):
            calls["launch"] += 1

        def close(self):
            pass

    class FakeGame:
        last_image = None
        grain = 100000

        def __init__(self, *args, **kwargs):
            pass

        def capture(self, *args, **kwargs):
            return "sandbox"

        def log(self, *args, **kwargs):
            pass

    monkeypatch.setattr(worker_mod, "discover_cli", lambda path: "mumu-cli.exe")
    monkeypatch.setattr(worker_mod, "instances", lambda cli: [])
    monkeypatch.setattr(worker_mod, "Device", FakeDevice)
    monkeypatch.setattr(worker_mod, "Game", FakeGame)
    monkeypatch.setattr(worker_mod, "Vision", lambda *a: SimpleNamespace(page=lambda im, verify=True: "sandbox"))
    monkeypatch.setattr(transport_mod, "run", lambda *args, **kwargs: "6.0.0")

    worker = Worker(Profile(minimize_emulator=False), tmp_path / "session", "launch", True)
    worker.publish = lambda k, v: events.append((k, v))
    worker.run()

    assert calls["fg"] == 1
    assert calls["launch"] == 0, "游戏已在前台焦点时不应再调 launch_game 死等 4 秒"
    assert ("status", "游戏已就绪") in events


def test_startup_unknown_splash_waits_without_calling_ensure_sandbox(tmp_path, monkeypatch):
    calls = {"ensure": 0, "sleep": 0, "close_x": 0}
    pages = iter(["unknown", "unknown", "sandbox"])
    events = []

    class FakeDevice:
        serial, width, height = "test", 1920, 1080
        last_capture = "boot-frame"

        def __init__(self, *args, **kwargs):
            self.info = {}

        def connect(self, **kwargs):
            return self.last_capture

        def capture(self):
            return "boot-frame"

        def launch_game(self, package):
            pass

        def tap(self, *args, **kwargs):
            raise AssertionError("unknown 闪屏页不应触发点击")

        def close(self):
            pass

    class FakeGame:
        last_image = None
        grain = 100000

        def __init__(self, *args, **kwargs):
            pass

        def capture(self, *args, **kwargs):
            return next(pages)

        def ensure_sandbox(self, **kwargs):
            calls["ensure"] += 1
            return "sandbox"

        def save_image(self, *args, **kwargs):
            pass

        def log(self, *args, **kwargs):
            pass

    class FakeVision:
        def __init__(self, *args, **kwargs):
            pass

        def page(self, frame, verify=True):
            return frame

        def close_x_point(self, frame):
            calls["close_x"] += 1
            return None

    monkeypatch.setattr(worker_mod, "discover_cli", lambda path: "mumu-cli.exe")
    monkeypatch.setattr(worker_mod, "instances", lambda cli: [])
    monkeypatch.setattr(worker_mod, "Device", FakeDevice)
    monkeypatch.setattr(worker_mod, "Game", FakeGame)
    monkeypatch.setattr(worker_mod, "Vision", FakeVision)
    monkeypatch.setattr(transport_mod, "run", lambda *args, **kwargs: "6.0.0")

    worker = Worker(Profile(minimize_emulator=False), tmp_path / "session", "launch", True)
    worker.control.sleep = lambda seconds: calls.__setitem__("sleep", calls["sleep"] + 1)
    worker.publish = lambda k, v: events.append((k, v))
    worker.run()

    assert calls["ensure"] == 0, "启动阶段遇 unknown 闪屏不应套娃调用 ensure_sandbox"
    assert calls["sleep"] == 2
    assert calls["close_x"] == 2
    assert ("status", "游戏已就绪") in events


def test_ensure_hide_on_skips_reopening_when_options_already_verified():
    game = Game.__new__(Game)
    taps = []
    game.d = SimpleNamespace(
        tap=lambda *a, **kw: taps.append(a),
        swipe=lambda *a, **kw: taps.append(("swipe", a)),
        control=SimpleNamespace(sleep=lambda _s: None),
    )
    game.v = SimpleNamespace(
        hide_mode=lambda _im: ("hidden", {"hidden": 0.9, "open": 0.2}),
    )
    game.j = SimpleNamespace(flag=lambda name: name == "hide_options_verified", set_flag=lambda *a: None)
    game.capture = lambda *a, **kw: np.zeros((1080, 1920, 3), dtype=np.uint8)
    game.log = lambda *a, **kw: None

    assert game.ensure_hide_on() == "hidden"
    assert taps == []
