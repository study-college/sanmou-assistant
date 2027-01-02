"""单格小型主城（战时主城）适配与托管（managed）状态免扰契约回归测试。

只依赖产品源码，公开仓库与本地主仓均可直接独立运行。
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sanmou_assistant.game import Game
from sanmou_assistant.models import (
    Observation,
    PaveRoute,
    Point,
    Profile,
    TeamPolicy,
    bandit_decision,
    decide,
    line_decision,
)
from sanmou_assistant.team_states import (
    ENTRUSTED,
    LEGACY_STATE,
    STATES,
    can_dispatch,
    display_label,
    is_entrusted,
)
from sanmou_assistant.transport import Control
from sanmou_assistant.vision import Text
from sanmou_assistant.worker import Worker, needs_detail


def _span(text: str, score: float, x0: float, y0: float, x1: float, y1: float) -> Text:
    return Text(text=text, score=score, x=(x0 + x1) / 2, y=(y0 + y1) / 2, box=(x0, y0, x1, y1))


# ---------- 1. 托管（managed）状态：等价委托的免扰契约 ----------


def test_managed_state_is_registered_and_equivalent_to_entrust():
    assert STATES["managed"] == "托管"
    assert LEGACY_STATE["managed"] == "marching"
    assert "managed" in ENTRUSTED and "entrust" in ENTRUSTED
    assert not can_dispatch("managed")
    assert is_entrusted("managed") and is_entrusted("entrust")
    assert not is_entrusted("idle") and not is_entrusted("stationary")
    assert display_label("托管", LEGACY_STATE["managed"], {"marching": "行军"}) == "托管"


def test_managed_team_never_opens_detail_or_recheck(tmp_path):
    assert needs_detail({"state": "managed"}, False) is False
    assert needs_detail({"state": "managed"}, True) is True

    worker = Worker(Profile(), tmp_path, command="run", dry_run=False)
    assert worker.recheck_due("main:2", {"state": "managed"}) is False
    assert worker.recheck_due("main:3", {"state": "entrust"}) is False


@pytest.mark.parametrize("role", ["merit", "bandits", "line"])
def test_managed_team_always_waits_across_core_decisions(role):
    target = Point(name="前线", x=200, y=200, actions=["guard", "march"])
    profile = Profile(
        account="测试角色",
        main_city=Point(name="我的主城", x=100, y=100),
        targets=[target],
        line_targets=[target],
    )
    policy = TeamPolicy(slot=2, group="main", role=role, minimum=80, refill_enabled=True)
    obs = Observation(
        policy.key,
        state=LEGACY_STATE["managed"],
        location=(160, 160),
        strength=12000,
        maximum=30000,
        stamina=150,
        supply=100,
        wounded=False,
        auto_refill=True,
        marker_state="managed",
        marker_label="托管",
    )
    if role == "line":
        d = line_decision(policy, obs, target=target)
    elif role == "bandits":
        d = bandit_decision(profile, policy, obs, grain=2_000_000)
    else:
        d = decide(profile, policy, obs, grain=2_000_000, phase="backup")
    assert d.action == "wait"
    assert "托管" in d.reason


def test_managed_guard_team_never_recalled_by_guard_refill_wait(tmp_path):
    profile = Profile(account="测试", main_city=Point(name="我的主城", x=100, y=100))
    worker = Worker(profile, tmp_path, command="run", dry_run=False)
    policy = TeamPolicy(slot=1, group="guard", role="merit", minimum=80)
    obs = Observation(
        policy.key,
        state=LEGACY_STATE["managed"],
        location=(220, 220),
        strength=5000,
        maximum=30000,
        wounded=False,
        marker_state="managed",
        marker_label="托管",
    )
    called = []
    fake_game = SimpleNamespace(recall=lambda *a, **kw: called.append(a))
    assert worker.guard_refill_wait(fake_game, policy, obs) is True
    assert called == []


# ---------- 2. 单格小型主城（战时主城）识别与校准 ----------


def test_small_city_return_badge_falls_back_to_tight_box_when_neighbor_name_merges(tmp_path):
    """单格小型主城紧邻其他玩家主城导致宽框 OCR 粘连时，窄框复查仍准确识别本人主城。"""
    frame = np.full((1080, 1920, 3), 80, dtype=np.uint8)
    rects_seen = []

    class FakeVision:
        def page(self, image, verify=True):
            return "sandbox"

        def map_coordinates(self, image):
            return (790, 813)

        def find(self, image, labels, rect=(0, 0, 1920, 1080), exact=False):
            rects_seen.append(rect)
            # 模拟宽框 (880,440,1040,585) 因右侧紧邻玩家铭牌粘连成「回城青云挽鹤」而 exact 失败
            if "回城" in labels and rect == (905, 518, 1018, 580):
                return _span("回城", 0.999, 926, 536, 999, 566)
            return None

    device = SimpleNamespace(tap=lambda *a, **kw: None, capture=lambda: frame, control=Control())
    profile = Profile(account="测试角色", main_city=Point(name="我的主城", x=790, y=813))
    game = Game(device, FakeVision(), profile, None, tmp_path, lambda *a: None)

    assert game.main_city_selected(frame) is True
    assert (880, 440, 1040, 585) in rects_seen
    assert (905, 518, 1018, 580) in rects_seen

    game.calibrate_home(frame)
    assert (profile.main_city.x, profile.main_city.y) == (790, 813)


def test_small_city_calibrate_home_flings_up_to_five_times_to_reach_compass(tmp_path):
    """单格小型主城在偏远视距下需多于 3 次甩滑出视口时，最多 5 次甩滑切罗盘后再居中。"""
    off_center = np.full((1080, 1920, 3), 80, dtype=np.uint8)
    other_tile = np.full((1080, 1920, 3), 82, dtype=np.uint8)
    compass_view = np.full((1080, 1920, 3), 84, dtype=np.uint8)
    centered = np.full((1080, 1920, 3), 86, dtype=np.uint8)
    home_selected = np.full((1080, 1920, 3), 88, dtype=np.uint8)
    state = {"img": off_center, "swipes": 0}
    actions = []

    class FakeVision:
        def page(self, image, verify=True):
            return "sandbox"

        def active_task_visible(self, image):
            return False

        def map_coordinates(self, image):
            if image is other_tile:
                return (791, 813)
            if image is home_selected:
                return (790, 813)
            return None

        def find(self, image, labels, rect=(0, 0, 1920, 1080), exact=False):
            if "回城" in labels and rect == (15, 920, 180, 1075):
                return None if image is compass_view else _span("回城", 0.999, 70, 1008, 144, 1039)
            if "回城" in labels and rect == (880, 440, 1040, 585):
                return _span("回城", 0.999, 926, 536, 999, 566) if image is home_selected else None
            return None

    def tap(x, y, delay=0):
        actions.append(("tap", x, y))
        if (x, y) == (960, 512) and state["img"] is off_center:
            state["img"] = other_tile
        elif (x, y) == (90, 1000):
            assert state["img"] is compass_view
            state["img"] = centered
        elif (x, y) == (960, 512) and state["img"] is centered:
            state["img"] = home_selected

    def swipe(x1, y1, x2, y2, dur=250):
        state["swipes"] += 1
        actions.append(("swipe", state["swipes"]))
        if state["swipes"] >= 4:
            state["img"] = compass_view

    device = SimpleNamespace(
        tap=tap,
        swipe=swipe,
        capture=lambda: state["img"],
        control=SimpleNamespace(sleep=lambda _: None),
    )
    profile = Profile(account="测试角色", main_city=Point(name="我的主城", x=100, y=200))
    game = Game(device, FakeVision(), profile, None, tmp_path, lambda *a: None)

    game.calibrate_home(off_center)

    assert state["swipes"] == 4
    assert ("tap", 90, 1000) in actions
    assert (profile.main_city.x, profile.main_city.y) == (790, 813)


def test_small_city_calibrate_home_falls_back_to_539_when_512_misses_tile(tmp_path):
    """单格小型主城罗盘居中后，若 (960,512) 未点中任何地块，允许补点一次 (960,539) 命中。"""
    compass_view = np.full((1080, 1920, 3), 80, dtype=np.uint8)
    centered = np.full((1080, 1920, 3), 84, dtype=np.uint8)
    missed = np.full((1080, 1920, 3), 85, dtype=np.uint8)
    home_selected = np.full((1080, 1920, 3), 88, dtype=np.uint8)
    state = {"img": compass_view}
    taps = []

    class FakeVision:
        def page(self, image, verify=True):
            return "sandbox"

        def active_task_visible(self, image):
            return False

        def map_coordinates(self, image):
            return (790, 813) if image is home_selected else None

        def find(self, image, labels, rect=(0, 0, 1920, 1080), exact=False):
            if "回城" in labels and rect == (15, 920, 180, 1075):
                return None
            if "回城" in labels and rect == (880, 440, 1040, 585):
                return _span("回城", 0.999, 926, 536, 999, 566) if image is home_selected else None
            return None

    def tap(x, y, delay=0):
        taps.append((x, y))
        if (x, y) == (90, 1000):
            state["img"] = centered
        elif (x, y) == (960, 512):
            state["img"] = missed
        elif (x, y) == (960, 539):
            state["img"] = home_selected

    device = SimpleNamespace(
        tap=tap,
        capture=lambda: state["img"],
        control=SimpleNamespace(sleep=lambda _: None),
    )
    profile = Profile(account="测试角色", main_city=Point(name="我的主城", x=100, y=200))
    game = Game(device, FakeVision(), profile, None, tmp_path, lambda *a: None)

    game.calibrate_home(compass_view)

    assert taps == [(90, 1000), (960, 512), (960, 539)]
    assert (profile.main_city.x, profile.main_city.y) == (790, 813)
