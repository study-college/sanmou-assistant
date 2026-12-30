"""2026-12-29：解除 8 处冗余多重强绑定的离线回归测试。"""
from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from sanmou_assistant.game import Game
from sanmou_assistant.journal import Journal
from sanmou_assistant.models import Observation, Point, Profile
from sanmou_assistant.vision import Text, Vision


def _text(label: str, x: float = 100, y: float = 100) -> Text:
    return Text(label, .99, x, y, (x - 20, y - 10, x + 20, y + 10))


def _bare_vision() -> Vision:
    v = Vision.__new__(Vision)
    v.connection_prompt = lambda im: (None, None)
    v.bandit_assist_prompt = lambda im: None
    v.confirm_dialog = lambda im: None
    v.battle_retreat_prompt = lambda im: None
    v.stamina_insufficient_prompt = lambda im: None
    v.pave_stamina_prompt = lambda im: None
    v.supply_prompt = lambda im: None
    v.chat_close_point = lambda im: None
    v.channel_menu_panel = lambda im: None
    v.sandbox_badge = lambda im: False
    v.deploy_button_enabled = lambda im: False
    v.enemy_warning = lambda im: None
    v.war_summary_button = lambda im: None
    v.navigation_back_point = lambda im: None
    v.joined = lambda *a, **kw: ""
    v.read = lambda *a, **kw: []
    v.find = lambda *a, **kw: None
    v._page_headers = lambda im: []
    return v


@pytest.mark.parametrize("hero_count,army_text,staminas,expected_strength,expected_stamina", [
    (1, "450/500", ["体力 180"], (450, 500), 180),
    (2, "9800/10000", ["体力 160", "体力 142"], (9800, 10000), 142),
])
def test_full_team_reads_one_or_two_hero_lineups(hero_count, army_text, staminas, expected_strength, expected_stamina):
    v = Vision.__new__(Vision)
    v.page = lambda im: "team"
    v.refill_checkbox = lambda im: None
    v.checked = lambda *a: None

    def fake_read(image, rect=(0, 0, 1920, 1080), minimum=.62, scale=1):
        if rect == (1360, 385, 1905, 565):
            return [_text(army_text, 1500, 420), _text("100/100", 1500, 520)]
        if rect == (410, 365, 1345, 657):
            spans = [_text(st, 500 + i * 300, 625) for i, st in enumerate(staminas[:hero_count])]
            return spans
        return []

    v.read = fake_read
    obs = v.full_team(np.zeros((1080, 1920, 3), np.uint8), "main:1")
    assert (obs.strength, obs.maximum) == expected_strength
    assert obs.supply == 100
    assert obs.stamina == expected_stamina
    assert obs.wounded is False


@pytest.mark.parametrize("army_text,hero_staminas,expected_strength,expected_stamina", [
    ("450/500", ["180/200"], (450, 500), 180),
    ("9800/10000", ["155/200", "130/200"], (9800, 10000), 130),
])
def test_read_overview_reads_one_or_two_hero_lineups(army_text, hero_staminas, expected_strength, expected_stamina):
    game = Game.__new__(Game)

    def fake_read(image, rect=(0, 0, 1920, 1080), minimum=.62, scale=1):
        if rect == (1325, 475, 1800, 607):
            return [_text(army_text, 1450, 510), _text("100/100", 1450, 575)]
        if rect == (477, 374, 1304, 666):
            return [_text(st, 600 + i * 250, 635) for i, st in enumerate(hero_staminas)]
        return []

    game.v = SimpleNamespace(read=fake_read)
    obs = game.read_overview(np.zeros((1080, 1920, 3), np.uint8), "main:1")
    assert (obs.strength, obs.maximum) == expected_strength
    assert obs.supply == 100
    assert obs.stamina == expected_stamina
    assert obs.wounded is False


def test_city_buildings_page_accepts_single_building_card():
    v = _bare_vision()
    v.find = lambda im, labels, rect=None, exact=False: _text("请选择建筑") if "请选择建筑" in labels else None
    v.joined = lambda im, rect=None: "仓库" if rect == (0, 710, 1900, 820) else ""
    assert v._page(np.zeros((1080, 1920, 3), np.uint8)) == "city_buildings"


def test_alliance_page_accepts_nation_header_with_single_feature():
    v = _bare_vision()
    v._page_headers = lambda im: [_text("国家", 250, 40)]
    v.find = lambda im, labels, rect=None, exact=False: _text("官职") if "官职" in labels else None
    assert v._page(np.zeros((1080, 1920, 3), np.uint8)) == "alliance"


def test_verify_target_accepts_left_heading_name_without_level():
    from sanmou_assistant.game import GameError

    game = Game.__new__(Game)
    game.v = SimpleNamespace(
        map_coordinates=lambda im: (796, 549),
        joined=lambda im, rect=None: "",
        read=lambda im, rect=None, minimum=.62: [_text("云梦泽", 350, 310)],
    )
    game.verify_target(None, Point(name="云梦泽", x=796, y=549, expected_name="云梦泽"))

    game.v.read = lambda im, rect=None, minimum=.62: [_text("其他城池", 350, 310)]
    with pytest.raises(GameError, match="目标名称不符"):
        game.verify_target(None, Point(name="云梦泽", x=796, y=549, expected_name="云梦泽"))


def test_transfer_dispatch_continues_without_auto_refill_checkbox(tmp_path):
    profile = Profile(account="测试", main_city=Point(x=100, y=100))
    journal = Journal(tmp_path / "runtime.sqlite", "test")
    try:
        state = {"submitted": False}
        blank = np.zeros((1080, 1920, 3), np.uint8)
        gold = cv2.cvtColor(np.full((1080, 1920, 3), (25, 180, 220), np.uint8), cv2.COLOR_HSV2BGR)

        def find(im, labels, rect=None, exact=False):
            if "出征" in labels:
                return _text("出征", 1651, 992)
            if "调动" in labels:
                return _text("调动", 1250, 300)
            return None

        vision = SimpleNamespace(
            find=find,
            page=lambda im, verify=True: "deployment",
            joined=lambda im, rect=None: "调动" if rect == (750, 20, 1190, 125) else "",
            deployment_status=lambda *a: "marching" if state["submitted"] else "home",
            deployment_strength=lambda *a, **kw: 33000,
            labeled_checkbox=lambda *a, **kw: None,
            checked=lambda *a, **kw: None,
            deploy_button_enabled=lambda *a, **kw: True,
        )

        def tap(x, y, *a):
            if (round(x), round(y)) == (1717, 984):
                state["submitted"] = True

        device = SimpleNamespace(tap=tap, control=SimpleNamespace(sleep=lambda _s: None))
        game = Game(device, vision, profile, journal, tmp_path, lambda *a: None)
        game.account_checked = True
        game.reopen_target = lambda point: blank
        game.capture = lambda *a, **kw: gold
        policy = profile.teams[0]
        obs = Observation(policy.key, state="home", strength=33000, maximum=33000, wounded=False)
        game._dispatch(policy, obs, Point(name="营帐", x=644, y=285, actions=["transfer"]), "transfer")
        assert state["submitted"] is True
    finally:
        journal.close()
