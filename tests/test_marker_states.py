"""铺路到达判定、快路径与角标状态的纯离线单元测试（不连接设备、不依赖本机截图归档）。"""
from __future__ import annotations

import numpy as np

from sanmou_assistant.models import Observation, Point, Profile, decide
from sanmou_assistant.team_states import (
    LEGACY_STATE,
    can_dispatch,
    display_label,
    is_busy,
    is_entrusted,
    is_in_battle,
    is_moving,
    marker_with_home_evidence,
)
from sanmou_assistant.vision import Vision
from sanmou_assistant.worker import needs_detail, pave_at_point


def test_pave_arrival_requires_stationary_at_the_target():
    obs = Observation("main:1", state="outside", location=(10, 20), marker_state="stationary")
    assert pave_at_point(obs, (10, 20))
    assert not pave_at_point(obs, (10, 21))
    # 调动停留是建筑里的停留，不算铺路到点
    for state in ("transfer_stay", "siege_transfer_stay"):
        obs.marker_state = state
        assert not pave_at_point(obs, (10, 20))
    # 没有角标时退回旧判定，保证旧路径不中断
    obs.marker_state = None
    assert pave_at_point(obs, (10, 20))


def test_fast_path_only_reads_details_for_teams_we_might_dispatch():
    assert needs_detail({"state": "stationary"}, False)          # 停留：要读兵力才能派
    assert needs_detail({"state": "idle"}, False)                # 空闲：要读兵力才能派
    assert needs_detail({"state": "training"}, False)            # 智能练兵：等同空闲，可派
    assert needs_detail({"state": "transfer_stay"}, False)       # 营帐里：可能要派
    assert not needs_detail({"state": "busy"}, False)            # 忙碌：不派，省掉详情
    assert not needs_detail({"state": "march"}, False)           # 行军：不派
    assert not needs_detail({"state": "guard"}, False)           # 驻守：不派
    assert needs_detail({"state": "busy"}, True)                 # 有待核对订单：仍要读现场
    assert not needs_detail({"state": "unknown"}, False)         # 未识别：不派，省掉详情
    assert needs_detail(None, False)                             # 没有整帧结果：退回逐队


def test_dispatch_rules_follow_the_learned_states():
    assert (can_dispatch("idle") and can_dispatch("training")
            and can_dispatch("stationary") and can_dispatch("transfer_stay"))
    for state in ("busy", "march", "transfer", "siege_transfer", "guard", "retreat", "fighting",
                  "queued_battle", "unknown", "entrust"):
        assert not can_dispatch(state)
    assert is_busy("busy")
    assert is_in_battle("fighting") and is_in_battle("queued_battle")
    assert is_moving("march") and is_moving("retreat") and is_moving("transfer")
    assert is_moving("siege_transfer")
    assert can_dispatch("siege_transfer_stay") and not is_moving("siege_transfer_stay")


def test_entrust_team_is_left_alone():
    p = Profile(account="测试", main_city=Point(x=100, y=200),
                targets=[Point(name="目标地", x=300, y=280)])
    t = p.teams[0]
    t.role = "merit"
    obs = Observation(t.key, state=LEGACY_STATE["entrust"], strength=33000, maximum=33000,
                      stamina=200, supply=100, wounded=False, marker_state="entrust")
    decision = decide(p, t, obs, 1000000)
    assert decision.action == "wait" and "委托" in decision.reason
    assert not needs_detail({"state": "entrust"}, False)
    assert needs_detail({"state": "entrust"}, True)      # 有待核对订单仍要看现场
    assert is_entrusted("entrust") and not is_entrusted("idle")
    assert display_label("委托", LEGACY_STATE["entrust"], {"marching": "行军"}) == "委托"


def test_home_only_states_require_consistent_location_evidence():
    for state in ("idle", "training"):
        marker = {"state": state, "label": state, "confidence": .9}
        assert marker_with_home_evidence(marker, True)["state"] == state
        assert marker_with_home_evidence(marker, False)["state"] == "unknown"
    stationary = {"state": "stationary", "label": "停留"}
    assert marker_with_home_evidence(stationary, False) is stationary


def test_training_marker_is_dispatchable_like_idle():
    p = Profile(account="测试", main_city=Point(x=100, y=200),
                targets=[Point(name="目标地", x=300, y=280)])
    t = p.teams[0]
    t.role = "merit"
    obs = Observation(t.key, state="home", strength=33000, maximum=33000,
                      stamina=200, supply=100, wounded=False, marker_state="training")
    assert decide(p, t, obs, 1000000).action == "merit"


def test_overview_prefers_marker_label_and_falls_back_to_legacy():
    legacy = {"home": "主城待命", "active": "任务进行中"}
    assert display_label("忙碌", "active", legacy) == "忙碌"
    assert display_label("调动停留", "outside", legacy) == "调动停留"
    assert display_label(None, "home", legacy) == "主城待命"
    assert display_label(None, "别的词", legacy) == "待识别"


def test_team_standing_on_target_keeps_the_configured_action_order():
    p = Profile(account="测试", main_city=Point(x=100, y=200),
                targets=[Point(name="目标地", x=300, y=280, actions=["attack", "guard", "occupy", "march"])])
    t = p.teams[0]
    t.role = "merit"
    obs = Observation(t.key, state="outside", strength=33000, maximum=33000, stamina=100, supply=100,
                      wounded=False, location=(200, 200), marker_state="stationary")
    assert decide(p, t, obs, 1000000).action == "merit"
    assert p.targets[0].actions == ["attack", "guard", "occupy", "march"]
    obs.location = (290, 275)
    assert p.targets[0].actions == ["attack", "guard", "occupy", "march"]


def test_hide_setting_defaults_to_on_and_survives_round_trip():
    p = Profile(account="测试")
    assert p.hide_before_run is True
    restored = Profile.from_dict(p.to_dict())
    assert restored.hide_before_run is True
    restored.hide_before_run = False
    assert Profile.from_dict(restored.to_dict()).hide_before_run is False


def test_needs_detail_skips_wounded_and_busy():
    assert not needs_detail({"state": "wounded"}, False)
    assert not needs_detail({"state": "busy"}, False)
    assert needs_detail({"state": "wounded"}, True)   # 有待核对订单仍要读现场


def test_old_hide_setting_name_is_migrated():
    legacy = Profile(account="测试").to_dict()
    legacy.pop("hide_before_run")
    legacy["close_hide_before_run"] = False
    assert Profile.from_dict(legacy).hide_before_run is False


def test_frame_clear_rejects_synthetic_whiteout_fog_and_accepts_vivid_hud():
    vision = Vision.__new__(Vision)
    washed_fog = np.full((1080, 1920, 3), 232, dtype=np.uint8)
    assert vision.frame_clear(washed_fog) is False
    vivid_hud = np.full((1080, 1920, 3), (40, 120, 210), dtype=np.uint8)
    assert vision.frame_clear(vivid_hud) is True
