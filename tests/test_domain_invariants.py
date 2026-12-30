"""跨模块核心游戏领域不变量契约测试（替代散文重复叮嘱：亲卫边界、委托免扰、低粮隔离）。"""
from __future__ import annotations

from types import SimpleNamespace
import pytest

from sanmou_assistant.journal import Journal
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
from sanmou_assistant.target_ops import set_backup_point, switch_primary_target
from sanmou_assistant.worker import Worker, needs_detail


def test_guard_teams_forbidden_from_bandits_and_never_use_main_city_reserve_transfer():
    """亲卫队（guard:1..3）：游戏禁止讨伐（讨贼自动拒绝），低兵不用主城预备兵也不走武勋备用调动。"""
    profile = Profile(
        account="测试角色",
        main_city=Point(name="主城", x=100, y=100),
        targets=[Point(name="前线", x=150, y=150, actions=["attack", "march"])],
        backup_enabled=True,
        merit_backup=Point(name="备用营", x=120, y=120, actions=["transfer"]),
    )
    for slot in (1, 2, 3):
        guard_bandit = TeamPolicy(slot=slot, group="guard", role="bandits", minimum=80)
        obs_full = Observation(
            guard_bandit.key, state="home", strength=30000, maximum=30000,
            stamina=150, supply=100, wounded=False, auto_refill=True, marker_state="idle",
        )
        bd = bandit_decision(profile, guard_bandit, obs_full, grain=2_000_000, food_gate=False)
        assert bd.action == "wait", f"亲卫队 {guard_bandit.key} 严禁参与讨贼"

        guard_merit = TeamPolicy(slot=slot, group="guard", role="merit", minimum=80)
        # 在主城低兵：等待建筑内自动补兵，绝不触发主队借预备兵的 transfer
        obs_low_home = Observation(
            guard_merit.key, state="home", location=(100, 100), strength=10000, maximum=30000,
            stamina=150, supply=100, wounded=False, auto_refill=True, marker_state="idle",
        )
        d_home = decide(profile, guard_merit, obs_low_home, grain=2_000_000)
        assert d_home.action == "wait" and "一键补兵" in d_home.reason

        # 在野外非建筑格低兵：只能先触发 guard_return 回主城/已知建筑，绝不直派或点一键补兵
        obs_low_wild = Observation(
            guard_merit.key, state="outside", location=(180, 180), strength=10000, maximum=30000,
            stamina=150, supply=100, wounded=False, auto_refill=True, marker_state="stationary",
        )
        d_wild = decide(profile, guard_merit, obs_low_wild, grain=2_000_000)
        assert d_wild.action == "guard_return"


@pytest.mark.parametrize("role", ["merit", "bandits", "line"])
def test_entrust_teams_are_never_dispatched_recalled_refilled_or_detail_scanned(role):
    """委托（entrust）队伍：全模块不派、不回、不补、无未决单不开详情。"""
    target = Point(name="目标点", x=200, y=200, actions=["guard", "march"])
    profile = Profile(
        account="测试角色",
        main_city=Point(name="主城", x=100, y=100),
        targets=[target],
        line_targets=[target],
    )
    policy = TeamPolicy(slot=1, group="main", role=role, minimum=80, refill_enabled=True)
    obs = Observation(
        policy.key, state="marching", location=(160, 160), strength=12000, maximum=30000,
        stamina=150, supply=100, wounded=False, auto_refill=True,
        marker_state="entrust", marker_label="委托",
    )
    assert needs_detail({"state": "entrust"}, has_pending=False) is False
    if role == "line":
        d = line_decision(policy, obs, target=target)
    else:
        d = decide(profile, policy, obs, grain=2_000_000, phase="backup")
    assert d.action == "wait"


def test_low_grain_only_gates_merit_dispatch_and_merit_backup_transfer(tmp_path):
    """低粮恢复只约束刷武勋新出征与武勋备用调动；备用达标回城、讨贼、拉线均不受低粮阻塞。"""
    target = Point(name="前线", x=220, y=220, actions=["guard", "march"])
    backup = Point(name="备用营", x=130, y=130, actions=["transfer"])
    profile = Profile(
        account="测试角色",
        main_city=Point(name="主城", x=100, y=100),
        targets=[target],
        line_targets=[target],
        backup_enabled=True,
        merit_backup=backup,
        food_enabled=True,
        food_low=500_000,
        food_recover=1_000_000,
    )
    merit_team = profile.teams[0]
    merit_team.role = "merit"
    bandit_team = profile.teams[1]
    bandit_team.role = "bandits"
    line_team = profile.teams[2]
    line_team.role = "line"

    worker = Worker(profile, tmp_path, command="run", dry_run=False)
    worker.journal = Journal(tmp_path / "runtime.sqlite", "scope-food")
    worker.merit_active = False
    try:
        low_grain_game = SimpleNamespace(grain=100_000)

        # 1. 武勋满兵新出征 & 主城低兵调动备用点：受低粮与 food_recovery 拦截
        worker.merit_active = True
        obs_merit_ready = Observation(
            merit_team.key, state="home", strength=30000, maximum=30000,
            stamina=150, supply=100, wounded=False, auto_refill=True, marker_state="idle",
        )
        assert worker.team_decision(low_grain_game, merit_team, obs_merit_ready, food_recovery=True).action == "wait"

        obs_merit_low = Observation(
            merit_team.key, state="home", strength=10000, maximum=30000,
            stamina=150, supply=100, wounded=False, auto_refill=True, marker_state="idle",
        )
        assert worker.team_decision(low_grain_game, merit_team, obs_merit_low, food_recovery=True).action == "wait"

        # 2. 武勋备用点已征够出击下限回主城（return）：不受低粮与 food_recovery 拦截
        worker.journal.set_phase(merit_team.key, "backup")
        obs_backup_ready = Observation(
            merit_team.key, state="outside", location=(130, 130), strength=28000, maximum=30000,
            stamina=150, supply=100, wounded=False, auto_refill=True, marker_state="busy",
        )
        assert worker.team_decision(low_grain_game, merit_team, obs_backup_ready, food_recovery=True).action == "return"

        # 3. 无刷武勋队时讨贼不受低粮阻塞；拉线在任何粮草下均不受阻塞
        worker.merit_active = False
        obs_bandit = Observation(
            bandit_team.key, state="home", strength=30000, maximum=30000,
            stamina=150, supply=100, wounded=False, auto_refill=True, marker_state="idle",
        )
        assert worker.team_decision(low_grain_game, bandit_team, obs_bandit, food_recovery=True).action == "bandits"

        obs_line = Observation(
            line_team.key, state="home", strength=30000, maximum=30000,
            stamina=150, supply=100, wounded=False, auto_refill=True, marker_state="idle",
        )
        assert line_decision(line_team, obs_line, target=target).action == "line"
    finally:
        worker.journal.close()


@pytest.mark.parametrize("mode", ["merit", "line"])
def test_hot_target_update_always_drops_camera_view_and_keeps_pending_orders(tmp_path, mode):
    """消融失败模式门禁：任何目标/调动点热更新在轮次边界生效时必须调用 game.drop_view() 且不丢在途未决订单。"""
    profile = Profile(
        account="测试角色",
        main_city=Point(name="主城", x=100, y=100),
        targets=[Point(name="旧武勋", x=200, y=200, actions=["attack", "march"])],
        line_targets=[Point(name="旧拉线", x=210, y=210, actions=["guard", "march"])],
    )
    profile.teams[0].role = "merit"
    profile.teams[1].role = "line"

    worker = Worker(profile, tmp_path / f"s_{mode}", command="run", dry_run=False)
    worker.folder.mkdir(parents=True, exist_ok=True)
    worker.journal = Journal(tmp_path / f"rt_{mode}.sqlite", f"scope-{mode}")
    try:
        pending_id = worker.journal.prepare("main:1", mode, "在途未决行动")
        dropped = []
        game = SimpleNamespace(p=profile, drop_view=lambda: dropped.append(True), log=lambda *a, **kw: None)

        if mode in ("merit", "line"):
            updated, _ = switch_primary_target(profile, mode=mode, address="新坐标(350,360)")
        worker.queue_target_update(updated, source="agent")
        assert worker.apply_pending_updates(game) is True
        assert len(dropped) == 1
        assert any(row[0] == pending_id for row in worker.journal.pending("main:1"))
    finally:
        worker.journal.close()


def test_orphan_pave_settlement_cleans_in_memory_route_state(tmp_path):
    """消融失败模式门禁：铺路路线取消分配并按现场结清孤儿订单时，同步清除内存中的 pave_finished 与 retry_at 陈旧键。"""
    profile = Profile(account="测试角色", main_city=Point(name="主城", x=100, y=100))
    profile.teams[1].role = "pave"
    profile.teams[1].route = "废弃路线"
    route = PaveRoute(name="废弃路线", team="main:2", points=[[120, 120]], enabled=True)
    profile.pave_routes = [route]

    worker = Worker(profile, tmp_path / "orphan", command="run", dry_run=False)
    worker.folder.mkdir(parents=True, exist_ok=True)
    worker.journal = Journal(tmp_path / "orphan.sqlite", "scope-orphan")
    worker.active_slots = {1, 2}
    worker.guard_slots = set()
    try:
        fp = worker.pave_fingerprint(route)
        worker.journal.begin_pave("main:2", "废弃路线", 0, "攻占 (120,120)", "100,100", fp)
        worker.pave_finished.add("废弃路线")
        worker.pave_finished_reasons["废弃路线"] = "旧暂停"
        worker.retry_at["pave:废弃路线"] = 9999999999.0

        # 用户删除/取消分配该路线
        worker.profile.pave_routes = []
        worker.profile.teams[1].role = "merit"
        obs_home = Observation(
            "main:2", state="home", location=(100, 100), strength=30000, maximum=30000,
            wounded=False, marker_state="idle",
        )
        worker.observe_team = lambda _g, _p: obs_home
        game = SimpleNamespace(log=lambda *a, **kw: None)
        worker.settle_orphan_pave_orders(game)

        assert worker.journal.pending("main:2") == []
        assert "废弃路线" not in worker.pave_finished
        assert "废弃路线" not in worker.pave_finished_reasons
        assert "pave:废弃路线" not in worker.retry_at
    finally:
        worker.journal.close()
