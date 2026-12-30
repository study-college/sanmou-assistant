"""2026-12-04 架构复盘专项修复回归：冷却期免空扫详情、批读最小子集、状态词表统一与亿级武勋换算。"""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
import time

import pytest

from sanmou_assistant.journal import Journal
from sanmou_assistant.models import Observation, Point, Profile, TeamPolicy
from sanmou_assistant.worker import Worker


def _make_worker(tmp_path):
    profile = Profile(
        account="测试角色",
        main_city=Point(name="主城", x=100, y=100),
        targets=[Point(name="目标点", x=120, y=120, actions=["march"])],
    )
    for team in profile.teams[:3]:
        team.role = "merit"
    worker = Worker(profile, tmp_path, command="run", dry_run=False)
    worker.journal = Journal(tmp_path / "runtime.sqlite", "scope-a")
    worker.active_slots = {1, 2, 3}
    worker.guard_slots = set()
    return worker


def test_cooldown_team_skips_detail_scan_and_batch_scopes_to_needed_teams(tmp_path):
    worker = _make_worker(tmp_path)
    teams = worker.profile.teams[:3]
    # main:1 在 retry_at 冷却中；main:2 在行军免扫；仅 main:3 空闲需读详情并出击。
    worker.retry_at["main:1"] = time.time() + 120
    worker.retry_reason["main:1"] = "目标点 的 行军 未进入出征页"

    scanned = []
    batch_contexts = []
    dispatched = []

    class FakeGame:
        grain = 2_000_000
        account_checked = True

        def read_all_marker_states(self, groups=None):
            return {
                1: {"state": "idle", "label": "空闲", "confidence": 1.0},
                2: {"state": "march", "label": "行军", "confidence": 0.99},
                3: {"state": "idle", "label": "空闲", "confidence": 1.0},
            }

        def remembered_identity(self, key):
            return ""

        @contextmanager
        def team_reading_batch(self, policies):
            batch_contexts.append(tuple(p.key for p in policies))
            yield

        def scan_team(self, policy, marker_hint=None):
            scanned.append(policy.key)
            return Observation(
                policy.key, state="home", strength=30000, maximum=30000,
                stamina=150, supply=100, wounded=False, auto_refill=True,
                marker_state="idle", marker_label="空闲",
            )

        def dispatch(self, policy, obs, point, kind):
            dispatched.append((policy.key, point.name, kind))

        def ensure_sandbox(self, **kwargs):
            return "sandbox"

        def log(self, *args, **kwargs):
            pass

    try:
        game = FakeGame()
        decisions = []
        worker.event.connect(lambda k, v: decisions.append(v) if k == "decision" else None)
        worker.process_team_batch(game, teams)

        # 冷却中的 main:1 与行军中的 main:2 均不应打开详情页，批读上下文只包含 main:3
        assert scanned == ["main:3"]
        assert batch_contexts == [("main:3",)]
        assert dispatched == [("main:3", "目标点", "merit")]
        d1 = next(d for d in decisions if d["team"] == "main:1")
        assert d1["action"] == "wait" and "稍后自动重读并重试" in d1["reason"]

        # 冷却到期后，main:1 恢复完整扫描并正常出击
        worker.retry_at["main:1"] = time.time() - 1
        scanned.clear()
        batch_contexts.clear()
        dispatched.clear()
        worker.process_team_batch(game, teams[:2])
        assert scanned == ["main:1"]
        assert batch_contexts == [("main:1",)]
        assert dispatched == [("main:1", "目标点", "merit")]
    finally:
        worker.journal.close()


@pytest.mark.parametrize("moving_marker", ["march", "transfer", "siege_transfer", "retreat"])
def test_guard_refill_wait_does_not_recall_moving_guard_teams(tmp_path, moving_marker):
    profile = Profile(main_city=Point(name="主城", x=100, y=100))
    guard = TeamPolicy(slot=1, group="guard", role="merit", minimum=90)
    profile.teams.append(guard)
    worker = Worker(profile, tmp_path, command="run", dry_run=False)
    recalls = []

    class FakeGame:
        def recall(self, policy, obs, **kwargs):
            recalls.append((policy.key, kwargs))

    obs = Observation(
        guard.key, state="outside", location=(200, 200),
        strength=15000, maximum=30000, wounded=False,
        marker_state=moving_marker, marker_label="移动中",
    )
    assert worker.guard_refill_wait(FakeGame(), guard, obs) is True
    assert recalls == []




def test_check_merit_uses_hundred_million_unit_for_yi(tmp_path):
    worker = _make_worker(tmp_path)
    try:
        events = []
        worker.event.connect(lambda k, v: events.append((k, v)))
        game = SimpleNamespace(read_merit=lambda: (120_000_000, "1.2亿"), log=lambda *a, **kw: None)
        worker.check_merit(game)
        merit = [v for k, v in events if k == "merit"]
        assert merit and merit[0]["unit"] == 100_000_000
    finally:
        worker.journal.close()
