"""2026-12-09 实机复盘回归：亲卫拉线兵力缓存续命死循环与征满立刻重读。"""

import time

from PySide6.QtWidgets import QApplication

from sanmou_assistant.models import Observation, Point, Profile, TeamPolicy, guard_at_refill_building
from sanmou_assistant.worker import Worker


class _FakeJournal:
    def pending(self, _key):
        return []

    def phase(self, _key):
        return ""

    def set_phase(self, _key, _phase):
        pass

    def close(self):
        pass


class _GuardLineGame:
    def __init__(self, hud, scan_obs):
        self.account_checked = True
        self.grain = 1_000_000
        self.hud = hud
        self.scan_obs = scan_obs
        self.scanned = 0
        self.dispatched = []
        self.recalls = []
        self.logs = []

    def read_all_marker_states(self, groups=None):
        return dict(self.hud)

    def scan_team(self, policy):
        self.scanned += 1
        return self.scan_obs

    def ensure_sandbox(self):
        pass

    def log(self, message, level="INFO"):
        self.logs.append((level, message))

    def dispatch(self, policy, obs, point, kind):
        self.dispatched.append((policy.key, kind, (point.x, point.y), obs.strength))

    def recall(self, policy, obs, **kwargs):
        self.recalls.append((policy.key, kwargs))


def _make_guard_line_worker(tmp_path):
    guard = TeamPolicy(slot=1, group="guard", role="line", minimum=95, refill_enabled=False)
    backup = Point(name="云梦泽", x=796, y=549, actions=["attack", "occupy", "guard"])
    target = Point(name="冰面", x=768, y=592, actions=["march"])
    profile = Profile(
        teams=[guard],
        line_targets=[target],
        line_backups={guard.key: backup},
    )
    worker = Worker(profile, tmp_path, command="run", dry_run=False)
    worker.journal = _FakeJournal()
    worker.guard_slots = {1}
    return worker, profile, guard


def test_line_hud_snapshot_does_not_refresh_cache_timestamp(tmp_path):
    """整帧快照抄出的旧兵力绝不能刷新 line_snapshot 时间戳，否则 45s 轮询会无限续命 TTL。"""
    app = QApplication.instance() or QApplication([])
    worker, _profile, guard = _make_guard_line_worker(tmp_path)
    original_ts = time.time() - 60.0  # 1 分钟前缓存，尚未过期（TTL=180s）
    worker.line_snapshot[guard.key] = (20913, 33000, original_ts)
    worker.line_last_marker[guard.key] = "transfer_stay"

    full_obs = Observation(
        guard.key, state="outside", strength=33000, maximum=33000,
        location=(796, 549), wounded=False,
        marker_state="transfer_stay", marker_label="调动停留",
    )
    game = _GuardLineGame(
        hud={guard.key: {"state": "transfer_stay", "label": "调动停留", "confidence": 0.98}},
        scan_obs=full_obs,
    )

    # 缓存未过期：走整帧快照，不飞镜头读队，且缓存时间戳不能被改新
    worker.process_line(game)
    assert game.scanned == 0
    assert worker.line_snapshot[guard.key][2] == original_ts

    # 时间推进超过 TTL 后必须触发完整重读并立刻派出
    worker.line_snapshot[guard.key] = (20913, 33000, time.time() - worker.LINE_STRENGTH_TTL - 1.0)
    worker.process_line(game)
    assert game.scanned == 1
    assert game.dispatched == [(guard.key, "line", (768, 592), 33000)]

    worker.deleteLater()
    app.processEvents()


def test_guard_line_recruit_done_forces_immediate_reread_and_dispatch(tmp_path):
    """亲卫从自然征兵切回可派态（如调动停留）时，即使缓存和冷却都未到期，也立刻重读并出击。"""
    app = QApplication.instance() or QApplication([])
    worker, _profile, guard = _make_guard_line_worker(tmp_path)
    worker.line_snapshot[guard.key] = (20913, 33000, time.time())
    worker.line_last_marker[guard.key] = "guard_recruiting"
    worker.guard_refill_next[guard.key] = time.time() + 500.0

    full_obs = Observation(
        guard.key, state="outside", strength=33000, maximum=33000,
        location=(796, 549), wounded=False,
        marker_state="transfer_stay", marker_label="调动停留",
    )
    game = _GuardLineGame(
        hud={guard.key: {"state": "transfer_stay", "label": "调动停留", "confidence": 0.98}},
        scan_obs=full_obs,
    )

    worker.process_line(game)
    assert game.scanned == 1
    assert guard.key not in worker.guard_refill_next
    assert game.dispatched == [(guard.key, "line", (768, 592), 33000)]

    worker.deleteLater()
    app.processEvents()


def test_guard_recruiting_snapshot_without_location_treated_as_in_building(tmp_path):
    """自然征兵角标本身就是已在补兵建筑内的证据，整帧快照无坐标也不应误报“坐标未读到”。"""
    app = QApplication.instance() or QApplication([])
    worker, profile, guard = _make_guard_line_worker(tmp_path)
    logs = []
    worker.event.connect(lambda k, v: logs.append(v) if k == "log" else None)

    obs = Observation(
        guard.key, state="recruiting", strength=20913, maximum=33000,
        location=None, wounded=False,
        marker_state="guard_recruiting", marker_label="自然征兵",
    )
    assert guard_at_refill_building(profile, guard, obs) is True

    game = _GuardLineGame(hud={}, scan_obs=obs)
    assert worker.guard_refill_wait(game, guard, obs) is True
    assert game.recalls == []
    assert not any("坐标未读到" in str(item.get("message", "")) for item in logs)

    worker.deleteLater()
    app.processEvents()


def test_guard_marching_without_strength_skips_unknown_strength_log(tmp_path):
    """亲卫行军中且兵力缓存已清时应直接安静等待，不再误报“亲卫兵力/上限未读到”。"""
    app = QApplication.instance() or QApplication([])
    worker, _profile, guard = _make_guard_line_worker(tmp_path)
    events = []
    worker.event.connect(lambda k, v: events.append((k, v)))

    obs = Observation(
        guard.key, state="marching", strength=None, maximum=33000,
        location=None, wounded=None,
        marker_state="march", marker_label="行军",
    )
    game = _GuardLineGame(hud={}, scan_obs=obs)
    assert worker.guard_refill_wait(game, guard, obs) is True
    assert game.recalls == []
    assert not any(
        k == "log" and "兵力/上限未读到" in str(v.get("message", ""))
        for k, v in events
    )

    worker.deleteLater()
    app.processEvents()
