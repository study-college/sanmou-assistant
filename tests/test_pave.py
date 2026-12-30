import time

import numpy as np
import pytest

from sanmou_assistant.game import (Game, GameError, LineRefillUnavailable,
                                   PavePointUnavailable, PaveUnknown)
from sanmou_assistant.journal import Journal
from sanmou_assistant.models import (Observation, PaveRoute, Point, Profile,
                                     pave_summary)
from sanmou_assistant.worker import Worker


class FakeGame:
    def __init__(self, worker, observations):
        self.worker = worker
        self.observations = observations
        self.calls = []
        self.account_checked = True
        self.reserved_teams = set()
        self.unknown = False
        self.unavailable = False

    def scan_team(self, policy):
        self.calls.append(("scan", policy.key))
        return self.observations[policy.key]

    def pave_dispatch(self, policy, obs, target, ident):
        self.calls.append(("pave", policy.key, tuple(target), ident))
        if self.unknown:
            raise PaveUnknown("测试：提交结果未知")
        if self.unavailable:
            raise PavePointUnavailable(f"测试：{target} 没有攻占")

    def ensure_sandbox(self):
        self.calls.append(("sandbox",))

    def log(self, *args):
        pass


def make_profile(points, team="main:2"):
    profile = Profile(account="测试", main_city=Point(name="主城", x=600, y=280))
    profile.pave_routes = [PaveRoute(name="路线A", team=team, points=points, enabled=True)]
    return profile


def observation(key, state, location, strength=33000, wounded=False):
    return Observation(key, observed_at=time.time(), state=state, strength=strength,
                       maximum=33000, wounded=wounded, location=location)


def make_worker(tmp_path, profile):
    worker = Worker(profile, tmp_path, command="run", dry_run=False)
    worker.journal = Journal(tmp_path / "runtime.sqlite", "scope")
    return worker


def progress(worker, route="路线A"):
    return worker.journal.pave_progress(route)


def seeded(worker, idx=0, status="running", note="", origin="100,100"):
    fingerprint = worker.pave_fingerprint(worker.profile.pave_routes[0])
    worker.journal.set_pave("路线A", idx, status, note, fingerprint=fingerprint, origin=origin)
    return fingerprint


def pave_calls(game):
    return [call for call in game.calls if call[0] == "pave"]


def test_pave_dispatches_first_segment_from_home(tmp_path):
    worker = make_worker(tmp_path, make_profile([[400, 400], [300, 300]]))
    game = FakeGame(worker, {"main:2": observation("main:2", "home", (100, 100))})
    worker.process_pave(game)
    assert len(pave_calls(game)) == 1
    state = progress(worker)
    assert state["idx"] == 0 and state["status"] == "running"
    assert worker.journal.pending("main:2") == []
    assert state["intent"] == ""


def test_unknown_pave_return_to_different_base_recovers_without_skipping_target(tmp_path):
    worker = make_worker(tmp_path, make_profile([[400, 400]]))
    route = worker.profile.pave_routes[0]
    worker.journal.begin_pave(route.team, route.name, 0, "target", "100,100", worker.pave_fingerprint(route))
    worker.journal.db.execute("UPDATE pave SET updated=0")
    worker.journal.db.commit()
    game = FakeGame(worker, {route.team: observation(route.team, "outside", (600, 300))})
    worker.process_pave(game)
    # 停在别处：先把未确认订单结清为"恢复中"，不跳过目标；下一轮再派当前段。
    assert not pave_calls(game)
    worker.process_pave(game)
    assert pave_calls(game)[0][2] == (400, 400)
    assert progress(worker)["idx"] == 0 and progress(worker)["status"] == "running"
    worker.process_pave(game)
    assert pave_calls(game)[0][2] == (400, 400)


def test_edited_completed_route_keeps_team_reserved_before_progress_reset(tmp_path):
    worker = make_worker(tmp_path, make_profile([[400, 400]]))
    seeded(worker, idx=1, status="done")
    worker.profile.pave_routes[0].points = [[300, 300]]
    assert worker.pave_team_keys() == {"main:2"}
    policy = next(t for t in worker.profile.teams if t.key == "main:2")
    game = FakeGame(worker, {policy.key: observation(policy.key, "home", (100, 100))})
    assert worker.team_decision(game, policy, game.observations[policy.key], False).action == "wait"
    worker.process_pave(game)
    assert pave_calls(game)[0][2] == (300, 300)


def test_generic_observation_does_not_settle_pave_or_assign_merit_phase(tmp_path):
    worker = make_worker(tmp_path, make_profile([[400, 400]]))
    ident = worker.journal.begin_pave("main:2", "路线A", 0, "攻占 (400, 400)",
                                     "100,100", worker.pave_fingerprint(worker.profile.pave_routes[0]))
    game = FakeGame(worker, {"main:2": observation("main:2", "marching", None)})
    policy = next(t for t in worker.profile.teams if t.key == "main:2")
    worker.observe_team(game, policy)
    assert worker.journal.pending(policy.key)[0][0] == ident
    assert worker.journal.phase(policy.key) != "merit"
    worker.process_pave(game)
    assert worker.journal.pending(policy.key) == []
    assert progress(worker)["status"] == "running"


def test_pave_first_segment_can_start_from_a_standing_team(tmp_path):
    worker = make_worker(tmp_path, make_profile([[400, 400]]))
    seeded(worker, idx=0, status="idle", origin="")
    game = FakeGame(worker, {"main:2": observation("main:2", "outside", (580, 250))})
    worker.process_pave(game)
    assert len(pave_calls(game)) == 1


def test_pave_waits_while_team_is_marching(tmp_path):
    worker = make_worker(tmp_path, make_profile([[400, 400], [300, 300]]))
    seeded(worker, note="(400,400)")
    game = FakeGame(worker, {"main:2": observation("main:2", "marching", None)})
    worker.process_pave(game)
    assert not pave_calls(game)


def test_pave_advances_after_arrival_and_dispatches_next(tmp_path):
    worker = make_worker(tmp_path, make_profile([[400, 400], [300, 300]]))
    seeded(worker, note="(400,400)")
    game = FakeGame(worker, {"main:2": observation("main:2", "outside", (400, 400))})
    worker.process_pave(game)
    assert len(pave_calls(game)) == 1
    state = progress(worker)
    assert state["idx"] == 1 and state["status"] == "running" and state["note"] == "(300,300)"


def test_pave_full_recheck_at_target_does_not_dispatch_duplicate(tmp_path):
    worker = make_worker(tmp_path, make_profile([[400, 400]]))
    seeded(worker)
    game = FakeGame(worker, {})
    readings = iter([observation("main:2", "outside", (399, 400)),
                     observation("main:2", "outside", (400, 400))])
    game.scan_team = lambda policy: (game.calls.append(("scan", policy.key)), next(readings))[1]
    worker.process_pave(game)
    assert not pave_calls(game)
    assert progress(worker)["idx"] == 1 and progress(worker)["status"] == "done"


def test_pave_missing_location_after_full_recheck_waits_without_dispatch(tmp_path):
    worker = make_worker(tmp_path, make_profile([[400, 400]]))
    seeded(worker)
    game = FakeGame(worker, {"main:2": observation("main:2", "outside", None)})
    worker.process_pave(game)
    assert not pave_calls(game)
    assert progress(worker)["idx"] == 0 and progress(worker)["status"] == "running"


def test_pave_marks_done_after_last_point(tmp_path):
    worker = make_worker(tmp_path, make_profile([[400, 400]]))
    seeded(worker, note="(400,400)")
    game = FakeGame(worker, {"main:2": observation("main:2", "outside", (400, 400))})
    worker.process_pave(game)
    state = progress(worker)
    assert state["idx"] == 1 and state["status"] == "done"
    assert not pave_calls(game)


def test_pave_resumes_when_team_returns_home_mid_route(tmp_path):
    worker = make_worker(tmp_path, make_profile([[400, 400], [300, 300]]))
    seeded(worker, note="(400,400)")
    game = FakeGame(worker, {"main:2": observation("main:2", "home", (100, 100))})
    worker.process_pave(game)
    # 铺路就是多阶段：队伍停下来了（哪怕在家）就恢复当前段，不再用"回城后继续"开关挡着。
    assert pave_calls(game)[0][2] == (400, 400)


def test_pave_resume_after_wounding_retries_unfinished_segment(tmp_path):
    profile=make_profile([[400,400],[300,300]])
    profile.pave_routes[0].resume_after_return=True
    worker=make_worker(tmp_path,profile)
    seeded(worker)
    game=FakeGame(worker,{"main:2":observation("main:2","wounded",(100,100),wounded=True)})
    worker.process_pave(game)
    assert progress(worker)["idx"]==0 and progress(worker)["status"]=="recovering"
    assert not pave_calls(game)
    game.observations["main:2"]=observation("main:2","home",(100,100),strength=12000)
    worker.process_pave(game)
    assert pave_calls(game)[0][2]==(400,400)
    assert progress(worker)["status"]=="running" and progress(worker)["idx"]==0


def test_pave_completed_segment_is_not_lost_when_next_starts_from_home(tmp_path):
    worker=make_worker(tmp_path,make_profile([[400,400],[300,300]]))
    seeded(worker,idx=1,status="idle")
    game=FakeGame(worker,{"main:2":observation("main:2","home",(100,100))})
    worker.process_pave(game)
    assert pave_calls(game)[0][2]==(300,300)
    assert progress(worker)["idx"]==1


def test_pave_night_or_long_occupation_never_expires_an_active_segment(tmp_path):
    worker=make_worker(tmp_path,make_profile([[400,400]]))
    seeded(worker)
    worker.journal.db.execute("UPDATE pave SET updated=?",(time.time()-7200,));worker.journal.db.commit()
    game=FakeGame(worker,{"main:2":observation("main:2","active",(570,242))})
    worker.process_pave(game)
    assert not pave_calls(game) and progress(worker)["status"]=="running"
    assert progress(worker)["idx"]==0


def test_pave_no_longer_checks_target_ownership_before_repeating(tmp_path):
    # 旧逻辑会导航核对目标归属（pave_point_completed）；0.7.4 只看角标状态，停在别处就恢复当前段。
    profile=make_profile([[400,400],[300,300]])
    worker=make_worker(tmp_path,profile);seeded(worker)
    game=FakeGame(worker,{"main:2":observation("main:2","home",(100,100))})
    worker.process_pave(game)
    assert pave_calls(game)[0][2]==(400,400) and progress(worker)["idx"]==0


def test_pave_next_segment_can_start_from_another_confirmed_standing_location(tmp_path):
    worker = make_worker(tmp_path, make_profile([[400, 400], [300, 300]]))
    seeded(worker, idx=1, status="idle")
    game = FakeGame(worker, {"main:2": observation("main:2", "outside", (600, 300))})
    worker.process_pave(game)
    assert pave_calls(game)[0][2] == (300, 300)


def test_pave_event_carries_progress_and_next_point():
    route = PaveRoute(name="路线A", team="main:2", points=[[400, 400], [300, 300], [560, 235]], enabled=True)
    event = Worker.pave_event(route, "main:2", 2, "idle")
    assert event["done"] == 2 and event["total"] == 3
    assert event["next"] == [560, 235] and event["status"] == "idle"
    done = Worker.pave_event(route, "main:2", 3, "done")
    assert done["next"] is None and done["done"] == done["total"]


def test_pave_skips_consecutive_unavailable_points_and_dispatches_next(tmp_path):
    worker = make_worker(tmp_path, make_profile([[400, 400], [300, 300], [560, 235]]))
    game = FakeGame(worker, {"main:2": observation("main:2", "outside", (100, 100))})

    def dispatch(policy, obs, target, ident):
        game.calls.append(("pave", policy.key, tuple(target), ident))
        if tuple(target) != (560, 235):
            raise PavePointUnavailable(f"测试：{target} 没有攻占")

    game.pave_dispatch = dispatch
    worker.process_pave(game)
    state = progress(worker)
    assert [call[2] for call in pave_calls(game)] == [(400, 400), (300, 300), (560, 235)]
    assert state["idx"] == 2 and state["status"] == "running"
    assert state["intent"] == "" and worker.journal.pending("main:2") == []


def test_pave_startup_skips_all_already_paved_points_in_one_pass(tmp_path):
    worker = make_worker(tmp_path, make_profile([[400, 400], [300, 300], [560, 235]]))
    game = FakeGame(worker, {"main:2": observation("main:2", "outside", (100, 100))})
    game.unavailable = True
    worker.process_pave(game)
    assert len(pave_calls(game)) == 3
    assert progress(worker)["idx"] == 3 and progress(worker)["status"] == "done"
    assert worker.journal.pending("main:2") == []


def test_pave_skip_last_point_marks_route_done(tmp_path):
    worker = make_worker(tmp_path, make_profile([[400, 400]]))
    game = FakeGame(worker, {"main:2": observation("main:2", "home", (100, 100))})
    game.unavailable = True
    worker.process_pave(game)
    state = progress(worker)
    assert state["idx"] == 1 and state["status"] == "done"
    assert worker.journal.pending("main:2") == []


def test_pave_unknown_submit_is_not_replayed_and_keeps_team_reserved(tmp_path):
    worker = make_worker(tmp_path, make_profile([[400, 400]]))
    game = FakeGame(worker, {"main:2": observation("main:2", "home", (100, 100))})
    game.unknown = True
    worker.process_pave(game)
    state = progress(worker)
    assert state["status"] == "dispatching" and state["intent"]
    assert worker.journal.pending("main:2")
    assert worker.pave_team_keys() == {"main:2"}
    worker.retry_at.clear()
    game.calls.clear()
    worker.process_pave(game)
    assert not pave_calls(game)


def test_pave_recovers_at_target_after_restart(tmp_path):
    worker = make_worker(tmp_path, make_profile([[400, 400]]))
    fingerprint = worker.pave_fingerprint(worker.profile.pave_routes[0])
    ident = worker.journal.begin_pave("main:2", "路线A", 0, "攻占 (400, 400)", "100,100", fingerprint)
    game = FakeGame(worker, {"main:2": observation("main:2", "outside", (400, 400))})
    worker.process_pave(game)
    state = progress(worker)
    assert state["idx"] == 1 and state["status"] == "done" and state["intent"] == ""
    assert worker.journal.pending("main:2") == []
    assert worker.journal.db.execute("SELECT status FROM intents WHERE id=?", (ident,)).fetchone()[0] == "accepted"


def test_pave_restart_arrival_immediately_continues_next_segment(tmp_path):
    worker = make_worker(tmp_path, make_profile([[400, 400], [300, 300]]))
    fingerprint = worker.pave_fingerprint(worker.profile.pave_routes[0])
    worker.journal.begin_pave("main:2", "路线A", 0, "攻占 (400, 400)", "100,100", fingerprint)
    game = FakeGame(worker, {"main:2": observation("main:2", "outside", (400, 400))})
    worker.process_pave(game)
    assert [call[2] for call in pave_calls(game)] == [(300, 300)]
    assert progress(worker)["idx"] == 1 and progress(worker)["status"] == "running"
    assert worker.journal.pending("main:2") == []


def test_pave_origin_unchanged_after_cooldown_is_rejected(tmp_path):
    worker = make_worker(tmp_path, make_profile([[400, 400]]))
    fingerprint = worker.pave_fingerprint(worker.profile.pave_routes[0])
    ident = worker.journal.begin_pave("main:2", "路线A", 0, "攻占 (400, 400)", "100,100", fingerprint)
    worker.journal.db.execute("UPDATE pave SET updated=? WHERE route=?", (time.time() - 400, "路线A"))
    worker.journal.db.commit()
    game = FakeGame(worker, {"main:2": observation("main:2", "outside", (100, 100))})
    worker.process_pave(game)
    state = progress(worker)
    assert state["status"] == "idle" and state["intent"] == ""
    assert worker.journal.pending("main:2") == []
    assert worker.journal.db.execute("SELECT status FROM intents WHERE id=?", (ident,)).fetchone()[0] == "rejected"


def test_pave_team_reserved_while_blocked_and_done_releases(tmp_path):
    worker = make_worker(tmp_path, make_profile([[400, 400]]))
    assert worker.pave_team_keys() == {"main:2"}
    worker.journal.set_pave("路线A", 0, "blocked", "队伍回城")
    assert worker.pave_team_keys() == {"main:2"}
    worker.journal.set_pave("路线A", 1, "done", "")
    assert worker.pave_team_keys() == set()


def test_pave_route_change_resets_progress(tmp_path):
    worker = make_worker(tmp_path, make_profile([[400, 400], [300, 300]]))
    seeded(worker, idx=1, status="done", note="")
    worker.profile.pave_routes[0].points = [[500, 200]]
    game = FakeGame(worker, {"main:2": observation("main:2", "home", (100, 100))})
    worker.process_pave(game)
    state = progress(worker)
    assert state["idx"] == 0 and state["status"] == "running"
    assert [call[2] for call in pave_calls(game)] == [(500, 200)]


def test_unassigned_route_never_enters_pave_batch(tmp_path):
    """回归：没有人选中的路线只是草稿，不参与铺路，也不拦开始执行。"""
    profile = make_profile([[400, 400]])
    profile.pave_routes[0].team = ""
    worker = make_worker(tmp_path, profile)
    assert worker.pave_team_keys() == set()
    assert profile.validate() == []


def test_pave_route_validation():
    profile = Profile(account="x", main_city=Point(name="主城", x=1, y=1))
    profile.pave_routes = [PaveRoute(name="A", team="main:9", points=[[1, 2]])]
    assert any("队伍不存在" in error for error in profile.validate())
    profile.pave_routes = [PaveRoute(name="A", team="main:2", points=[[4000, 2]])]
    assert any("无效坐标" in error for error in profile.validate())
    profile.pave_routes = [PaveRoute(name="A", team="main:2", points=[])]
    assert any("坐标" in error for error in profile.validate())
    profile.pave_routes = [PaveRoute(name="A", team="main:2", points=[[1, 2]]),
                           PaveRoute(name="A", team="main:3", points=[[3, 4]])]
    assert any("名称重复" in error for error in profile.validate())
    profile.pave_routes = [PaveRoute(name="A", points=[[1, 2]], enabled=True),
                           PaveRoute(name="B", points=[[3, 4]], enabled=True)]
    profile.teams[1].role, profile.teams[1].route = "pave", "A"
    profile.teams[2].role, profile.teams[2].route = "pave", "A"
    profile.normalize()
    assert profile.validate() == [], "2026-12-10 起允许多支队伍共用同一条铺路路线前仆后继执行"


def test_pave_route_has_no_coordinate_count_cap():
    """2026-11-10：用户 118 段的长路线被旧的“1～30 个坐标”拦住，取消上限后应能保存。"""
    profile = Profile(account="x", main_city=Point(name="主城", x=1, y=1))
    points = [[100 + i, 200 + i] for i in range(118)]
    profile.pave_routes = [PaveRoute(name="一队铺路", points=points, enabled=True)]
    profile.teams[1].role, profile.teams[1].route = "pave", "一队铺路"
    profile.normalize()
    assert profile.validate() == []
    restored = Profile.from_dict(profile.to_dict())
    assert len(restored.pave_routes[0].points) == 118
    assert restored.pave_routes[0].points[-1] == [217, 317]


def test_pave_route_roundtrip_and_labels():
    profile = Profile(account="x", main_city=Point(name="主城", x=1, y=1))
    profile.pave_routes = [PaveRoute(name="A", team="main:2",
                                     points=[[1, 2, "空地"], [3, 4]], enabled=True)]
    restored = Profile.from_dict(profile.to_dict())
    assert restored.pave_routes[0].points == [[1, 2, "空地"], [3, 4]]
    assert pave_summary(restored.pave_routes[0].points) == "空地(1,2) → (3,4)"


class StubControl:
    def sleep(self, seconds):
        return None


class StubDevice:
    def __init__(self):
        self.taps = []
        self.control = StubControl()

    def tap(self, x, y, delay=0):
        self.taps.append((x, y))


class StubText:
    x, y = 1000, 400


class MarkerVision:
    """最小 Vision 替身：出征页/卡片状态可空，动作图标与按钮状态给固定值。"""

    def __init__(self, page_after="deployment", status_after="outside"):
        self.page_after = page_after
        self.status_after = status_after
        self.status_calls = 0

    def action_buttons(self, image):
        return {}

    def frame_clear(self, image):
        return True

    def deploy_button_enabled(self, image):
        return True

    def deployment_hint(self, image):
        return ""

    def page(self, image, verify=True):
        return self.page_after

    def find(self, image, labels, rect=None, exact=False):
        return StubText()

    def joined(self, image, rect):
        if rect and rect[0] == 750 and rect[1] < 30:
            return "攻占"
        return ""

    def labeled_checkbox(self, image, labels, rect):
        return (1335,842)

    def checked(self, image, x, y):
        return False

    def deployment_status(self, image, slot, center_x=None):
        self.status_calls += 1
        return "outside" if self.status_calls <= 2 else self.status_after

    def deployment_strength(self, image, slot):
        return 33000


def stub_game(tmp_path, vision, image):
    game = Game.__new__(Game)
    game.p = Profile(account="x", main_city=Point(name="主城", x=1, y=1))
    game.j = Journal(tmp_path / "runtime.sqlite", "scope")
    game.v, game.d = vision, StubDevice()
    game.account_checked = True
    game.emit = lambda *args: None
    game.log = lambda *args: None
    game.capture = lambda *args: image
    game.save_image = lambda *args: None
    game.go_to = lambda point: image
    return game


class MenuVision(MarkerVision):
    def __init__(self, buttons):
        super().__init__()
        self.buttons = buttons

    def action_buttons(self, image):
        return self.buttons

    def find(self, image, labels, rect=None, exact=False):
        return None


def test_pave_unreadable_action_menu_is_not_treated_as_unavailable(tmp_path):
    image = np.zeros((1080, 1920, 3), np.uint8)
    game = stub_game(tmp_path, MenuVision({}), image)
    policy = game.p.teams[0]
    obs = observation(policy.key, "outside", (400, 400))
    ident = game.j.begin_pave(policy.key, "路线A", 0, "攻占 (400,400)", "100,100", "fp")
    with pytest.raises(GameError, match="动作菜单未确认"):
        game.pave_dispatch(policy, obs, (400, 400), ident)
    assert not game.d.taps


def test_pave_confirmed_menu_without_occupy_is_unavailable(tmp_path):
    image = np.zeros((1080, 1920, 3), np.uint8)
    game = stub_game(tmp_path, MenuVision({"march": (1238, 365, .99)}), image)
    policy = game.p.teams[0]
    obs = observation(policy.key, "outside", (400, 400))
    ident = game.j.begin_pave(policy.key, "路线A", 0, "攻占 (400,400)", "100,100", "fp")
    with pytest.raises(PavePointUnavailable):
        game.pave_dispatch(policy, obs, (400, 400), ident)
    assert not game.d.taps


def test_pave_dispatch_requires_new_evidence_after_submit(tmp_path):
    image = np.zeros((1080, 1920, 3), np.uint8)
    image[947:1020, 1580:1860] = (0, 200, 255)  # 出征按钮金色
    vision = MarkerVision(page_after="deployment", status_after="outside")
    game = stub_game(tmp_path, vision, image)
    policy = next(t for t in game.p.teams if t.key == "main:2")
    obs = observation("main:2", "outside", (400, 400))
    ident = game.j.begin_pave("main:2", "路线A", 0, "攻占 (400, 400)", "100,100", "fp")
    try:
        game.pave_dispatch(policy, obs, (400, 400), ident)
    except PaveUnknown:
        pass
    else:
        raise AssertionError("停留状态原样返回不能算铺路出发成功")


def test_pave_unknown_auto_return_never_toggles_checkbox(tmp_path):
    image = np.zeros((1080,1920,3),np.uint8)
    vision = MarkerVision()
    vision.checked = lambda *a:None
    game = stub_game(tmp_path,vision,image)
    policy = game.p.teams[0]
    obs = observation(policy.key,"outside",(400,400))
    ident = game.j.begin_pave(policy.key,"路线A",0,"攻占 (400,400)","100,100","fp")
    try:
        with pytest.raises(GameError,match="状态未识别"):
            game.pave_dispatch(policy,obs,(400,400),ident)
        assert (1335,842) not in game.d.taps
        assert game.j.pending(policy.key)[0][0] == ident
    finally:
        game.j.close()


def test_bandits_skip_teams_reserved_for_pave(tmp_path):
    """复核问题 3 回归：讨贼不得抢占仍有未完成路线的队伍。"""
    from types import SimpleNamespace

    profile = Profile(account="x", main_city=Point("主城", 1, 1))
    profile.pave_routes = [PaveRoute("A", "main:2", [[20, 20]], True)]
    profile.food_enabled = False
    journal = Journal(tmp_path / "runtime.sqlite", "scope")
    worker = Worker(profile, tmp_path, command="run", dry_run=False)
    worker.journal = journal
    team = next(t for t in profile.teams if t.key == "main:2")
    team.role = "bandits"
    home = Observation("main:2", observed_at=time.time(), state="home", strength=33000,
                       maximum=33000, wounded=False, stamina=200, supply=100,
                       location=(100, 100))
    joined, scanned = [], []
    game = SimpleNamespace(
        account_checked=True, j=journal, p=profile, grain=1000000,
        v=SimpleNamespace(joined=lambda *a: "",
                          bandit_rallies=lambda *a: [{"id": "r", "text": "贼寇", "join": (1, 2)}],
                          bandit_availability=lambda *a: ("reward", 1)),
        open_bandit_list=lambda: None, ensure_sandbox=lambda: None,
        emit=lambda *a: None,
        scan_team=lambda policy: (scanned.append(policy.key), home)[1],
        join_bandits=lambda policy, *a, **kw: joined.append(policy.key),
        reserved_teams=worker.pave_team_keys(),
    )
    Game.bandits(game, True)
    assert game.reserved_teams == {"main:2"}
    assert scanned == [] and joined == []
    # 同一条件下去掉铺路归属，讨贼会选中该队；证明上面的断言确实拦截了抢队。
    game.reserved_teams = set()
    Game.bandits(game, True)
    assert joined == ["main:2"]


def test_pave_dispatch_accepts_when_badge_state_changes(tmp_path):
    image = np.zeros((1080, 1920, 3), np.uint8)
    image[947:1020, 1580:1860] = (0, 200, 255)
    vision = MarkerVision(page_after="deployment", status_after="marching")
    game = stub_game(tmp_path, vision, image)
    policy = next(t for t in game.p.teams if t.key == "main:2")
    obs = observation("main:2", "outside", (400, 400))
    obs.marker_state = "stationary"
    states = iter([{"state": "stationary"}, {"state": "march"}])
    game.read_team_marker = lambda img, slot: next(states)
    ident = game.j.begin_pave("main:2", "路线A", 0, "攻占 (400, 400)", "100,100", "fp")
    game.pave_dispatch(policy, obs, (400, 400), ident)
    # 五张卡实测间距 250：第 2 队点 385；提交按钮固定在 1717,984。
    assert (385, 880) in game.d.taps
    assert (1717, 984) in game.d.taps


class BlockedCardVision(MarkerVision):
    """提交前卡片状态明确不可派（撤退/重伤等）：选卡与自动回城核对照常通过。"""

    def __init__(self, status):
        super().__init__(page_after="deployment", status_after=status)
        self._card_status = status

    def deployment_status(self, image, slot, center_x=None):
        self.status_calls += 1
        return self._card_status


def pave_blocked_case(tmp_path, status):
    image = np.zeros((1080, 1920, 3), np.uint8)
    image[947:1020, 1580:1860] = (0, 200, 255)
    game = stub_game(tmp_path, BlockedCardVision(status), image)
    saved = []
    game.save_image = lambda img, name, *args: saved.append(name)
    policy = next(t for t in game.p.teams if t.key == "main:2")
    obs = observation(policy.key, "outside", (400, 400))
    ident = game.j.begin_pave(policy.key, "路线A", 0, "攻占 (400,400)", "100,100", "fp")
    return game, policy, obs, ident, saved


def test_pave_dispatch_blocked_by_retreat_card_never_submits(tmp_path):
    # 2026-11-13 实机教训：观测停留 → 走到目标 → 卡片已是“撤退”，旧代码仍连点出征。
    game, policy, obs, ident, saved = pave_blocked_case(tmp_path, "retreat")
    with pytest.raises(GameError, match="撤退"):
        game.pave_dispatch(policy, obs, (400, 400), ident)
    assert (1717, 984) not in game.d.taps      # 绝不能点出征
    assert (385, 880) in game.d.taps           # 选卡点击本身已经发生
    assert "pave-team-not-ready" in saved      # 拦截留证
    game.j.close()


def test_pave_dispatch_blocked_by_wounded_card_never_submits(tmp_path):
    game, policy, obs, ident, saved = pave_blocked_case(tmp_path, "wounded")
    with pytest.raises(GameError, match="重伤"):
        game.pave_dispatch(policy, obs, (400, 400), ident)
    assert (1717, 984) not in game.d.taps
    assert "pave-team-not-ready" in saved
    game.j.close()


def test_low_food_does_not_block_pave_dispatch(tmp_path):
    # 用户 2026-11-15：粮食恢复只约束刷武勋新出征和备用调动，不约束铺路；
    # 到点后照常派出下一段。
    worker = make_worker(tmp_path, make_profile([[400,400],[300,300]]))
    seeded(worker, idx=0, status='running')
    game = FakeGame(worker, {'main:2':observation('main:2','outside',(400,400))})
    worker.process_pave(game)
    assert progress(worker)['idx'] == 1 and progress(worker)['status'] == 'running'
    assert [call[2] for call in pave_calls(game)] == [(300, 300)]
    assert worker.pave_team_keys() == {'main:2'}
    worker.journal.close()


# ---------- 2026-11-25 铺路调动点、一键补兵、busy 区分与单队停止 ----------


class RallyFakeGame(FakeGame):
    """支持调动点 dispatch、一键补兵失败模拟、角标与日志记录的铺路测试替身。"""

    def __init__(self, worker, observations, hud=None):
        super().__init__(worker, observations)
        self.hud = hud or {}
        self.logs = []
        self.refill_error = None
        self.transfer_refill_error = None

    def read_all_marker_states(self):
        return dict(self.hud)

    def scan_pave_team(self, policy):
        self.calls.append(("scan_pave", policy.key))
        obs = self.observations[policy.key]
        return Observation(policy.key, state=obs.state, location=obs.location,
                           wounded=obs.wounded, note="铺路快照",
                           marker_state=obs.marker_state, marker_label=obs.marker_label)

    def dispatch(self, policy, obs, point, kind):
        self.calls.append(("dispatch", policy.key, (point.x, point.y), kind))
        if self.transfer_refill_error:
            raise LineRefillUnavailable(self.transfer_refill_error)

    def pave_dispatch(self, policy, obs, target, ident):
        self.calls.append(("pave", policy.key, tuple(target), ident))
        if self.refill_error:
            raise LineRefillUnavailable(self.refill_error)
        if self.unknown:
            raise PaveUnknown("测试：提交结果未知")
        if self.unavailable:
            raise PavePointUnavailable(f"测试：{target} 没有攻占")

    def recall(self, *args, **kwargs):
        self.calls.append(("recall",))
        raise AssertionError("铺路停止后必须留在调动点/原地，绝不能回主城")

    def log(self, message, level="INFO"):
        self.logs.append((level, message))


def test_pave_rally_point_roundtrip_validation_and_fingerprint_stability():
    rally = Point(name="前线营帐", x=520, y=310, expected_name="前线营帐", enabled=True)
    profile = Profile(account="测试", main_city=Point(name="主城", x=600, y=280))
    route = PaveRoute(name="路线A", team="main:2", points=[[400, 400], [300, 300]],
                      enabled=True, rally_point=rally)
    profile.pave_routes = [route]
    profile.teams[1].role, profile.teams[1].route = "pave", "路线A"
    profile.normalize()
    assert profile.validate() == []

    restored = Profile.from_dict(profile.to_dict())
    assert restored.pave_routes[0].rally_point is not None
    assert (restored.pave_routes[0].rally_point.x, restored.pave_routes[0].rally_point.y) == (520, 310)

    # 修改或清除调动点不得改变路线指纹，保留已完成进度。
    fp_with = Worker.pave_fingerprint(restored.pave_routes[0])
    restored.pave_routes[0].rally_point = Point(name="新营帐", x=530, y=320, enabled=True)
    assert Worker.pave_fingerprint(restored.pave_routes[0]) == fp_with
    restored.pave_routes[0].rally_point = None
    assert Worker.pave_fingerprint(restored.pave_routes[0]) == fp_with

    # 非法调动点坐标会被拦截。
    profile.pave_routes[0].rally_point = Point(name="坏点", x=4000, y=10)
    assert any("调动点" in err for err in profile.validate())


def test_pave_transfers_to_rally_first_then_dispatches_from_rally(tmp_path):
    profile = make_profile([[400, 400], [300, 300]])
    profile.pave_routes[0].rally_point = Point(name="前线营帐", x=520, y=310, enabled=True)
    worker = make_worker(tmp_path, profile)
    game = RallyFakeGame(worker, {"main:2": observation("main:2", "home", (600, 280))})

    # 启动时在主城 → 先调动到调动点，不消耗铺路段数。
    worker.process_pave(game)
    assert [c for c in game.calls if c[0] == "dispatch"] == [("dispatch", "main:2", (520, 310), "pave_transfer")]
    assert not pave_calls(game)
    assert progress(worker)["idx"] == 0

    # 到达调动点（调动停留）→ 直接从调动点出发攻占第 1 段。
    game.calls.clear()
    at_rally = observation("main:2", "outside", (520, 310))
    at_rally.marker_state = "transfer_stay"
    game.observations["main:2"] = at_rally
    worker.process_pave(game)
    assert not [c for c in game.calls if c[0] == "dispatch"]
    assert [c[2] for c in pave_calls(game)] == [(400, 400)]
    assert progress(worker)["idx"] == 0 and progress(worker)["status"] == "running"
    worker.journal.close()


def test_pave_mid_route_standing_on_tile_continues_without_rally_transfer(tmp_path):
    """铺完第 1 段停在城外土地（stationary）时，直接从该地继续铺第 2 段，不能误调回调动点。"""
    profile = make_profile([[400, 400], [300, 300]])
    profile.pave_routes[0].rally_point = Point(name="前线营帐", x=520, y=310, enabled=True)
    worker = make_worker(tmp_path, profile)
    seeded(worker, idx=0, status="running")
    at_tile = observation("main:2", "outside", (400, 400))
    at_tile.marker_state = "stationary"
    game = RallyFakeGame(worker, {"main:2": at_tile})
    worker.process_pave(game)
    assert not [c for c in game.calls if c[0] == "dispatch"]
    assert [c[2] for c in pave_calls(game)] == [(300, 300)]
    assert progress(worker)["idx"] == 1 and progress(worker)["status"] == "running"
    worker.journal.close()


def test_pave_home_low_strength_without_refill_stops_and_warns_user(tmp_path):
    """主城且兵力低于出击下限、未开启一键补兵：日志明确提醒调低下限并停止该队铺路。"""
    profile = make_profile([[400, 400]])
    profile.teams[1].refill_enabled = False
    profile.teams[1].min_mode = "percent"
    profile.teams[1].minimum = 90
    worker = make_worker(tmp_path, profile)
    game = RallyFakeGame(worker, {"main:2": observation("main:2", "home", (600, 280), strength=10000)})
    worker.process_pave(game)
    assert not pave_calls(game)
    assert "路线A" in worker.pave_finished
    assert any("调低出击下限" in msg for _lvl, msg in game.logs)
    assert not [c for c in game.calls if c[0] == "recall"]
    # 停止后下一轮不再重复尝试。
    game.calls.clear()
    worker.process_pave(game)
    assert not game.calls
    worker.journal.close()


def test_pave_refill_unavailable_stops_single_team_at_rally_and_keeps_other_teams(tmp_path):
    """补兵不足时：仅停止该支铺路队并留在调动点（不回主城），另一支铺路队继续执行。"""
    profile = Profile(account="测试", main_city=Point(name="主城", x=600, y=280))
    profile.pave_routes = [
        PaveRoute(name="路线A", team="main:2", points=[[400, 400], [300, 300]],
                  enabled=True, rally_point=Point(name="营帐A", x=520, y=310, enabled=True)),
        PaveRoute(name="路线B", team="main:3", points=[[410, 410]], enabled=True),
    ]
    worker = make_worker(tmp_path, profile)
    obs2 = observation("main:2", "outside", (520, 310), strength=10000)
    obs2.marker_state = "transfer_stay"
    obs3 = observation("main:3", "home", (600, 280), strength=33000)
    game = RallyFakeGame(worker, {"main:2": obs2, "main:3": obs3})

    def custom_pave(policy, obs, target, ident):
        game.calls.append(("pave", policy.key, tuple(target), ident))
        if policy.key == "main:2":
            raise LineRefillUnavailable("出征页没有一键补兵按钮，当前补不动")

    game.pave_dispatch = custom_pave
    worker.process_pave(game)
    assert "路线A" in worker.pave_finished
    assert "路线B" not in worker.pave_finished
    assert not [c for c in game.calls if c[0] == "recall"]
    assert not worker.control.stop.is_set()
    assert progress(worker, "路线A")["idx"] == 0
    assert progress(worker, "路线B")["status"] == "running"
    worker.journal.close()


def test_pave_distinguishes_busy_occupation_from_home_and_rally_recruiting(tmp_path):
    """busy 区分：城外地块占领继续等待；回到主城自动补兵或回到调动点征兵立即恢复续铺。"""
    profile = make_profile([[400, 400], [300, 300]])
    profile.pave_routes[0].rally_point = Point(name="前线营帐", x=520, y=310, enabled=True)
    worker = make_worker(tmp_path, profile)
    seeded(worker, idx=0, status="running")

    # 1) 在城外目标地块上 busy（正在占领）→ 必须等待，绝不打断。
    occupying = observation("main:2", "active", (400, 400), strength=25000)
    occupying.marker_state = "busy"
    game = RallyFakeGame(worker, {"main:2": occupying}, hud={"main:2": {"state": "busy", "label": "忙碌", "confidence": 0.99}})
    worker.process_pave(game)
    assert not pave_calls(game)
    assert progress(worker)["status"] == "running"

    # 2) 被击败回到主城触发主城自动补兵，角标仍为 busy → 识别为主城，立刻调去调动点恢复续铺。
    home_busy = observation("main:2", "active", (600, 280), strength=33000)
    home_busy.marker_state = "busy"
    game.observations["main:2"] = home_busy
    worker.pave_busy_checked["main:2"] = 0  # 模拟超过复核间隔
    worker.process_pave(game)
    assert [c for c in game.calls if c[0] == "dispatch"] == [("dispatch", "main:2", (520, 310), "pave_transfer")]
    assert progress(worker)["idx"] == 0

    # 3) 回到调动点营帐内自然征兵（busy）→ 不干等自然征兵，直接进出征页续铺未完成点。
    game.calls.clear()
    rally_busy = observation("main:2", "active", (520, 310), strength=20000)
    rally_busy.marker_state = "busy"
    game.observations["main:2"] = rally_busy
    worker.pave_busy_checked["main:2"] = 0
    worker.process_pave(game)
    assert [c[2] for c in pave_calls(game)] == [(400, 400)]
    worker.journal.close()


class RefillPaveVision(MarkerVision):
    """铺路出征页一键补兵测试替身：支持模拟补兵前后兵力、区块值、卡片状态与按钮有无。"""

    def __init__(self, strengths, card_status="recruiting", has_button=True, quota_after=1000):
        super().__init__(page_after="deployment", status_after="marching")
        self._strengths = iter(strengths)
        self._last_strength = strengths[-1]
        self._card_status = card_status
        self._has_button = has_button
        self._quota_after = quota_after
        self.quota_calls = 0

    def deployment_strength(self, image, slot, center_x=None):
        try:
            self._last_strength = next(self._strengths)
        except StopIteration:
            pass
        return self._last_strength

    def refill_button(self, image):
        return (1420, 1005) if self._has_button else None

    def refill_quota(self, image):
        self.quota_calls += 1
        return 3000 if self.quota_calls == 1 else self._quota_after

    def deployment_status(self, image, slot, center_x=None):
        return self._card_status


def test_pave_dispatch_clicks_refill_and_allows_recruiting_card(tmp_path):
    """在营帐出征页兵力低于下限时点击一键补兵，补够后允许征兵卡片直接出征。"""
    image = np.zeros((1080, 1920, 3), np.uint8)
    image[947:1020, 1580:1860] = (0, 200, 255)
    vision = RefillPaveVision([15000, 15000, 31000, 31000], card_status="recruiting", has_button=True)
    game = stub_game(tmp_path, vision, image)
    policy = next(t for t in game.p.teams if t.key == "main:2")
    policy.refill_enabled = True
    policy.min_mode, policy.minimum = "percent", 90
    obs = observation("main:2", "active", (520, 310), strength=15000)
    obs.marker_state = "busy"
    states = iter([{"state": "busy"}, {"state": "march"}])
    game.read_team_marker = lambda img, slot: next(states)
    ident = game.j.begin_pave("main:2", "路线A", 0, "攻占 (400, 400)", "520,310", "fp")
    game.pave_dispatch(policy, obs, (400, 400), ident)
    assert (1420, 1005) in game.d.taps   # 点击了一键补兵
    assert (1717, 984) in game.d.taps    # 补够后正常提交出征
    game.j.close()


def test_pave_dispatch_raises_refill_unavailable_when_button_missing(tmp_path):
    image = np.zeros((1080, 1920, 3), np.uint8)
    vision = RefillPaveVision([15000], card_status="outside", has_button=False)
    game = stub_game(tmp_path, vision, image)
    policy = next(t for t in game.p.teams if t.key == "main:2")
    policy.refill_enabled = True
    obs = observation("main:2", "outside", (520, 310), strength=15000)
    ident = game.j.begin_pave("main:2", "路线A", 0, "攻占 (400, 400)", "520,310", "fp")
    with pytest.raises(LineRefillUnavailable):
        game.pave_dispatch(policy, obs, (400, 400), ident)
    assert (1717, 984) not in game.d.taps
    game.j.close()


def test_pave_dispatch_blocks_occupying_card_and_unknown_card_when_busy(tmp_path):
    """占领卡片必须严拦；角标为 busy 且卡片未识别时也不允许冒然提交。"""
    for card_status, match in (("occupying", "占领"), ("unknown", "未识别")):
        case_dir = tmp_path / card_status
        case_dir.mkdir()
        image = np.zeros((1080, 1920, 3), np.uint8)
        vision = RefillPaveVision([33000], card_status=card_status, has_button=True)
        game = stub_game(case_dir, vision, image)
        policy = next(t for t in game.p.teams if t.key == "main:2")
        obs = observation("main:2", "active", (520, 310), strength=33000)
        obs.marker_state = "busy"
        ident = game.j.begin_pave("main:2", "路线A", 0, "攻占 (400, 400)", "520,310", "fp")
        with pytest.raises(GameError, match=match):
            game.pave_dispatch(policy, obs, (400, 400), ident)
        assert (1717, 984) not in game.d.taps
        game.j.close()


def test_pave_friendly_tile_with_abandon_or_build_only_is_skipped_as_done(tmp_path):
    """我方/友军地块无攻占但有“放弃/筑城”等菜单文字时，判定已完成并抛 PavePointUnavailable。"""
    class FriendlyTileVision(MarkerVision):
        def find(self, image, labels, rect=None, exact=False):
            return StubText() if "放弃" in labels else None

    image = np.zeros((1080, 1920, 3), np.uint8)
    game = stub_game(tmp_path, FriendlyTileVision(), image)
    policy = game.p.teams[0]
    obs = observation(policy.key, "outside", (520, 310))
    ident = game.j.begin_pave(policy.key, "路线A", 0, "攻占 (400,400)", "520,310", "fp")
    with pytest.raises(PavePointUnavailable):
        game.pave_dispatch(policy, obs, (400, 400), ident)
    game.j.close()


def test_pave_ui_saves_rally_point_and_enables_refill_checkbox(tmp_path, monkeypatch):
    import json
    from PySide6.QtWidgets import QApplication, QCheckBox, QPushButton, QRadioButton
    from sanmou_assistant.ui import PaveRouteDialog, Window

    app = QApplication.instance() or QApplication([])
    dialog = PaveRouteDialog([[400, 400]])
    dialog.rally.setText("前线营帐(520,310)")
    dialog.accept()
    opts = dialog.options()
    assert opts["rally_point"] is not None
    assert (opts["rally_point"].x, opts["rally_point"].y) == (520, 310)
    dialog.close()

    window = Window(tmp_path)
    window.add_pave_route()
    window.pave_table.item(0, 0).setText("营帐铺路")
    editor = window.pave_table.cellWidget(0, 4)
    editor._points = [[400, 400], [300, 300]]
    editor._options = {"rally_point": opts["rally_point"]}
    window.sync_routes_from_table()
    monkeypatch.setattr("sanmou_assistant.ui.QInputDialog.getItem",
                        lambda *args, **kwargs: ("营帐铺路", True))
    for btn in window.team_table.cellWidget(1, 2).findChildren(QRadioButton):
        if btn.property("role") == "pave":
            btn.click()
    refill = window.team_table.cellWidget(1, 7).findChild(QCheckBox)
    detail = window.team_table.cellWidget(1, 7).findChild(QPushButton)
    assert refill is not None and refill.isEnabled()
    assert detail is not None and not detail.isVisibleTo(window.team_table)
    assert window.save()
    saved = Profile.from_dict(json.loads((tmp_path / "active-profile.json").read_text(encoding="utf-8")))
    assert saved.pave_routes[0].rally_point is not None
    assert (saved.pave_routes[0].rally_point.x, saved.pave_routes[0].rally_point.y) == (520, 310)
    reopened = Window(tmp_path)
    assert "520,310" in reopened.pave_table.item(0, 2).text()
    assert reopened.pave_table.cellWidget(0, 4)._options["rally_point"].x == 520
    window.close()
    reopened.close()
    app.processEvents()
