"""2026-12-10 界面滚动布局、一键清理/自动保存与多队共用铺路回归测试。"""
from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QScrollArea

from sanmou_assistant import ui as ui_module
from sanmou_assistant.game import Game, PavePointUnavailable
from sanmou_assistant.journal import Journal
from sanmou_assistant.models import (
    Observation,
    PaveRoute,
    Point,
    Profile,
    TeamPolicy,
    pave_route_teams,
)
from sanmou_assistant.ui import Window
from sanmou_assistant.vision import Text
from sanmou_assistant.worker import Worker

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")




# ---------- 1. 目标与铺路子页签统一可滚动布局 ----------

def test_target_tabs_all_scrollable(tmp_path):
    app = QApplication.instance() or QApplication([])
    win = Window(tmp_path)
    try:
        tabs = (win.merit_target_tab, win.line_target_tab, win.pave_tab)
        for tab in tabs:
            assert isinstance(tab, QScrollArea)
            assert tab.widgetResizable() is True

        for row in range(len(win.profile.teams)):
            win.set_team_role(row, "line")
        assert len(win.line_backup_edits) == 8
        win.show()
        app.processEvents()
        for ed in win.line_backup_edits.values():
            assert ed.sizeHint().height() >= 24

    finally:
        win.close()
        app.processEvents()


# ---------- 2. 征兵点单行清除、一键填全、一键清空与自动保存 ----------

def test_rally_and_backup_bulk_apply_clear_and_autosave(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    clip = [""]
    monkeypatch.setattr(ui_module, "clipboard_text", lambda: clip[0])

    profile = Profile(
        account="测试主公",
        main_city=Point("主城", 100, 100, expected_name="测试主公"),
        line_backups={"main:5": Point("旧拉线营", 222, 222, expected_name="旧拉线营")},
    )
    profile.teams[0].role = "line"
    profile.teams[1].role = "line"
    profile.teams[4].role = "idle"  # 不显示在拉线页，用于验证一键清空只清眼前行
    profile.normalize()
    (tmp_path / "active-profile.json").write_text(
        json.dumps(profile.to_dict(), ensure_ascii=False), encoding="utf-8",
    )

    win = Window(tmp_path)
    try:
        # 武勋备用征兵点：粘贴识别 -> 自动落盘 -> 单行清除 -> 自动落盘
        clip[0] = "武勋营(301,302)"
        assert win.paste_recognize_merit_backup() is True
        saved = Profile.from_dict(json.loads((tmp_path / "active-profile.json").read_text(encoding="utf-8")))
        assert saved.merit_backup is not None and (saved.merit_backup.x, saved.merit_backup.y) == (301, 302)

        assert win.clear_merit_backup() is True
        saved = Profile.from_dict(json.loads((tmp_path / "active-profile.json").read_text(encoding="utf-8")))
        assert saved.merit_backup is None

        # 拉线征兵点：一键填给全部 -> 自动保存 -> 单行清除 -> 一键清空全部（不动非当前角色 main:5）
        clip[0] = "拉线营(401,402)"
        assert win.apply_line_backup_to_all() is True
        saved = Profile.from_dict(json.loads((tmp_path / "active-profile.json").read_text(encoding="utf-8")))
        assert saved.line_backups["main:1"].x == 401
        assert saved.line_backups["main:2"].x == 401

        assert win.clear_line_backup(win.line_backup_edits["main:1"]) is True
        saved = Profile.from_dict(json.loads((tmp_path / "active-profile.json").read_text(encoding="utf-8")))
        assert "main:1" not in saved.line_backups
        assert saved.line_backups["main:2"].x == 401

        assert win.clear_all_line_backups() is True
        saved = Profile.from_dict(json.loads((tmp_path / "active-profile.json").read_text(encoding="utf-8")))
        assert "main:1" not in saved.line_backups and "main:2" not in saved.line_backups
        assert "main:5" in saved.line_backups and saved.line_backups["main:5"].x == 222

    finally:
        win.close()
        app.processEvents()


# ---------- 3. 手动铺路多队共用同一路线前仆后继 ----------

class _SharedPaveFakeGame:
    def __init__(self, observations, *, unavailable=None):
        self.observations = observations
        self.unavailable = set(unavailable or ())
        self.dispatched = []
        self.logs = []
        self.account_checked = True
        self.reserved_teams = set()

    def read_all_marker_states(self, groups=None):
        out = {}
        for key, obs in self.observations.items():
            if obs.marker_state:
                out[key] = {"state": obs.marker_state, "label": obs.marker_label or obs.marker_state, "confidence": 0.99}
        return out

    def scan_team(self, policy):
        return self.observations[policy.key]

    def locate_team(self, policy):
        return self.observations[policy.key]

    def pave_dispatch(self, policy, obs, target, ident, check_strength=True):
        if tuple(target) in self.unavailable:
            raise PavePointUnavailable("已有归属")
        self.dispatched.append((policy.key, tuple(target)))

    def ensure_sandbox(self):
        pass

    def log(self, msg, level="INFO"):
        self.logs.append((level, msg))


def test_shared_pave_route_multiple_teams_relay_and_wounded_isolation(tmp_path):
    profile = Profile(
        account="测试",
        main_city=Point("主城", 100, 100),
        pave_routes=[PaveRoute(name="共享路", points=[[200, 200], [205, 200]])],
    )
    profile.teams[0].role, profile.teams[0].route = "pave", "共享路"
    profile.teams[1].role, profile.teams[1].route = "pave", "共享路"
    profile.teams[2].role, profile.teams[2].route = "pave", "共享路"
    profile.normalize()
    assert profile.validate() == []
    assert [t.key for t in pave_route_teams(profile, profile.pave_routes[0])] == ["main:1", "main:2", "main:3"]

    worker = Worker(profile, tmp_path, command="run", dry_run=False)
    worker.journal = Journal(tmp_path / "runtime.sqlite", "scope-shared-pave")
    worker.active_slots = {1, 2, 3}
    try:
        # 第 1 轮：1 队重伤、2 队与 3 队前仆后继同时攻占第 1 段 (200, 200)（允许重复占领）
        obs = {
            "main:1": Observation("main:1", state="wounded", location=(100, 100), strength=5000, maximum=30000,
                                  wounded=True, marker_state="wounded"),
            "main:2": Observation("main:2", state="home", location=(100, 100), strength=30000, maximum=30000,
                                  wounded=False, marker_state="idle"),
            "main:3": Observation("main:3", state="home", location=(100, 100), strength=30000, maximum=30000,
                                  wounded=False, marker_state="idle"),
        }
        game = _SharedPaveFakeGame(obs)
        worker.process_pave(game)
        assert game.dispatched == [("main:2", (200, 200)), ("main:3", (200, 200))]
        assert "共享路" not in worker.pave_finished

        # 第 2 轮：2 队率先到点 (200, 200) -> 共享游标推进到段 2 (205, 200)，2 队与 3 队继续往前铺
        game.dispatched.clear()
        obs["main:2"] = Observation("main:2", state="outside", location=(200, 200), strength=29000, maximum=30000,
                                    wounded=False, marker_state="stationary")
        obs["main:3"] = Observation("main:3", state="outside", location=(198, 200), strength=29000, maximum=30000,
                                    wounded=False, marker_state="stationary")
        worker.process_pave(game)
        assert worker.journal.pave_progress("共享路")["idx"] == 1
        assert game.dispatched == [("main:2", (205, 200)), ("main:3", (205, 200))]
    finally:
        worker.journal.close()


def test_shared_pave_route_single_team_low_strength_stop_does_not_block_others(tmp_path):
    profile = Profile(
        account="测试",
        main_city=Point("主城", 100, 100),
        pave_routes=[PaveRoute(name="共享路", points=[[200, 200]])],
    )
    profile.teams[0].role, profile.teams[0].route, profile.teams[0].refill_enabled = "pave", "共享路", False
    profile.teams[1].role, profile.teams[1].route, profile.teams[1].refill_enabled = "pave", "共享路", False
    profile.teams[0].minimum = 80
    profile.teams[1].minimum = 80
    profile.normalize()

    worker = Worker(profile, tmp_path, command="run", dry_run=False)
    worker.journal = Journal(tmp_path / "runtime.sqlite", "scope-shared-stop")
    worker.active_slots = {1, 2}
    try:
        obs = {
            "main:1": Observation("main:1", state="home", location=(100, 100), strength=5000, maximum=30000,
                                  wounded=False, marker_state="idle"),
            "main:2": Observation("main:2", state="home", location=(100, 100), strength=30000, maximum=30000,
                                  wounded=False, marker_state="idle"),
        }
        game = _SharedPaveFakeGame(obs)
        worker.process_pave(game)
        # 1 队兵力不足单队停手，但整条路线未停，2 队正常顶上
        assert ("共享路", "main:1") in worker.pave_finished_teams
        assert "共享路" not in worker.pave_finished
        assert game.dispatched == [("main:2", (200, 200))]
    finally:
        worker.journal.close()


