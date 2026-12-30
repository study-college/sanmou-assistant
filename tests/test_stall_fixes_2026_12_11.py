"""2026-12-11 长时间卡顿/弹窗死循环排查与实机验证回归测试。"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from sanmou_assistant.game import Game, GameError, RecognitionUnavailable
from sanmou_assistant.models import Point, Profile, TeamPolicy
from sanmou_assistant.vision import Text, Vision
from sanmou_assistant.worker import Worker

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS = REPO_ROOT / "sanmou_assistant" / "assets"




def _make_game(tmp_path):
    profile = Profile(
        account="测试主公",
        main_city=Point("主城", 939, 726, expected_name="测试主公"),
        teams=[
            TeamPolicy(slot=1, group="main", role="merit", minimum=95, stamina=40, supply=50),
            TeamPolicy(slot=1, group="guard", role="merit", minimum=30, stamina=20, supply=50),
        ],
    )
    device = MagicMock()
    device.control = MagicMock()
    vision = MagicMock()
    journal = MagicMock()
    journal.pending.return_value = False
    game = Game(device, vision, profile, journal, tmp_path, MagicMock())
    game.account_checked = True
    game.active_slots = {1}
    game.guard_slots = {1}
    game.avatar_page = 2
    game.log = MagicMock()
    game.save_image = MagicMock()
    return game, profile


def _paste_gold_close(frame: np.ndarray, cx: int, cy: int):
    """在 1920x1080 画面 (cx, cy) 处绘制标准金色面板关闭叉号。"""
    mask = cv2.imdecode(np.fromfile(ASSETS / "panel-close-mask.png", dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    assert mask is not None
    h, w = mask.shape
    x0, y0 = cx - w // 2, cy - h // 2
    roi = frame[y0:y0 + h, x0:x0 + w]
    roi[mask > 0] = (90, 180, 220)  # BGR 金色，命中 HSV(10..45, 30..255, 110..255)


def test_close_x_point_matches_share_and_bookmark_gold_modal_and_blocks_sensitive():
    vision = Vision.__new__(Vision)
    vision.close_x = None
    vision.joined = lambda _img, _rect: "坐标分享 11级木材(1022,762)"

    # 大弹窗（坐标分享）右上金色 X
    share_img = np.full((1080, 1920, 3), 38, dtype=np.uint8)
    _paste_gold_close(share_img, 1538, 226)
    pt = vision.close_x_point(share_img)
    assert pt is not None
    assert abs(pt[0] - 1538) <= 3 and abs(pt[1] - 226) <= 3

    # 小弹窗（添加收藏）右上金色 X
    vision.joined = lambda _img, _rect: "添加收藏 4级铁矿 确定"
    star_img = np.full((1080, 1920, 3), 38, dtype=np.uint8)
    _paste_gold_close(star_img, 1362, 326)
    pt2 = vision.close_x_point(star_img)
    assert pt2 is not None
    assert abs(pt2[0] - 1362) <= 3 and abs(pt2[1] - 326) <= 3

    # 敏感弹窗（登录/充值/维护）必须拒绝点击
    vision.joined = lambda _img, _rect: "充值优惠 立即购买"
    assert vision.close_x_point(share_img) is None




def test_read_all_marker_states_aborts_immediately_when_screen_is_not_sandbox(tmp_path):
    game, _ = _make_game(tmp_path)
    game.marker_reader = MagicMock(return_value=MagicMock())
    game.ensure_avatar_page = MagicMock(
        side_effect=RecognitionUnavailable("当前页面暂未识别，等待画面恢复后自动重读")
    )

    with pytest.raises(RecognitionUnavailable):
        game.read_all_marker_states(groups=("guard", "main"))
    # 第一组已确认页面不在沙盘，绝不再白跑第二组
    assert game.ensure_avatar_page.call_count == 1


def test_read_all_marker_states_still_skips_only_failed_pager_switch(tmp_path):
    game, _ = _make_game(tmp_path)
    reader = MagicMock()
    reader.avatars_visible.return_value = True
    reader.read_slots.return_value = {1: {"slot": 1, "state": "idle", "label": "空闲", "confidence": 0.9}}
    game.marker_reader = MagicMock(return_value=reader)
    game.capture = MagicMock(return_value=np.zeros((1080, 1920, 3), dtype=np.uint8))
    game.v.frame_clear.return_value = True
    game._marker_with_wound = lambda _im, _s, m: m

    def _switch(group):
        if group == "guard":
            raise RecognitionUnavailable("右侧头像列未确认切换到亲卫页，本轮暂停")
        return np.zeros((1080, 1920, 3), dtype=np.uint8)

    game.ensure_avatar_page = MagicMock(side_effect=_switch)
    states = game.read_all_marker_states(groups=("guard", "main"), restore_main=False)
    assert "main:1" in states
    assert game.ensure_avatar_page.call_count == 2




def test_map_zoom_in_works_on_bright_snow_background_and_rejects_blank():
    vision = Vision()
    # 模拟白雪亮背景：将模板贴入雪地，但把下半截原本包含旧石头阴影的区域改成亮白雪地
    snow = np.full((1080, 1920, 3), 215, dtype=np.uint8)
    tpl = cv2.imdecode(np.fromfile(ASSETS / "map-zoom-in-mask.png", dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    assert tpl is not None
    patch = tpl.copy()
    patch[46:, :] = 225  # 下半截模拟雪地强反差覆盖原黑石头背景
    snow[812:812 + tpl.shape[0], 20:20 + tpl.shape[1]] = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)

    pt = vision.map_zoom_point(snow, zoom_in=True)
    assert pt == pytest.approx((56, 848), abs=2)

    dark = np.full((1080, 1920, 3), 35, dtype=np.uint8)
    assert vision.map_zoom_point(dark, zoom_in=True) is None
