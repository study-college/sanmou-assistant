from __future__ import annotations

import re
import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .models import Observation
from .team_markers import HUD_OFFSETS, SLOT_Y


@dataclass
class Text:
    text: str
    score: float
    x: float
    y: float
    box: tuple[float, float, float, float]


@dataclass(frozen=True)
class CityResourceRow:
    name: str
    resource: str
    level: int
    location: Text


@dataclass(frozen=True)
class CityFarmSelection:
    name: str
    level: int
    button: Text
    remaining: int


CITY_RESOURCE_NAMES = {"农田": "grain", "林场": "wood", "铁矿": "iron", "石矿": "stone"}


def pairs(text: str) -> list[tuple[int, int]]:
    text = text.replace("／", "/").replace(" ", "").replace(",", "")
    return [(int(a), int(b)) for a, b in re.findall(r"(\d{1,7})/(\d{1,7})", text)]


def quantity(text: str) -> int | None:
    match = re.search(r"(\d+(?:\.\d+)?)(万|亿)?", text.replace(",", ""))
    if not match:
        return None
    return round(float(match[1]) * {None: 1, "万": 10000, "亿": 100000000}[match[2]])


def clean_label(text: str) -> str:
    """剥掉低分辨率识别粘连在栏目名前的装饰圆点。

    2026-12-07 真帧：`page()` 首遍把检测短边压到 128 后，`·资源获取` /
    `·今日可进行事项` 的装饰圆点会与文字并进同一个检测框，精确匹配永远不中，
    页型落到 `unknown`（战事批复页）。圆点只是版面装饰，不属于文案，统一在
    识别出口剥掉；不改内部空格与其余字符，数值与文案调用方口径不变。
    """
    return text.strip().lstrip("·•").strip()


def clock_seconds(text: str) -> int | None:
    match = re.search(r"(?<!\d)(\d{1,2})[:：](\d{2})(?:[:：](\d{2}))?", text)
    if not match:
        return None
    a, b, c = match.groups()
    return int(a)*3600 + int(b)*60 + int(c) if c is not None else int(a)*60+int(b)


SANDBOX_NAV_LABELS = ("武将", "同盟", "国家", "职业", "征战", "证战")
HIDE_PANEL_ANCHORS = [
    "隐藏部队模型", "隐藏部队名字", "隐藏行军线", "隐藏建筑名字",
    "隐藏战术指令", "隐藏同盟计划", "隐藏国家计划", "最低视角",
]


def sandbox_hud(bottom: str, xunfang: bool) -> bool:
    """沙盘 HUD 判据（纯函数）：右下角固定“寻访”徽记 + 底栏任意一个导航按钮。"""
    return bool(xunfang and any(name in bottom for name in SANDBOX_NAV_LABELS))


class Vision:
    # 页型第一次识别为 unknown 时，第二次复核用的检测边长（模型默认 736，越慢但越细）。
    FALLBACK_DETECT_LIMIT = 480
    # 地块动作菜单的搜索范围与图标命中阈值（1920×1080 实机标定）。
    ACTION_MENU_BOX = (1050, 120, 1920, 950)
    ACTION_ICON_MIN = .85
    # page 识别路径的共享存储置信度：page 各检查的最低消费置信度就是 .62，
    # 帧内共享统一按 .62 存储，调用方再按自己的 minimum 过滤，结果与直接识别一致。
    PAGE_STORE_MINIMUM = .62

    def __init__(self, control=None):
        self.checkpoint = control.checkpoint if control is not None else lambda: None
        self.checkpoint()
        from rapidocr_onnxruntime import RapidOCR
        self.ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=2)
        self.precise_detector_limit = getattr(getattr(self.ocr, "text_det", None), "limit_side_len", None)
        self.return_arrow = cv2.imdecode(np.fromfile(Path(__file__).with_name("assets") / "return-arrow-mask.png", dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if self.return_arrow is None:
            raise RuntimeError("回城按钮识别资源无法读取")
        current_arrow = cv2.imdecode(np.fromfile(Path(__file__).with_name("assets") / "return-arrow-current-mask.png", dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if current_arrow is None:
            raise RuntimeError("回城按钮新版识别资源无法读取")
        self.return_arrows = (self.return_arrow, current_arrow)
        self.team_stop = cv2.imdecode(np.fromfile(Path(__file__).with_name("assets") / "team-stop-mask.png", dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if self.team_stop is None:
            raise RuntimeError("队伍任务中止图标识别资源无法读取")
        self.navigation_back = cv2.imdecode(np.fromfile(Path(__file__).with_name("assets") / "navigation-back-mask.png", dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if self.navigation_back is None:
            raise RuntimeError("页面返回箭头识别资源无法读取")
        self.home_marker = cv2.imdecode(np.fromfile(Path(__file__).with_name("assets") / "home-team-marker-mask.png", dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if self.home_marker is None:
            raise RuntimeError("主城队伍标记识别资源无法读取")
        self.returning_marker = cv2.imdecode(np.fromfile(Path(__file__).with_name("assets") / "returning-team-mask.png", dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if self.returning_marker is None:
            raise RuntimeError("返回队伍标记识别资源无法读取")
        self.cache = OrderedDict()
        self.page_cache = OrderedDict()
        self.line_cache = OrderedDict()
        self.saw_text = False
        # page() 识别期间的帧内共享上下文；只在一次 _page 调用内存活，结束/异常即清空。
        self._page_ctx = None
        self.emit = lambda kind, value: None
        # 右下角“隐藏”小眼睛：眼睛=可见，带斜杠=隐藏已开启（实机 2026-11-02 校准）。
        self.hide_eye_box = (1548, 108, 1618, 176)
        self.hide_eye = {}
        for name, key in (("eyeball-open.png", "open"), ("eyeball-hidden.png", "hidden")):
            path = Path(__file__).with_name("assets") / "hide-toggle" / name
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                self.hide_eye[key] = image
        self.reward_templates = []
        # 右下角“寻访”徽记：沙盘界面必定存在，用来替代不可靠的顶部资源栏判据。
        self.xunfang = cv2.imdecode(np.fromfile(Path(__file__).with_name("assets") / "xunfang-mask.png",
                                                dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        # 活动/礼包整屏弹层右上角的叉号（实机 2026-11-03 首登 BLG 活动页校准）。
        self.close_x = None
        close_path = Path(__file__).with_name("assets") / "close-x.png"
        if close_path.is_file():
            close_image = cv2.imdecode(np.fromfile(close_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if close_image is not None:
                close_hsv = cv2.cvtColor(close_image, cv2.COLOR_BGR2HSV)
                self.close_x = (((close_hsv[:, :, 2] >= 150) & (close_hsv[:, :, 1] <= 140)).astype(np.uint8)) * 255
        # 地块动作菜单图标（1920×1080 原生）：行军/调动/驻守/攻城/攻占/征兵/升级。
        self.action_icons = {}
        icon_dir = Path(__file__).with_name("assets") / "action-icons"
        for key in ("march", "transfer", "guard", "siege", "occupy", "recruit", "upgrade"):
            path = icon_dir / f"{key}.png"
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR) if path.is_file() else None
            if image is not None:
                self.action_icons[key] = image
        for name in ("reward-chest.png", "reward-chest-live.png"):
            path = Path(__file__).with_name("assets") / name
            if path.is_file():
                template = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                if template is not None:
                    self.reward_templates.append(template)

    def reward_chest(self, image, task):
        """只认已核对底栏文字右上方的宝箱；金色圆点、文字和其他位置不算。"""
        labels = {"drill": ["征战", "证战"], "alliance_rewards": ["同盟", "国家"]}.get(task)
        if not labels:
            return None
        anchor = self.find(image, labels, (850, 970, 1770, 1065), exact=True)
        if anchor is None:
            return None
        x0, x1 = max(0, round(anchor.x-20)), min(1920, round(anchor.x+150))
        crop = image[920:1008, x0:x1]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        best = None
        for template in self.reward_templates:
            for scale in (.75, .85, .95, 1., 1.1, 1.2):
                small = cv2.resize(template, None, fx=scale, fy=scale)
                h, w = small.shape
                if h > gray.shape[0] or w > gray.shape[1]:
                    continue
                _, score, _, point = cv2.minMaxLoc(cv2.matchTemplate(gray, small, cv2.TM_CCOEFF_NORMED))
                if score < .76 or best and score <= best["score"]:
                    continue
                x, y = point
                hsv = cv2.cvtColor(crop[y:y+h, x:x+w], cv2.COLOR_BGR2HSV)
                gold = cv2.inRange(hsv, (10, 80, 180), (43, 255, 255))
                white = cv2.inRange(hsv, (0, 0, 210), (179, 100, 255))
                if cv2.countNonZero(gold) < w*h*.2 or cv2.countNonZero(white) < w*h*.07:
                    continue
                best = {"x": x0+x+w/2, "y": 920+y+h/2, "score": round(score,4), "task": task}
        return best

    def read(self, image: np.ndarray, rect: tuple = (0, 0, 1920, 1080), minimum: float = .62, scale: float = 1) -> list[Text]:
        self.checkpoint()
        x0, y0, x1, y1 = rect
        # page() 识别帧内共享：同一帧里先扫过的较大区域，其包含的小区域直接过滤共享结果，
        # 不再重复 OCR（标题/底栏/中央弹层各检查互相重叠）。共享只发生在一次 _page 调用内，
        # 且一律按 PAGE_STORE_MINIMUM 存储、按调用方 minimum 过滤，坐标保持原图映射。
        ctx = getattr(self, "_page_ctx", None)
        if (ctx is not None and scale == 1 and image is ctx["image"]
                and image.shape[:2] == (1080, 1920)
                and getattr(getattr(self.ocr, "text_det", None), "limit_side_len", None) == ctx["limit"]):
            stored = None
            for region, spans in ctx["regions"]:
                if region[0] <= x0 and region[1] <= y0 and x1 <= region[2] and y1 <= region[3]:
                    stored = spans
                    break
            if stored is None:
                stored = tuple(self._scan_region(image, rect))
                ctx["regions"].append((rect, stored))
            found = [t for t in stored if t.score >= minimum and x0 <= t.x <= x1 and y0 <= t.y <= y1]
            if found:
                self.saw_text = True
            return list(found)
        crop = image[y0:y1, x0:x1]
        if not crop.size:
            return []
        # 只复用像素完全相同的裁剪；兵力、倒计时等像素变化立即重新识别。
        fingerprint = hashlib.blake2b(crop.tobytes(), digest_size=16).digest()
        detector = getattr(self.ocr, "text_det", None)
        key = (rect, crop.shape, minimum, scale, getattr(detector, "limit_side_len", None), fingerprint)
        if key in self.cache:
            self.cache.move_to_end(key)
            # 命中缓存也表示本帧读到了文字，否则局部像素变化时会错误跳过高精度页型复核。
            if self.cache[key]:
                self.saw_text = True
            return list(self.cache[key])
        if scale != 1:
            crop = cv2.resize(crop, None, fx=scale, fy=scale)
        results, _ = self.ocr(crop, use_cls=False)
        self.checkpoint()
        spans = []
        for box, label, score in results or []:
            if score < minimum:
                continue
            b = np.asarray(box) / scale
            left, top, right, bottom = float(b[:, 0].min()+x0), float(b[:, 1].min()+y0), float(b[:, 0].max()+x0), float(b[:, 1].max()+y0)
            spans.append(Text(clean_label(label), float(score), (left+right)/2, (top+bottom)/2, (left, top, right, bottom)))
        if spans:
            self.saw_text = True
        self.cache[key] = tuple(spans)
        if len(self.cache) > 96:
            self.cache.popitem(last=False)
        return spans

    def _page_headers(self, image) -> list[Text]:
        """顶部左右两条固定标题区合成一张图一次识别；坐标映射回原图。

        两条高度相同（0–175），上下叠放、中间垫 4 行黑边防止检测框跨缝；
        上半是左条 (0,0,450,175)，下半是右条 (750,0,1190,175)。
        """
        gap = np.zeros((4, 450, 3), np.uint8)
        right = image[0:175, 750:1190]
        if right.shape[1] < 450:
            right = np.hstack([right, np.zeros((175, 450 - right.shape[1], 3), np.uint8)])
        stacked = np.vstack([image[0:175, 0:450], gap, right])
        results, _ = self.ocr(stacked, use_cls=False)
        self.checkpoint()
        spans = []
        for box, label, score in results or []:
            if score < self.PAGE_STORE_MINIMUM:
                continue
            b = np.asarray(box)
            x0, y0 = float(b[:, 0].min()), float(b[:, 1].min())
            x1, y1 = float(b[:, 0].max()), float(b[:, 1].max())
            if (y0 + y1) / 2 >= 175:  # 中心在下半：平移回原图右条位置，框顶抬到条内
                y0, y1 = max(y0 - 179, 0), max(y1 - 179, 0)
                x0, x1 = x0 + 750, x1 + 750
            else:  # 中心在上半（含跨缝框）：按左条处理，框底压回条内
                y1 = min(y1, 175)
            spans.append(Text(clean_label(label), float(score), (x0 + x1) / 2, (y0 + y1) / 2,
                              (x0, y0, x1, y1)))
        if spans:
            self.saw_text = True
        return spans

    def _scan_region(self, image, rect) -> list[Text]:
        """page 帧内共享的原始识别：按 PAGE_STORE_MINIMUM 存储，坐标映射回原图。"""
        x0, y0, x1, y1 = rect
        crop = image[y0:y1, x0:x1]
        if not crop.size:
            return []
        detector = getattr(self.ocr, "text_det", None)
        saved_limit = getattr(detector, "limit_side_len", None)
        capped = False
        if (detector is not None and isinstance(saved_limit, int) and saved_limit > 128
                and getattr(detector, "limit_type", None) == "min"):
            h, w = crop.shape[:2]
            if h > 0 and w > 0:
                # 复核允许最多 2× 原生放大：RapidOCR 的 min 限长对小图本就会放大，
                # 完全不放大时 175px 高的月卡条只按 128 识别，会把「一键领取」读成
                # 「键领取」而落到 unknown。上限仍受扁长条 1920 宽预算与 saved_limit 约束，
                # 避免 12-04 之前 1920 宽扁长条被插值膨胀出上千万像素的性能问题。
                native_cap = min(saved_limit, h, w)
                target_limit = max(128, min(saved_limit, native_cap * 2))
                if w > h and w * (target_limit / h) > 1920:
                    target_limit = max(128, round(1920 * h / w))
                if target_limit < saved_limit:
                    detector.limit_side_len = target_limit
                    capped = True
        try:
            results, _ = self.ocr(crop, use_cls=False)
        finally:
            if capped:
                detector.limit_side_len = saved_limit
        self.checkpoint()
        spans = []
        for box, label, score in results or []:
            if score < self.PAGE_STORE_MINIMUM:
                continue
            b = np.asarray(box)
            left, top = float(b[:, 0].min() + x0), float(b[:, 1].min() + y0)
            right, bottom = float(b[:, 0].max() + x0), float(b[:, 1].max() + y0)
            spans.append(Text(clean_label(label), float(score), (left + right) / 2, (top + bottom) / 2,
                              (left, top, right, bottom)))
        return spans

    def joined(self, image, rect=(0, 0, 1920, 1080)) -> str:
        return " | ".join(t.text for t in self.read(image, rect))

    def read_line(self, image, minimum=.9):
        """已隔离的单行数字使用同一识别模型，跳过文字位置检测。"""
        self.checkpoint()
        key = (image.shape, minimum, hashlib.blake2b(image.tobytes(), digest_size=16).digest())
        if key in self.line_cache:
            self.line_cache.move_to_end(key)
            return self.line_cache[key]
        results, _ = self.ocr(image, use_det=False, use_cls=False)
        self.checkpoint()
        value = results[0][0].strip() if results and len(results) == 1 and results[0][1] >= minimum else None
        self.line_cache[key] = value
        if len(self.line_cache) > 64:
            self.line_cache.popitem(last=False)
        return value

    def find(self, image, labels: list[str], rect=(0, 0, 1920, 1080), exact=False) -> Text | None:
        return self.find_in(self.read(image, rect), labels, exact)

    @staticmethod
    def find_in(spans: list[Text], labels: list[str], exact=False) -> Text | None:
        """在已识别的一批文字里找按钮。按钮会把两个字拉开时只合并同一行相邻文字。"""
        for label in labels:
            hits = [t for t in spans if (t.text.replace(" ", "") == label if exact else label in t.text.replace(" ", ""))]
            if hits:
                return max(hits, key=lambda t: t.score)
            ordered = sorted(spans,key=lambda t:t.x)
            for i,first in enumerate(ordered):
                group = [first]
                for second in ordered[i+1:i+3]:
                    previous = group[-1]
                    if abs(second.y-first.y) > 12 or not -8 <= second.box[0]-previous.box[2] <= 75 or min(first.score,second.score) < .75:
                        break
                    group.append(second)
                    value = "".join(t.text.replace(" ","") for t in group)
                    if value == label if exact else label in value:
                        left,top = min(t.box[0] for t in group),min(t.box[1] for t in group)
                        right,bottom = max(t.box[2] for t in group),max(t.box[3] for t in group)
                        return Text(value,min(t.score for t in group),(left+right)/2,(top+bottom)/2,(left,top,right,bottom))
        return None

    def signin_count(self, image) -> int | None:
        # 累计计数的描边艺术字容易漏检，先读原图，再提取金色数字。
        spans = self.read(image, (417,916,520,986))
        digits_spans = sorted([t for t in spans if t.text.isdigit()], key=lambda t:t.x)
        # 检测器可能把同一数字重复框成“3”和“31”，不能拼成331当作反证。
        overlap = any(a.box[2] > b.box[0] for a,b in zip(digits_spans,digits_spans[1:]))
        original = "" if overlap else "".join(t.text for t in digits_spans)
        crop = image[925:972,443:500]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        gold = cv2.inRange(hsv,(15,80,100),(40,255,255))
        digits = cv2.cvtColor(255-gold,cv2.COLOR_GRAY2BGR)
        digits = cv2.copyMakeBorder(digits,15,15,15,15,cv2.BORDER_CONSTANT,value=(255,255,255))
        spans = self.read(digits,(0,0,digits.shape[1],digits.shape[0]))
        counts = [int(t.text) for t in spans if t.text.isdigit() and t.score >= .9]
        # 例如原图分别读成“2”和“7”，不能把置信度较低的“7”丢掉后误报为 2 天。
        if len(counts) == 1 and original == str(counts[0]):
            return counts[0]
        # 30的0比旧57px窗口更宽；两个完整小窗直接识别一致才接受，禁止把3C猜为30。
        readings = []
        for rect in ((439,922,511,976),(440,920,512,977)):
            x0,y0,x1,y1 = rect
            hsv = cv2.cvtColor(image[y0:y1,x0:x1],cv2.COLOR_BGR2HSV)
            canvas = cv2.cvtColor(255-cv2.inRange(hsv,(15,80,100),(40,255,255)),cv2.COLOR_GRAY2BGR)
            canvas = cv2.copyMakeBorder(canvas,12,12,12,12,cv2.BORDER_CONSTANT,value=(255,255,255))
            self.checkpoint()
            results,_ = self.ocr(canvas,use_det=False,use_cls=False)
            self.checkpoint()
            if not results or len(results) != 1:
                return None
            label,score = results[0]
            # 单字识别偶尔会带标点（"52."），先剥掉非数字再判断，两窗仍须一致。
            digits_text = "".join(ch for ch in label if ch.isdigit())
            if not digits_text or score < .8:
                return None
            readings.append(int(digits_text))
        if len(set(readings)) == 1 and (not original or str(readings[0]).startswith(original)):
            return readings[0]
        return None

    @staticmethod
    def reward_claimed(image, rect) -> bool:
        """Match the green check shape, rather than treating every green reward as claimed."""
        x0,y0,x1,y1 = map(int, rect)
        crop = image[max(0,y0):min(image.shape[0],y1),max(0,x0):min(image.shape[1],x1)]
        if not crop.size:
            return False
        mask = cv2.inRange(cv2.cvtColor(crop,cv2.COLOR_BGR2HSV),(40,130,130),(90,255,255))
        template = cv2.imdecode(np.fromfile(Path(__file__).with_name('assets')/'reward-check-mask.png',dtype=np.uint8),0)
        for scale in (.65,.75,.85,1,1.1,1.2):
            sample = cv2.resize(template,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST)
            if sample.shape[0] <= mask.shape[0] and sample.shape[1] <= mask.shape[1]:
                if cv2.minMaxLoc(cv2.matchTemplate(mask,sample,cv2.TM_CCOEFF_NORMED))[1] >= .78:
                    return True
        return False

    def signin_cards(self, image):
        cards = {}
        for text in self.read(image,(782,97,1896,830),minimum=.8):
            match = re.fullmatch(r'第\s*(\d{1,2})\s*天',text.text)
            if match and 1 <= int(match[1]) <= 28 and text.y + 155 < 830:
                cards[int(match[1])] = text
        return cards

    def signin_milestones(self, image):
        return sorted([(int(match[1]),text) for text in self.read(image,(545,991,1910,1058),minimum=.8)
                       if (match := re.fullmatch(r'(\d{1,4})天',text.text.replace(' ','')))],key=lambda row:row[0])

    @staticmethod
    def navigation_icon(image, name):
        # 地图上的彩色队名会遮住活动/月卡文字；只匹配已采集的图标白色笔画。
        template = cv2.imdecode(np.fromfile(Path(__file__).with_name('assets')/f'nav-{name}.png',dtype=np.uint8),0)
        region = cv2.inRange(cv2.cvtColor(image[95:167,140:1120],cv2.COLOR_BGR2HSV),(0,0,170),(179,65,255))
        _,score,_,(x,y) = cv2.minMaxLoc(cv2.matchTemplate(region,template,cv2.TM_CCOEFF_NORMED))
        if score < .82:
            return None
        return (140+x+template.shape[1]/2,95+y+template.shape[0]/2)

    @staticmethod
    def navigation_toggle(image):
        region = cv2.inRange(cv2.cvtColor(image[95:170,140:1150],cv2.COLOR_BGR2HSV),(15,50,150),(45,255,255))
        candidates = []
        for filename, minimum in (("nav-toggle.png", .85), ("nav-toggle-compact.png", .86)):
            template = cv2.imdecode(np.fromfile(Path(__file__).with_name('assets')/filename,dtype=np.uint8),0)
            for sample in (template,cv2.flip(template,1)):
                _,score,_,(x,y) = cv2.minMaxLoc(cv2.matchTemplate(region,sample,cv2.TM_CCOEFF_NORMED))
                if score >= minimum:
                    candidates.append((score,140+x+sample.shape[1]/2,95+y+sample.shape[0]/2))
        if not candidates:
            return None
        _,x,y = max(candidates)
        return (x,y)

    @staticmethod
    def single_visit_ticket(image, single):
        x,y = int(single.x),int(single.y)
        hsv = cv2.cvtColor(image[y-115:y-65,x-110:x-50],cv2.COLOR_BGR2HSV)
        red = cv2.inRange(hsv,(0,120,85),(12,255,255)) | cv2.inRange(hsv,(170,120,85),(179,255,255))
        return cv2.countNonZero(red) >= 150

    def bandit_rallies(self, image) -> list[dict]:
        """当前可见行：集结文字与倒计时必须有；有加入加号=可加入，已参加/无加号=本号已在集结。"""
        import time
        observed_at = time.time()
        rows = []
        for offset in (0,215,430):
            y = 375+offset
            if y+34 > 902:
                continue
            status = self.joined(image,(960,285+offset,1300,337+offset))
            seconds = clock_seconds(status)
            if "集结中" not in status or seconds is None or seconds <= 30:
                continue
            crop = image[y-25:y+25,1265:1315]
            hsv = cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
            white = cv2.inRange(hsv,(0,0,160),(179,65,255))
            # 空槽加号的十字笔画；已占用兵种图标和旁边金色旗帜不能作为加入。
            center = white[13:38,16:35]
            horizontal = cv2.countNonZero(center[10:17,:])
            vertical = cv2.countNonZero(center[:,7:12])
            corners = sum(cv2.countNonZero(c) for c in (white[3:12,3:12],white[3:12,38:47],white[38:47,3:12],white[38:47,38:47]))
            row_text = self.joined(image,(480,230+offset,1780,338+offset))
            if "贼寇" not in row_text:
                continue
            captain = self.joined(image, (640, 235+offset, 960, 290+offset))
            joined = "已参加" in row_text.replace(" ", "")
            if horizontal < 45 or vertical < 35 or corners > 45:
                # 加号消失不等于集结消失：识别“已参加”状态行，本号已在该集结。
                if not joined and "已参加" in self.joined(image,(1210,250+offset,1350,345+offset)).replace(" ", ""):
                    joined = True
                if joined:
                    rows.append({"join":None, "joined":True, "remaining_seconds":seconds, "text":row_text,
                                 "captain":captain, "observed_at":observed_at, "deadline":observed_at+seconds})
                continue
            rows.append({"join":(1290,y), "joined":False, "remaining_seconds":seconds, "text":row_text,
                         "captain":captain, "observed_at":observed_at, "deadline":observed_at+seconds})
        return rows

    def horn_point(self, image):
        """邮件/演武图标同行最右、世界聊天上方的固定号角；未识别不代表次数为零。"""
        if image is None or not isinstance(image, np.ndarray) or image.shape[:2] != (1080, 1920):
            return None
        template = cv2.imdecode(np.fromfile(Path(__file__).with_name("assets") / "horn-mask.png",
                                            dtype=np.uint8), cv2.IMREAD_COLOR)
        if template is None or template.shape[:2] != (70, 70):
            raise RuntimeError("号角识别资源无法读取")
        x0, y0, x1, y1 = (580, 800, 740, 950)
        crop = image[y0:y1, x0:x1]
        mask = np.zeros((70, 70), np.uint8)
        cv2.circle(mask, (35, 35), 34, 255, -1)
        scores = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED, mask=mask)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if not np.isfinite(score) or score < .82:
            return None
        return {"x": x0 + x + 35, "y": y0 + y + 35, "score": round(float(score), 3)}

    def bandit_availability(self, image, detail=False):
        """Reward eligibility and assistance are distinct, agreed complete readings."""
        rects = ((800, 785, 1145, 845), (785, 780, 1160, 850)) if detail else (
            (135, 880, 445, 951), (120, 875, 455, 956))
        results = []
        for rect in rects:
            labels = [t.text.replace(" ", "") for t in self.read(image, rect, minimum=.88)]
            label = next((text for text in labels if "讨贼奖励次数" in text or text == "当前可协助讨贼"), "")
            if label == "当前可协助讨贼":
                results.append(("assist", 0))
                continue
            if re.fullmatch(r"讨贼奖励次数[:：]?", label):
                label += next((text for text in labels if re.fullmatch(r"\d{1,2}", text)), "")
            match = re.fullmatch(r"讨贼奖励次数[:：]?(\d{1,2})", label)
            results.append(("reward", int(match[1])) if match else ("unknown", None))
        return results[0] if results[0] == results[1] else ("unknown", None)

    @staticmethod
    def checked(image, x, y) -> bool | None:
        roi = image[y-19:y+19, x-19:x+19]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, (35, 65, 90), (95, 255, 255))
        if cv2.countNonZero(green) > 70:
            return True
        # 已校验的复选框：未勾选时内部是灰色，不以全黑的未知页面判 false。
        if float(np.mean(roi)) > 20 and float(np.mean(hsv[:, :, 1])) < 80:
            return False
        return None

    def page(self, image, verify=True) -> str:
        """识别页型。verify=False 用于“没看清就再截一帧”的等待循环，省掉昂贵的复核。"""
        import time
        started = time.monotonic()
        self.checkpoint()
        key = (image.shape, hashlib.blake2b(image.tobytes(), digest_size=16).digest())
        cache = self.page_cache
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        # 默认检测器把几十像素高的导航裁剪放大到736像素，造成大量无效计算。
        # 只给页面识别使用较小的检测尺寸；兵力、次数和金额仍按原精度读取。
        detector = getattr(self.ocr, "text_det", None)
        original = getattr(detector, "limit_side_len", None)
        first_exact = []
        try:
            if original is not None:
                detector.limit_side_len = 128
            self.saw_text = False
            # 帧内共享上下文只覆盖这一次识别：帧对象、检测限长和带结果都按本次识别重建，
            # 结束或异常立即清空，绝不跨帧/跨次复用。
            ctx1 = {"image": image, "limit": getattr(detector, "limit_side_len", None), "regions": []}
            self._page_ctx = ctx1
            result = self._page(image)
            first_exact = [(r, s) for r, s in ctx1["regions"] if min(r[2] - r[0], r[3] - r[1]) <= 128]
        finally:
            self._page_ctx = None
            if original is not None:
                detector.limit_side_len = original
        # 一帧里连一个字都没读到（切页动画、黑屏）时原精度复核也读不出页型，
        # 只白花几秒；只有读到了文字但页型仍不明时才用更高精度再核一次。
        # 复核用 480 而不是模型默认的 736：战事批复页在 400 以下会漏检，480 起正常；
        # 首遍短边 ≤128 的小条已是原生分辨率，直接沿用首遍结果免重复扫描。
        if result == "unknown" and verify and original is not None and self.saw_text:
            try:
                detector.limit_side_len = min(int(original), self.FALLBACK_DETECT_LIMIT)
                self._page_ctx = {
                    "image": image,
                    "limit": getattr(detector, "limit_side_len", None),
                    "regions": list(first_exact),
                }
                result = self._page(image)
            finally:
                self._page_ctx = None
                detector.limit_side_len = original
        self.checkpoint()
        # 未复核的 unknown 不进缓存：同一帧之后若需要严格识别，还要能真正复核一次。
        if result != "unknown" or verify:
            cache[key] = result
            if len(cache) > 8:
                cache.popitem(last=False)
        seconds = time.monotonic()-started
        if seconds > 3 or result == "unknown":
            self.emit("vision", {"stage":"page", "page":result, "seconds":round(seconds,3)})
        return result

    def _page(self, image) -> str:
        prompt, _ = self.connection_prompt(image)
        if prompt:
            return prompt
        if self.bandit_assist_prompt(image) is not None:
            return "bandit_assist_confirm"
        if self.confirm_dialog(image) is not None:
            return "dispatch_confirm"
        if self.battle_retreat_prompt(image) is not None:
            return "battle_retreat_confirm"
        # 2026-11-26 实机：低体力出征会弹「是否前往补充体力」，不认会造成全 Worker 停等。
        if self.stamina_insufficient_prompt(image) is not None:
            return "stamina_insufficient_prompt"
        # 体力和补给提示都盖在结果页上，先识别模态再看底层页面。
        if self.pave_stamina_prompt(image) is not None:
            return "pave_stamina_prompt"
        if self.supply_prompt(image) is not None:
            return "supply_prompt"
        # 聊天面板的“前往好友”不是地图前往；先核对两个专有控件。
        if self.chat_close_point(image) is not None:
            return "chat"
        if self.channel_menu_panel(image) is not None:
            return "channel_menu"
        # 2026-11-23 性能优化：右下角寻访徽章清晰在位（0 ms 模板匹配）时，画面不会是
        # 带全屏暗罩的强敌预警（全宽 OCR 耗时 ~1s）、战事批复、出征页或二级页面；
        # 上方已完成断线/维护/二次确认/聊天/渠道菜单硬核对，这里直接区分内城与沙盘，
        # 未命中再落回完整页型链，兼顾提速与零漏判。
        if self.sandbox_badge(image):
            if self.find(image, ["出城"], (15, 1000, 180, 1075), exact=True):
                return "city"
            bottom = self.joined(image, (700, 930, 1915, 1075))
            if sandbox_hud(bottom, True):
                return "sandbox"
        # 出征页有选队提示、黄色提交按钮和卡片状态三重独立证据（强敌预警等全屏暗罩弹窗下
        # deploy_button_enabled 为 False）；提前命中可省去全宽 enemy_warning 的 ~1s OCR。
        if self.deploy_button_enabled(image):
            selection = self.find(image, ["请选择出征部队", "选择部队自动铺路"], (475, 675, 1265, 760))
            rested_selection = self.find(image, ["休整状态"], (475, 675, 1265, 760)) and self.find(image, ["调动", "攻城", "攻占", "驻守", "行军"], (750, 20, 1190, 125), exact=True)
            if selection or rested_selection:
                if self.find(image, ["出征", "出证"], (1540, 932, 1895, 1036), exact=True):
                    if self._any_deployment_card_visible(image):
                        return "deployment"
            # 2026-12-01 实机：城外多建筑可选撤退点时弹出「请选择撤退的地点」，右下角为黄色「撤退」按钮。
            if (self.find(image, ["请选择撤退的地点", "选择撤退的地点"], (400, 665, 1180, 755))
                    and self.find(image, ["撤退"], (1540, 932, 1895, 1036), exact=True)):
                return "retreat_destination"
        # 顶部左右两条固定标题区（~200 ms）：明确的一级全屏页（地图沙盘/部队总览/部队）不会与
        # 强敌预警并存，提前返回可省掉高频导航与读队页上的 ~1s 全宽 enemy_warning 扫描。
        header = " | ".join(t.text for t in self._page_headers(image))
        if "地图沙盘" in header or "地图染色" in header:
            return "worldmap"
        if "部队总览" in header:
            return "overview"
        if "部队" in header and ("阵" in header or "交换" in self.joined(image, (310, 95, 410, 270))):
            return "team"
        # 出征提交后的模态弹窗（强敌预警）：全屏拦截，先于其余底层页型判断。
        if self.enemy_warning(image) is not None:
            return "enemy_warning"
        # 左侧竖排艺术字无法稳定 OCR；使用右侧两处横排栏目与批复按钮共同核对。
        if self.war_summary_button(image):
            return "war_summary"
        if "征兵" in header or "证兵" in header:
            settings = self.joined(image, (1230, 220, 1800, 290)).replace(" ", "")
            if "部队征兵设置" in settings or "部队证兵设置" in settings:
                return "camp_recruit"
        if ("征兵" in header or "证兵" in header) and self.find(image, ["请选择征兵部队"], (560,575,1320,667)):
            return "camp_recruit_list"
        if any(s in header for s in ("其他地方", "其他设备", "异地", "重新登录")):
            return "blocked"
        if "乔妹助手" in header and self.find(image, ["乔妹问答"], (0, 800, 260, 935), exact=True):
            return "guide"
        if "同盟" in header or "国家" in header:
            if (self.find(image, ["战事", "战争"], (900, 380, 1500, 700))
                    or self.find(image, ["成员", "官职", "科技", "捐献", "法令"], (600, 900, 1850, 1075))):
                return "alliance"
        if "领土" in header and self.find(image, ["开垦"], (120, 210, 1790, 305), exact=True):
            return "territory"
        # 个人信息页（点头像进入）：左上标题 + 个人数据/武勋栏共同确认，避免把聊天里
        # 的同名词当页面。武勋读数只在这一个已确认页面上取。
        if "个人信息" in header and ("个人数据" in self.joined(image, (1150, 640, 1900, 790))
                                     or "武勋" in self.joined(image, (1500, 430, 1720, 520))):
            return "profile"
        if "城务" in header:
            return "affairs"
        if "战争" in header:
            return "war"
        if "集结" in header and self.find(image,["已集结玩家"],(115,210,800,285)):
            return "rally"
        if "征兵所" in header or "证兵所" in header:
            return "reserve"
        if "军演" in header:
            return "drill"
        if "征战" in header or "证战" in header:
            return "campaign"
        if "活动" in header:
            return "activity"
        if "福利" in header:
            return "welfare"
        if "寻访" in header and self.find(image,["寻访一次"],(440,870,1080,985),exact=True):
            if '再寻访' in self.joined(image,(570,140,1370,230)) and self.find(image,['招贤纳士'],(140,130,380,250),exact=True) is None:
                return "visit_result"
            return "visit"
        if self.find(image, ["请选择建筑"], (0, 610, 450, 750), exact=True):
            cards = self.joined(image, (0, 710, 1900, 820))
            if any(name in cards for name in ("君王殿", "民居", "征兵所", "仓库", "磨坊", "林场", "铁矿", "石矿", "研究所")):
                return "city_buildings"
        # 非黄色按钮或快速通道未命中时仍走完整判定，灰色“出征不可用”也属于出征页。
        selection = self.find(image, ["请选择出征部队", "选择部队自动铺路"], (475, 675, 1265, 760))
        rested_selection = self.find(image, ["休整状态"], (475, 675, 1265, 760)) and self.find(image, ["调动", "攻城", "攻占", "驻守", "行军"], (750, 20, 1190, 125), exact=True)
        if selection or rested_selection:
            if self.find(image, ["出征", "出证"], (1540, 932, 1895, 1036), exact=True):
                if self._any_deployment_card_visible(image):
                    return "deployment"
        # 土地详情能遮住资源栏；沙盘还需用底部导航及右侧队伍页码交叉确认。
        # 左条与上方聊天面板同帧共享一次识别（见 chat_close_point）；判读底栏时只看
        # y≥930 的导航行，与旧左条 (20,930,430,1075) 口径一致，避免聊天内容里的
        # 「前往」被误判成世界地图按钮。右条含武将/同盟/职业/征战/寻访导航。
        left_zone = self.read(image, (0, 885, 430, 1075))
        right_bottom = self.read(image, (600, 930, 1915, 1080))
        bottom = " | ".join(t.text for t in left_zone if t.y >= 930)
        bottom += " | " + " | ".join(t.text for t in right_bottom if t.x >= 700 and t.y <= 1075)
        if "前往" in bottom:
            return "worldmap"
        # 出城与聊天文字相邻；独立核对按钮（左侧条已扫，这里只过滤共享结果），
        # 避免拥挤文字漏检或聊天中同词误判。
        if self.find(image, ["出城"], (15, 1000, 180, 1075), exact=True):
            return "city"
        if sandbox_hud(bottom, self.sandbox_badge(image)):
            return "sandbox"
        # 先扫外包中央区域供下方 center 与 monthly_claimed 同帧共享，避免重复 OCR。
        self.read(image, (350, 170, 1550, 850))
        center = self.joined(image, (450, 250, 1470, 800))
        if any(s in center for s in ("其他地方登录", "其他设备登录", "重新登录", "连接已断开")):
            return "blocked"
        if "一键领取" in self.joined(image, (700, 825, 1250, 1000)):
            return "monthly"
        claimed = self.joined(image, (350, 170, 1550, 850))
        if "已领取" in claimed and any(s in claimed for s in ("千石禄", "万石禄", "今日俸禄")):
            return "monthly_claimed"
        # 兜底:「点击空白处关闭」类活动/奖励弹层压暗底层页面,具体页型全部识别失败后才落到这里;
        # 以底部通用关闭文案为准,不写死弹层标题。月卡等带实体按钮的面板已在上方先行识别,不会被点掉。
        if "点击空白处关闭" in self.joined(image, (600, 990, 1350, 1080)).replace(" ", ""):
            return "dismissible_overlay"
        if self.navigation_back_point(image) is not None:
            return "navigable_page"
        return "unknown"

    def navigation_back_point(self, image, require_title=True):
        """只认游戏左上金色返回箭头和独立标题；不猜未知页面的关闭位置。"""
        template = getattr(self, "navigation_back", None)
        if template is None or image is None or image.shape[:2] != (1080, 1920):
            return None
        roi = image[8:74, 75:190]
        mask = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), (10, 30, 110), (45, 255, 255))
        _, score, _, point = cv2.minMaxLoc(cv2.matchTemplate(mask, template, cv2.TM_CCOEFF_NORMED))
        if score < .92:
            return None
        if not require_title:
            h, w = template.shape
            return {"x": round(75+point[0]+w/2), "y": round(8+point[1]+h/2)}
        labels = self.read(image, (190, 0, 750, 85), minimum=.88)
        titles = [t.text.replace(" ", "") for t in labels if re.fullmatch(r"[\u4e00-\u9fff]{2,16}", t.text.replace(" ", "")) and t.x < 650]
        if len(titles) != 1 or any(s in titles[0] for s in ("登录", "账号", "充值", "购买", "支付", "维护")):
            return None
        h, w = template.shape
        return {"x": round(75+point[0]+w/2), "y": round(8+point[1]+h/2),
                "title": titles[0], "score": round(score, 4)}

    @staticmethod
    def gold_control(image, filename, rect, minimum=.92, scales=(1.,), outline=False):
        """固定区域仅用于查找真实字形，不把区域中心当作按钮。冲突时拒绝。"""
        if image is None or not isinstance(image, np.ndarray) or image.shape[:2] != (1080, 1920):
            return None
        template = cv2.imdecode(np.fromfile(Path(__file__).with_name("assets") / filename, dtype=np.uint8), 0)
        x0, y0, x1, y1 = rect
        mask = cv2.inRange(cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2HSV), (10, 30, 110), (45, 255, 255))
        candidates = []
        for scale in scales:
            sample = cv2.resize(template, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            h, w = sample.shape
            if h > mask.shape[0] or w > mask.shape[1]:
                continue
            if outline:
                # 半透明地图上的金色背景不属于按钮。只比较叉号及紧邻轮廓，
                # 保留外缘负样本，纯金色块仍不能匹配成关闭按钮。
                support = cv2.dilate(sample, np.ones((3, 3), np.uint8))
                errors = cv2.matchTemplate(mask, sample, cv2.TM_SQDIFF_NORMED, mask=support)
                scores = 1 - np.nan_to_num(errors, nan=1., posinf=1., neginf=1.)
            else:
                scores = cv2.matchTemplate(mask, sample, cv2.TM_CCOEFF_NORMED)
            for _ in range(2):
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                if score < minimum:
                    break
                candidates.append((score, x0+x+w/2, y0+y+h/2))
                scores[max(0,y-h//2):y+h//2+1, max(0,x-w//2):x+w//2+1] = -1
        if not candidates:
            return None
        _, x, y = max(candidates)
        if any(abs(cx-x) > 25 or abs(cy-y) > 25 for _, cx, cy in candidates):
            return None
        return round(x), round(y)

    def navigation_close_point(self, image, page):
        if self.page(image) != page:
            return None
        if page in ("team", "guide", "affairs", "drill", "campaign", "activity", "welfare", "visit", "visit_result", "alliance", "profile"):
            point = self.navigation_back_point(image, require_title=False)
            return (point["x"], point["y"]) if point else None
        rects = {"overview": (1680, 55, 1860, 190), "reserve": (1680, 55, 1860, 190),
                 "war": (1680, 85, 1860, 230), "rally": (1680, 85, 1860, 230),
                 "territory": (1680, 85, 1860, 230), "camp_recruit": (1680, 85, 1860, 230),
                 "deployment": (1740, 450, 1915, 645), "retreat_destination": (1740, 450, 1915, 645),
                 "camp_recruit_list": (1740, 530, 1915, 720),
                 "monthly": (1580, 35, 1810, 210), "monthly_claimed": (1580, 35, 1810, 210)}
        rect = rects.get(page)
        return self.gold_control(image, "panel-close-mask.png", rect, minimum=.85,
                                 scales=(.8, .9, 1., 1.1, 1.2), outline=True) if rect else None

    def dismiss_point(self, image):
        label = self.find(image, ["点击空白处关闭"], (400, 940, 1550, 1080), exact=True)
        return (label.x, label.y) if label else None

    def sandbox_badge(self, image, minimum=.75) -> bool:
        """右下角“寻访”徽记是否存在；沙盘页型的硬证据（不受顶部半透明资源栏影响）。"""
        template = getattr(self, "xunfang", None)
        if (template is None or image is None or not isinstance(image, np.ndarray)
                or image.shape[:2] != (1080, 1920)):
            return False
        roi = cv2.cvtColor(image[900:1040, 1680:1920], cv2.COLOR_BGR2GRAY)
        if template.shape[0] > roi.shape[0] or template.shape[1] > roi.shape[1]:
            return False
        return float(cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED).max()) >= minimum

    # 地图左下角常驻的缩小（上箭头）/放大（下箭头）按钮：实机 2026-11-13 标定，
    # 位置固定、不会随弹层移动；只在这个小框里找，避免点到地图上的其他控件。
    MAP_ZOOM_BOXES = {"out": (0, 640, 135, 785), "in": (0, 780, 135, 925)}
    MAP_ZOOM_MIN = .55

    def map_zoom_point(self, image, zoom_in=False):
        """返回地图缩放按钮中心 (x, y)；识别不到就返回 None，不拿固定坐标盲点。

        用户 2026-11-13：双指缩放不稳定，地图左下角的放大/缩小按钮一直都在；
        向上（缩小）连点能退到“地图沙盘”（坐标输入页），向下（放大）连点能放到最大。
        """
        if image is None or not isinstance(image, np.ndarray) or image.shape[:2] != (1080, 1920):
            return None
        name = "map-zoom-in-mask.png" if zoom_in else "map-zoom-out-mask.png"
        path = Path(__file__).with_name("assets") / name
        if not path.is_file():
            return None
        template = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if template is None:
            return None
        x0, y0, x1, y1 = self.MAP_ZOOM_BOXES["in" if zoom_in else "out"]
        roi = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        best = None
        for scale in (1.0, .96, 1.04):
            sample = cv2.resize(template, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            height, width = sample.shape
            if height > roi.shape[0] or width > roi.shape[1]:
                continue
            result = cv2.matchTemplate(roi, sample, cv2.TM_CCOEFF_NORMED)
            _, score, _, location = cv2.minMaxLoc(result)
            if best is None or score > best[0]:
                best = (float(score), x0+location[0]+width/2, y0+location[1]+height/2)
        if best is not None and best[0] >= self.MAP_ZOOM_MIN:
            return (round(best[1]), round(best[2]))
        # 2026-12-11 实机：map-zoom-in-mask.png 下半截包含旧截背景阴影，雪地背景下整图得分会掉至 ~0.49；
        # 退而只比对模板上部纯图标核心（无背景阴影，高门槛 0.78），雪地/草地均 ≥0.90 且弹层/出征页 <0.50。
        if zoom_in and template.shape[0] >= 45 and template.shape[1] >= 65:
            glyph = template[0:45, 8:65]
            if glyph.shape[0] <= roi.shape[0] and glyph.shape[1] <= roi.shape[1]:
                result = cv2.matchTemplate(roi, glyph, cv2.TM_CCOEFF_NORMED)
                _, score, _, location = cv2.minMaxLoc(result)
                if float(score) >= .78:
                    cx = x0 + (location[0] - 8) + template.shape[1] / 2
                    cy = y0 + location[1] + template.shape[0] / 2
                    return (round(cx), round(cy))
        return None

    def city_building_point(self, image):
        if self.page(image) != "city":
            return None
        for filename in ("city-building-current-mask.png", "city-building-mask.png"):
            point = self.gold_control(image, filename, (15, 650, 190, 860), scales=(.85, 1., 1.15))
            if point:
                return point
        return None

    def checkbox_before(self, image, label, gap=80):
        """定位一行文字左侧的复选框方框中心；与 labeled_checkbox 同一套几何规则。"""
        x0, y0 = max(0, round(label.box[0])-gap), max(0, round(label.y)-28)
        x1, y1 = max(0, round(label.box[0])-12), round(label.y)+28
        # 定位方框本身，不把伸出边框的绿色勾当成方框轮廓。
        # 勾选后原 Canny 轮廓被切断且宽度变成 55px，反而只认得未勾选框。
        hsv = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        border = cv2.inRange(hsv, (0, 0, 65), (179, 65, 255))
        border = cv2.morphologyEx(border, cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8))
        contours, _ = cv2.findContours(border, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        centers = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if 32 <= w <= 54 and 32 <= h <= 50 and .75 < w/h < 1.3:
                center = (round(x0+x+w/2), round(y0+y+h/2))
                if abs(center[1]-label.y) <= 10 and not any(abs(cx-center[0]) < 8 and abs(cy-center[1]) < 8 for cx, cy in centers):
                    centers.append(center)
        return centers[0] if len(centers) == 1 else None

    def labeled_checkbox(self, image, labels, rect):
        label = self.find(image, labels, rect, exact=True)
        if label is None:
            return None
        return self.checkbox_before(image, label)

    def active_task_visible(self, image):
        # 已定位自己队伍的沙盘菜单；仅用于等待，不推断作战种类或提交成功。
        if not self.find(image, ["中止"], (920, 600, 1180, 745), exact=True):
            return False
        clocks = []
        spans = sorted(self.read(image, (850, 430, 1100, 515), minimum=.88), key=lambda t: t.x)
        for span in spans:
            label = span.text.replace(" ", "").replace("：", ":")
            # OCR 会把完整时钟分成相邻的“05:”和“30”；只拼同一行紧邻的秒字段。
            if re.fullmatch(r"\d{1,2}:", label):
                tails = [t.text.replace(" ", "").replace("：", ":") for t in spans
                         if t is not span and abs(t.y-span.y) <= 10 and -8 <= t.box[0]-span.box[2] <= 20
                         and re.fullmatch(r"\d{2}(?::\d{2})?", t.text.replace(" ", "").replace("：", ":"))]
                if len(tails) == 1:
                    label += tails[0]
            if re.fullmatch(r"\d{1,2}:\d{2}(?::\d{2})?", label):
                parts = [int(p) for p in label.split(":")]
                if all(p < 60 for p in parts[1:]):
                    clocks.append(clock_seconds(label))
        return len(clocks) == 1 and clocks[0] is not None and clocks[0] > 0

    def channel_menu_panel(self, image):
        # 浮球可拖到其他位置。先找白色面板，再核对四个专有入口；不把普通游戏白窗当渠道菜单。
        white = np.all(image > 225, axis=2).astype(np.uint8)
        _, _, stats, _ = cv2.connectedComponentsWithStats(white)
        for x, y, w, h, area in stats[1:]:
            if not (450 <= w <= 1000 and 230 <= h <= 650 and area >= w*h*.55):
                continue
            labels = self.joined(image, (int(x), int(y), int(x+w), int(y+h))).replace(" ", "")
            if sum(label in labels for label in ("优惠券", "积分商城", "会员卡", "福利活动", "礼券", "游戏会员")) >= 2:
                return (int(x), int(y), int(x+w), int(y+h))
        return None

    def bandit_assist_prompt(self, image):
        # 仅处理奖励耗尽的这一种二次确认，不能把任意“提示/确定”当可接受订单。
        text = self.joined(image, (560, 480, 1370, 590)).replace(" ", "")
        if not (("讨伐贼寇" in text or "奖励次数" in text) and any(s in text for s in ("已用尽", "用完", "帮助其他", "协助"))):
            return None
        cancel = self.find(image, ["取消"], (570, 610, 895, 707), exact=True)
        confirm = self.find(image, ["确定"], (1020, 610, 1355, 707), exact=True)
        return (cancel, confirm) if cancel and confirm else None

    def _dispatch_resource_prompt(self, image, kind, terms):
        """识别出征时的体力或补给提醒，返回同一帧的确认控件。"""
        # 复用 confirm_dialog 同一条标题区域（帧内共享识别，热路径几乎不增加 OCR 成本）。
        if self.find(image, ["提示"], (820, 345, 1110, 445), exact=True) is None:
            return None
        body = self.joined(image, (560, 470, 1350, 545)).replace(" ", "")
        if not any(q in body for q in ("是否确认出征", "确认出征", "继续出征")) or not any(word in body for word in terms):
            return None
        cancel = self.find(image, ["取消"], (650, 655, 810, 730), exact=True)
        confirm = self.find(image, ["确定", "确认", "确认出征", "继续出征"],
                            (1100, 655, 1280, 730), exact=True)
        if cancel is None or confirm is None:
            return None
        remember = self.find(image, ["今日登录不再提示", "不再提示", "不再提醒", "不触发"],
                             (770, 540, 1210, 677))
        return {"kind": kind, "body": body,
                "confirm_point": (round(confirm.x), round(confirm.y)),
                "cancel_point": (round(cancel.x), round(cancel.y)),
                "remember_label": remember}

    def pave_stamina_prompt(self, image):
        """派往铺路地块时出现的体力消耗提示。"""
        return self._dispatch_resource_prompt(image, "pave_stamina", ("铺路", "消耗体力"))

    def supply_prompt(self, image):
        """补给降低战斗伤害时的出征确认。"""
        return self._dispatch_resource_prompt(image, "supply", ("补给",))

    def stamina_insufficient_prompt(self, image):
        """出征时「部队中武将体力不足，是否前往补充体力？」提示。

        2026-11-26 夜间实机真帧：标题「提示」+ 正文「部队中武将体力不足，是否前往补充体力？」
        +「取消」/「前往」。只认这一整句且两个按钮都读到才返回，避免把任意「提示」弹层当成它。
        调用方点「取消」= 不前往补充体力入口，留在当前页由原任务按现场复核；绝不点「前往」。
        """
        if self.find(image, ["提示"], (820, 345, 1110, 445), exact=True) is None:
            return None
        body = self.joined(image, (560, 470, 1370, 610)).replace(" ", "")
        if not ("体力不足" in body or "补充体力" in body):
            return None
        cancel = self.find(image, ["取消"], (570, 610, 895, 707), exact=True)
        go = self.find(image, ["前往"], (1020, 610, 1355, 707), exact=True)
        if cancel is None or go is None:
            return None
        return {"kind": "stamina_insufficient", "body": body,
                "cancel_point": (round(cancel.x), round(cancel.y)),
                "go_point": (round(go.x), round(go.y))}

    def confirm_dialog(self, image):
        """出征前的二次确认弹窗：未加点武将 / 未携带满战法。

        2026-11-12 实测：点出征页右下 `出征` 后弹出；标题「提示」+ 正文两句之一
        + 「继续出征」和「前往加点/前往调整」两个按钮同时成立才认定。
        判据来自 session-03 scene-008/013/032 真帧；读不齐返回 None，调用方不得据此点击。
        """
        if self.find(image, ["提示"], (820, 345, 1110, 445), exact=True) is None:
            return None
        body = self.joined(image, (560, 480, 1370, 600)).replace(" ", "")
        kind = ("unleveled" if "未加点" in body
                else "unfull_skill" if ("未携带" in body or "满战法" in body or "战法" in body)
                else None)
        if kind is None:
            return None
        confirm = self.find(image, ["继续出征"], (560, 605, 1010, 715), exact=True)
        leave = self.find(image, ["前往加点", "前往调整"], (1010, 605, 1420, 715), exact=True)
        if confirm is None or leave is None:
            return None
        return {"kind": kind, "body": body,
                "continue_point": (round(confirm.x), round(confirm.y)),
                "leave_point": (round(leave.x), round(leave.y))}

    def battle_retreat_prompt(self, image):
        """游戏全局战斗撤退提示框（如定位队伍时误触部队下方回城/撤退按钮）。

        2026-11-25 实机真帧（194204-transition-not-recognized.png）：
        标题「提示」+ 正文「本场战斗后部队将会撤退，确认吗？」+「取消」/「确定」。
        同时兼容旧版「部队处于战斗状态…确认撤退」提示；复用 confirm_dialog 同一标题/正文/按钮
        区域，同帧共享 OCR 无额外热路径成本。任一项读不齐返回 None，调用方不得盲点。
        """
        if self.find(image, ["提示"], (820, 345, 1110, 445), exact=True) is None:
            return None
        body = self.joined(image, (560, 480, 1370, 600)).replace(" ", "")
        matched = (
            ("战斗后" in body and "撤退" in body and "确认" in body)
            or ("部队处于战斗状态" in body and "确认撤退" in body)
        )
        if not matched:
            return None
        cancel = self.find(image, ["取消"], (560, 605, 1010, 715), exact=True)
        confirm = self.find(image, ["确定", "确认"], (1010, 605, 1420, 715), exact=True)
        if cancel is None or confirm is None:
            return None
        return {"body": body,
                "cancel_point": (round(cancel.x), round(cancel.y)),
                "confirm_point": (round(confirm.x), round(confirm.y))}

    def enemy_warning(self, image):
        """强敌预警弹窗「敌军强盛，请主公三思！」。

        2026-11-12 实测（pages/enemy-too-strong-2026-11-12.png）：大标题 + 四行指标
        + 左下「该等级今日不再提示」+ 底部「暂且避让」/「继续进攻(N秒)」。
        `继续进攻` 初始是灰色倒计时按钮，倒计时未走完点了是点空，调用方必须等待。
        返回 {continue_point, avoid_point, checkbox, countdown}；读不齐返回 None。
        """
        # 左缘到 140：同帧寻访结果页「招贤纳士」标题与战事批复栏目也在这条带内，
        # 一次识别供多处检查共享。
        title = self.joined(image, (140, 130, 1650, 250)).replace(" ", "")
        if "强盛" not in title or "三思" not in title:
            return None
        avoid = self.find(image, ["暂且避让"], (750, 875, 1000, 965), exact=True)
        spans = self.read(image, (1170, 875, 1520, 965), minimum=.75)
        advance = None
        countdown = 0
        for span in spans:
            if "继续进攻" not in span.text.replace(" ", ""):
                continue
            advance = span
            found = re.search(r"(\d+)\s*秒", span.text.replace(" ", ""))
            if found is None:
                # OCR 常把 `继续进攻(N秒)` 拆成相邻两段，只拼同一行紧邻的秒字段。
                for other in spans:
                    if other is span or abs(other.y - span.y) > 12:
                        continue
                    tail = re.fullmatch(r"(\d{1,2})(?:秒)?", other.text.replace(" ", ""))
                    if tail and span.box[2] - 20 <= other.box[0] <= span.box[2] + 150:
                        found = tail
                        break
            if found is not None:
                countdown = int(found[1])
            break
        if avoid is None or advance is None:
            return None
        checkbox = None
        label = self.find(image, ["该等级今日不再提示"], (350, 880, 730, 965), exact=True)
        if label is not None:
            rect = (round(label.box[0]) - 12, round(label.y) - 34,
                    round(label.box[0]) + 90, round(label.y) + 34)
            # OCR 常把方框与文字并成一行、压缩画面还会把轮廓糊成一个整块；
            # 轮廓定位优先，退回“文字左缘 + 固定偏移”（与 refill_checkbox 同一套锚定思路）。
            checkbox = (self.checkbox_before(image, label)
                        or self.checkbox_square(image, rect)
                        or (round(label.box[0]) + 20, round(label.y)))
        return {"continue_point": (round(advance.x), round(advance.y)),
                "avoid_point": (round(avoid.x), round(avoid.y)),
                "checkbox": checkbox,
                "countdown": countdown}

    def chat_close_point(self, image):
        # 左下聊天条与底部左侧导航条同帧共享一次识别：这里先扫合并条，
        # 再按聊天面板原矩形过滤，保持「前往好友」只认面板内的判据。
        zone = [t for t in self.read(image, (0, 885, 430, 1075))
                if 0 <= t.x <= 250 and 885 <= t.y <= 972]
        if not self.find_in(zone, ["前往好友"], exact=True):
            return None
        if not self.find(image, ["发送"], (960, 970, 1660, 1065), exact=True):
            return None
        # 普通聊天与乔妹问答各有明确收起箭头；仅收起，不触碰输入/发送。
        if self.find(image, ["对话中"], (0, 975, 250, 1070), exact=True):
            return (1698, 540)
        return (1242, 540)

    def war_summary_button(self, image):
        button = self.find(image, ["批复"], (1000, 780, 1460, 950), exact=True)
        if not button or button.score < .80:
            return None
        section = (self.find(image, ["资源获取"], (820, 230, 1740, 300))
                   or self.find(image, ["今日可进行事项", "可进行事项"], (820, 535, 1740, 610)))
        return button if section is not None else None

    def connection_prompt(self, image):
        """断线正文和独立重连按钮共同成立；异地登录优先停止。"""
        # 正文与按钮分区；普通沙盘没有断线正文时不扫描整片动态地图。
        # 矩形上缘与下方二次确认弹窗的「提示」标题对齐，使同帧多次检查共享一次识别。
        spans = self.read(image, (550,345,1370,600), minimum=.85)
        body = "".join(t.text.replace(" ", "") for t in sorted(spans,key=lambda t:(t.y,t.x)))
        if "服务器维护" in body and self.find(image, ["回到登录"], (650, 600, 1300, 820), exact=True):
            return "maintenance", None
        if any(s in body for s in ("其他地方登录", "其他设备登录", "异地登录", "重新登录")):
            return "blocked", None
        network = any(s in body for s in ("网络连接已断开", "连接已断开", "与服务器断开连接",
                                           "无网络连接", "无网络", "网络连接异常", "网络异常",
                                           "连接服务器失败", "网络连接失败"))
        if not network:
            return None, None
        buttons = [t for t in self.read(image,(600,600,1320,820),minimum=.9) if t.score >= .9 and 600 <= t.y <= 820
                   and t.text.replace(" ", "") in ("重连", "重新连接")]
        if network and len(buttons) == 1:
            return "reconnect", buttons[0]
        if network:
            return "blocked", None
        return None, None

    def city_resource_rows(self, image) -> list[CityResourceRow]:
        """Match current field name/type/location on the same reclamation-list row."""
        spans = self.read(image, (700, 385, 1450, 945), minimum=.8)
        result = []
        for title in spans:
            match = re.fullmatch(r"(\d{1,2})级(农田|林场|铁矿|石矿)", title.text.replace(" ", ""))
            if not match or not 700 <= title.x < 960 or not 1 <= int(match[1]) <= 30:
                continue
            types = [t for t in spans if 960 <= t.x < 1115 and abs(t.y-title.y) <= 22
                     and t.text.replace(" ", "") == "开垦地"]
            locations = [t for t in spans if 1115 <= t.x < 1450 and abs(t.y-title.y) <= 22
                         and t.text.replace(" ", "") == "主城内"]
            if len(types) != 1 or len(locations) != 1:
                continue
            result.append(CityResourceRow(title.text, CITY_RESOURCE_NAMES[match[2]], int(match[1]), locations[0]))
        return sorted(result, key=lambda row: row.location.y)

    def city_resource_count(self, image) -> int | None:
        spans = self.read(image, (120, 315, 680, 377), minimum=.8)
        if not any(t.text.replace(" ", "") == "开垦数" for t in spans):
            return None
        values = [int(t.text) for t in spans if t.x > 550 and re.fullmatch(r"\d{1,3}", t.text)]
        return values[0] if len(values) == 1 else None

    def city_farm_selection(self, image) -> CityFarmSelection | None:
        """Two selected-field labels must agree; never use a tile's old appearance."""
        spans = self.read(image, (90, 215, 1700, 860), minimum=.8)
        names = []
        for span in spans:
            match = re.fullmatch(r"(\d{1,2})级(农田|林场|铁矿|石矿)", span.text.replace(" ", ""))
            if match:
                names.append((int(match[1]), match[2]))
        if len(names) < 2 or len(set(names)) != 1:
            return None
        level, name = names[0]
        if name != "农田" or not 1 <= level <= 30:
            return None
        for first in spans:
            if not 300 < first.x < 1650 or "屯田" not in first.text.replace(" ", ""):
                continue
            line = sorted([t for t in spans if abs(t.y-first.y) <= 14 and first.box[0]-5 <= t.x <= first.box[2]+180], key=lambda t: t.x)
            text = "".join(t.text for t in line).replace(" ", "").replace("（", "(").replace("）", ")")
            match = re.fullmatch(r"屯田\(?余(\d{1,2})\)?", text)
            if match:
                return CityFarmSelection(f"{level}级农田", level, first, int(match[1]))
        return None

    def deployment_strength(self, image, slot, center_x=None):
        # 少队时卡片整组居中：调用方给了真实卡中心就按中心定位兵力数字窗
        # （实机 2026-11-08 两队帧标定：数字中心 = 卡中心 + 60.5，窗口宽 109 与旧一致），
        # 没给保持旧五列固定偏移；双阈值一致校验不变。
        if not 1 <= slot <= 5:
            return None
        left = 145 + (slot-1)*249 if center_x is None else round(center_x) + 6
        hsv = cv2.cvtColor(image[968:1006,left:left+109],cv2.COLOR_BGR2HSV)
        readings = []
        for saturation,value in ((65,150),(80,140)):
            white = cv2.inRange(hsv,(0,0,value),(179,saturation,255))
            canvas = cv2.cvtColor(255-white,cv2.COLOR_GRAY2BGR)
            canvas = cv2.copyMakeBorder(canvas,15,15,15,15,cv2.BORDER_CONSTANT,value=(255,255,255))
            spans = self.read(canvas,(0,0,canvas.shape[1],canvas.shape[0]),minimum=.8)
            # 只接受一个完整数字；不拼接被切碎的 330、3000，也不从卡片其它文字找兵力。
            if len(spans) != 1 or not re.fullmatch(r"\d{1,7}",spans[0].text):
                return None
            readings.append(int(spans[0].text))
        return readings[0] if readings[0] == readings[1] else None

    def action_buttons(self, image, rect=None):
        """在地块菜单区域用图标模板找可用指令，返回 {key: (x, y, score)}。

        key 与 assets/action-icons 一致：march/transfer/guard/siege/occupy/recruit/upgrade。
        图标匹配比文字识别快一个数量级，命中即可直接点；全不中时调用方再退回 OCR。
        """
        icons = getattr(self, "action_icons", None)
        if not icons:
            return {}
        x1, y1, x2, y2 = rect or self.ACTION_MENU_BOX
        roi = image[y1:y2, x1:x2]
        if roi.size == 0:
            return {}
        found = {}
        for key, template in icons.items():
            if template.shape[0] > roi.shape[0] or template.shape[1] > roi.shape[1]:
                continue
            result = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, point = cv2.minMaxLoc(result)
            if score >= self.ACTION_ICON_MIN:
                found[key] = (x1 + point[0] + template.shape[1] // 2,
                              y1 + point[1] + template.shape[0] // 2,
                              float(score))
        return found

    MODAL_CLOSE_SENSITIVE_TERMS = (
        "登录", "账号", "充值", "购买", "支付", "维护",
        "异地", "其他设备", "其他地方", "退游", "退出游戏",
    )

    def close_x_point(self, image):
        """整屏活动/礼包/月卡页，或「坐标分享 / 添加收藏」等通用模态弹窗右上角的叉号。

        1) 先按原有亮色掩码匹配整屏活动大叉（close-x.png）；
        2) 未命中时，在右上方宽区域 (1100, 40, 1880, 420) 用标准金色叉号（panel-close-mask.png）
           匹配通用模态小弹窗（2026-12-11 实机：坐标分享 0.960、添加收藏命中、正常沙盘 None），
           并核对弹窗标题不含登录/充值/维护等敏感字样后才返回。
        """
        if image is None or not isinstance(image, np.ndarray) or image.shape[:2] != (1080, 1920):
            return None
        if self.close_x is not None:
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            bright = (((hsv[:, :, 2] >= 150) & (hsv[:, :, 1] <= 140)).astype(np.uint8)) * 255
            template = self.close_x
            x1, y1, x2, y2 = 1500, 60, 1800, 260
            roi = bright[y1:y2, x1:x2]
            if roi.shape[0] >= template.shape[0] and roi.shape[1] >= template.shape[1]:
                result = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
                _, score, _, point = cv2.minMaxLoc(result)
                if score >= .80:
                    return (x1 + point[0] + template.shape[1] // 2,
                            y1 + point[1] + template.shape[0] // 2)
        gold_x = self.gold_control(
            image, "panel-close-mask.png", (1100, 40, 1880, 420),
            minimum=.85, scales=(.8, .9, 1., 1.1, 1.2), outline=True,
        )
        if gold_x is None:
            return None
        header_text = self.joined(image, (240, max(0, gold_x[1] - 90), min(1880, gold_x[0] + 60), min(1080, gold_x[1] + 220))).replace(" ", "")
        if any(term in header_text for term in self.MODAL_CLOSE_SENSITIVE_TERMS):
            return None
        return gold_x

    def monthly_no_card(self, image):
        """月卡页只有购买/续费入口、没有可领取的俸禄：账号未开通或已过期。

        只用于"跳过"，绝不用于点击购买。判定同时要求：出现月卡档位（千石禄/万石禄等）、
        出现购买类字样，且全屏没有"一键领取"。
        """
        body = self.joined(image, (200, 80, 1700, 1000)).replace(" ", "")
        if "一键领取" in body:
            return False
        if "今日俸禄" in body and "已领取" in body:
            return False
        tiers = any(s in body for s in ("千石禄", "万石禄", "月卡", "俸禄", "返利"))
        buying = any(s in body for s in ("购买", "续费", "开通", "立即获得", "可回溯", "￥", "¥"))
        return tiers and buying

    def frame_clear(self, image):
        """画面是否已从过渡/云雾中恢复。

        移镜头的云雾会把整屏洗成灰白：底部导航的饱和度从正常 30–60 掉到 10 以下。
        以底栏饱和度为主判据；顶部资源条作为辅助，避免没有底栏的页面误判。
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        value, saturation = hsv[:, :, 2], hsv[:, :, 1]
        nav = saturation[1012:1072, 300:1820]
        top = saturation[8:62, 640:1700]
        top_value = value[8:62, 640:1700]
        if nav.size == 0 or top.size == 0:
            return True
        washed = float(nav.mean()) < 22 and (
            float(top.mean()) < 18 or float(top_value.mean()) > 110)
        return not washed

    def team_wounded(self, image, slot):
        """头像上的重伤白字可与撤退、调动停留等角标同屏。"""
        if not 1 <= slot <= len(SLOT_Y):
            return False
        y = SLOT_Y[slot - 1]
        left = 1808 + min(HUD_OFFSETS)
        right = 1880 + max(HUD_OFFSETS)
        portrait = cv2.resize(image[y - 30:y + 30, left:right], None, fx=2, fy=2)
        text = self.read_line(portrait, minimum=.50)
        return text is not None and "重伤" in re.sub(r"[\s|｜]+", "", text)

    def retreat_destination_info(self, image):
        """解析「请选择撤退的地点」弹层的目的地卡片与右下「撤退」提交按钮。"""
        if self.page(image) != "retreat_destination":
            return None
        submit = self.find(image, ["撤退"], (1540, 932, 1895, 1036), exact=True)
        if submit is None:
            return None
        titles = self.read(image, (380, 745, 1520, 845), minimum=.55)
        cards = []
        for item in sorted(titles, key=lambda t: t.x):
            name = item.text.strip()
            if not name or name in ("距离", "耗时"):
                continue
            cards.append({"name": name, "x": round(item.x), "y": 890})
        return {"submit": (round(submit.x), round(submit.y)), "cards": cards}

    def deploy_button_enabled(self, image):
        """出征按钮是否可点：按钮底色为黄色才算可用（灰色＝条件不满足）。"""
        roi = image[947:1020, 1580:1860]
        if roi.size == 0:
            return False
        mask = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), (12, 30, 130), (40, 255, 255))
        return cv2.countNonZero(mask) >= mask.size * .3

    def deployment_hint(self, image):
        """出征页标题下方的一行说明，例如“地块超出可占范围”“被攻击的建筑物没有连接地”。"""
        for region in ((430, 108, 1520, 200), (430, 40, 1520, 200)):
            text = self.joined(image, region).replace(" ", "")
            if len(text) >= 4:
                return text
        return ""

    def hide_mode(self, image):
        """右下角小眼睛当前状态：'hidden'=隐藏已开（带斜杠），'open'=元素可见。

        两个模板互相比较取高分；分不清时返回 (None, scores)，调用方不得乱点。
        """
        if len(self.hide_eye) < 2:
            return None, {}
        x1, y1, x2, y2 = self.hide_eye_box
        roi = image[y1:y2, x1:x2]
        if roi.shape[:2] != self.hide_eye["open"].shape[:2]:
            return None, {}
        scores = {key: float(cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED).max())
                  for key, template in self.hide_eye.items()}
        best = max(scores, key=scores.get)
        if scores[best] < .45 or scores[best] - min(scores.values()) < .05:
            return None, scores
        return ("hidden" if best == "hidden" else "open"), scores

    def hide_eye_visible(self, image) -> tuple[bool, float]:
        """右上角“隐藏”小眼睛图标是否在位。

        2026-11-25 实机规律：近景（0 档）与中景（1 档）小眼睛在位，最高匹配分 0.72～0.86；
        进入高空第 2 档战术视野后小眼睛精准消失，最高匹配分跌至 <0.20。
        以此作为高空第 2 档边沿触发状态机的确定性判据。
        """
        _state, scores = self.hide_mode(image)
        best = max(scores.values()) if scores else 0.0
        return (best >= .55), round(float(best), 4)

    def hide_panel_visible(self, image) -> bool:
        """“隐藏”设置面板是否已展开：右上角面板区命中任意一项隐藏选项即成立。"""
        return self.find(image, HIDE_PANEL_ANCHORS, (1260, 170, 1780, 920), exact=False) is not None

    @staticmethod
    def hide_option_checked(image, x, y) -> bool | None:
        """隐藏设置面板里单个选项是否勾选。

        面板复选框比普通弹窗大（约 64×64 区域），绿色对勾跨在中间，不能用
        38×38 的 `checked()`：实测勾选时绿色像素约 400，取消后约 0。
        读不清返回 None，调用方不得据此切换。
        """
        roi = image[max(0, y - 32):y + 32, max(0, x - 32):x + 32]
        if roi.shape[:2] != (64, 64):
            return None
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        green = cv2.countNonZero(cv2.inRange(hsv, (35, 65, 90), (95, 255, 255)))
        if green >= 150:
            return True
        if green <= 60 and float(np.mean(roi)) > 20:
            return False
        return None

    def stationary_return_visible(self, image, slot):
        return self.stationary_return_point(image, slot) is not None

    def team_task_stop_visible(self, image, slot):
        """只证明对应队伍有可中止任务，不用作点击位置或订单受理证据。"""
        if not 1 <= slot <= 5:
            return False
        y = (245,383,520,660,785)[slot-1]
        roi = image[y-38:y+53,1667:1785]
        if roi.shape[:2] != (91,118):
            return False
        gold = cv2.inRange(cv2.cvtColor(roi,cv2.COLOR_BGR2HSV),(10,35,110),(43,255,255))
        return cv2.minMaxLoc(cv2.matchTemplate(gold,self.team_stop,cv2.TM_CCOEFF_NORMED))[1] >= .90

    def stationary_return_point(self, image, slot):
        if not 1 <= slot <= 5:
            return None
        y = (245,383,520,660,785)[slot-1]
        roi = image[y-38:y+53,1667:1768]
        if roi.shape[:2] != (91,101):
            return None
        gold = cv2.inRange(cv2.cvtColor(roi,cv2.COLOR_BGR2HSV),(10,35,110),(43,255,255))
        # 已抵达后的弯箭头；不把行军中的“立即”加速按钮当作回城。
        for source in self.return_arrows:
            for scale in (1, .96, 1.04):
                template = source if scale == 1 else cv2.resize(
                    source, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
                _, score, _, point = cv2.minMaxLoc(cv2.matchTemplate(gold,template,cv2.TM_CCOEFF_NORMED))
                if score >= .90:
                    return (1667 + point[0] + template.shape[1] / 2,
                            y - 38 + point[1] + template.shape[0] / 2)
        return None

    def team_rows(self, image):
        """读左侧队伍行，返回 {"main": {slot: Text}, "guard": {slot: Text}}。

        2026-11-26 亲卫接入：亲卫页/亲卫总览的行名是「亲卫一/二/三」，
        主城页是「部队一…五」。两组分别校验行号连续，不能互相冒充。
        """
        # 2026-11-08 新赛季左侧列表整体上移：部队一在 y≈149，五队在 y≈601。
        # 旧赛季在 y≈221..674；取 90..810 的并集，兼容两种布局。
        # 2026-11-22 林复核：染色归一化实机伤图（金底没涂掉、其他队文字和画像被误伤），撤除。
        # 不改动原始像素，只做同行碎片合并——出错帧原图即可正确读出「部队四」。
        spans = list(self.read(image, (0, 90, 430, 810), minimum=.75))
        # 2026-11-21 实机：选中行（浅金底）会把「部队四」拆成「部队」+「四」两个
        # 同 y 碎片，逐 span 精确匹配导致选中队被当成不存在（每轮 TeamAbsent 自锁）。
        # 按 y 聚类合并同行碎片再匹配；武卫标签与队名行距约 28px，阈值 15 不会混入。
        spans.sort(key=lambda t: (t.y, t.x))
        lines = []
        for span in spans:
            if lines and abs(span.y - lines[-1][0].y) <= 15:
                lines[-1].append(span)
            else:
                lines.append([span])
        rows = {"main": {}, "guard": {}}
        for line in lines:
            text = "".join(t.text for t in sorted(line, key=lambda t: t.x)).replace(" ", "")
            match = re.fullmatch(r"(部队|亲卫)([一二三四五])", text)
            if not match:
                continue
            group = "main" if match[1] == "部队" else "guard"
            slot = "一二三四五".index(match[2]) + 1
            if group == "guard" and slot > 3:
                continue
            if slot in rows[group]:
                rows[group] = {}
                continue
            first = line[0]
            rows[group][slot] = Text(text, min(t.score for t in line), first.x,
                                     sum(t.y for t in line) / len(line), first.box)
        return rows

    def full_team_rows(self, image, group="main"):
        """兼容旧调用：只返回指定分组的行。默认主城。"""
        return dict(self.team_rows(image).get(group, {}))

    def avatar_pager(self, image):
        """读右侧头像列页码，返回 (当前页, 总页数)；读不到返回 None。

        2026-11-26 实机：页码位置随当前页队伍数变化——五队页在 y≈875，
        三队亲卫页在 y≈603，不能再用固定 ROI。这里在整条右侧列找唯一的
        “1/2”“2/2”小字，白/亮两种预处理必须一致；OCR 把斜杠读成 7/1/| 时
        仍按同一数字接受，但两位页码必须相同。
        """
        if image is None or image.shape[:2] != (1080, 1920):
            return None
        crop = image[180:900, 1740:1920]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        readings = []
        for mask in (cv2.inRange(hsv, (0, 0, 145), (179, 75, 255)),
                     cv2.inRange(hsv, (0, 0, 120), (179, 120, 255))):
            canvas = cv2.copyMakeBorder(255 - mask, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
            for span in self.read(canvas, (0, 0, canvas.shape[1], canvas.shape[0]), minimum=.55):
                text = span.text.replace(" ", "").strip(".")
                match = re.fullmatch(r"([12])[/7lI|]2", text)
                if match and span.score >= .8:
                    readings.append((int(match[1]), 2))
        if not readings:
            return None
        # 两种预处理一致才认；只读到一个也接受（另有调用方会复核头像页）。
        if len({value for value in readings}) != 1:
            return None
        return readings[0]

    def team_page_group(self, image) -> str | None:
        """识别部队详情页（team）当前处于「主城」还是「亲卫」分组；认不出返回 None。

        2026-12-04 实机标定：
        1. 左上双图标页签（0.05ms 像素对比）：主城城楼 (23,94,133,153) 与亲卫头盔 (134,94,244,153)，
           选中侧金色像素约 5500+、未选中侧为 0；
        2. 左上标题同行拼接（兼容无双页签赛季）：含「亲卫」为 guard，独立「部队」为 main；
        3. 左侧行名兜底（「部队一..五」vs「亲卫一..三」）。
        """
        if image is None or not isinstance(image, np.ndarray) or image.shape[:2] != (1080, 1920):
            return None
        gold_counts = {}
        for name, (x0, y0, x1, y1) in (("main", (23, 94, 133, 153)), ("guard", (134, 94, 244, 153))):
            hsv = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
            gold_counts[name] = int(np.count_nonzero(cv2.inRange(hsv, (12, 35, 140), (38, 255, 255))))
        if gold_counts["main"] >= 1200 and gold_counts["guard"] <= 300:
            return "main"
        if gold_counts["guard"] >= 1200 and gold_counts["main"] <= 300:
            return "guard"
        spans = sorted(self.read(image, (180, 0, 450, 88), minimum=.75), key=lambda t: t.x)
        header_text = "".join(t.text.replace(" ", "") for t in spans)
        if "亲卫" in header_text:
            return "guard"
        if header_text == "部队":
            return "main"
        rows = self.team_rows(image)
        if rows.get("guard") and not rows.get("main"):
            return "guard"
        if rows.get("main") and not rows.get("guard"):
            return "main"
        return None

    def deployment_category(self, image):
        """出征页左下“主城/亲卫”分类页签当前选中哪一组；认不出返回 None。

        2026-11-26 实机：选中页签的格子亮度约 96–103，未选中约 58–65。
        只比较两个相邻同尺寸格子，不用颜色猜。
        """
        if image is None or image.shape[:2] != (1080, 1920):
            return None
        values = {}
        for name, (x0, y0, x1, y1) in (
                ("main", (38, 672, 96, 730)), ("guard", (158, 672, 216, 730))):
            crop = image[y0:y1, x0:x1]
            values[name] = float(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 2].mean())
        if values["main"] - values["guard"] >= 15:
            return "main"
        if values["guard"] - values["main"] >= 15:
            return "guard"
        return None

    def home_team_visible(self, image, slot):
        if not 1 <= slot <= 5:
            return False
        y = SLOT_Y[slot - 1]
        best = 0.0
        for dx in HUD_OFFSETS:
            roi = image[y-40:y+53, 1700+dx:1790+dx]
            if roi.shape[:2] != (93,90):
                continue
            gold = cv2.inRange(cv2.cvtColor(roi,cv2.COLOR_BGR2HSV),(10,35,110),(43,255,255))
            best = max(best, float(cv2.matchTemplate(gold,self.home_marker,cv2.TM_CCOEFF_NORMED).max()))
        return best >= .92

    def returning_team_visible(self, image, slot):
        if not 1 <= slot <= 5:
            return False
        y = SLOT_Y[slot - 1]
        best = 0.0
        for dx in HUD_OFFSETS:
            roi = image[y:y+56, 1840+dx:1905+dx]
            if roi.shape[:2] != (56,65):
                continue
            white = cv2.inRange(cv2.cvtColor(roi,cv2.COLOR_BGR2HSV),(0,0,150),(179,65,255))
            best = max(best, float(cv2.matchTemplate(white,self.returning_marker,cv2.TM_CCOEFF_NORMED).max()))
        return best >= .92

    def refill_checkbox(self, image):
        # 主城队伍是“回城自动补兵”（x≈1664..1829，框中心≈1860）；
        # 亲卫队详情页是“建筑内自动补兵”（x≈1473..1700，框中心≈1738）。
        # 统一放宽左界并按标签右缘锚定紧邻方框，兼容主城与亲卫双布局。
        label = self.find(image, ["回城自动补兵", "建筑内自动补兵", "建筑内自动征兵"],
                          (1440, 860, 1850, 975), exact=True)
        if not label:
            return None
        rx0 = max(0, round(label.box[2]) - 4)
        rx1 = min(image.shape[1], round(label.box[2]) + 72)
        ry0 = max(0, round(label.y) - 28)
        ry1 = min(image.shape[0], round(label.y) + 28)
        square = self.checkbox_square(image, (rx0, ry0, rx1, ry1), min_side=20, max_side=50)
        if square is not None:
            return square
        return (min(image.shape[1] - 20, round(label.box[2]) + 31), round(label.y))

    @staticmethod
    def checkbox_square(image, rect, min_side=22, max_side=46):
        """在给定区域里找唯一的复选框方框中心（比 checkbox_before 更宽的尺寸范围）。

        强敌预警的复选框比补给提醒那类小一号（实测约 28×27），且 OCR 会把方框与
        文字合并成一行，checkbox_before 按文字左缘定位会落在框外；这里直接找方框轮廓。
        """
        x0, y0, x1, y1 = (int(value) for value in rect)
        x0, y0 = max(0, x0), max(0, y0)
        hsv = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        border = cv2.inRange(hsv, (0, 0, 65), (179, 65, 255))
        border = cv2.morphologyEx(border, cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8))
        contours, _ = cv2.findContours(border, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        centres = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if min_side <= w <= max_side and min_side <= h <= max_side and .7 < w / h < 1.4:
                centre = (round(x0 + x + w / 2), round(y0 + y + h / 2))
                if not any(abs(centre[0] - cx) < 6 and abs(centre[1] - cy) < 6 for cx, cy in centres):
                    centres.append(centre)
        return centres[0] if len(centres) == 1 else None

    def refill_button(self, image):
        """出征页右下的「一键补兵」按钮位置；区块不存在返回 None。

        2026-11-12：主城与营帐/城池的出征页都可能出现该按钮。按钮不存在＝当前补不动
        （没辎重 / 范围无辎重 / 兵池不足），调用方必须走兜底，不能当“点了没反应”重试。
        """
        button = self.find(image, ["一键补兵"], (1250, 955, 1620, 1065), exact=False)
        return (round(button.x), round(button.y)) if button else None

    def refill_quota(self, image):
        """「一键补兵」区块上方随当前队伍变化的数值；读不到返回 None。

        2026-11-12 实测（session-04）：表头「消耗辎重」，值 3828 → 点击后 0；
        必须与选中队伍同帧读取，禁止跨队缓存。
        表头在但数值读不到＝没识别出来，同样返回 None：0 只能来自明确识别到的
        数字 0。调用方只把 ==0 判为额度归零，OCR 抖动因此不会触发回城。
        """
        header = self.find(image, ["消耗辎重", "消耗辐重"], (1260, 890, 1580, 940), exact=False)
        if header is None:
            return None
        for span in self.read(image, (1320, 925, 1530, 995), minimum=.75):
            text = span.text.replace(" ", "").replace(",", "")
            if re.fullmatch(r"\d{1,6}", text):
                return int(text)
        # 表头在但数值读不到＝未识别（含数值被遮挡/涂灰的帧），不是“区块归零”。
        return None

    def full_team(self, image: np.ndarray, key: str) -> Observation:
        obs = Observation(key)
        if self.page(image) != "team":
            obs.note = "不是完整部队页面"
            return obs
        right = self.read(image, (1360, 385, 1905, 565))
        army = [p for t in right if t.y < 448 for p in pairs(t.text) if 100 < p[1] <= 1000000 and 0 <= p[0] <= p[1]]
        supply = [p for t in right if t.y > 485 for p in pairs(t.text) if p[1] == 100 and 0 <= p[0] <= 100]
        heroes = self.read(image, (410, 365, 1345, 657))
        if len(army) == 1:
            obs.strength, obs.maximum = army[0]
        if len(supply) == 1:
            obs.supply = supply[0][0]
        stamina = []
        for t in heroes:
            if 606 < t.y < 647:
                match = re.fullmatch(r"(?:体力\s*)?(\d{1,3})(?:/200)?", t.text.replace(" ", ""))
                if match and 0 <= int(match[1]) <= 200:
                    stamina.append(int(match[1]))
        if stamina:
            obs.stamina = min(stamina)
        injury = [t for t in heroes if t.y < 440 and ("重伤" in t.text or "重份" in t.text)]
        red_suspect = False
        for x in (465, 782, 1100):
            roi = cv2.cvtColor(image[390:426, x:x+195], cv2.COLOR_BGR2HSV)
            red = cv2.inRange(roi, (0, 120, 80), (2, 255, 130)) | cv2.inRange(roi, (177, 120, 80), (179, 255, 130))
            # 重伤横条的暗红字；疑似红字但 OCR 没读到时保持未知。
            if cv2.countNonZero(red) > 250:
                # 立绘亮红衣物不属于这种暗红字；疑似横条还须有字形高度的连通笔画。
                # 任何这样的红字仍保持未知，不能仅因OCR漏读“重伤”就认作恢复。
                _, _, components, _ = cv2.connectedComponentsWithStats(red)
                if any(2 <= w <= 40 and 18 <= h <= 36 and area >= 20
                       for _, _, w, h, area in components[1:]):
                    red_suspect = True
        obs.wounded = True if injury else (None if red_suspect or obs.strength is None else False)
        obs.injury_seconds = max((clock_seconds(t.text) or 0 for t in injury), default=None)
        names = sorted([t for t in heroes if 488 < t.y < 544 and re.search(r"\d+\s*[^\d\W]", t.text)], key=lambda t: t.x)
        obs.identity = "/".join(re.sub(r"^[\d\s]+", "", t.text) for t in names)
        pools = self.read(image, (1399, 833, 1624, 949))
        pool_label = " ".join(t.text for t in pools)
        obs.pool = "武卫一" if any(s in pool_label for s in ("武卫一", "武卫营一")) else "武卫二" if any(s in pool_label for s in ("武卫二", "武卫营二")) else "普通"
        reserves = [p for t in pools for p in pairs(t.text) if p[1] > 1000 and p[0] <= p[1]]
        if len(reserves) == 1:
            obs.reserve, obs.capacity = reserves[0]
        checkbox = self.refill_checkbox(image)
        obs.auto_refill = self.checked(image, *checkbox) if checkbox else None
        obs.note = "兵力已读取" if obs.strength is not None else "部队总兵力暂未读清"
        return obs

    def profile_merit(self, image) -> tuple[int | None, str]:
        """个人信息页右上角的“武勋”数值（实机样本 501.5万、15.1/15.2/15.6万）。

        读数只用于展示“这轮挂机大概涨了多少武勋”，不参与派兵判断；读不到就返回
        (None, "")，调用方记一条日志后继续，不重试成环。

        2026-11-15 真实帧复核（artifacts/analysis-2026-11-15-merit-read）：数字单独一个
        OCR 候选、置信度 0.9997；左侧勋章内「武」字稳定可识（「勋」常被误识成「助」，
        所以锚定只认「武」）。据此整行读取并要求数字紧邻「武」标签右侧、同一行：
        标签缺失、候选不是恰好一个、或几何位置对不上，一律当作没读到，不猜数。
        """
        def pick(spans):
            label = None
            found = []
            for t in spans:
                if "武" in t.text:
                    label = label or t
                text = t.text.replace(",", "").replace(" ", "")
                if re.fullmatch(r"\d+(?:\.\d+)?[万亿]?", text):
                    value = quantity(text)
                    if value is not None:
                        found.append((value, text, t))
            return label, found

        label, found = pick(self.read(image, (1500, 420, 1905, 525)))
        if label is None or len(found) != 1:
            return None, ""
        value, text, number = found[0]
        lx0, ly0, lx1, ly1 = label.box
        nx0, ny0, nx1, ny1 = number.box
        if lx1 > nx0 + 8:
            return None, ""  # 数字不在「武」标签右侧：位置对不上，不采纳。
        heights = (ly1 - ly0, ny1 - ny0)
        if min(heights) > 0 and min(ly1, ny1) - max(ly0, ny0) < 0.4 * min(heights):
            return None, ""  # 与标签不在同一行：可能漂到别行数字，不采纳。
        return value, text

    def grain(self, image) -> int | None:
        # 资源数字为浅色，前线玩家名为彩色描边；先移除背景文字，再核对库存与容量。
        def reading(spans):
            candidates = []
            for span in spans:
                text = span.text.replace("／", "/").replace(" ", "").replace(",", "")
                if re.fullmatch(r"\d+(?:\.\d+)?[万亿]?/\d+(?:\.\d+)?[万亿]?", text):
                    current, capacity = map(quantity, text.split("/"))
                    # 游戏奖励可令库存溢出仓库上限，现场显示红字。容量不是库存的上界；
                    # 仍须两路完整库存/容量一致，拒绝截断、负数和无效容量。
                    if current is not None and current >= 0 and capacity is not None and capacity > 0:
                        candidates.append((current, capacity))
            return candidates[0] if len(candidates) == 1 else None
        hsv = cv2.cvtColor(image[35:89, 1096:1289], cv2.COLOR_BGR2HSV)
        cleaned_images = []
        for idx, (saturation, brightness) in enumerate(((65, 132), (88, 142))):
            mask = cv2.inRange(hsv, (0, 0, brightness), (179, saturation, 255))
            # 满仓后的库存是红字，容量仍是白/浅灰字；同一行一起读取，
            # 否则只剩容量，原图检测又常把库存和容量拆成两段。
            mask |= cv2.inRange(hsv, (0, 100, brightness), (10, 255, 255))
            mask |= cv2.inRange(hsv, (170, 100, brightness), (179, 255, 255))
            canvas = cv2.cvtColor(255-mask, cv2.COLOR_GRAY2BGR)
            if idx:
                canvas = cv2.copyMakeBorder(canvas, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cleaned_images.append(canvas)
        # 两种独立滤色的完整库存/容量必须一致；不完整、低置信度或冲突走原检测兜底。
        if callable(getattr(self, "ocr", None)):
            direct = []
            for cleaned in cleaned_images:
                label = self.read_line(cleaned)
                direct.append(reading([Text(label, 1, 0, 0, (0,0,0,0))]) if label else None)
            if direct[0] is not None and direct[0] == direct[1]:
                return direct[0][0]
        results = []
        for cleaned in cleaned_images:
            cleaned = cv2.copyMakeBorder(cleaned, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            results.append(reading(self.read(cleaned, (0, 0, cleaned.shape[1], cleaned.shape[0]))))
        if all(value is not None for value in results):
            return results[0][0] if results[0] == results[1] else None
        # 满仓红字及百万级暗灰容量（V≈145）仍需两个原图完整读数一致；不能从带玩家名前缀的残缺数字取值。
        raw = [reading(self.read(image, rect)) for rect in ((1096, 32, 1290, 93), (1050, 32, 1290, 93))]
        return raw[0][0] if raw[0] is not None and raw[0] == raw[1] else None

    def map_coordinates(self, image, rect=(630, 550, 1290, 825)) -> tuple[int, int] | None:
        return self._coordinates_from_spans(self.read(image, rect))

    @staticmethod
    def _coordinates_from_spans(spans) -> tuple[int, int] | None:
        values = []
        for t in spans:
            found = re.search(r"[（(\[]?\s*(\d{1,4})\s*[,，·.]\s*(\d{1,4})\s*[）)\]]?", t.text)
            if found:
                values.append((int(found[1]), int(found[2])))
        return values[0] if len(set(values)) == 1 else None

    def tile_truce(self, image) -> dict | None:
        """识别沙盘选中地块左侧详情卡片里的「免战 HH:MM:SS」倒计时。

        2026-11-25 实机真帧（200447/200911/201333-target-951-713.png）：
        左侧详情区 (320,320,760,560) 中「免战」标签与同行右侧有效倒计时（HH:MM:SS > 0）
        同时成立才判为免战，避免把玩家/同盟名误判为免战。
        """
        return self._truce_from_spans(self.read(image, (320, 320, 760, 560), minimum=.80))

    @staticmethod
    def _truce_from_spans(spans) -> dict | None:
        label = next((t for t in spans if t.text.replace(" ", "") == "免战"), None)
        if label is None:
            return None
        for other in sorted(spans, key=lambda t: t.x):
            if other is label or abs(other.y - label.y) > 22 or other.x <= label.x + 60:
                continue
            cleaned = other.text.replace(" ", "").replace("：", ":")
            seconds = clock_seconds(cleaned)
            if seconds is not None and seconds > 0:
                return {"seconds": seconds, "text": cleaned}
        return None

    def tile_detail(self, image, *, allow_offset: bool = False, hint_point: tuple[float, float] | None = None) -> dict:
        """从同一帧核对标题、坐标、详情卡片归属与免战；支持以实际点击点为锚点读取偏置安全区地块。"""
        def parse_spans(title_spans, card_spans, *, check_card_x: bool):
            title_raw = ""
            level = None
            title_span_hit = None
            for span in title_spans:
                cleaned = span.text.replace(" ", "")
                if "空地" in cleaned:
                    title_raw = cleaned
                    level = 0
                    title_span_hit = span
                    break
                match = re.search(r"(\d{1,2})级(?:粮食|木材|铁矿|石料|农田|林场|石矿|铜矿)", cleaned)
                if match:
                    val = int(match[1])
                    if 1 <= val <= 15:
                        title_raw = cleaned
                        level = val
                        title_span_hit = span
                        break
            if not title_raw and title_spans:
                centered = ([s for s in title_spans if 680 <= s.x <= 1240 and 180 <= s.y <= 320]
                            if not check_card_x else title_spans)
                if centered:
                    title_raw = "".join(s.text.replace(" ", "") for s in centered)
                    title_span_hit = centered[0]
            left_text = "".join(s.text.replace(" ", "") for s in card_spans)
            ally = re.search(r"[\[［【]([^\]］】]{1,6})[\]］】]", left_text)
            labels = [s for s in card_spans if s.text.replace(" ", "") == "主公"
                      and (not check_card_x or 30 <= s.x <= 150)]
            owner_name = ""
            for label in labels:
                values = [s for s in card_spans if 65 <= s.x - label.x <= 340
                          and abs(s.y - label.y) <= 18 and s.text.strip()]
                if values:
                    owner_name = min(values, key=lambda s: s.x).text.strip()
                    break
            if not owner_name:
                # 兼容玩家名前带红色/金色勋章导致 OCR 将“主公”与名字粘连成同一词（如“主公拦路小兵三号”）。
                for span in card_spans:
                    cleaned = span.text.replace(" ", "")
                    if cleaned.startswith("主公") and len(cleaned) >= 3:
                        owner_name = cleaned[2:]
                        break
            has_defender = any(
                "守军" in s.text and (not check_card_x or 20 <= s.x <= 240) for s in card_spans
            )
            has_card_content = bool(
                labels or ally or any(
                    k in left_text for k in ("免战", "粮食", "木材", "铁矿", "石料", "/小时")
                )
            )
            ownership = "unknown"
            if owner_name:
                ownership = "owned"
            elif not labels and not ally and has_defender:
                ownership = "neutral"
            return title_raw, level, title_span_hit, left_text, ally, ownership, owner_name, has_defender, has_card_content

        def read_montage(ox: int = 0, oy: int = 0):
            h, w = image.shape[:2]
            def crop_band(y0, y1, x0, x1, *, min_y: int = 0):
                ty0 = max(min_y, y0 + oy)
                cy0, cy1 = max(0, min(h - 1, ty0)), max(1, min(h, y1 + oy))
                cx0, cx1 = max(0, min(w - 1, x0 + ox)), max(1, min(w, x1 + ox))
                out = np.zeros((y1 - y0, x1 - x0, *image.shape[2:]), dtype=image.dtype)
                if cy1 <= cy0 or cx1 <= cx0:
                    return out
                sub = image[cy0:cy1, cx0:cx1]
                dy, dx = cy0 - (y0 + oy), cx0 - (x0 + ox)
                out[dy:dy + sub.shape[0], dx:dx + sub.shape[1]] = sub
                return out

            gap = np.zeros((8, 440, *image.shape[2:]), dtype=image.dtype)
            # 顶部资源栏占 y=0..108，标题裁切自动避开顶栏防止把资源数字误读为地块名。
            montage = np.concatenate((crop_band(250, 322, 740, 1180, min_y=115), gap,
                                      crop_band(320, 555, 340, 780, min_y=115), gap,
                                      crop_band(632, 704, 740, 1180, min_y=115)))
            spans = self.read(montage, (0, 0, 440, len(montage)), minimum=.68)
            t_spans = [s for s in spans if 0 <= s.y < 72]
            c_spans = [s for s in spans if 80 <= s.y < 315]
            k_spans = [s for s in spans if s.y >= 323]
            return t_spans, c_spans, k_spans

        center_offset = (0, 0)
        if allow_offset:
            rect = (350, 140, 1850, 920)
            # 偏左落点的详情标签可能落到扩展动作区左边。
            spans = self.read(image, (90, 140, 1850, 920), minimum=.68)
            coord = self._coordinates_from_spans(spans) or self.map_coordinates(image, rect)
            title_spans = [s for s in spans if s.y < 555]
            card_spans = [s for s in spans if s.x < 1050 and 240 <= s.y <= 690]
            buttons = self.action_buttons(image, rect)
            title_raw, level, _, left_text, ally, ownership, owner_name, has_defender, has_card_content = parse_spans(
                title_spans, card_spans, check_card_x=False)
        else:
            init_ox = round(hint_point[0] - 960) if hint_point is not None else 0
            init_oy = round(hint_point[1] - 540) if hint_point is not None else 0
            title_spans, card_spans, coord_spans = read_montage(init_ox, init_oy)
            coord = self._coordinates_from_spans(coord_spans)
            title_raw, level, title_hit, left_text, ally, ownership, owner_name, has_defender, has_card_content = parse_spans(
                title_spans, card_spans, check_card_x=True)
            # 估算近景停偏 (ox, oy)：有点击锚点时先叠加 init_ox/init_oy，再按标题/坐标/绿字精修。
            est_ox, est_oy = init_ox, init_oy
            if title_hit is not None:
                est_ox = round((740 + init_ox + title_hit.x) - 960)
                est_oy = round((250 + init_oy + title_hit.y) - 290)
            else:
                coord_hit = next((s for s in coord_spans if "(" in s.text or "（" in s.text), None)
                if coord_hit is not None:
                    est_ox = round((740 + init_ox + coord_hit.x) - 958)
                    est_oy = round((632 + init_oy + (coord_hit.y - 323)) - 670)
                elif isinstance(image, np.ndarray) and image.shape[:2] == (1080, 1920):
                    gy0 = max(140, 560 + min(0, init_oy) - 60)
                    gy1 = min(940, 760 + max(0, init_oy) + 80)
                    gx0 = max(250, 600 + min(0, init_ox) - 100)
                    gx1 = min(1720, 1350 + max(0, init_ox) + 120)
                    hsv_c = cv2.cvtColor(image[gy0:gy1, gx0:gx1], cv2.COLOR_BGR2HSV)
                    ys_g, xs_g = np.where(cv2.inRange(hsv_c, (45, 70, 120), (85, 255, 255)) > 0)
                    if len(xs_g) >= 20:
                        est_ox = round((gx0 + float(np.median(xs_g))) - 1047)
                        est_oy = round((gy0 + float(np.median(ys_g))) - 669)
            if abs(est_ox) > 15 or abs(est_oy) > 12:
                center_offset = (est_ox, est_oy)
            btn_x0 = max(650, min(1100, 1050 + center_offset[0]))
            btn_x1 = min(1920, max(1650, 1850 + center_offset[0]))
            btn_y0 = max(100, min(280, 140 + center_offset[1]))
            btn_y1 = min(980, max(820, 920 + center_offset[1]))
            buttons = (self.action_buttons(image, (btn_x0, btn_y0, btn_x1, btn_y1))
                       if (abs(center_offset[0]) > 25 or abs(center_offset[1]) > 25)
                       else self.action_buttons(image))
            if not buttons and hint_point is not None:
                buttons = self.action_buttons(image, (200, 120, 1860, 920))
            # 2026-11-30 实机几何：右侧首按钮与标题/左卡/坐标保持刚性偏移 (1238, 365)。
            # 若标题/坐标均未推算出偏移且首次读卡缺归属/标题/坐标，按已识别的动作按钮反推平移量再重读。
            if ((ownership == "unknown" or not title_raw or coord is None)
                    and buttons and est_ox == init_ox and est_oy == init_oy):
                anchor_btn = buttons.get("occupy") or buttons.get("siege") or min(buttons.values(), key=lambda b: b[1])
                btn_ox = round(anchor_btn[0] - 1238)
                btn_oy = round(anchor_btn[1] - 365)
                if abs(btn_ox) <= 460 and abs(btn_oy) <= 280:
                    est_ox, est_oy = btn_ox, btn_oy
                    if abs(est_ox) > 15 or abs(est_oy) > 12:
                        center_offset = (est_ox, est_oy)
            # 偏置点击（偏移可达 ±460×280px）或平移停偏时，按估算偏移重读一次紧凑拼图。
            if ((ownership == "unknown" or not title_raw or coord is None)
                    and (abs(est_ox - init_ox) > 15 or abs(est_oy - init_oy) > 12)
                    and abs(est_ox) <= 460 and abs(est_oy) <= 280):
                t2, c2, k2 = read_montage(est_ox, est_oy)
                c2_coord = self._coordinates_from_spans(k2)
                tr2, lv2, _, lt2, al2, ow2, on2, hd2, hc2 = parse_spans(t2, c2, check_card_x=True)
                if ow2 != "unknown" or (not title_raw and tr2) or (coord is None and c2_coord is not None) or hc2:
                    card_spans = c2
                    if ow2 != "unknown" or not title_raw or hc2:
                        title_raw, level, left_text, ally, ownership, owner_name, has_defender, has_card_content = (
                            tr2, lv2, lt2, al2, ow2, on2, hd2, hc2
                        )
                    if c2_coord is not None:
                        coord = c2_coord
            if coord is None:
                coord = self.map_coordinates(image)
                if coord is None and (buttons or hint_point is not None):
                    # 城池详情或偏置地块的坐标可能在较大范围内。
                    coord = self.map_coordinates(image, (250, 200, 1780, 920))
        # 2026-11-30 第一性原理实测规则：能「攻占」的地只有无主野地（左卡必写「守军」）与敌方地（左卡不写「守军」）；
        # 只要左卡已明确读出且无「守军」，结合「攻占/攻城」按钮即可确定为有主敌地，不因玩家名/勋章 OCR 拆字误判 unknown。
        if ownership == "unknown" and has_card_content and ("occupy" in buttons or "siege" in buttons):
            ownership = "neutral" if has_defender else "owned"
        return {
            "coord": coord,
            "title": title_raw,
            "level": level,
            "has_owner": ownership == "owned",
            "ownership": ownership,
            "owner_name": owner_name,
            "ally_tag": ally[1] if ally else "",
            "left_text": left_text,
            "truce": self._truce_from_spans(card_spans),
            "buttons": buttons,
            "center_offset": center_offset,
        }

    @staticmethod
    def _card_state(value: str) -> str:
        """卡片状态文字 → 状态；读不到返回空串。"""
        if "重伤" in value:
            return "wounded"
        # 铺路/攻占过程中卡片会显示占领倒计时；队伍参战时会显示“战斗”。
        for label, state in (("撤退", "retreat"), ("集结", "outside"), ("战斗", "fighting"),
                             ("占领", "occupying"), ("返回", "returning"),
                             ("征兵", "recruiting"), ("证兵", "recruiting"), ("补兵", "recruiting"),
                             ("驻守", "guarding"), ("行军", "marching"),
                             ("调动", "outside"), ("停留", "outside"), ("空闲", "home")):
            if label in value:
                return state
        return ""

    def _any_deployment_card_visible(self, image) -> bool:
        """核对出征页至少有一张已知状态的部队卡片（兼容主队 1～5 列与亲卫/少队居中卡槽）。"""
        if any(self.deployment_status(image, slot) != "unknown" for slot in range(1, 6)):
            return True
        return any(self.deployment_status(image, 1, center_x=cx) != "unknown"
                   for cx in (642, 392, 892, 517, 767))

    def deployment_status(self, image, slot: int, center_x=None) -> str:
        # 少队时卡片整组居中；调用方给 center_x 就按卡片左边缘读，没给才退回旧五列。
        x = (round(center_x) - 125) if center_x is not None else 25 + (slot-1)*249
        value = self.joined(image, (x, 750, x+235, 821))
        state = self._card_state(value)
        if state:
            return state
        # 2026-11-13 实机：战斗/暗色卡片上“征兵/占领”可能整行读不到。
        # 用同一区域做对比度增强后再读一次，从根上减少 unknown，而不是让调用方干等。
        roi = image[745:850, x:x+235]
        if roi.size:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            enhanced = cv2.cvtColor(cv2.equalizeHist(gray), cv2.COLOR_GRAY2BGR)
            state = self._card_state(self.joined(enhanced, (0, 0, roi.shape[1], roi.shape[0])).replace(" ", ""))
            if state:
                return state
        return "unknown"

    def deployment_card_selected(self, image, center_x: int) -> bool:
        """核对出征页指定中心 x 的部队卡片是否带有金色高亮选中框。

        2026-11-25 出征选卡实机真帧标定：
        选中卡片顶边 (y=752..762, x=cx-115..cx+115) 金色亮框像素 ~924，未选中卡片为 0。
        用于在点击「出征」前确认已真正选中目标槽位，防止左边缘浮球遮挡或征兵不可选导致误派旁边队伍。
        """
        if image is None or getattr(image, "ndim", 0) != 3 or image.shape[0] < 770:
            return False
        left = max(0, round(center_x) - 115)
        right = min(image.shape[1], round(center_x) + 115)
        if right - left < 60:
            return False
        top_bar = image[752:762, left:right]
        hsv = cv2.cvtColor(top_bar, cv2.COLOR_BGR2HSV)
        gold = int(np.count_nonzero(
            (hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 34)
            & (hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 180)
        ))
        return gold >= 120

    def deployment_hp_ratio(self, image, slot: int, center_x: int | None = None) -> float | None:
        """0.2ms 纯像素读取出征页部队卡片底部绿血条填充比例（0.0～1.0），误差 ±0.5%。

        2026-12-10 实机真帧标定（1920×1080）：满兵（33000/33000）绿条宽 204px，
        32190→199px(97.5%)、28240→175px(85.8%)、26342→163px(79.9%)，无需飞回主城查上限。
        """
        if image is None or getattr(image, "ndim", 0) != 3 or image.shape[:2] != (1080, 1920):
            return None
        if not 1 <= slot <= 5:
            return None
        cx = (145 + (slot - 1) * 249) if center_x is None else round(center_x)
        left, right = max(0, cx - 115), min(1920, cx + 115)
        bar = image[1008:1022, left:right]
        if bar.size == 0:
            return None
        hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
        green = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 100)
        cols = int(green.any(axis=0).sum())
        if cols <= 0:
            return None
        return min(1.0, cols / 204.0)

    def deployment_stamina_info(self, image) -> tuple[int, int | None] | None:
        """读取出征页右侧当前选中部队的实时体力与本次动作实际消耗。

        例如：「体力 64(不消耗)」→ (64, 0)；「体力 19(-20)」→ (19, 20)；
        兼容双框重叠粘连（如 spans=['体力', '21', '1(-20)'] → (21, 20)）。
        括号部分未读清时返回 (current, None)。
        """
        if image is None or getattr(image, "ndim", 0) != 3 or image.shape[:2] != (1080, 1920):
            return None
        spans = self.read(image, (1615, 695, 1905, 755), minimum=.60)
        label = next((s for s in spans if "体力" in s.text), None)
        if label is None:
            return None
        right_spans = [
            s for s in sorted(spans, key=lambda t: t.x)
            if s is not label and s.x > label.x + 15 and abs(s.y - label.y) <= 25
        ]
        current: int | None = None
        for s in right_spans:
            m = re.match(r"(\d{1,3})", s.text.replace(" ", ""))
            if m:
                val = int(m.group(1))
                if 0 <= val <= 300:
                    current = val
                    break
        if current is None:
            m = re.search(r"体力\D{0,2}(\d{1,3})", label.text.replace(" ", ""))
            if m:
                val = int(m.group(1))
                if 0 <= val <= 300:
                    current = val
        if current is None:
            return None
        row_text = "".join(s.text.replace(" ", "") for s in [label, *right_spans])
        cost: int | None = None
        if "不消耗" in row_text:
            cost = 0
        else:
            mc = re.search(r"[（(][-－—]\s*(\d{1,3})[)）]", row_text)
            if mc:
                cval = int(mc.group(1))
                if 0 <= cval <= 300:
                    cost = cval
        return current, cost

    def deployment_stamina(self, image) -> int | None:
        """读取出征页右侧当前选中部队的实时体力值（如「体力 64(不消耗)」「体力 185(-15)」）。"""
        info = self.deployment_stamina_info(image)
        return info[0] if info is not None else None

    def deployment_travel_seconds(self, image) -> int | None:
        """读取出征页右侧当前选中部队到目标的行军耗时（秒），如「耗时 00:04:21」→ 261。"""
        if image is None or getattr(image, "ndim", 0) != 3 or image.shape[:2] != (1080, 1920):
            return None
        spans = self.read(image, (1615, 750, 1905, 805), minimum=.60)
        label = next((s for s in spans if "耗时" in s.text), None)
        if label is None:
            return None
        for s in sorted(spans, key=lambda t: t.x):
            if s is label or s.x <= label.x + 15 or abs(s.y - label.y) > 25:
                continue
            secs = clock_seconds(s.text.replace(" ", ""))
            if secs is not None:
                return secs
        return clock_seconds(label.text.replace(" ", ""))



