"""架构与工程卫生静态门禁（替代 AGENTS.md / .agents/rules 中的散文禁令，随本地与 CI 自动执行）。"""
from __future__ import annotations

import ast
import json
import os
import re
import tomllib
from pathlib import Path
from typing import get_args

import pytest

from sanmou_assistant import __version__
from sanmou_assistant.evidence import EvidenceLimitError, EvidenceStore
from sanmou_assistant.models import PaveRoute, Profile
from sanmou_assistant.team_states import (
    DISPATCHABLE,
    LEGACY_STATE,
    MOVING,
    STATES,
    LegacyObsState,
    MarkerState,
)

ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = ROOT / "sanmou_assistant"
SCRIPTS_DIR = ROOT / "scripts"
TESTS_DIR = ROOT / "tests"

# 仅属于旧 Observation.state 而非 17 态 MarkerState 的词表
LEGACY_ONLY_STATES = frozenset(set(get_args(LegacyObsState)) - set(get_args(MarkerState)))

# Replace-Don't-Layer：已彻底移除的历史死代码符号，禁止回潮
RETIRED_SYMBOLS = frozenset({
    "normalize_selected_rows",
    "map_zoom",
    "ensure_near_max_zoom",
    "pan_to_near_tile",
    "find_near_screen_yellow_tiles",
    "find_nearby_yellow_neighbors",
    "band_text",
    "highlighted_signin_card",
    "selected_sandbox",
    "sandbox_menu_point",
    "line_team_keys",
    "_line_target_unselectable",
    "ENGAGED",
})


def _iter_py_trees(folder: Path):
    for path in sorted(folder.glob("*.py")):
        source = path.read_text("utf-8")
        yield path, source, ast.parse(source, filename=str(path))


def test_no_adb_kill_server_anywhere():
    """严禁在任何源码或脚本中执行全局 adb kill-server。"""
    offenders = []
    for folder in (PKG_DIR, SCRIPTS_DIR):
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix in {".py", ".ps1", ".cmd"}:
                text = path.read_text("utf-8-sig")
                if "kill-server" in text:
                    offenders.append(path.relative_to(ROOT).as_posix())
    assert not offenders, f"禁止调用全局 adb kill-server：{offenders}"


def _looks_like_marker_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute) and node.attr == "marker_state":
        return True
    if isinstance(node, ast.Name) and node.id in {"marker_state", "before_state", "after_state"}:
        return True
    if isinstance(node, ast.Subscript):
        text = ast.unparse(node)
        if ("hud" in text or "marker" in text) and ("'state'" in text or '"state"' in text):
            return True
    return False


def _extract_string_constants(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        out: set[str] = set()
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                out.add(elt.value)
        return out
    return set()


def test_no_legacy_state_strings_compared_to_marker_state():
    """严禁将 marker_state / hud 状态与旧 Observation.state 字符串（如 marching/returning/home）混比。"""
    violations = []
    for path, _src, tree in _iter_py_trees(PKG_DIR):
        for node in ast.walk(tree):
            if not isinstance(node, ast.Compare):
                continue
            sides = [node.left, *node.comparators]
            if any(_looks_like_marker_expr(side) for side in sides):
                for side in sides:
                    bad = _extract_string_constants(side) & LEGACY_ONLY_STATES
                    if bad:
                        violations.append(f"{path.name}:{node.lineno}: {ast.unparse(node)} (混入旧词 {sorted(bad)})")
    assert not violations, "检测到新旧状态词表串味：\n" + "\n".join(violations)


def test_no_banned_vision_antipatterns():
    """严禁原图染色归一化及在归属/武勋解析中使用无结构锚点的自由子串匹配（如 '主公' in text）。"""
    vision_path = PKG_DIR / "vision.py"
    source = vision_path.read_text("utf-8")
    tree = ast.parse(source, filename=str(vision_path))
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "normalize_selected_rows":
            violations.append(f"vision.py:{node.lineno}: 禁止恢复原图染色函数 normalize_selected_rows")
        if isinstance(node, ast.FunctionDef) and node.name in {"tile_detail", "profile_merit"}:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Compare) and any(isinstance(op, (ast.In, ast.NotIn)) for op in sub.ops):
                    if isinstance(sub.left, ast.Constant) and sub.left.value == "主公":
                        # 仅允许对单 span 精确/前缀词元判断，禁止在整块拼合自由文本 left_text/text 中用 '主公' in ...
                        rhs = ast.unparse(sub.comparators[0])
                        if "text" in rhs and "span" not in rhs and "line" not in rhs:
                            violations.append(f"vision.py:{sub.lineno}: 禁止无锚点自由文本子串匹配 {ast.unparse(sub)}")
    assert not violations, "\n".join(violations)


def test_no_dead_legacy_apis_reintroduced():
    """Replace-Don't-Layer：已清理的废弃函数、属性与常量不得回潮。"""
    found = []
    for path, _src, tree in _iter_py_trees(PKG_DIR):
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in RETIRED_SYMBOLS:
                found.append(f"{path.name}:{node.lineno}: def {node.name}")
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in RETIRED_SYMBOLS:
                        found.append(f"{path.name}:{node.lineno}: {target.id} = ...")
    assert not found, f"检测到已废弃死代码回潮：{found}"


def test_hygiene_no_rolling_evidence_or_cwd_or_clipboard_or_bak():
    """测试卫生门禁：禁引用滚动 data/.../_evidence、禁传当前工作目录、禁写系统剪贴板、禁留 *.bak*。"""
    rolling_re = re.compile(r"(?:^|/)" + "data" + r"/(?:sessions|accounts)/[^\s'\"]*_evidence")
    violations = []

    for path, _src, tree in _iter_py_trees(TESTS_DIR):
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                val = node.value.replace("\\", "/")
                if rolling_re.search(val):
                    violations.append(f"{path.name}:{node.lineno}: 禁止引用 7 天滚动淘汰目录 {node.value!r}")
            if isinstance(node, ast.Call):
                call_src = ast.unparse(node)
                if isinstance(node.func, ast.Name) and node.func.id in {"Worker", "Journal", "EvidenceStore"}:
                    for arg in list(node.args) + [kw.value for kw in node.keywords]:
                        arg_src = ast.unparse(arg)
                        if arg_src in {"Path()", "Path('.')", 'Path(".")', "os.getcwd()", "'.'", '"."'}:
                            violations.append(f"{path.name}:{node.lineno}: 构造 {node.func.id} 必须使用 tmp_path，禁止 {arg_src}")
                if ".clipboard().setText(" in call_src:
                    violations.append(f"{path.name}:{node.lineno}: 禁止直接改写宿主系统剪贴板 {call_src}")

    ignored_top = {".git", ".venv", "venv", "data", "dist", "build", "__pycache__", ".pytest_cache", "art" + "ifacts"}
    for entry in ROOT.iterdir():
        if entry.name in ignored_top or entry.is_symlink():
            continue
        if entry.is_file() and ".bak" in entry.name:
            violations.append(f"残留备份文件：{entry.name}")
        elif entry.is_dir():
            for root_dir, dirs, files in os.walk(entry, followlinks=False):
                dirs[:] = [d for d in dirs if d not in ignored_top and not (Path(root_dir) / d).is_symlink()]
                for fname in files:
                    if ".bak" in fname:
                        rel = (Path(root_dir) / fname).relative_to(ROOT).as_posix()
                        violations.append(f"残留备份文件：{rel}")

    assert not violations, "测试卫生或工作区洁净度违规：\n" + "\n".join(violations)


def test_reparse_point_and_symlink_guards(tmp_path):
    """文件枚举与清理严禁跨符号链接或 NTFS 重解析点越界。"""
    store = EvidenceStore(tmp_path / "sessions" / "20261207-000000")
    routine_dir = store.root / "routine"
    routine_dir.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"png")
    link = routine_dir / "linked.png"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("当前 Windows 账户未开启创建符号链接权限，跳过动态 symlink 创建验证")
    with pytest.raises(EvidenceLimitError):
        store.files("routine")


def _calls_journal_intent_prepare(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.Expr)):
        return False
    for sub in ast.walk(stmt):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
            if sub.func.attr in {"prepare", "begin_pave"}:
                owner = ast.unparse(sub.func.value)
                if owner in {"self.j", "self.journal", "game.j", "journal"}:
                    return True
    return False


def test_journal_prepare_calls_guarded_by_try_block():
    """所有返回订单 ident 的 journal.prepare / begin_pave 调用后必须紧跟 try 保护块以防孤儿 prepared。"""
    unguarded = []
    for path, _src, tree in _iter_py_trees(PKG_DIR):
        if path.name == "journal.py":
            continue
        for node in ast.walk(tree):
            for attr_name in ("body", "orelse", "finalbody"):
                body = getattr(node, attr_name, None)
                if not isinstance(body, list):
                    continue
                for idx, stmt in enumerate(body):
                    if _calls_journal_intent_prepare(stmt):
                        try_offset = next(
                            (off for off, nxt in enumerate(body[idx + 1 : idx + 10]) if isinstance(nxt, ast.Try)),
                            None,
                        )
                        if try_offset is None:
                            unguarded.append(f"{path.name}:{stmt.lineno}: {ast.unparse(stmt)} 后缺少紧邻的 try 结清保护块")
                        else:
                            between_src = "\n".join(ast.unparse(s) for s in body[idx + 1 : idx + 1 + try_offset])
                            if ".tap(" in between_src or ".swipe(" in between_src:
                                unguarded.append(f"{path.name}:{stmt.lineno}: prepare 与 try 之间禁止发出未受保护的设备输入")
    assert not unguarded, "\n".join(unguarded)


def test_team_states_and_marker_manifest_integrity():
    """17 态词表、类型注解与角标模板 manifest.json 必须严格自洽且可派态与移动态互斥。"""
    marker_literals = set(get_args(MarkerState))
    legacy_literals = set(get_args(LegacyObsState))
    assert set(STATES) == marker_literals
    assert set(LEGACY_STATE) == marker_literals
    assert set(LEGACY_STATE.values()) <= legacy_literals
    assert set(DISPATCHABLE) <= marker_literals
    assert set(MOVING) <= marker_literals
    assert set(DISPATCHABLE) & set(MOVING) == set(), "可派状态与移动中状态严禁重叠"
    assert "unknown" not in DISPATCHABLE and "entrust" not in DISPATCHABLE and "managed" not in DISPATCHABLE

    markers_dir = PKG_DIR / "assets" / "team-markers"
    manifest = json.loads((markers_dir / "manifest.json").read_text("utf-8"))
    templates = manifest.get("templates", [])
    assert templates, "manifest.json 模板列表不能为空"
    manifest_files = set()
    for item in templates:
        state = item["state"]
        fname = item["file"]
        assert state in STATES, f"模板 {fname} 使用了未登记状态 {state}"
        assert state not in {"idle", "unknown"}, f"状态 {state} 不得注册正向角标模板"
        fpath = markers_dir / fname
        assert fpath.is_file() and fpath.stat().st_size > 0, f"缺失角标模板文件：{fname}"
        manifest_files.add(fname)
    actual_pngs = {p.name for p in markers_dir.glob("*.png")}
    assert manifest_files == actual_pngs, f"manifest 与目录 PNG 不一致：{manifest_files ^ actual_pngs}"


def test_default_models_contain_no_hardcoded_user_data():
    """默认配置模型严禁硬编码个人账号、主城坐标或真实战场目标。"""
    p = Profile()
    assert p.account == ""
    assert p.main_city is None or (p.main_city.x == 0 and p.main_city.y == 0)
    assert p.targets == []
    assert p.line_targets == []
    assert p.merit_backup is None
    assert p.line_backups == {}
    pr = PaveRoute()
    assert pr.points == [] and pr.enabled is False and pr.rally_point is None


def test_release_and_build_whitelist_files_exist_and_version_synced():
    """构建、离线说明书渲染与公开仓导出白名单引用的文件必须存在且版本号严格一致。"""
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
    assert pyproject["project"]["version"] == __version__

    required_root = (
        "README.md",
        "pyproject.toml",
        "run_assistant.py",
        "requirements-runtime.txt",
        "requirements-build.txt",
        "requirements-lock.txt",
        "启动助手.cmd",
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "CHANGELOG.md",
        "CONTRIBUTING.md",
        "CODE_OF_CONDUCT.md",
        "SECURITY.md",
        "SUPPORT.md",
    )
    for name in required_root:
        assert (ROOT / name).is_file(), f"缺少根目录白名单文件：{name}"

    required_docs = (
        "09-user-guide.md",
        "AGENT-GUIDE.md",
        "ROADMAP.md",
        "guide.css",
        "RELEASE-0.8.1.md",
        f"RELEASE-{__version__}.md",
    )
    for name in required_docs:
        assert (ROOT / "docs" / name).is_file(), f"缺少 docs 白名单文件：docs/{name}"


def test_no_duplicated_dispatchable_whitelist_tuples():
    """消融失败模式门禁 #1：除 team_states.py 外，禁止手写包含 stationary 在内的 >=4 个可派状态白名单元组，强制复用 can_dispatch / DISPATCHABLE。"""
    disp_set = set(DISPATCHABLE)
    violations = []
    for path, _src, tree in _iter_py_trees(PKG_DIR):
        if path.name == "team_states.py":
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
                items = {e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
                if "stationary" in items and len(items & disp_set) >= 4:
                    violations.append(f"{path.name}:{node.lineno}: 禁止重复手写可派状态白名单 {ast.unparse(node)}")
    assert not violations, "\n".join(violations)


def test_apply_pending_updates_calls_drop_view():
    """消融失败模式门禁 #2：Worker.apply_pending_updates 应用运行时热更新时必须调用 drop_view() 作废旧镜头快路。"""
    worker_path = PKG_DIR / "worker.py"
    tree = ast.parse(worker_path.read_text("utf-8"), filename=str(worker_path))
    found_fn = False
    calls_drop_view = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "apply_pending_updates":
            found_fn = True
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "drop_view":
                    calls_drop_view = True
    assert found_fn and calls_drop_view, "Worker.apply_pending_updates 必须在热更新生效时调用 game.drop_view()"


