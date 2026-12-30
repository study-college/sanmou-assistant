# 三谋助手 0.14.0：给 AI Agent 的操作与维护说明

本说明适用于收到的分发包。以解压目录为项目根目录，不依赖作者电脑的磁盘、用户名、账号或模拟器编号。

## 文件与数据

| 路径 | 用途 |
|---|---|
| `app/SanmouAssistant.exe` | 自带 Python、Qt、OpenCV、ONNX 和 OCR 模型的 Windows x64 程序 |
| `source/sanmou_assistant/` | 与程序同版本的完整产品源码和识别资源 |
| `source/scripts/` | 源码环境安装、启动、构建和组装分发包 |
| `source/tests/` | 不依赖作者账号截图的可运行回归测试（含架构与领域不变量门禁） |
| `docs/使用说明.md` | 首次设置、使用和故障反馈 |
| `release-manifest.json` | 版本、文件大小与 SHA256 清单 |
| `data/` | 用户首次运行后创建；账号配置、日志和持久订单在这里 |

根目录启动器和直接打开 `app/SanmouAssistant.exe` 使用同一个根目录 `data`。不要同时启动源码和程序控制同一个实例（实例互斥锁拒绝第二个控制者）。在 Agent CLI 操作中始终显式传入绝对 `--data-dir`，避免误用默认 `LocalAppData` 目录。当前账号由 `data/accounts.json` 标记；各账号的配置、会话和 SQLite 位于 `data/accounts/<账号ID>/`。

## 开始前

1. 确认用户本次允许的范围：只要求研究/排障时，只读文件、日志和只读 SQLite，不接管模拟器或游戏。
2. 获准连接后，按名称、编号和预览选中目标 Windows MuMu 5 实例（核对 `nx_main/mumu-cli.exe`，不假设实例编号恒为 `0`）。
3. 由用户本人登录游戏；通过“发现游戏包名”识别渠道，并校验当前角色名与主城坐标。
4. 操作前检查 `data/accounts.json`、所选账号 `profile.json`、最新会话 `events.jsonl` 与只读 SQLite；进程存活不代表 Worker 仍在运行。

## 命令行

在 PowerShell 中执行（把 `$root` 换成实际解压路径并加引号，无需管理员权限）：

```powershell
$root = 'C:\Games\SanmouAssistant'
$exe = Join-Path $root 'app\SanmouAssistant.exe'
$data = Join-Path $root 'data'
& $exe --data-dir $data --command runtime
& $exe --data-dir $data --command discover
& $exe --data-dir $data --command packages
& $exe --data-dir $data --command preview
& $exe --data-dir $data --command calibrate
& $exe --data-dir $data --command scan
& $exe --data-dir $data --command diagnostics --output (Join-Path $root 'feedback.zip')
```

可用 `--account-id <账号ID>` 指定账号，或用 `--profile <文件>` 读取独立配置（二者互斥）。窗口版 exe 无控制台可见 stdout 时，读取 `data/accounts/<账号ID>/sessions/<时间>/result.json`（最近 2000 条摘要）与未截断的 `events.jsonl`。
- `runtime`：检查本地 Qt/OpenCV/ONNX/OCR，不连接模拟器。
- `discover` / `packages` / `preview`：只读发现实例、包名或当前画面，不导航不下单。
- `calibrate` / `scan`：导航核对主城或读取部队（CLI `calibrate` 仅输出 `calibrated` 事件，不自动改写配置文件）。
- 具真实游戏影响的命令（`run --execute`、`return --execute`、`dailies --execute`、`farming --execute`）仅在用户明确授权下执行：

```powershell
& $exe --data-dir $data --command run --execute --max-orders 2 --duration 600
& $exe --data-dir $data --command pave-reset
```

停止任务通过 UI“停止任务”、`ctl stop` 或关闭窗口触发（只停止新输入并释放实例锁，不关闭模拟器、不撤在途部队）。不要使用直接 ADB 输入绕过 Worker 或实例互斥。

## 运行时控制与热换坐标（`ctl` 接口）

支持两种运行模式下的免重启热换坐标与状态控制：
1. **人机同屏协同**：桌面 GUI 启动后自动监听本机 `127.0.0.1` 并写入 `data/control-server.json`（含随机 Bearer Token），`ctl` 修改与 GUI 双向实时同步。
2. **无头后台托管**：运行 `& $exe --data-dir $data --command serve`，再用同一套 `ctl` 命令管理。

### `ctl` 常用命令（输出单段 JSON，退出码 0 成功 / 1 失败）

```powershell
& $exe ctl --data-dir $data accounts
& $exe ctl --data-dir $data status --account-id <账号ID>
& $exe ctl --data-dir $data targets --account-id <账号ID>

# 运行中热切换拉线或武勋目标
& $exe ctl --data-dir $data switch-target --account-id <账号ID> `
    --mode line --address "前线焦点(300,300)" --actions guard,attack,march
& $exe ctl --data-dir $data switch-target --account-id <账号ID> `
    --mode merit --address "目标城(320,310)" --actions attack,occupy,guard --keep-others

# 热更新备用征兵点（支持 --mode merit | line）
& $exe ctl --data-dir $data set-backup --account-id <账号ID> --mode line --team all --address "前线营帐(310,305)"
& $exe ctl --data-dir $data set-backup --account-id <账号ID> --mode merit --address "备用营帐(330,320)" --enable

# 启停与巡检控制
& $exe ctl --data-dir $data start --account-id <账号ID> --command run --execute
& $exe ctl --data-dir $data pause --account-id <账号ID>
& $exe ctl --data-dir $data resume --account-id <账号ID>
& $exe ctl --data-dir $data wake --account-id <账号ID>
& $exe ctl --data-dir $data refresh --account-id <账号ID>
& $exe ctl --data-dir $data logs --account-id <账号ID> --limit 50
& $exe ctl --data-dir $data stop --account-id <账号ID>
```

当 GUI 与 `serve` 均未运行时，`accounts`、`targets`、`switch-target`、`set-backup` 自动离线降级读写并校验 `profile.json`（返回 `"live_applied": false, "source": "offline"`）。`data/control-server.json` 含本机访问令牌，严禁外发或写入公开日志。

## 排障、源码开发与隐私

- **诊断导出**：默认“安全诊断”仅含环境版本、事件计数与无原始消息的告警元数据；仅显式选择“完整诊断”（CLI `--include-private`）才包含配置、近期订单/日志与最多 12 张事件截图（≤16 MiB）。两者均不自动联网上传。
- **数据安全**：遇到 `prepared/uncertain` 订单先核对现场与截图，不直接删库解锁；备份运行期 SQLite 须使用 SQLite backup API 或停机收束 WAL。
- **源码与验证**：在 `source` 目录使用标准 CPython 3.11–3.12 x64 运行 `scripts/setup-source.ps1`，执行 `.venv/Scripts/python.exe -m pytest -q`（包含架构静态门禁 `test_architecture_lints.py` 与领域契约测试 `test_domain_invariants.py`）。开发期直接跑源码 UI，阶段完成后再用 `scripts/build.ps1` 构建与 `scripts/package_release.py` 打包（本机缺匿名映射默认拒绝；公开源码或 CI 显式传 `--allow-no-anonymization`）。
- **验证边界报告**：严格区分离线单测、`--command runtime`、`--ui-proof`（offscreen 仅证明控件布局可渲染）、单次真机提交与长期无人值守，不将本机私有 `data/` 或真实账号截图混入公开包。原创代码按根目录 `LICENSE`（MIT）发布，第三方权利见 `THIRD_PARTY_NOTICES.md`。
