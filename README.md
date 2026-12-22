# My Agent

一个从只读诊断 loop 逐步生长出来的最小 coding agent。它现在具备 Plan/Build collaboration
mode、结构化 Goal、可持久化 permission profile、流式模型输出、tool 进度、交互审批、可中断/恢复
turn、命令行历史和自动 context compaction。Build 主循环是：

```text
user task -> model -> tool proposal -> approval -> tool result -> model -> final answer
```

Build mode 暴露这些工具：

- `list_files`
- `read_file`
- `search`
- `apply_patch`
- `git_diff`
- `exec_command`
- `read_tool_output`
- `update_goal`

`update_goal` 把跨 turn 的任务目标和步骤进度写入 `session.json`。它是 Build mode 中的 harness
工具，不会直接产生文件或进程副作用，也不向 Plan mode 暴露。

`exec_command` 接受结构化 `argv`、workspace-relative `cwd` 和受 harness 上限约束的
`timeout_seconds`，不接受 shell command string。例如：

```json
{
  "argv": ["python3", "-m", "unittest", "discover", "-s", "tests"],
  "cwd": ".",
  "timeout_seconds": 60
}
```

当前 policy 只允许常见 test/check/build 形态，例如 `pytest`、`python -m unittest`、
`ruff check`、`black --check`、`mypy`、`npm run lint`、`cargo check` 和 `go build`。
它拒绝 shell operator、可执行文件路径、任意 Python 脚本、`python -c`、shell、安装命令
和文件操作命令。子进程不接收 stdin/TTY，只继承筛选后的基础环境变量；provider API key
不会传入。超时会终止整个 process group。stdout/stderr observation 各自取最多 4 KiB 原始字节
的首尾预览（另加截断标记和元数据），原始输出每路最多保存 1 MiB 到会话 SQLite 数据库。
模型用返回的 `metadata.output_artifact.artifact_id` 调用 `read_tool_output`，按 byte offset
回读同一会话保存的输出；默认每页 4 KiB，最大 8 KiB，不重跑命令。Plan/Build 均可只读回查。
归档配额、失败语义、调用例子和与长期记忆的区别见 [工具输出存储](docs/tool-output.md)。

CLI 创建的新 session 默认使用 `--sandbox workspace-write`。在 macOS 上，`exec_command` 会由
`/usr/bin/sandbox-exec` 以 Seatbelt profile 启动：允许读取宿主文件，写入只开放给当前 workspace
和临时目录，并额外禁止写 `.git`、`.my-agent` 与网络访问。`--sandbox danger-full-access` 会显式
关闭这层 OS 隔离；permission profile 只控制审批，`trusted` 不会自动关闭 sandbox。当前尚未实现
Linux/Windows backend，请求 `workspace-write` 时会失败关闭而不是静默裸跑。
运行中的 session 可通过 CLI `/sandbox` 或 Web 顶栏切换；切换会经过 typed
`sandbox.switch -> sandbox.changed` 控制面并写回 `session.json`。running 或 pending turn 存在时
拒绝切换，避免同一个 turn 的不同工具调用处于不同隔离边界。
`apply_patch` 每次只允许修改一个 workspace-relative 文件，支持 `Add File`、`Update File`
和 `Delete File`。例如：

```text
*** Begin Patch
*** Update File: app.py
@@
-return 1
+return 2
*** End Patch
```

更新使用精确上下文匹配；匹配失败或上下文不唯一时不会写入。绝对路径、`..`、symlink、
`.git` 和 `.my-agent` 都会被拒绝。Add/Update 使用同目录临时文件和 `os.replace()`
完成单文件原子替换。单次 patch 最多 100,000 字符，Update 目标最多 1 MB。

`git_diff` 使用固定参数直接调用 Git，不启动 shell。它返回 `HEAD` 到当前工作树的 tracked
diff，因此同时覆盖 staged 和 unstaged 修改，并附带 untracked 文件名。可以用可选的
workspace-relative `path` 限定范围；untracked 内容需要继续调用 `read_file`。输出最多
12,000 字符、untracked 最多 200 个，并且要求 workspace 位于已有 `HEAD` commit 的
Git 仓库中。

## Run

先安装终端 UI 与 Skill frontmatter 解析依赖：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Provider Configuration

程序默认从同一个用户级目录读取 provider 配置和凭据：

```text
~/.config/my-agent/
  config.json
  credentials.json
```

`config.json` 保存默认 `provider/model`、base URL、模型目录、context/output 上限和 provider
options；`credentials.json` 只保存 API key。完整格式见
[`docs/config.example.json`](docs/config.example.json) 和
[`docs/credentials.example.json`](docs/credentials.example.json)。credentials 使用与 OpenCode
`auth.json` 类似的 provider-keyed 结构：

```json
{
  "deepseek": {"type": "api", "key": "..."},
  "openai": {"type": "api", "key": "..."}
}
```

`credentials.json` 必须是 `0600`；权限更宽时程序会拒绝读取。`DEEPSEEK_API_KEY` 和
`OPENAI_API_KEY` 优先于文件中的对应 key。`MY_AGENT_CONFIG`、`MY_AGENT_CREDENTIALS` 或 CLI
的 `--config`、`--credentials` 可以覆盖默认路径。配置文件不存在时使用内置的 DeepSeek 和
OpenAI 模型目录；凭据文件不存在时仍可使用环境变量。

要增加同一 provider 的模型，只需在该 provider 的 `models` 对象中加入模型 ID、说明和 token
上限，模型便会出现在 `/model` 选择器中。只有已经实现 adapter 的 provider 才会显示为可选项；
当前实现为 `deepseek` 和 `openai`。

CLI 提供 `ask`、`chat`、`resume`、本地 Web `ui` 和 transport-facing `serve` 入口。
执行一个可恢复的单轮任务：

```bash
export DEEPSEEK_API_KEY=...
.venv/bin/python cli.py ask \
  --model deepseek-flash \
  --workspace . \
  "Inspect this repo and suggest what to test."
```

`session: <session_id>`、tool 状态和重试信息写到 stderr；模型正文以 delta 形式流式写到
stdout。之后可以用同一个 ID 继续对话：

```bash
.venv/bin/python cli.py resume <session_id> --workspace .
```

要直接进入多轮 REPL：

```bash
.venv/bin/python cli.py chat --workspace .
```

## Local Web UI

`ui` 在 loopback 地址上启动与 CLI 共用的 multi-session AppServer，并提供浏览器客户端：

```bash
DEEPSEEK_API_KEY=... .venv/bin/python cli.py ui --workspace . --open-browser
```

默认地址是 `http://127.0.0.1:8765/`；端口被占用时可以传 `--port 0` 让操作系统选择可用端口，
实际 URL 会打印到 stderr。页面支持：

- 创建、恢复、重命名和切换持久化 session；侧边栏支持 `…`、右键和 `Shift+F10`
  打开会话菜单，名称保存在 `session.json`
- 流式 answer/thinking、provider retry 和 tool activity
- `apply_patch` / `exec_command` 的 once/session/deny 审批
- Plan mode 计划正文、执行或修改操作
- 当前 Goal 的目标、步骤和状态，以及 idle 时的显式清除操作
- 主聊、侧聊都可在输入框右下角分别切换模型和推理强度。点击模型名可刷新目录、查看最近响应；只有支持调节强度的模型才显示档位菜单。上下键浏览，Enter 选择，Esc 收起。
- 主聊、侧聊都可在输入框切换 Build、Plan、Ask 和权限策略，窄屏时自动分行。模式决定可用工具，权限决定哪些操作要审批；即使选「可信」，Ask 和 Plan 仍然只读。命令沙箱单独通过顶部菜单或 `/sandbox` 设置。
- `supervised` / `accept_edits` / `trusted` 权限策略切换
- 分类 context 使用量、pending turn 的 retry/abort 和运行中 turn 的 interrupt
- 在输入框键入 `/` 打开本地命令列表，输入 `/co` 可筛选。用上下键选中、Tab 补全、Enter 确认，也可直接点选。选中 `/compact` 只填入命令，可继续写重点；再次按 Enter 或点发送才请求压缩。
- **原文追问**：在主聊中选中一条已完成消息的部分文字，点击浮层「在侧边聊天中提问」。同一选区复用未发送的本地草稿，首次发送才创建会话。之后可以从该选区再开一条独立侧聊。右侧「侧聊」列出本会话的追问和未发送草稿，点击可重新打开并短暂高亮原文；窄屏可点「回到原文」收起面板并定位。
- 新侧聊继承选区之前的对话，最后一条消息只保留到选区末尾，另附选中片段作为引文。包含后文的历史摘要不会带入。旧侧聊保留创建时的历史。侧聊默认沿用主聊模型，可独立改选。双方后续消息不回流，仍共用工作区文件和项目记忆；不会复制主聊的工具输出附件或授权。
- **侧聊模式**：新侧聊默认 Ask，只读追问。用侧聊输入框上的按钮或 `/mode` 切到 Plan 讨论方案，或切到 Build 实施。已创建的侧聊保留自己的模式，切换不影响主聊。新侧聊默认使用 `supervised` 和 `workspace-write`，不继承主聊的高权限设置。Build 写入的文件对主聊同样可见。
- **管理侧聊**：原文旁和侧栏同步显示运行中、待审批、待处理、待确认计划或已完成等状态。侧聊行末「⋯」可重命名、归档或删除。归档会关闭该侧聊并收起原文链接；展开「已归档」，点标题可定位原文，点「⋯ → 恢复」后可继续原对话。历史消息、选区和本地草稿保留，运行时授权不保留。
- 删除需二次确认，只清理目标侧聊的记录、工具输出、轨迹及本浏览器草稿，不删除主聊或其他追问，也不回滚工作区文件。未发送过的草稿只在浏览器本地删除。运行中、压缩中或有未完成回合时，须先处理该任务再归档或删除。
- `/model`、`/effort`、`/mode`、`/permissions`、`/sandbox` 在输入框上方展开选项；当前值带勾。上下键浏览，Enter 或 Tab 确认，Esc 返回命令列表。草稿里的选择不会创建会话；已有会话与按钮共用切换逻辑。
- `/status` 查看本会话的模型、模式、权限和沙箱；`/context`、`/goal`、`/rules`、`/verify`、`/skills` 定位到对应面板。`/rename` 编辑名称，`/new` 打开草稿。这些命令不作为消息发送。
- 在 Web 的 `/context` 面板展开「历史压缩摘要」，可以看到当前已保存的摘要原文和它覆盖的历史消息数。展开才调用只读 RPC `context.summary`；查看、收起或刷新都不会生成新摘要。当前 turn 的工具输出检查点不是历史摘要，不在这里展示。
- 手动压缩期间，查看同一会话的网页显示「正在压缩历史」并禁用发送；刷新通过 `session.read` 的 `projection.manual_compacting` 恢复显示。进程内状态通过非持久化事件 `context.manual_compaction_status` 同步，不代表 turn 或压缩成功。只有摘要提交后才发布 `context.compacted`。
- 可在任一页面点击「取消本次压缩」。网页使用快照中的 `projection.manual_compaction.operation_id` 调用 `context.compact.cancel`，不调用 `turn.interrupt`。`cancelling` 表示已请求取消，不表示模型已经退出；`not_active` 表示目标已不再运行，不撤销已提交的摘要。取消不保证退还模型已消耗的 tokens。自动压缩仍属于正在进行的 turn，不使用此接口。
- 网页从 `bootstrap.js` 的 `supportedMethods` 读取当前服务注册的 RPC；`deduplicatedMethods` 只用于判断传输失败后能否用同一请求 ID 重试。未声明 `context.compact` 时，菜单提示重启，手输 `/compact` 也不会发送请求。升级后端后刷新页面即可重新读取能力；方法存在不代表当前会话可执行它。
- 每批模型步骤达到预算后暂停并询问“继续或停止”，继续时从下一步恢复，不伪造 final answer
- provider 报告 API key 缺失或认证失败时，显示凭据面板并将 key 原子写入
  `credentials.json`（`0600`）；保存后热重载当前 session 并自动重试 pending turn

浏览器不直接调用 provider 或 tool。所有操作都通过 `POST /api/rpc` 进入 `AppServer`，异步状态通过
`GET /api/events` long-poll 消费 typed events；历史消息和未完成 turn 的物化视图都由
`session.read` 返回。
HTTP server 只允许 loopback bind/Host，启动时生成随机 token，RPC/event 请求必须携带
`X-My-Agent-Token`。它不返回 CORS header，并设置 CSP、`frame-ancestors 'none'`、`no-store` 和
`nosniff`。这个 token 是本地页面的 CSRF/跨站访问防线，不是远程部署的用户鉴权机制。
API key 只通过 loopback RPC 传给配置层，不进入 trace、session、event 或 RPC response；浏览器不会把
key 写入 `localStorage`。环境变量仍是启动时的最高优先级，但通过页面保存的 key 会立即成为当前
进程的有效凭据，并在后续启动未覆盖环境变量时从 `credentials.json` 加载。

每个页面先通过 `events.subscribe` 创建独立 subscription，再使用自己的 `subscription_id` long-poll。
同一事件会 fan-out 到所有匹配的页面，多个 tab 不再争抢一个全局队列。subscription 只存在于当前
进程并有空闲过期时间；页面收到 `410` 后会携带各 session 的最后 sequence 自动重建订阅。

同一 session 存储目录只允许一个 AppServer 进程持有。`ui` 和 `serve` 启动时会对
`<sessions-dir>/.app-server.lock` 获取操作系统级 lease；重复启动会打印现有实例的 PID、instance ID
和启动时间，而不是让两个进程并发改写 `session.json` / `events-v2.jsonl`。一个 AppServer 仍可同时
服务外部浏览器、Codex 内置浏览器和多个 tab。HTTP response、`/api/health`、`bootstrap.js` 以及
JSONL `server.ready` 都携带当前 instance ID；页面发现后端重启后会自动刷新并获取新 token。

## Multi-session JSONL AppServer

`serve` 启动一个绑定当前 workspace 的长生命周期 AppServer。它不会在启动时隐式创建 session；
客户端通过同步 RPC 管理多个 session，再从同一个 stdout 接收异步 agent events：

```bash
DEEPSEEK_API_KEY=... .venv/bin/python cli.py serve --workspace .
```

```json
{"channel":"request","rpc_version":1,"request_id":"req-1","method":"session.create","params":{"mode_id":"plan"}}
```

对应 response 使用同一个 `request_id`：

```json
{"channel":"response","rpc_version":1,"request_id":"req-1","ok":true,"result":{"session":{"session_id":"<id>","active":true}}}
```

创建后可以启动 turn：

```json
{"channel":"request","rpc_version":1,"request_id":"req-2","method":"turn.start","params":{"session_id":"<id>","user_input":"Inspect this repo"}}
```

`turn.start` response 只说明 command 已被接收。模型、tool、approval 和 terminal event 通过
`channel=event` 异步发送，仍使用 `protocol_version`、`event_id`、`session_id` 和单 session
递增 `sequence`。response 与 event 之间不承诺全局先后顺序；客户端按 `request_id` 关联 RPC，
按 `(session_id, sequence)` 处理事件。

Web 在 `turn.start` 中传入可选的 `expected_mode_id`、`expected_model_ref` 和 `expected_reasoning_effort`。
服务端启动前在同一会话锁内核对选择；如果另一窗口刚切换了模式、模型或档位，返回 `conflict`，
不启动 turn。输入内容保留，确认后可重新发送。

control plane 提供：

- `session.create/list/read/resume/close/rename`
- `session.side.inspect`、`session.side.archive`、`session.side.delete`。归档和删除都校验 `session_id` 与 `parent_session_id`；归档传 `archived: true`，恢复传 `archived: false`，删除须传 `confirm: true`。删除先提交 SQLite 事务，再清理该侧聊的 `trace.jsonl` 和 `trajectory.json`；若 `traces_removed: false`，记录已删除，但仍有本地文件需手动检查。
- `model.list`、`mode.list`、`permission.list`、`permission.grants.list`、`sandbox.list`、`context.inspect`、
  `goal.read`
- `turn.start/retry/interrupt/abort`
- `approval.resolve`、`model.switch`、`mode.switch`、`permission.switch`、
  `permission.grant.revoke`、`permission.grants.clear`、`sandbox.switch`
- `plan.execute/revise`、`goal.clear`、`events.subscribe/unsubscribe`

`session.close` 只停止并卸载内存 runtime，不删除磁盘记录；`session.resume` 将它重新加载。AppServer
保证同一 session 同时只有一个 active turn，不同 session 可以并发运行。客户端断线后调用
`events.subscribe`，通过 `after_sequences` 提交各 session 最后确认的 sequence；service 先把遗漏的
durable events 放入该 subscription，再开始 fan-out 新事件。`session.read` 同时返回服务端维护的
`turn -> item` projection，用于刷新后恢复未完成视图。

`session.read` 的 `projection.pending_approval` 只返回当前运行时仍在等待的工具审批，其他时候为
`null`。切换主聊、重新打开侧聊或刷新页面时，Web 按会话恢复同一请求及其补丁或命令预览。
多个页面同时处理时，只有第一个决定生效。审批不写入浏览器草稿；服务进程重启后，历史
`approval.requested` 事件只供回溯，不会重新弹出可操作的旧请求或自动执行工具。

stdio transport 适合本地 UI 子进程并持有一个连接级 subscription；local Web transport 为每个页面
提供独立 long-poll subscription。它们仍只服务本地进程，不提供远程用户鉴权；未来换成
WebSocket/SSE 时可以继续复用同一 AppServer、subscription 和 projection 边界。

SQLite 的 `events` 表与 `trace.jsonl` 用途不同：前者只保存客户端 UI 恢复所需的 durable terminal facts，
例如完整的 `item.completed` 和 turn 终态；`item.started` / `item.delta` 只实时 fan-out，不逐 token
落盘。后者记录更详细的 model request/response、tool call/result 和 plan lifecycle，供 trajectory
和调试使用。

## Runtime Concepts

这些概念不是同一层的枚举：

- `thread/session`：长生命周期对话容器，持有历史、配置、计划和多个 turn。本项目代码使用 `session`；
  产品界面也可以把它称为 thread。
- `turn`：一次用户输入触发的一次执行，从 `turn.started` 到 completed/failed/interrupted/aborted。
- `item`：turn 内具有稳定 identity 的内容或动作，例如 user message、reasoning、assistant message、
  tool call 和 plan；经历 started/delta/completed/failed 生命周期。
- `mode`：应用于运行时的协作策略预设，决定 system instructions、可见工具和完成协议。它不拥有独立
  对话，也不是执行容器。
- `plan`：`plan mode` 是一种 mode；模型产出的具体计划则是跨 turn 保存、可修改和审批的 artifact。
- `subagent`：拥有独立 context、turn 和执行状态的子 runtime，通常通过父子关系和主 agent 协作；
  它是一种执行拓扑，不是 mode。
- `goal`：跨多个 turn 持续存在的目标与进度状态，是 `SessionState` 的持久字段，不是 mode。当前 v1
  每个 session 只保存一个 Goal，包含 objective、最多 12 个有序 step 和派生的 active/completed 状态。

## Goal Boundaries

`update_goal` 只接受 `objective` 和完整的 `steps` 数组，每步只接受 `description` 和 `status`。
objective 去除首尾空白后最多 500 字符；step description 最多 240 字符且不能重复；status 必须是
`pending`、`in_progress` 或 `completed` 字符串，同时最多一个 step 为 `in_progress`，也允许没有。
非法参数返回 `invalid_goal` tool observation，不修改旧 Goal，模型可在同一个 turn 中修正参数。
磁盘中的 Goal 使用相同的内容校验，并要求显式 status 与步骤一致；损坏状态会报错，不会静默清空。

同一 objective 的更新保留 Goal ID；修改 objective 会替换当前 Goal 并生成新 ID。所有步骤均为
`completed` 时 Goal 才派生为 `completed`，否则为 `active`；重新提交未完成步骤会重新激活同一目标。
这是模型报告的进度，不是 harness 对验收证据的独立认证。

Goal 是 context，不是自动调度指令。turn 可以因讨论或澄清而正常结束，未完成 Goal 保持 active；
失败、重试、恢复或 `/abort` 不会自动完成或回滚已经更新的 Goal。清除必须显式通过 `/goal` 或
`goal.clear`，且仅允许在没有 running/pending turn 时执行。Plan 和 Ask 可以看到当前 Goal，但不能更新它。

## Collaboration Modes

三种协作模式共用同一个 agent loop。Harness 按模式提供指令、限制可注册的工具，并决定是否解析计划：

- `build`：主聊初始默认模式，提供读写和受控命令工具。实际执行仍受本会话的权限和沙箱约束。
  `update_goal` 允许模型提交完整 Goal 快照；成功结果既成为下一次模型请求的 observation，
  也立即持久化并发布 `goal.updated` typed event。
- `ask`：新侧聊默认模式。只读查证并直接回答，不生成待审批计划。
- `plan`：只读探索和澄清，完整方案可以提交给用户审批。批准执行时切换到 Build。

Ask 和 Plan 只注册 `list_files`、`read_file`、`read_tool_output`、`search`、`git_diff`、`load_skill`。
即使权限设为 `trusted`，模型也不能调用 `apply_patch`、`exec_command` 或 `update_goal`。
只读限制的是模型工具，不影响保存会话、草稿或用户主动管理项目记忆。

可以启动时指定，也可以在空闲会话中用 `/mode` 选择。`cli.py ask` 是单次提问入口，
与只读模式不同，需显式传 `--mode ask` 才指定只读：

```bash
.venv/bin/python cli.py chat --workspace . --mode ask
.venv/bin/python cli.py chat --workspace . --mode plan
```

当 Plan mode 给出完整方案时，它必须输出一个完整的 `<proposed_plan>...</proposed_plan>` block。
这个 block 是 model 和 harness 之间的 completion protocol：provider adapter 只返回普通文本；
terminal 使用增量过滤器隐藏可能跨多个 chunk 的协议标签，同时实时显示计划正文；`AgentLoop`
在完整响应结束后提取第一对完整标签中的 block，并把 `ProposedPlan(status=proposed)` 保存到
`session.json`。模型偶尔添加的标签前引导语或标签后确认话术不会阻止 gate；结束标签后的冗余
话术不会渲染。普通回答不会生成可审批计划，但仍会正常流式显示，session 会继续停留在 Plan mode。

交互终端会在计划正文之后立即打开 action selector：`Execute plan` 默认高亮，确认后 harness
将计划标记为 `approved`、切换到 Build mode，并启动一个带 `approved_plan_id` 的新 turn；选择
`Revise plan` 会把旧计划标记为 `revising`，保持 Plan mode，等待用户输入修改意见。模型必须重新
输出完整计划后才会再次进入 `proposed`，旧计划不能直接执行。按 `Esc` 会保留 proposed plan，
稍后仍可执行 `/approve`。非交互终端不会阻塞等待 selector，也会提示使用 `/approve` 或继续修改。

只有关联的 Build turn 返回真正的 final answer，计划才变为 `completed`；model error 保留 pending
turn 供 `/retry`。`--max-steps` 是单批执行预算：达到预算会发出
`turn.continuation_required`，保留 pending turn 和已完成 observation，由用户继续下一批或 `/abort`。
只有 `/abort` 或输出截断才会把执行中的计划恢复为 `proposed`，允许再次审批。

collaboration mode 与 permission profile 是两个不同维度。`/mode` 选择任务协作方式；
`/permissions` 选择敏感工具的审批策略：

- `supervised`：`apply_patch` 和通过硬限制的 `exec_command` 都询问，默认值
- `accept_edits`：自动允许 workspace 内 patch，命令仍询问
- `trusted`：自动允许通过硬限制的 patch 和命令

Profile 使用有序的 `action + resource pattern -> allow/ask/deny` 规则，未匹配的新 action 默认拒绝。
Profile 选择保存在 `session.json`，可以按 session 独立切换；running 或 pending turn 存在时拒绝
切换。它只决定是否进入人工审批，不会覆盖 workspace/path 检查、`.git` / `.my-agent` 保护、
结构化 argv 要求或命令白名单。

`chat` 和 `resume` 中，`apply_patch` 与 `exec_command` 在执行前会暂停当前 turn 并要求审批：

- `y` / `once`：只允许本次调用
- `a` / `session`：本进程内允许相同的 action/resource
- `n` / `deny`：不执行工具，将拒绝作为 tool observation 返回给模型

`apply_patch` 的 session resource 是同一 workspace-relative path；`exec_command` 是同一组
normalized `argv`。`/grants` 可以查看这些精确授权，并逐项撤销或全部清空。grant 只存在于当前
runtime 内存中，不写入 session 快照，关闭/恢复 session、`/new` 或重启 AppServer 都会清空。
撤销只影响后续权限判断，不会中断已经开始执行的工具。审批事实仍会进入 trace 和 durable
`approval.resolved` event；grant 快照使用 live-only event，不会被 event replay 恢复。
非交互 `ask` 无法展示审批 UI，因此 `supervised` / `accept_edits` 中需要询问的操作会被拒绝；
只有显式选择 `--permission-profile trusted` 才会自动执行通过硬限制的敏感工具。

REPL 支持这些本地命令：

- `/exit`：保存并退出
- `/new`：新建 session
- `/sessions`：列出 session
- `/summary`：显示当前 session 摘要
- `/trace`：显示当前 raw trace 路径
- `/tools`：列出可用工具
- `/context`：查看估算的 context 使用量和 compaction 状态
- `/compact [重点]`：会话空闲时让当前模型压缩已完成的历史，例如 `/compact 保留 RPC 兼容性决定和未验证项`。Web 输入框也支持；它不是普通对话，不会启动新 turn。
- `/memory`：管理当前工作区的项目记忆。CLI 可用菜单或 `/memory list`、`/memory add 正文`、`/memory delete ID`；Web 在侧栏「项目记忆」查看原文、保存或确认删除。也可在不创建聊天、不配置模型的情况下运行 `.venv/bin/python cli.py memory --workspace . add "提交前运行离线测试"`，把 `add "…"` 换成 `list` 或 `delete ID` 即可查看或删除。
- 记忆保存在会话 SQLite 库中，按解析后的工作区路径隔离。每个工作区最多 8 条，每条最多 240 个字符。每个新 turn 开始时冻结当前清单，作为用户级背景发给本轮选定的模型；不是权限，不要存凭据。`/memory` 查看实时清单，`/context` 查看本轮快照与估算用量。删除只影响之后的新 turn，不改变进行中的工具步骤、重试或已保存的快照，也不擦除历史回复或备份。
- `/rules`：查看最近 turn 使用的项目规则快照来源、状态与 SHA-256
- `/skills`：查看目录、来源和最近 turn 的加载记录，上下选择后 Enter 切换下一轮的手动选择；`/skills <name>` 同样可选，`/skills --clear` 清空
- `/verification`：查看本轮已提交的修改与验证证据，不等于任务验收
- `/goal`：查看当前结构化 Goal；idle 且没有 pending turn 时可以清除
- `/model`：打开模型选择器，用上下方向键选择、`Enter` 切换、`Esc` 取消
- `/effort`：切换当前模型的推理强度；`/summary` 可核对当前档位和最近响应的模型 ID
- `/mode`：用同样的选择器切换 Build、Plan、Ask；running 或 pending turn 存在时拒绝切换
- `/permissions`：切换 `supervised`、`accept_edits` 或 `trusted` 权限策略
- `/grants`：查看并撤销当前 runtime 的精确 `allow_session` 授权
- `/sandbox`：切换命令的 OS 隔离边界；running 或 pending turn 存在时拒绝切换
- `/approve`：执行保留的 proposed plan，主要用于取消 selector、恢复 session 或非 TTY 场景
- `/config`：显示实际配置/凭据路径、默认模型和已解析 provider，不显示 API key
- `/retry`：从失败的 model step 恢复，不重复用户消息或已完成 tool
- `/recover`：检查异常退出的工具记录后，显式确认恢复；默认选项仍是保持暂停
- `/abort`：丢弃 pending turn 的消息；已经产生的文件或进程副作用不会回滚
- `/help`：显示命令帮助

REPL 使用 `prompt_toolkit`，支持左右移动光标、行内插入和上下方向键历史。输入 `/` 会显示
全部 slash commands 及说明；菜单打开时用上下方向键移动，按 `Enter` 直接执行选中的命令。
`Tab`/`Shift-Tab` 仍可用于正向或反向补全。执行 `/model` 后会直接打开模型选择器，当前模型
默认高亮；用上下方向键移动并按 `Enter` 确认，不需要手动输入 model ID。`/mode` 和
`/permissions`、`/grants` 和 `/sandbox` 使用相同交互。底部状态栏持续显示当前 `provider/model`、collaboration mode、
permission profile、context 百分比、估算用量和 pending
状态，同时显示当前 sandbox mode。历史保存在 `.my-agent/history`，权限设为 `0600`。
输入过程中按 `Ctrl-C` 只清空当前行；turn 运行或等待审批时按 `Ctrl-C` 会发送
`InterruptTurn`。中断后的 pending turn 可以执行 `/retry` 继续，或用 `/abort` 丢弃。
模型调用失败后同样可以执行 `/retry` 或 `/abort`。
交互 stdin/stdout 是 TTY 时，CLI 会显式启用完整 terminal layout；即使宿主错误地报告
`TERM=dumb`，slash menu 也不会退化为纯文本 `input()`。

`/context` 会展开当前 request 的分类账单：`System prompt`、`Tool definitions`、
`Project rules`、`Conversation summary`、`Conversation` 和 `Protocol overhead`。它还会显示完整 context limit、
输入预算、输出预留、最近一次 provider input usage，以及 active/summarized message 数量。没有
注入 request 的 MCP 或 subagent 不会为了界面效果显示成虚构分类；未加载规则时 `Project rules` 为零。
`Skill catalog` 和 `Loaded skills` 分别统计实际发送的目录描述与正文指导，未加载时为零，不重复计入 Conversation。
当前 Goal 会以结构化 JSON 追加到 system instructions，因此计入 `System prompt`，不会另造一个
无法与实际请求对齐的 token 类别。

### 项目规则

每个新 turn 只读取 `<workspace>/AGENTS.md`，不向父目录搜索，也不递归加载子目录或个人规则。
本仓库的 `AGENTS.md` 提供了测试命令和现有架构边界。规则文件必须是 UTF-8 普通文件，最多 32 KiB；
拒绝符号链接（包括指向 workspace 内部的链接）。文件缺失或为空不影响运行；读取失败、编码错误、
超大文件会明确报错，不调用模型，也不静默截断规则。当前安全文件读取使用 macOS/Linux 的 POSIX 语义。

调用链是 `AgentLoop.run_turn -> load_project_rules -> UserMessage.project_rules -> turn.started checkpoint
-> ContextManager.prepare -> ModelRequest -> provider`。正文、状态和哈希随用户消息写入现有 SQLite
会话记录，提交完成才允许调用模型；不新增数据库表或改动 provider API。每个 turn 单独保留快照，
增加的存储量最多约 32 KiB 正文/turn；将来会话规模需要时再做内容去重，不引入第二套真相源。

重试、续跑和显式崩溃恢复使用原快照；下一次新 turn 才重新读文件。旧会话没有规则快照时显示
“尚无规则快照”，不会用今天的文件伪造历史。`/abort` 沿用现有语义：删除该 pending turn 的消息及其
规则正文快照，已记录的来源哈希事件仍保留。若规则加载失败，修正文件后需放弃该 turn，再发起新 turn。

ContextManager 将当前快照渲染为独立的 user-role 项目指导，放在历史消息前，不提升为 system policy；
规则不替代显式用户要求或执行权限。普通消息发给 provider 前移除快照元数据，避免把旧规则再次发送。
规则正文不会被历史摘要替代，预算超限仍明确失败。`Project rules` 使用与其他分类相同的估算方法，
包含指导消息包装，不是厂商 tokenizer 的精确用量，也不会与 Conversation 重复计数。

Web 右侧显示最近 turn 的来源、作用范围、状态及完整 SHA-256；CLI 使用 `/rules` 和 `/context`。
`turn.started` 事件与 trajectory 携带来源清单，`model_request.context` 携带实际规则版本和预算，
事件不重复携带正文。回归测试运行 `.venv/bin/python -m unittest discover -s tests -p test_rules.py`。
项目规则不承担 Skill 选择或加载；远程规则、自动脚本执行和规则热替换仍未实现。

### Skills：发现、选择与加载

Skills 是按需加载的任务指导，不是新的 mode、agent loop 或执行权限。provider 不需要知道
Skill 是什么，只接收 harness 组装好的普通消息和 `load_skill` 工具定义。

CLI `/skills` 和 Web inspector 共用 `discover_skills()`；Web 的只读 `skills.list` 不需要已有会话。
目录刷新只读元数据；真正的新 turn 才冻结目录并将允许自动选择的名称、描述加入模型上下文。
默认发现范围按优先级排列，同名项保留首项，其余项明确显示被哪个绝对路径覆盖：

1. workspace 及其父级，从近到远，读取 `.agents/skills`、`.claude/skills`、`.codex/skills`、
   `.opencode/skills`、`.cursor/skills`，按此顺序；父级扫描在 home 或文件系统根目录之前停止。
2. 配置 `skills.paths` 中明确指定的额外 Skill 根目录，按配置顺序。
3. home 下的上述目录，以及 `$CODEX_HOME/skills`、其 `.system` 子目录和
   `$XDG_CONFIG_HOME/opencode/skills`；环境变量未设置时使用 `~/.codex` 和 `~/.config`。

每个根目录只扫描直接的 `<name>/SKILL.md`，不递归整盘、不进入其他项目，不默认加入插件缓存或
历史版本。命名空间/插件集合需要配置到实际的 skills 根目录；缺失 `SKILL.md` 会显示诊断。
这不是“整台电脑所有 Skill 均兼容”的承诺。相同路径会去重，个人文件不会被复制到项目或修改。

发现配置位于现有 `config.json`，示例见 `docs/config.example.json`：

```json
{"skills": {"discover_parents": true, "discover_personal": true, "paths": []}}
```

`paths` 最多 32 项，只接受绝对路径或 `~` 路径。修改配置后重启；开关影响新 turn 的发现，不是
撤销旧快照的权限机制。嵌入式 `AgentLoop`/`AppServer` 默认隔离共享目录，CLI 启动时显式传入上述配置，
所以离线测试不依赖或读取开发者的个人 Skills。AGENTS.md 仍然只读 workspace 根文件，不随 Skills 扩大范围。

最小格式沿用 [Agent Skills 的 YAML frontmatter](https://agentskills.io/specification)：

```markdown
---
name: test-review
description: Review changed tests for missing edge cases and assertion quality.
---
Read the changed tests and compare their assertions with the intended behavior.
```

当前支持的命名子集是 1-64 个 ASCII 小写字母、数字和单个连字符，且必须与目录名一致。
`description` 必须是 1-1024 字符的非空字符串，支持 YAML 折叠/多行描述，拒绝终端控制字符。
采用固定版本 `PyYAML==6.0.3` 的 SafeLoader，额外拒绝重复键、anchor/alias 与过深/过复杂结构。
另外尊重布尔字段 `disable-model-invocation` 和 `user-invocable`：前者为 true 时不向模型列出目录项，
也拒绝模型加载；后者为 false 时禁止手动选择。它们参考 [Claude 的调用控制](https://code.claude.com/docs/en/skills)。
其他字段提示忽略，`allowed-tools` 不授予权限，`context: fork` 不创建 subagent。动态命令、参数替换、
hooks、引用资源和脚本执行均未实现；跨产品目录兼容不代表完整运行时兼容。

扫描使用 macOS/Linux 目录句柄逐层打开路径，拒绝任意层级的符号链接和非普通 `SKILL.md` 文件。
frontmatter 含分隔符最多 8 KiB，每个目录最多 128 个直接条目，合并后最多 128 个有效唯一名称；
数量超限明确报错，不静默截取。隐藏目录不递归，Codex 的 `.system` 是显式添加的独立来源。
普通非目录条目不作为 Skill；单个 Skill 失败只排除该项并返回路径和诊断，不阻塞聊天或其他有效项。
YAML 最多 16 层、1024 个解析事件；解析器异常不回显原始文件内容。

目录保留绝对来源路径、来源作用域及 `frontmatter_sha256`，不是正文哈希或安全认证。
首次加载才验证完整文件为 UTF-8、正文非空、整体不超过 64 KiB，并记录整个文件的 SHA-256、大小及
`manual`/`model` 选择原因。每个 turn 最多加载 8 项；工具加载超过当前上下文预算会失败且不保留正文。
工作流是否适合任务、是否依赖当前产品没有的工具，不由格式校验保证。

调用流程：

```text
CLI /skills 选择 / Web 勾选 -> StartTurn.skills（仅下一轮）
  -> AgentLoop.run_turn
  -> discover_skills -> TurnSkills.catalog（元数据快照）
  -> 手动选择的正文先加载 -> turn.started checkpoint
  -> ContextManager.prepare -> ModelRequest -> provider
  -> 模型按描述调用 load_skill(name)
  -> tool.started checkpoint -> 安全读取 -> TurnSkills.loaded
  -> 正文进入 tool result -> tool.finished checkpoint（保存结果、正文快照与来源）
  -> 下一次 ContextManager.prepare 生成本轮请求视图 -> 模型继续工作
```

目录仍是 user-role 指导；手动选择的正文在第一次模型请求前作为独立 user-role 指导加入历史前方。
模型自动选择的正文则由 `load_skill` 的 tool result 返回，带 `tool_call_id`、来源清单和
`body_included=true`，不再另放一份 user-role 正文。二者都不提升成 system policy，也不授予权限。
重复加载返回确认与来源，`body_included=false`；手动选中后模型又请求同一 Skill 也只返回确认，
保留首次选择的 `reason=manual`。同一请求中每个 Skill 的正文最多出现一份，不影响调用与结果配对。
`ContextManager` 分别计入 `Skill catalog` 与 `Loaded skills`；后者包含手动指导和携带正文的工具消息，
不再重复计入 Conversation，沿用估算值而非厂商精确 tokenizer。预算预检包含完整工具结果与协议开销。
模型自动选择依赖描述与提示，不使用关键字硬匹配、embedding 或 RAG，不保证每次都会选择正确 Skill。

目录与正文快照随当前 UserMessage 写入 SQLite；provider 只收到剥离 harness 元数据后的普通消息。
手动加载在首个模型请求前持久化，模型加载在下一次请求前持久化；写盘失败不能继续调用模型。
重试、续跑、显式恢复使用原目录和已加载正文，历史压缩不会替换当前正文；尚未加载的正文是在第一次加载时
取得版本，不假装它已提前冻结。frontmatter 在 turn 中改变会拒绝新加载，要求新建 turn 刷新目录。
下一条用户任务重新发现目录、不沿用上一 turn 的激活状态。ContextManager 按当前 turn 从快照生成请求
视图：本轮自动正文只放在第一个匹配来源的成功工具结果中；旧 turn 的 Skill 工具结果替换为过期提示，
保留 call ID 和来源，不修改持久历史。摘要只记录 Skill 名称、来源与过期状态，不复制正文。
这管理的是加载器注入的正文，不会删除模型已经写进回答的内容，也不会清除其他读取工具的结果。

`turn.started` 和 `model_request.context.skills` 仍只记录来源清单；自动加载的工具完成事件和 trace
包含实际返回正文，以便回放。持久历史同时保留加载快照和工具结果；去重针对模型请求，不是存储去重。
CLI `/skills` 和 Web“最近 Turn · 已加载”展示选择原因、来源、完整文件哈希；Web 刷新/恢复后可回看。
手动选择只驻留当前客户端，发送成功后清空；切换会话或刷新页面不保存未发送的选择。目录 RPC 失败不阻塞聊天。

例如项目里有 `test-review`，描述为“检查测试覆盖、边界条件和断言质量”，用户任务相同：
“检查 tests/test_cart.py 有没有遗漏数量为 0 或负数的情况，不修改文件。”

- 自动：直接发送任务，不勾选 Skill。第一请求只有目录；模型认为相关才发出 `load_skill`，第二请求
  通过工具结果看到正文。模型也可能不选择它。
- 手动：先在 Web 勾选 `test-review`，或在 CLI 输入 `/skills test-review`，再发送相同任务。
  `StartTurn.skills` 明确传入名称，Harness 提前读取正文，第一请求就有指导，不需要模型先请求加载。
- 手动指“用户决定选哪个”，不是用户亲自读文件；两种入口都由 Harness 读取。仅在自然语言中提到
  Skill 名称不会自动变成结构化手动选择，仍由模型决定调用。
- 一个 turn 可以有多次模型请求和工具调用；正文在整轮内保留，下一条用户消息才结束其激活作用域。

定向验证：`.venv/bin/python -m unittest discover -s tests -p 'test_skill*.py'`。
离线浏览器验收覆盖手动选择、模型工具正文、来源恢复、下一轮过期、纯文本渲染和手机布局，不调用真实模型。

### 流式输出

默认启用流式输出；`--no-stream` 可以只在本轮结束时显示完整答案。thinking 默认仍会发给
DeepSeek，但 CLI 只显示 `thinking...` 状态；使用 `--show-thinking` 才会流式打印
`reasoning_content`。context 上限和输出预留可以显式覆盖：

```bash
.venv/bin/python cli.py chat \
  --context-window-tokens 1000000 \
  --max-output-tokens 64000 \
  --show-thinking
```

默认 session 目录是：

```text
<workspace>/.my-agent/sessions/
  agent.sqlite3
  <session_id>/
    trace.jsonl
    trajectory.json
<workspace>/.my-agent/history
```

可以用 `--sessions-dir` 把 session 放到 workspace 之外。`list_files` 默认会忽略
`.my-agent`，避免 agent 把自己的运行记录当成待诊断源码。

如果所选 provider 没有可用 API key，CLI 会直接报错，不会假装完成诊断。
`trace.jsonl` 还会记录 provider retry、context compaction、pending turn 恢复和错误，后续
可以用来做失败分析、eval 或训练数据整理。

## 模型目录与推理强度

默认使用 `deepseek/deepseek-flash`。旧会话里未单独配置的官方 `deepseek-v4-flash` 会解析到
新 ID。DeepSeek 使用 Chat Completions，OpenAI 使用 Responses。主聊与侧聊各自保存模型和档位；
有 running/pending turn 时不能切换。`session.create` 和 `model.switch` 可同时传入
`model_ref` 与 `reasoning_effort`。切换模型时采用目标模型的默认档位。

- Web 启动、回到前台以及页面可见时每 6 小时检查一次；模型菜单上的刷新按钮可手动检查。
  交互 CLI 打开 `/model` 或 `/effort` 时按需检查。无客户端时不轮询。
- `model.list` 无参数时只读本地快照；`refresh: "due"` 在过期时查询，`refresh: "force"`
  手动刷新（5 秒内合并）。同一服务共享内存缓存。失败保留最近成功结果，5 分钟后可再次按需检查。
- 只向已配 Key 的官方端点发送 `GET /models`，不跟随重定向，不发送会话内容。
  自定义端点只使用本地配置。目录同步不修改配置文件、不切换当前模型、不提高本地输出预算。
- [DeepSeek 目录](https://api-docs.deepseek.com/zh-cn/api/list-models/)可返回展示名、容量、输入类型和档位；
  带完整文本、推理及容量信息的新 DeepSeek 模型可供选择。图文指模型能力，不代表此客户端支持上传图片。
  [OpenAI 目录](https://developers.openai.com/api/reference/resources/models/methods/list)主要返回 ID；
  只展示已配置的模型和目录列出的已适配 Responses 型号（如 GPT-6.3 Astra）。列出不代表生成请求已验证。
- 菜单区分请求模型和当前会话最近一次收到的响应 `model` 字段。若厂商只给出别名，不能据此确认底层构建号。
  带日期的「官方记录」来自 [DeepSeek 模型说明](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)，
  是随代码附带的参考值，不是实测版本。旧会话没有该字段时，等下一次回答再显示。

DeepSeek 默认开启 thinking，`--reasoning-effort` 支持 `none`（关闭）、`low`、`high`（默认）、`max`。
也可以设置 `providers.deepseek.options.reasoning_effort` 或用 `--thinking disabled` 关闭。
档位调整推理投入，不是对模型智力的评分。
开启 thinking 且发生 tool calls 时，agent 会把
`reasoning_content` 保存在内部 `AssistantMessage` 中，并在后续 API 请求里回传。
OpenAI reasoning 默认使用配置中的 `medium` effort 和 `auto` summary，也可以用
`--reasoning-effort` 覆盖。Responses API 返回的原生 output items 会作为 opaque
`provider_data` 保存，以便 reasoning model 在 tool result 后继续调用；harness 不解析这些字段。

## Runtime Layers

代码按这几个边界拆分：

- `cli.py`：解析 `ask/chat/resume/serve/ui`，控制 REPL 或组装 AppServer transport，不参与 agent 决策
- `terminal.py`：封装 command completion、context UI、history 和 typed event 流式渲染，不参与 agent 决策
- `protocol.py`：定义 transport-neutral command/event 类型、V2 turn/item 生命周期、序号和 JSON 编解码
- `rpc.py`：定义同步 request/response envelope、`request_id` 和结构化 RPC error
- `event_store.py`：按 session 追加 durable typed events，校验单调 sequence，并按 cursor 重放
- `event_broker.py`：管理 per-client subscription、session filter、fan-out 和空闲过期
- `server_instance.py`：对 session 存储根目录持有跨进程 AppServer lease，并记录实例诊断元数据
- `projection.py`：把 typed events 物化为可供 UI 刷新恢复的 `session -> turn -> item` 视图
- `service.py`：按 session 路由命令，编排 model/mode/plan/abort 状态转换，保存 session，并把内部
  runtime event 提升为客户端协议事件
- `app_server.py`：管理多 session runtime 生命周期、catalog，并把 RPC 翻译为 typed command
- `transport.py`：实现 multiplexed JSONL stdio transport，区分 control/response/event channel
- `web_server.py`：实现 loopback HTTP RPC、event long-poll、随机 token 和静态 UI 资源服务
- `web/`：浏览器端 session/context 投影与 typed event 渲染，不包含 agent 决策
- `runtime.py`：单 session 执行器；在 worker 中驱动一个 turn，并发布内部 `RuntimeEvent`
- `control.py`：定义 cancellation、permission request 和 approval decision 契约
- `session.py`：序列化统一 `Message`、context 状态和可重试的 `PendingTurn`
- `config.py`：合并内置模型目录、用户 provider 配置和独立凭据，并解析 `provider/model`
- `model_catalog.py`：查询官方模型元数据、合并本地配置和目录快照、区分能力来源
- `context.py`：估算 token、保留 active turn，并摘要压缩较老的 completed turns
- `goals.py`：校验单一当前 Goal 的完整快照、派生状态，并生成模型可读的结构化 context
- `modes.py`：定义 collaboration mode 的 system instructions、tool allowlist 和 plan completion protocol
- `agent_loop.py`：维护 model -> tool -> observation -> model 循环，并发出统一 `AgentEvent`
- `provider.py`：定义厂商无关的 request、typed event、ordered output、usage、metadata、
  capability 和 classified error
- `model_invoker.py`：位于 harness 内，负责 retry/backoff、cancellation 和 provider stream
  contract 检查
- `providers/deepseek.py`：只执行一次 DeepSeek API attempt，转换 Chat Completions payload、
  解析 SSE，并把原生响应或错误提升为统一协议
- `providers/openai.py`：只执行一次 OpenAI Responses API attempt，解析语义化 SSE、function call、
  reasoning summary、usage 和 continuation items
- `providers/factory.py`：把 CLI provider 配置绑定为一个具体 adapter；它不是运行时全局插件注册表
- `tools.py`：定义 tool schema、registry、执行入口和统一 `ToolResult`
- `execution.py`：在清理后的环境中管理子进程、输出捕获、timeout 和 process group
- `sandbox.py`：把 sandbox policy 映射为平台 execution backend；当前实现 macOS Seatbelt
- `patches.py`：解析并提交单文件 patch，不依赖 shell 命令
- `workspace.py` / `permissions.py`：限制路径范围、受保护目录和命令形态
- `trace.py` / `trajectory.py`：分别保存 raw event log 和规范化 trajectory

一次 turn 的调用顺序是：

```text
CLI or AppServer loads SessionState
  -> resolves the persisted collaboration mode
     -> builds a mode-specific ToolRegistry and system prompt
  -> local CLI sends StartTurnCommand directly
     or remote client sends turn.start RPC to AppServer
        -> AppServer validates params and creates StartTurnCommand
  -> AgentService routes the command to the registered session
     -> translates it into the internal StartTurn command
  -> AgentRuntime starts one worker and publishes lifecycle events
  -> AgentLoop appends UserMessage
  -> PendingTurn records the stable turn_id, step, and completed tool calls
  -> current Goal is appended to the mode instructions when present
  -> ContextManager estimates the next request
     -> if needed, summarize old completed turns and keep recent raw messages
  -> AgentLoop creates one provider-neutral ModelRequest
  -> ModelInvoker applies harness retry/cancellation policy
  -> selected ProviderAdapter performs one API attempt and maps its wire protocol
  -> typed ModelEvent deltas become internal AgentEvent / RuntimeEvent
  -> AgentService converts them to versioned, sequenced turn/item protocol events
     -> SessionProjection applies every live event by stable turn_id/item_id
     -> EventStore appends durable terminal facts such as ItemCompletedEvent
     -> EventBroker fans every live event out to matching client subscriptions
  -> CLI or remote client renders ItemStarted/Delta/Completed/Failed lifecycle events
  -> ModelCompleted contains ordered text/reasoning/tool-call output plus usage/metadata
  -> AgentLoop either accepts a final answer
     -> in Plan mode, a complete proposed_plan block becomes persisted ProposedPlan state
     or asks ToolRegistry to validate and describe every tool call
  -> write/exec action becomes PermissionRequest
     -> client receives ApprovalRequestedEvent
     -> local CLI sends ResolveApprovalCommand
        or remote client sends approval.resolve RPC
     -> the same suspended tool call resumes; the model is not called again first
  -> approved call executes; denied call becomes a failed ToolResult
     -> exec_command applies the persisted sandbox policy before spawning the process
     -> update_goal validates and replaces the persisted Goal snapshot without approval
  -> ToolResult becomes ToolResultMessage
     -> goal changes also publish durable goal.updated events for every client projection
  -> next model request sees the new observation
  -> after edits, git_diff exposes the actual working-tree delta
  -> exec_command runs the narrowest allowlisted validation
  -> AgentService saves messages, trace, and trajectory after the terminal event

Plan approval is a separate transition:

proposed plan -> action selector -> ExecutePlanCommand -> AgentService
                              -> approve -> Build -> StartTurn(approved_plan_id)
                              \-> Revise -> revising -> new proposed plan
                              \-> Esc -> keep proposed for /approve
Build execution -> final answer: completed
                -> step budget: waiting_user -> continue next batch / abort
                -> abort/length: proposed again
```

`AppServer` 是 UI/transport 的 control-plane 边界；`AgentService` 是 session runtime 与 harness 的
应用边界。`StartTurnCommand`、
`InterruptTurnCommand`、`ResolveApprovalCommand`、`SwitchModelCommand`、`SwitchModeCommand`、
`SwitchPermissionProfileCommand`、`SwitchSandboxCommand`、`ClearGoalCommand`、
`ExecutePlanCommand`、`RevisePlanCommand` 和 `AbortTurnCommand` 都只包含可序列化字段。输出不再是
`kind: str + data: dict`，而是 `ItemStartedEvent`、`ItemDeltaEvent`、`ItemCompletedEvent`、
`TurnContinuationRequiredEvent`、
`ApprovalRequestedEvent`、`GoalUpdatedEvent`、`GoalClearedEvent`、`TurnCompletedEvent` 等具体
dataclass；每个事件包含协议版本、event ID、
session ID、可选 turn ID、单 session 递增序号、durable 标记和显式状态，并可转换为 JSON object。

`AgentRuntime` 降为 service 内部的单 session 执行器，状态机仍使用 `idle`、`running_model`、
`waiting_approval`、`running_tool`、`completed`、`failed`、`interrupted`。`ask/chat/resume` 仍在进程
内调用 service；`serve` 用一个 AppServer 持有多个 runtime。后续 WebSocket adapter 只需解码 RPC、
调用 `AppServer.handle()` 并编码 response/event，不需要复制 session lifecycle、plan approval 或
mode switching。`AgentLoop` 不读取 stdin，也不知道 prompt_toolkit、AppServer、event store 或
transport。

Context token 数量是估算，不是 provider tokenizer 的精确计数。超过输入预算的 85% 时，
harness 划定已完成的历史，向**当前模型**发送不带工具的独立摘要请求，不进入 agent loop。
输入是上一份摘要和新增历史；不重发旧 reasoning、原生 provider 数据或过期 Skill 正文。
手动 `/compact` 走相同路径，但不必等到阈值，可附加最多 1000 字符的重点。它不重新读取已经
被前一份摘要概括的历史。无新历史时不调用 API；待处理的计划不因压缩而失去原文。

摘要有真实的模型延迟和 token 开销：通常一份请求，超过输入预算则分片滚动合并，每次压缩最多
4 个分片（传输重试另计）。只接受完整结束、非空、不含工具调用、长度受控且能缩小上下文的结果。
模型请求使用现有 DeepSeek / OpenAI adapter，不依赖 OpenAI 专属的 `/responses/compact`。
摘要是普通历史数据，不放进 system prompt，也不充当审批或执行回执。SQLite 保留原始消息；
检查点写入后才使用新摘要。中断前已经发送的摘要请求可能计费，恢复后未提交的摘要可能重新生成。
单个未完成 turn 不参与语义摘要，仍使用[工具输出回读检查点](docs/tool-output.md)；70% 是压缩目标而非硬门槛。

`ModelInvoker` 只会在尚未向终端输出任何 text、reasoning 或 tool-call delta 时自动重试
adapter 标记为 retryable 的错误。provider adapter 本身从不循环重试，只分类并返回错误。
流中途失败时自动重放可能造成重复输出，所以 harness 保留 `PendingTurn`，由用户
执行 `/retry` 从同一个 model step 恢复。已经成功执行的 tool call ID 会被记住，不会在恢复时
再次执行。中断检查发生在 request、SSE chunk、重试等待和工具执行边界；Python `urllib`
正在等待网络读取时无法立即强制关闭底层 socket，因此模型中断最坏仍可能等到当前 I/O 返回
或请求 timeout。子进程中断会直接终止整个 process group。

`exec_command` 的 allowlist 是 harness policy，macOS Seatbelt 是独立的 execution boundary。
前者决定“哪类命令可被提出”，permission profile 决定“是否询问用户”，后者限制获准进程的实际
写入和网络能力。当前 `workspace-write` 仍允许读取宿主可读文件，因此不是秘密隔离；也尚未限制
CPU、内存、进程数或总运行时。开放任意 shell、包安装、外部 MCP 或无人值守 subagent 前仍需
更完整的跨平台 sandbox 与资源治理。

`final_answer` 仍然是 harness 的判断：当规范化后的 `ModelResponse.tool_calls` 为空时，这次 turn
完成。Plan mode 在这个分支上进一步检查 completion protocol，区分普通回答与 `proposed_plan`；
provider API 层不判断任务或计划是否完成。turn 完成不代表整个 session 结束，是否继续下一轮由
CLI REPL 决定。

## Adding a Provider

当前真正实现并测试的 adapter 是 DeepSeek Chat Completions 和 OpenAI Responses。统一协议已经
把接入新厂商所需的改动限制在 provider 边界内，但不能把这一点表述为“已经兼容所有模型 API”。
新增 Anthropic、Gemini 或 OpenAI-compatible endpoint 时，按下面顺序扩展：

1. 实现一个 `ProviderAdapter`，提供不可变的 `ModelProfile` 和 `stream_once()`；每次调用只发起
   一次厂商请求，不在 adapter 内做 retry、tool execution、context compaction 或权限判断。
2. 把统一 `ModelRequest` 降低为厂商 payload；把厂商 stream 提升为 `TextDelta`、
   `ReasoningDelta`、`ToolCallDelta` 和唯一的 `ModelCompleted`。
3. 把厂商输出保存在有序 `ModelOutputItem` 中，将 stop reason、usage 和 error 映射到统一类型；
   response ID、实际模型 ID、request ID 和少量诊断字段放入 `ModelMetadata`。
4. 在 `providers/factory.py` 添加显式构造分支和该 adapter 的配置校验，然后增加相同的 contract
   tests：message/tool 转换、fragmented tool arguments、usage、错误分类、stream 终止和 retry 边界。

`AgentLoop` 只依赖 `ModelInvoker`，因此一个合格的新 adapter 不应要求修改 loop、session、
tool registry、approval 或 trajectory 的控制逻辑。若新厂商需要图像输入、prompt caching、
structured output 等当前统一 request 尚未表达的能力，应先扩展 canonical protocol 和 capability，
再在各 adapter 中显式支持或拒绝，不能把厂商私有字段直接传进 harness。

## Test

任务级回归与 Web 验收见 [docs/task-regressions.md](docs/task-regressions.md)。脚本模型测试不代表真实模型完成率。

```bash
PYTHONPATH=. .venv/bin/python -m unittest discover -s tests
```

## Development Log

项目从最小只读 loop、DeepSeek adapter、thinking/tool use、canonical trajectory，
逐步演进到 session-aware runtime 和受控文件编辑。完整里程碑和设计决策见
[docs/development-log.md](docs/development-log.md)。

## Persistence and Recovery

Web 主聊和侧聊按会话分别恢复输入文字、光标或选区、输入框和消息区的滚动位置。停在底部时跟随新消息，
上翻后保持阅读位置。浏览器或服务重启后，重新打开对应会话即可恢复；尚未发送过的主聊点「新建」找回，
侧聊点原文旁或右侧「侧聊」里的「未发送草稿」找回。每个工作区只有一份未创建会话的新主聊草稿，
未创建会话的侧聊按主聊和原文选区区分。

未发送文字只保存在当前浏览器配置的 `localStorage`（明文），按站点（含端口）和工作区隔离。
换浏览器、换端口或清除站点数据后无法从服务端找回。浏览器禁用存储时，仅在当前页面内暂存并提示。
未发送内容不进入模型上下文、会话记录或轨迹。清空输入框或 `turn.start` 成功会移除相应草稿；
启动失败时可继续编辑。首次发送才创建 session，首条消息提供默认标题，手动命名优先。

## Verification Evidence

Web inspector 和 CLI `/verification` 使用同一份从 SQLite tool attempts 派生的视图，RPC 为
`verification.read`（`session_id`，可选 `turn_id`）。旧 session 无工具账本时不补造验证证据。

- `checks_passed` 只表示记录中相应命令成功退出，不代表测试覆盖充分或任务验收。
- `stale` 表示本 turn 记录到检查之后再次成功 apply_patch；相同命令和 cwd 重跑可以更新对应状态。
- `unknown` 保留缺失结果、超时、中断的不确定性；拒绝或未启动的命令不算通过。
- 新鲜度只基于本 turn 的串行 patch 顺序，不追踪外部编辑、其他 session 或命令内部的文件修改。
- 显示的时间是工具检查点记录时间。旧账本没有时间就保持未知；没有自动执行、强制门禁或无限重试。

## Storage

运行状态与持久事件现在存放在 sessions root 的 `agent.sqlite3` 中，采用短事务和
`synchronous=FULL`；消息与 session 元数据作为同一快照提交，revision 防止旧快照覆盖新状态。
SQLite 使用默认 rollback journal，当前不引入 WAL 或网络文件系统部署。

旧版 JSON 会话需要先停止使用该 sessions root 的服务，然后显式迁移：

```bash
.venv/bin/python cli.py migrate --sessions-dir .my-agent/sessions
```

迁移会保留原文件、创建带 SHA-256 manifest 的 `.legacy-backup-*`，在暂存数据库完成校验后才
切换。损坏记录或消息数量不一致会中止，不会静默丢弃。不要把这些包含对话内容的文件提交到 Git。

运行线程在关键事件等待持久化确认：状态、对应事件和工具 attempt 在同一事务提交，之后才向
客户端发布并继续执行。文字增量仍是 live-only；事件序号按块预留，允许间隙但重启后不会重用。
存储失败会停止启动后续工具，该运行实例只能关闭并重新恢复；退出时不会把失败检查点重新保存。

未正常结束的进程会留下 `recovery_required`，不会自动续跑。CLI `/recover` 或 RPC `turn.recover`
表示用户检查工作区后确认恢复；普通 `/retry` / `turn.retry` 不绕过这个确认。工具已经开始但结果
未提交时标记为 `unknown`，不会重放原调用。恢复会补齐未知/未执行 observation，交回模型检查现状。
这不是任意外部工具的 exactly-once 保证，也不恢复旧进程或 allow-session 权限。

Web 会展示待确认的工具名称、call ID 和参数；只有勾选已检查工作区，才能点击“确认恢复”。
运行中的服务发生存储故障时，界面会禁用继续执行，要求修复存储并重启。
`unknown` 不表示工具失败，不能据此再次执行付款、部署、文件修改等不可重复操作。
恢复仍允许模型根据观察重新规划；这不能阻止模型主动提出语义相同的新调用，需继续依赖权限审批。

`turn.start` / `turn.recover` 在首个检查点提交后才返回接受成功。投影读取不会看见未提交的修改。
同一 sessions root 同时只允许一个 CLI 或 AppServer 写入；多个 Web 页面连接同一 AppServer 不受影响。
数据库文件权限为 `0600`，但不是加密存储；本轮不提供自动备份轮换、远程多节点写入或磁盘损坏修复。

有副作用的 RPC 以 `request_id` 去重：相同 ID 和参数返回原响应，不重复 dispatch；相同 ID 换参数
返回 `idempotency_conflict`。已登记但响应未保存的请求返回 `request_outcome_unknown`，需要查询会话
确认，不能换一个 ID 盲目重发。记录只保存参数摘要，不保存原始 API Key。客户端应区分“重发同一
请求”和“用户主动发起新的操作”；不同 request ID 不会被合并。
Web 遇到网络异常时，针对服务端声明支持去重的写操作，只额外重发一次相同 ID 的请求。
`request_outcome_unknown` 不会自动换新 ID 重试；请先查询会话实际状态。

## Export Trajectory

```bash
WORKSPACE=/path/to/repo
SESSION_ID=20260803-120000-abcdef
PYTHONPATH=. python3 scripts/export_trajectory.py \
  --trace "$WORKSPACE/.my-agent/sessions/$SESSION_ID/trace.jsonl" \
  --output "$WORKSPACE/.my-agent/sessions/$SESSION_ID/trajectory.json"
```

`trace.jsonl` 是原始事件流；导出的 `trajectory.json` 使用 `my-agent.trajectory.v8`，先按 turn
分组，再按 step 分组，避免不同 turn 中相同 step 编号发生碰撞。每轮结束后会自动刷新
`trajectory.json`，手动导出主要用于重新生成或校验现有 session trajectory。turn 和 session 级的
`goal_events`、`goal_updates` / `goal_clears` metrics，以及 approval、interruption、plan、
continuation 和 context 字段继续保留。

v8 在每个 turn 下增加 `execution_summary`，只从已有 `tool_result` 派生，不新增运行时状态：

- `changed_files`：成功 `apply_patch` 报告的文件路径，按首次出现顺序去重；包括后来被再次修改或
  删除的路径，不代表最终净 diff，也不追踪命令、用户或外部进程的文件修改。
- `evidence`：成功 patch 和所有具有结果的 `exec_command` 请求，按 trace 中结果事件的顺序排列。
  每条保留 `tool_name`、`call_id`、`step`、`ts`，不按时间戳重排或合并重试。
- patch 条目保留 `operation`、`changed_files`；命令条目区分 `requested_argv` / `requested_cwd`
  与工具返回的 `normalized_argv` / `cwd`，并保留 `category`、`status`、`ok`、`exit_code`、
  `timed_out`、`interrupted`、`duration_ms`、`truncated`。缺失结果字段为 `null`，缺失 status 为
  `unknown`；`requested_cwd` 未指定时按工具默认值 `.` 展示。
- `denied`、`invalid_request`、`repeated_call`、`spawn_error` 等结果仍作为请求记录保留，不算已执行。
  `interrupted` 可能发生在进程启动之前，不能仅凭状态判断命令已运行。
- 摘要不复制 stdout/stderr，可通过对应 turn、step 和 `call_id` 回查原始 observation。
  它不从模型文字、Goal completed、批准记录或只有 `tool_call` 的提议生成执行证据。

`success` 仅表示命令进程报告成功，不证明测试覆盖了修改、整个任务正确或 Goal 已验证完成。
本轮不增加验证过期判定、自动测试或完成门禁，也不改变 agent loop 的停止逻辑。
