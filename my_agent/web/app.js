"use strict";

const bootstrap = window.__MY_AGENT__;
const sideClient = location.pathname === "/side";
const sideParams = new URLSearchParams(location.search);
const sideParent = sideClient ? sideParams.get("parent") : null;
let sourceAnchor = sideClient && sideParams.has("message_index") ? Object.fromEntries(
  ["message_index", "start", "length"].map(key => [key, Number(sideParams.get(key))])
) : null;
document.body.classList.toggle("side-client", sideClient);
let forkBoundary = null;
let dockParent = null;
let dockAnchor = null;
let dockSession = null;
let sourceQuote = "";
const sourceTexts = new WeakMap();
// Each rendered text node points back to its exact UTF-16 position in the source.
const sourceOffsets = new WeakMap();

const elements = {
  body: document.body,
  workspacePath: document.querySelector("#workspace-path"),
  sessionList: document.querySelector("#session-list"),
  sessionTitle: document.querySelector("#session-title"),
  sessionTitleText: document.querySelector("#session-title-text"),
  sessionRenameForm: document.querySelector("#session-rename-form"),
  sessionTitleInput: document.querySelector("#session-title-input"),
  sessionRenameCancel: document.querySelector("#session-rename-cancel"),
  sessionRenameSave: document.querySelector("#session-rename-save"),
  sessionContextMenu: document.querySelector("#session-context-menu"),
  sessionMenuRename: document.querySelector("#session-menu-rename"),
  connectionStatus: document.querySelector("#connection-status"),
  conversation: document.querySelector("#conversation"),
  emptyState: document.querySelector("#empty-state"),
  newSession: document.querySelector("#new-session"),
  sidebarToggle: document.querySelector("#sidebar-toggle"),
  inspectorToggle: document.querySelector("#inspector-toggle"),
  inspectorClose: document.querySelector("#inspector-close"),
  sideToggle: document.querySelector("#side-toggle"),
  dockContext: document.querySelector("#dock-context"),
  dockChat: document.querySelector("#dock-chat"),
  contextPanel: document.querySelector("#context-panel"),
  sidePanel: document.querySelector("#side-panel"),
  backdrop: document.querySelector("#backdrop"),
  modeSelector: document.querySelector("#mode-selector"),
  sandboxMenuTrigger: document.querySelector("#sandbox-menu-trigger"),
  sandboxMenuValue: document.querySelector("#sandbox-menu-value"),
  sandboxMenu: document.querySelector("#sandbox-menu"),
  modelMenuTrigger: document.querySelector("#model-menu-trigger"),
  modelMenuValue: document.querySelector("#model-menu-value"),
  modelMenu: document.querySelector("#model-menu"),
  modelOptions: document.querySelector("#model-options"),
  modelSource: document.querySelector("#model-source"),
  effortMenuTrigger: document.querySelector("#effort-menu-trigger"),
  effortMenuValue: document.querySelector("#effort-menu-value"),
  effortMenu: document.querySelector("#effort-menu"),
  modelDetails: document.querySelector("#model-details"),
  refreshModels: document.querySelector("#refresh-models"),
  permissionMenuTrigger: document.querySelector("#permission-menu-trigger"),
  permissionMenuValue: document.querySelector("#permission-menu-value"),
  permissionMenu: document.querySelector("#permission-menu"),
  composer: document.querySelector("#composer"),
  manualCompactionStatus: document.querySelector("#manual-compaction-status"),
  manualCompactionLabel: document.querySelector("#manual-compaction-label"),
  cancelCompaction: document.querySelector("#cancel-compaction"),
  promptInput: document.querySelector("#prompt-input"),
  commandMenu: document.querySelector("#command-menu"),
  commandChoices: document.querySelector("#command-choices"),
  sessionStatus: document.querySelector("#session-status"),
  statusValues: document.querySelector("#status-values"),
  sendPrompt: document.querySelector("#send-prompt"),
  stopTurn: document.querySelector("#stop-turn"),
  approvalPanel: document.querySelector("#approval-panel"),
  approvalTitle: document.querySelector("#approval-title"),
  approvalDetails: document.querySelector("#approval-details"),
  planPanel: document.querySelector("#plan-panel"),
  executePlan: document.querySelector("#execute-plan"),
  revisePlan: document.querySelector("#revise-plan"),
  recoveryPanel: document.querySelector("#recovery-panel"),
  recoveryLabel: document.querySelector("#recovery-label"),
  recoveryTitle: document.querySelector("#recovery-title"),
  recoveryError: document.querySelector("#recovery-error"),
  recoveryAttempts: document.querySelector("#recovery-attempts"),
  recoveryConfirmation: document.querySelector("#recovery-confirmation"),
  recoveryConfirmed: document.querySelector("#recovery-confirmed"),
  retryTurn: document.querySelector("#retry-turn"),
  abortTurn: document.querySelector("#abort-turn"),
  credentialPanel: document.querySelector("#credential-panel"),
  credentialTitle: document.querySelector("#credential-title"),
  credentialError: document.querySelector("#credential-error"),
  credentialPath: document.querySelector("#credential-path"),
  credentialKey: document.querySelector("#credential-key"),
  credentialSave: document.querySelector("#credential-save"),
  credentialAbort: document.querySelector("#credential-abort"),
  contextPercent: document.querySelector("#context-percent"),
  contextTokens: document.querySelector("#context-tokens"),
  usageFill: document.querySelector("#usage-fill"),
  contextBreakdown: document.querySelector("#context-breakdown"),
  contextMeta: document.querySelector("#context-meta"),
  historySummary: document.querySelector("#history-summary"),
  historySummaryText: document.querySelector("#history-summary-text"),
  rulesView: document.querySelector("#rules-view"),
  projectMemory: document.querySelector("#project-memory"),
  memoryControls: document.querySelector("#memory-controls"),
  memoryList: document.querySelector("#memory-list"),
  memoryForm: document.querySelector("#memory-form"),
  memoryInput: document.querySelector("#memory-input"),
  skillsView: document.querySelector("#skills-view"),
  refreshSkills: document.querySelector("#refresh-skills"),
  loadedSkills: document.querySelector("#loaded-skills"),
  goalView: document.querySelector("#goal-view"),
  verificationView: document.querySelector("#verification-view"),
  clearGoal: document.querySelector("#clear-goal"),
  permissionGrantList: document.querySelector("#permission-grant-list"),
  clearPermissionGrants: document.querySelector("#clear-permission-grants"),
  activityList: document.querySelector("#activity-list"),
  clearActivity: document.querySelector("#clear-activity"),
  toast: document.querySelector("#toast"),
};

const state = {
  sessions: [],
  models: [],
  discoveryEnabled: false,
  checkingModels: false,
  modes: [],
  permissionProfiles: [],
  sandboxProfiles: [],
  currentGoal: null,
  permissionGrants: [],
  selectedSession: null,
  navigationRevision: 0,
  sending: false,
  draftCreation: null,
  skillCatalog: null,
  selectedSkills: new Set(),
  verificationRequest: 0,
  historySummaryRequest: 0,
  busySessions: new Set(),
  manualCompactions: new Map(),
  pendingCompactionCancels: new Set(),
  attentionSessions: new Set(),
  lastSequence: new Map(),
  liveItems: new Map(),
  itemElements: new Map(),
  activities: [],
  subscriptionID: "",
  pendingApprovals: new Map(),
  credentialRequest: null,
  credentialsPath: "",
  credentialSaving: false,
  sessionMenuSessionID: null,
  renamingSessionID: null,
  reloadingServer: false,
  stopped: false,
};

let toastTimer = null;

// Browser-only state. This module gets the composer and transcript, never a
// session, credential form, service token or RPC client.
function createChatView(workspace, input, box) {
  const prefix = "my-agent:view:v1:" + JSON.stringify(workspace) + ":";
  const drafts = prefix + "draft:";
  const positions = prefix + "scroll:";
  const host = sideClient && window.frameElement ? parent : window;
  const fallback = host.myAgentVolatileViews ??= new Map();
  let warned = false;
  let key = null;
  let readingTop = null; // null follows the newest message, including during streaming.

  function read(name) {
    if (fallback.has(name)) return fallback.get(name);
    try { return JSON.parse(localStorage.getItem(name)); }
    catch { return null; }
  }

  function write(name, value) {
    try {
      if (value === null) localStorage.removeItem(name);
      else localStorage.setItem(name, JSON.stringify(value));
      fallback.delete(name);
    } catch {
      fallback.set(name, value);
      if (!warned) {
        warned = true;
        showToast("浏览器本地存储不可用，草稿和阅读位置仅在当前页面保留");
      }
    }
  }

  function sideDrafts(id) {
    const startKey = drafts + "side:" + id + ":";
    const keys = new Set(fallback.keys());
    try { for (const name of Object.keys(localStorage)) keys.add(name); }
    catch { /* Storage blocked; use this page's drafts. */ }
    const entries = [];
    for (const name of keys) {
      if (!name.startsWith(startKey) || !read(name)?.text) continue;
      const [message_index, start, length] = name.slice(startKey.length).split(":").map(Number);
      if (![message_index, start, length].every(Number.isSafeInteger) || message_index < 0 || start < 0 || length <= 0) continue;
      entries.push({ session_id: null, title: "未发送草稿", fork_anchor: { message_index, start, length } });
    }
    return entries;
  }

  function save(edit = false) {
    if (!key) return;
    const saved = read(drafts + key);
    // A delayed selection or scroll event must not resurrect an earlier draft.
    if (!edit && (!input.value || saved?.text !== input.value || !input.clientHeight)) return;
    const draft = input.value ? {
      text: input.value, start: input.selectionStart, end: input.selectionEnd,
      direction: input.selectionDirection, top: input.scrollTop,
    } : null;
    if (!edit && saved.start === draft.start && saved.end === draft.end &&
        saved.direction === draft.direction && saved.top === draft.top) return;
    write(drafts + key, draft);
    if (key.startsWith("side:") && Boolean(saved) !== Boolean(draft)) {
      parent.postMessage({ type: "side.drafts" }, location.origin);
    }
  }

  function setText(text) {
    input.value = text;
    resizePrompt();
    save(true);
  }

  function open(id) {
    const next = id ? "session:" + id : sideClient ? sideDraftKey(sideParent, sourceAnchor) : "new";
    if (next === key) return;
    key = next;
    const draft = read(drafts + key);
    input.value = typeof draft?.text === "string" ? draft.text : "";
    resizePrompt();
    if (input.value) {
      input.setSelectionRange(draft.start, draft.end, draft.direction);
      input.scrollTop = draft.top || 0;
    }
    const top = read(positions + key);
    readingTop = Number.isFinite(top) && top >= 0 ? top : null;
  }

  // Creating a session does not mean the server has accepted its first turn.
  function adopt(id) {
    const previous = key;
    key = "session:" + id;
    save(true);
    if (read(drafts + previous)?.text === input.value) write(drafts + previous, null);
  }

  function savePosition() {
    if (!key || !box.clientHeight) return;
    const bottom = box.scrollHeight - box.clientHeight - box.scrollTop <= 2;
    const top = bottom ? null : Math.max(0, box.scrollTop);
    if (top === readingTop) return;
    readingTop = top;
    write(positions + key, top);
  }

  function restorePosition() {
    if (!key || !box.clientHeight) return;
    box.scrollTo({ top: readingTop ?? box.scrollHeight, behavior: "instant" });
  }

  function accepted() {
    // Another tab may already have started a different draft.
    if (read(drafts + key)?.text === input.value) write(drafts + key, null);
    input.value = "";
    resizePrompt();
    write(positions + key, null);
    readingTop = null;
    restorePosition();
  }

  function forget(key) {
    write(drafts + key, null);
    write(positions + key, null);
  }

  input.addEventListener("input", () => save(true));
  for (const name of ["selectionchange", "select", "keyup", "scroll", "blur"]) {
    input.addEventListener(name, () => save());
  }
  box.addEventListener("scroll", savePosition);
  new ResizeObserver(restorePosition).observe(box);
  window.addEventListener("pagehide", () => { save(); savePosition(); });
  return { open, adopt, accepted, setText, sideDrafts, restorePosition, forget,
    follow() { if (readingTop === null) restorePosition(); } };
}

function sideDraftKey(id, anchor) {
  return "side:" + id + ":" + [anchor.message_index, anchor.start, anchor.length].join(":");
}

const chatView = createChatView(bootstrap?.workspace, elements.promptInput, elements.conversation);

// List only commands this client can actually dispatch.
const composerCommands = [
  { name: "/compact", description: "压缩历史 · 可填写重点", editArguments: true,
    method: "context.compact", unavailable: "请重启服务以启用压缩" },
  { name: "/context", description: "查看上下文用量", run: () => revealInspector(elements.contextPercent) },
  { name: "/status", description: "查看会话状态", run: () => revealInspector(elements.sessionStatus) },
  { name: "/model", description: "选择模型", choices: modelChoices, current: () => elements.modelMenuTrigger.dataset.value, select: switchModel },
  { name: "/effort", description: "选择推理强度", choices: effortChoices, current: currentEffort, select: switchEffort },
  { name: "/mode", description: "选择协作模式", choices: modeChoices, current: () => state.selectedSession?.mode_id, select: switchMode },
  { name: "/permissions", description: "选择权限策略", choices: permissionChoices, current: () => elements.permissionMenuTrigger.dataset.value, select: switchPermissionProfile },
  { name: "/sandbox", description: "选择命令沙箱", choices: sandboxChoices, current: () => elements.sandboxMenuTrigger.dataset.value, select: switchSandbox },
  { name: "/skills", description: "选择下轮 Skill", run: () => revealInspector(elements.skillsView) },
  { name: "/memory", description: "管理项目记忆", method: "memory.list",
    unavailable: "请重启服务以启用项目记忆", run: () => revealInspector(elements.memoryList) },
  { name: "/goal", description: "查看当前目标", run: () => revealInspector(elements.goalView) },
  { name: "/rules", description: "查看本轮项目规则", run: () => revealInspector(elements.rulesView) },
  { name: "/verify", description: "查看本轮验证记录", run: () => revealInspector(elements.verificationView) },
  { name: "/rename", description: "重命名会话", run: beginSessionRename },
  { name: "/new", description: "新建对话", run: createSession },
];

const supportedMethods = new Set(Array.isArray(bootstrap?.supportedMethods) ? bootstrap.supportedMethods : []);

function unavailableReason(command) {
  return command?.method && !supportedMethods.has(command.method) ? command.unavailable : "";
}

function revealInspector(target) {
  setDockView(false);
  if (elements.inspectorToggle.getClientRects().length) openOverlay("inspector-open");
  const details = target.closest("details");
  if (details) details.open = true;
  target.scrollIntoView({ block: "nearest" });
}

function sideThreads() {
  const parent = selectedSessionID();
  return parent ? state.sessions.filter(s => s.parent_session_id === parent) : [];
}

function closeSideFrame() {
  document.querySelector("#side-frame").replaceChildren();
  dockParent = null;
  dockAnchor = null;
  dockSession = null;
}

function openSide(anchor, sessionID = null) {
  if (sideClient || elements.dockChat.disabled) return;
  if (sessionID && sessionSummary(sessionID)?.archived) return;
  if (!sessionID || sessionID !== dockSession) {
    const frame = document.createElement("iframe");
    frame.title = "独立侧聊";
    frame.dataset.quote = sourceRange(anchor)?.toString() || "";
    dockParent = selectedSessionID();
    dockAnchor = anchor;
    dockSession = sessionID;
    const params = new URLSearchParams({ parent: dockParent, ...anchor });
    if (sessionID) params.set("session", sessionID);
    frame.src = "/side?" + params;
    document.querySelector("#side-frame").replaceChildren(frame);
  }
  setDockView(true);
  if (anchor) jumpToSource(anchor);
}

function setDockView(chat) {
  if (chat && elements.dockChat.disabled) return;
  elements.sidePanel.hidden = !chat;
  elements.contextPanel.hidden = chat;
  elements.body.classList.toggle("side-open", chat);
  elements.dockChat.setAttribute("aria-pressed", String(chat));
  elements.dockContext.setAttribute("aria-pressed", String(!chat));
  elements.sideToggle.setAttribute("aria-expanded", String(chat));
  if (chat) {
    renderSideThreads();
    if (elements.inspectorToggle.getClientRects().length) openOverlay("inspector-open");
    void refreshSessions().catch(error => showToast(error.message));
  }
  document.querySelector("#inspector").scrollTop = 0;
}

// DOM positions count UTF-16 units; persisted anchors count Python Unicode characters.
function textSpans(body) {
  const spans = [];
  const walker = document.createTreeWalker(body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const node = walker.currentNode;
    const start = sourceOffsets.get(node);
    if (start !== undefined) spans.push({ node, start, end: start + node.length });
  }
  return spans;
}

function selectedAnchor(range) {
  const parent = range.commonAncestorContainer;
  const body = (parent.nodeType === Node.TEXT_NODE ? parent.parentElement : parent)
    .closest?.("[data-message-index] .message-body");
  if (!body || !elements.conversation.contains(body) || !range.toString().trim()) return null;
  const article = body.closest("[data-message-index]");
  const raw = sourceTexts.get(article);
  const before = range.cloneRange();
  before.selectNodeContents(body);
  before.setEnd(range.startContainer, range.startOffset);
  const left = before.toString().length;
  const right = left + range.toString().length;
  let pos = 0, start = null;
  for (const span of textSpans(body)) {
    const end = pos + span.node.length;
    if (pos <= left && left < end) start = span.start + left - pos;
    if (start !== null && right <= end) {
      const finish = span.start + right - pos;
      return { message_index: Number(article.dataset.messageIndex),
        start: [...raw.slice(0, start)].length, length: [...raw.slice(start, finish)].length };
    }
    pos = end;
  }
  return null;
}

function sourceRange(anchor) {
  if (!anchor) return null;
  const article = elements.conversation.querySelector(`[data-message-index="${anchor.message_index}"]`);
  if (!article) return null;
  const raw = [...sourceTexts.get(article)];
  const start = raw.slice(0, anchor.start).join("").length;
  const end = start + raw.slice(anchor.start, anchor.start + anchor.length).join("").length;
  const spans = textSpans(article.querySelector(".message-body"));
  const first = spans.find(s => s.end > start && s.start < end);
  const last = spans.findLast(s => s.start < end && s.end > start);
  if (!first || !last) return null;
  const range = document.createRange();
  range.setStart(first.node, Math.max(start - first.start, 0));
  range.setEnd(last.node, Math.min(end - last.start, last.node.length));
  return range;
}

let pulseTimer;
function jumpToSource(anchor) {
  const range = sourceRange(anchor);
  if (!range) { showToast("未找到引用的原文"); return; }
  const box = elements.conversation.getBoundingClientRect();
  const rect = range.getClientRects()[0];
  if (!rect) return;
  elements.conversation.scrollBy({ top: rect.top - box.top - box.height / 3, behavior: "instant" });
  const horizontal = range.startContainer.parentElement.closest("pre, .table-wrap");
  if (horizontal) horizontal.scrollLeft += rect.left - horizontal.getBoundingClientRect().left - 20;
  if (!CSS.highlights) {
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    return;
  }
  clearTimeout(pulseTimer);
  const pulse = new Highlight(range);
  pulse.priority = 1; // Keep the flash above persistent links while session.list refreshes.
  CSS.highlights.set("source-pulse", pulse);
  pulseTimer = setTimeout(() => CSS.highlights.delete("source-pulse"), 1300);
}

function bindSelection() {
  const action = document.querySelector("#ask-selection");
  let anchor = null;
  function dismiss() {
    action.hidden = true;
    anchor = null;
  }
  function place() {
    const selection = window.getSelection();
    if (selection.isCollapsed || !selection.rangeCount || elements.dockChat.disabled) return dismiss();
    const range = selection.getRangeAt(0);
    anchor = selectedAnchor(range);
    if (!anchor) return dismiss();
    const rects = range.getClientRects();
    const rect = rects[rects.length - 1];
    if (!rect) return dismiss();
    const box = elements.conversation.getBoundingClientRect();
    if (rect.bottom < box.top || rect.top > box.bottom) return dismiss();
    action.hidden = false;
    const x = (rect.left + rect.right - action.offsetWidth) / 2;
    const above = rect.top - action.offsetHeight - 8;
    action.style.left = Math.max(8, Math.min(x, innerWidth - action.offsetWidth - 8)) + "px";
    action.style.top = Math.min(innerHeight - action.offsetHeight - 8,
      above < 8 ? rect.bottom + 8 : above) + "px";
  }
  document.addEventListener("selectionchange", place);
  document.addEventListener("pointerdown", event => { if (!action.contains(event.target)) dismiss(); });
  document.addEventListener("keydown", event => { if (event.key === "Escape") dismiss(); });
  elements.conversation.addEventListener("scroll", () => { if (!action.hidden) place(); });
  window.addEventListener("resize", dismiss);
  action.onmousedown = event => event.preventDefault();
  action.onclick = () => {
    if (!anchor) return;
    const selected = anchor;
    dismiss();
    window.getSelection().removeAllRanges();
    openSide(selected);
  };
}

function sideStatus(session) {
  if (!session.session_id) return "";
  if (session.archived) return "已归档";
  const live = {
    running_model: "运行中", running_tool: "运行中", waiting_approval: "待审批",
    compacting: "压缩中", storage_error: "存储异常",
  }[session.runtime_state];
  if (live) return live;
  if (session.has_pending_turn) return "待处理";
  if (session.has_proposed_plan) return "待确认计划";
  return "已完成";
}

function sideMarker(status) {
  const label = document.createElement("small");
  label.className = "side-status";
  label.textContent = status;
  if (["待审批", "待处理", "待确认计划", "存储异常"].includes(status)) label.dataset.tone = "attention";
  if (["运行中", "压缩中"].includes(status)) label.dataset.tone = "busy";
  return label;
}

// Cross-tab messages invalidate the list only. The server owns membership and actions.
const sideChanges = !sideClient && typeof BroadcastChannel !== "undefined"
  ? new BroadcastChannel("my-agent:side:" + bootstrap?.workspace) : null;

async function changeSide(session, action, title) {
  const id = session.session_id;
  const parentID = session.parent_session_id;
  if (selectedSessionID() !== parentID) throw new Error("请回到原主聊后重试");
  if (!id) {
    const key = sideDraftKey(parentID, session.fork_anchor);
    if (!dockSession && dockAnchor && key === sideDraftKey(dockParent, dockAnchor)) closeSideFrame();
    chatView.forget(key);
    renderSideThreads();
    return;
  }
  if (action === "rename") {
    if (!session.active) await rpc("session.resume", { session_id: id });
    await saveSessionTitle(id, title);
  } else {
    const method = action === "delete" ? "session.side.delete" : "session.side.archive";
    if (!supportedMethods.has(method)) throw new Error("请重启 Agent 服务并刷新页面以启用侧聊管理");
    const target = { session_id: id, parent_session_id: parentID };
    if (action === "delete") {
      const result = await rpc(method, { ...target, confirm: true });
      if (!result.traces_removed) showToast("侧聊已删除，但本地轨迹文件未能全部清理");
    } else {
      await rpc(method, { ...target, archived: !session.archived });
    }
    if (dockSession === id) closeSideFrame();
    if (action === "delete") chatView.forget("session:" + id);
    sideChanges?.postMessage(parentID);
  }
  await refreshSessions();
}

function editSide(session, action) {
  const dialog = document.querySelector("#side-dialog");
  const input = dialog.querySelector("input");
  const error = dialog.querySelector("#side-error");
  const cancel = dialog.querySelector('[type="button"]');
  const submit = dialog.querySelector('[type="submit"]');
  const deleting = action === "delete";
  const name = sessionDisplayName(session);
  dialog.querySelector("strong").textContent = deleting ? "删除" + (session.session_id ? "侧聊" : "草稿") + "？" : "重命名侧聊";
  input.hidden = deleting;
  input.value = deleting ? "" : name;
  const warning = dialog.querySelector("#side-warning");
  warning.hidden = !deleting;
  warning.textContent = session.session_id
    ? "将永久删除「" + name + "」的对话、工具输出和轨迹。主聊不受影响，已修改的文件不会回滚。"
    : "将删除选区「" + (sourceRange(session.fork_anchor)?.toString() || "").slice(0, 80) + "」的本地草稿。";
  error.hidden = true;
  submit.textContent = deleting ? "确认删除" : "保存";
  submit.classList.toggle("danger", deleting);
  cancel.onclick = () => dialog.close();
  dialog.oncancel = event => { if (submit.disabled) event.preventDefault(); };
  dialog.querySelector("form").onsubmit = async event => {
    event.preventDefault();
    if (submit.disabled) return;
    const title = input.value.trim();
    try {
      const invalid = !deleting && validateSessionTitle(title);
      if (invalid) throw new Error(invalid);
      submit.disabled = cancel.disabled = true;
      await changeSide(session, action, title);
      dialog.close();
    } catch (err) {
      error.textContent = err.message;
      error.hidden = false;
    } finally {
      submit.disabled = cancel.disabled = false;
    }
  };
  dialog.showModal();
  if (deleting) cancel.focus();
  else { input.focus(); input.select(); }
}

function sideMenu(session, anchor) {
  const menu = document.querySelector("#side-actions");
  const blocked = session.has_pending_turn || ["running_model", "running_tool", "compacting",
    "waiting_approval", "storage_error"].includes(session.runtime_state);
  for (const button of menu.querySelectorAll("button")) {
    const action = button.dataset.action;
    button.hidden = action === "rename" ? !session.session_id || session.archived :
      action === "archive" && !session.session_id;
    if (action === "archive") button.textContent = session.archived ? "恢复" : "归档";
    if (action === "delete") button.textContent = session.session_id ? "删除" : "删除草稿";
    button.disabled = action !== "rename" && Boolean(blocked);
    button.title = button.disabled ? "请先处理侧聊中的任务" : "";
    button.onclick = () => {
      menu.hidePopover();
      if (action === "archive") void changeSide(session, action).catch(error => showToast(error.message));
      else editSide(session, action);
    };
  }
  const rect = anchor.getBoundingClientRect();
  menu.showPopover();
  menu.style.left = Math.max(8, rect.right - menu.offsetWidth) + "px";
  menu.style.top = (rect.bottom + menu.offsetHeight < innerHeight - 8 ? rect.bottom : rect.top - menu.offsetHeight) + "px";
  menu.querySelector("button:not([hidden]):enabled")?.focus();
}

function renderSideThreads() {
  if (sideClient) return;
  const all = sideThreads();
  const children = all.filter(s => !s.archived);
  const archived = all.filter(s => s.archived);
  const id = selectedSessionID();
  if (id) children.push(...chatView.sideDrafts(id).map(s => ({ ...s, parent_session_id: id })));
  const links = new Map();
  const ranges = [];
  function makeRow(s) {
    const anchor = s.fork_anchor;
    const range = sourceRange(anchor);
    const row = document.createElement("div");
    row.className = "side-row";
    const button = document.createElement("button");
    button.type = "button";
    button.className = "side-thread";
    if (s.session_id) button.dataset.sessionId = s.session_id;
    const active = s.session_id ? s.session_id === dockSession :
      !dockSession && dockAnchor && sideDraftKey(id, anchor) === sideDraftKey(id, dockAnchor);
    button.setAttribute("aria-pressed", String(Boolean(active)));
    const title = document.createElement("strong");
    title.textContent = sessionDisplayName(s);
    button.append(title);
    const status = sideStatus(s);
    if (status) button.append(sideMarker(status));
    button.onclick = () => {
      if (!s.archived) return openSide(anchor, s.session_id);
      closeOverlays();
      jumpToSource(anchor);
    };
    if (s.archived) button.title = "定位原文";
    if (range) {
      const quote = document.createElement("span");
      quote.textContent = range.toString();
      button.append(quote);
    }
    if (range && !s.archived) {
      ranges.push(range);
      const link = document.createElement("button");
      link.type = "button";
      link.className = "thread-link";
      link.textContent = "↳ " + title.textContent;
      link.title = range.toString();
      if (status) link.append(sideMarker(status));
      link.onclick = button.onclick;
      if (!links.has(anchor.message_index)) links.set(anchor.message_index, []);
      links.get(anchor.message_index).push(link);
    }
    const more = document.createElement("button");
    more.type = "button";
    more.className = "side-more";
    more.textContent = "⋯";
    more.title = "管理侧聊";
    more.setAttribute("aria-label", "管理「" + title.textContent + "」");
    more.onclick = () => sideMenu(s, more);
    row.append(button, more);
    return row;
  }
  document.querySelector("#side-current").replaceChildren(...children.map(makeRow));
  const archive = document.querySelector("#side-archive");
  archive.hidden = !archived.length;
  archive.querySelector("summary").textContent = "已归档 · " + archived.length;
  document.querySelector("#side-archived").replaceChildren(...archived.map(makeRow));
  for (const group of elements.conversation.querySelectorAll(".message-followups")) {
    group.replaceChildren(...(links.get(Number(group.parentElement.dataset.messageIndex)) || []));
  }
  if (CSS.highlights) CSS.highlights.set("side-links", new Highlight(...ranges));
  const picker = document.querySelector("#side-threads");
  picker.hidden = !children.length && !archived.length;
  picker.classList.toggle("expanded", !dockParent);
  document.querySelector("#side-empty").hidden = Boolean(dockParent || !picker.hidden);
  elements.dockChat.textContent = children.length ? "侧聊 · " + children.length : "侧聊";
}


function closeCommandMenu() {
  elements.commandMenu.hidden = true;
  elements.commandChoices.hidden = true;
  elements.promptInput.removeAttribute("aria-activedescendant");
}

function memoryRow(note) {
  const row = document.createElement("div");
  row.className = "memory-row";
  const body = document.createElement("p");
  body.textContent = note.text;
  const time = document.createElement("time");
  time.dateTime = note.created_at;
  time.textContent = formatTime(note.created_at);
  const remove = document.createElement("button");
  const cancel = document.createElement("button");
  for (const button of [remove, cancel]) {
    button.className = "text-button";
    button.type = "button";
  }
  remove.textContent = "删除";
  cancel.textContent = "取消";
  cancel.hidden = true;
  remove.onclick = () => {
    if (!cancel.hidden) {
      void changeMemory("memory.delete", { memory_id: note.memory_id });
      return;
    }
    remove.textContent = "确认删除";
    cancel.hidden = false;
    cancel.focus();
  };
  cancel.onclick = () => {
    remove.textContent = "删除";
    cancel.hidden = true;
    remove.focus();
  };
  row.append(body, time, remove, cancel);
  return row;
}

let memoryRead = 0;
async function refreshMemories() {
  const read = ++memoryRead;
  if (!elements.projectMemory.open) return;
  try {
    const { memories } = await rpc("memory.list");
    if (read !== memoryRead) return;
    elements.memoryList.replaceChildren(...memories.map(memoryRow));
    if (!memories.length) elements.memoryList.textContent = "还没有项目记忆";
  } catch (error) {
    if (read === memoryRead) elements.memoryList.textContent = "读取项目记忆失败：" + error.message;
  }
}

async function changeMemory(method, params) {
  if (elements.memoryControls.disabled) return;
  elements.memoryControls.disabled = true;
  try {
    await rpc(method, params);
    if (method === "memory.add") elements.memoryInput.value = "";
  } catch (error) {
    showToast("未能确认操作结果：" + error.message);
  } finally {
    await refreshMemories();
    elements.memoryControls.disabled = false;
  }
}

function selectCommandOption(option) {
  for (const item of elements.commandMenu.children) {
    item.setAttribute("aria-selected", String(item === option));
  }
  elements.promptInput.setAttribute("aria-activedescendant", option.id);
  option.scrollIntoView({ block: "nearest" });
}

function acceptCommand(name, fillOnly) {
  const command = composerCommands.find(item => item.name === name);
  const reason = unavailableReason(command);
  if (reason) {
    showToast(reason);
    return;
  }
  closeCommandMenu();
  chatView.setText(name + (command.editArguments ? " " : ""));
  elements.promptInput.focus();
  if ((!fillOnly || command.choices) && !command.editArguments) elements.composer.requestSubmit();
}

function atCommandEnd() {
  const input = elements.promptInput;
  return !input.disabled && input.selectionStart === input.value.length && input.selectionEnd === input.value.length;
}

function renderCommandMenu() {
  const prefix = elements.promptInput.value.toLowerCase();
  const matches = atCommandEnd() && /^\/[a-z]*$/u.test(prefix) && !composerCommands.some(c => c.name === prefix)
    ? composerCommands.filter(c => c.name.startsWith(prefix)) : [];
  if (!matches.length) {
    closeCommandMenu();
    return;
  }
  const options = matches.map(command => {
    const option = document.createElement("button");
    option.type = "button";
    option.tabIndex = -1;
    option.id = "command-option-" + command.name.slice(1);
    option.className = "command-option";
    option.dataset.command = command.name;
    option.setAttribute("role", "option");
    const name = document.createElement("code");
    name.textContent = command.name;
    const description = document.createElement("span");
    const reason = unavailableReason(command);
    if (reason) option.setAttribute("aria-disabled", "true");
    description.textContent = reason || [command.description, command.current?.()].filter(Boolean).join(" · ");
    option.append(name, description);
    return option;
  });
  elements.commandMenu.replaceChildren(...options);
  elements.commandMenu.hidden = false;
  selectCommandOption(options[0]);
}

const modeDescriptions = {
  build: "按权限策略编辑文件、执行受控命令",
  plan: "只读探索，生成可审批的计划",
  ask: "只读问答，不编辑文件或执行命令",
};

const permissionLabels = {
  supervised: "监督",
  accept_edits: "自动编辑",
  trusted: "可信",
};

const permissionDescriptions = {
  supervised: "编辑文件和运行命令默认需审批",
  accept_edits: "自动编辑文件，运行命令默认需审批",
  trusted: "自动编辑文件并运行符合安全策略的命令",
};

const sandboxLabels = {
  "workspace-write": "工作区写入",
  "danger-full-access": "完全访问",
};

function requestID() {
  if (globalThis.crypto && typeof globalThis.crypto.randomUUID === "function") {
    return globalThis.crypto.randomUUID();
  }
  return `request-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function verifyServerInstance(response) {
  const responseInstanceID = response.headers.get("X-My-Agent-Instance");
  if (
    !responseInstanceID ||
    !bootstrap.instanceID ||
    responseInstanceID === bootstrap.instanceID
  ) {
    return;
  }
  if (!state.reloadingServer) {
    state.reloadingServer = true;
    state.stopped = true;
    setConnection("服务已重启", "offline");
    showToast("Agent 服务已重启，正在重新连接");
    window.setTimeout(() => window.location.reload(), 300);
  }
  throw new Error("Agent server instance changed");
}

async function rpc(method, params = {}, id = requestID()) {
  const request = {
    method: "POST",
    keepalive: method === "events.unsubscribe",
    headers: {
      "Content-Type": "application/json",
      "X-My-Agent-Token": bootstrap.token,
    },
    body: JSON.stringify({
      channel: "request",
      rpc_version: bootstrap.rpcVersion,
      request_id: id,
      method,
      params,
    }),
  };
  let response;
  try {
    response = await fetch("/api/rpc", request);
  } catch (error) {
    if (!bootstrap.deduplicatedMethods?.includes(method)) throw error;
    // A transport retry must retain the same request ID and body.
    response = await fetch("/api/rpc", request);
  }
  verifyServerInstance(response);
  if (!response.ok) {
    throw new Error(`HTTP ${response.status}`);
  }
  const envelope = await response.json();
  if (!envelope.ok) {
    const error = new Error(envelope.error?.message || "RPC failed");
    if (envelope.error?.code === "request_outcome_unknown") {
      error.message = "请求已登记，但执行结果尚不明确。请检查会话状态，不要重复提交新任务。";
    }
    error.code = envelope.error?.code;
    error.data = envelope.error?.data;
    throw error;
  }
  return envelope.result || {};
}

function setConnection(label, connectionState) {
  elements.connectionStatus.textContent = label;
  elements.connectionStatus.dataset.state = connectionState;
}

function showToast(message) {
  elements.toast.textContent = message;
  elements.toast.hidden = false;
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    elements.toast.hidden = true;
  }, 4500);
}

function shortSessionID(sessionID) {
  const parts = sessionID.split("-");
  return parts.length > 2 ? parts.slice(-2).join("-") : sessionID;
}

function sessionDisplayName(session) {
  return session?.title?.trim() || (session?.message_count ? shortSessionID(session.session_id) : "新对话");
}

function formatTime(value) {
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.valueOf())) return "";
  return new Intl.DateTimeFormat("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  }).format(date);
}

function formatTokens(value) {
  const count = Number(value || 0);
  if (count >= 1_000_000) return `${(count / 1_000_000).toFixed(1)}M`;
  if (count >= 1_000) return `${(count / 1_000).toFixed(1)}K`;
  return String(count);
}

function selectedSessionID() {
  return state.selectedSession?.session_id || null;
}

function sessionSummary(sessionID) {
  return state.sessions.find((item) => item.session_id === sessionID);
}

function updateSessionSummary(sessionID, updates = {}) {
  const item = sessionSummary(sessionID);
  if (item) Object.assign(item, updates);
  renderSessionList();
}

function renderSessionList() {
  const fragment = document.createDocumentFragment();
  for (const session of state.sessions) {
    if (session.parent_session_id) continue;
    const row = document.createElement("div");
    row.className = "session-row";
    row.dataset.sessionId = session.session_id;
    if (session.session_id === selectedSessionID()) row.dataset.current = "true";

    if (state.renamingSessionID === session.session_id) {
      const form = document.createElement("form");
      form.className = "session-inline-rename";
      const input = document.createElement("input");
      input.type = "text";
      input.maxLength = 80;
      input.value = session.title || sessionDisplayName(session);
      input.setAttribute("aria-label", "会话名称");
      input.autocomplete = "off";
      input.spellcheck = false;
      const cancel = document.createElement("button");
      cancel.type = "button";
      cancel.textContent = "×";
      cancel.title = "取消重命名";
      cancel.setAttribute("aria-label", "取消重命名");
      const save = document.createElement("button");
      save.type = "submit";
      save.textContent = "✓";
      save.title = "保存名称";
      save.setAttribute("aria-label", "保存名称");
      form.append(input, cancel, save);
      form.addEventListener("submit", (event) =>
        renameSidebarSession(event, session.session_id, input, save),
      );
      cancel.addEventListener("click", cancelSidebarRename);
      input.addEventListener("keydown", (event) => {
        if (event.key === "Escape") {
          event.preventDefault();
          cancelSidebarRename();
        }
      });
      row.append(form);
      fragment.append(row);
      continue;
    }

    const button = document.createElement("button");
    button.type = "button";
    button.className = "session-item";
    button.dataset.sessionId = session.session_id;
    if (session.session_id === selectedSessionID()) {
      button.setAttribute("aria-current", "page");
    }

    const name = document.createElement("span");
    name.className = "session-name";
    name.textContent = sessionDisplayName(session);
    name.title = session.title || session.session_id;

    const indicator = document.createElement("span");
    indicator.className = "session-indicator";
    if (state.pendingApprovals.has(session.session_id)) {
      indicator.dataset.state = "attention";
      indicator.title = "等待审批";
    } else if (isCompacting(session.session_id)) {
      indicator.dataset.state = "busy";
      indicator.title = "正在压缩历史";
    } else if (state.busySessions.has(session.session_id)) {
      indicator.dataset.state = "busy";
      indicator.title = "运行中";
    } else if (state.attentionSessions.has(session.session_id)) {
      indicator.dataset.state = "attention";
      indicator.title = "需要处理";
    }

    const meta = document.createElement("span");
    meta.className = "session-meta";
    meta.textContent = `${session.message_count || 0} 条消息 · ${formatTime(session.updated_at)}`;

    button.append(name, indicator, meta);
    button.addEventListener("click", () => {
      closeSessionMenu();
      selectSession(session.session_id);
    });
    button.addEventListener("keydown", (event) => {
      if (event.key === "ContextMenu" || (event.shiftKey && event.key === "F10")) {
        event.preventDefault();
        openSessionMenu(session.session_id, { anchor: more, focus: true });
      }
    });

    const more = document.createElement("button");
    more.type = "button";
    more.className = "session-actions";
    more.textContent = "⋯";
    more.title = `“${sessionDisplayName(session)}”的操作`;
    more.setAttribute("aria-label", `“${sessionDisplayName(session)}”的操作`);
    more.setAttribute("aria-haspopup", "menu");
    more.setAttribute("aria-expanded", "false");
    more.setAttribute("aria-controls", "session-context-menu");
    more.addEventListener("click", (event) => {
      event.stopPropagation();
      if (
        !elements.sessionContextMenu.hidden &&
        state.sessionMenuSessionID === session.session_id
      ) {
        closeSessionMenu();
        return;
      }
      openSessionMenu(session.session_id, { anchor: more, focus: false });
    });

    row.addEventListener("contextmenu", (event) => {
      event.preventDefault();
      openSessionMenu(session.session_id, {
        point: { x: event.clientX, y: event.clientY },
        focus: true,
      });
    });
    row.append(button, more);
    fragment.append(row);
  }
  elements.sessionList.replaceChildren(fragment);
}

function openSessionMenu(sessionID, { anchor = null, point = null, focus = false } = {}) {
  closeChoiceMenus();
  closeSessionMenu();
  state.sessionMenuSessionID = sessionID;
  elements.sessionContextMenu.hidden = false;
  const menuRect = elements.sessionContextMenu.getBoundingClientRect();
  const anchorRect = anchor?.getBoundingClientRect();
  const desiredLeft = point ? point.x : anchorRect.right - menuRect.width;
  const desiredTop = point ? point.y : anchorRect.bottom + 4;
  const left = Math.max(8, Math.min(desiredLeft, window.innerWidth - menuRect.width - 8));
  let top = Math.max(8, Math.min(desiredTop, window.innerHeight - menuRect.height - 8));
  if (!point && top < desiredTop) top = Math.max(8, anchorRect.top - menuRect.height - 4);
  elements.sessionContextMenu.style.left = `${left}px`;
  elements.sessionContextMenu.style.top = `${top}px`;
  for (const button of elements.sessionList.querySelectorAll(".session-actions")) {
    button.setAttribute(
      "aria-expanded",
      String(button.closest(".session-row")?.dataset.sessionId === sessionID),
    );
  }
  if (focus) elements.sessionMenuRename.focus();
}

function closeSessionMenu() {
  if (!elements.sessionContextMenu.hidden) elements.sessionContextMenu.hidden = true;
  state.sessionMenuSessionID = null;
  for (const button of elements.sessionList.querySelectorAll(".session-actions")) {
    button.setAttribute("aria-expanded", "false");
  }
}

const effortLabels = { none: "关闭", low: "低", medium: "中", high: "高", xhigh: "超高", max: "最高" };
const discoveryLabels = {local: "本地配置", custom: "自定义端点", missing_key: "未配置 Key",
  auth_error: "凭据无效", unavailable: "刷新失败", ok: "已同步"};

function selectedModel() {
  return state.models.find(m => m.ref === elements.modelMenuTrigger.dataset.value);
}

function currentEffort() {
  return state.selectedSession?.reasoning_effort || selectedModel()?.default_effort;
}

function effortChoices() {
  const model = selectedModel();
  return (model?.effort_levels || []).map(value => ({
    value, label: effortLabels[value] || value, description: value + (value === model.default_effort ? " · 默认" : ""),
  }));
}

function switchEffort(effort) {
  if (effort !== currentEffort()) return switchModel(selectedModel().ref, effort);
}

function modelChoices() {
  return state.models.map(m => {
    const status = m.listed === false ? "目录未列出" :
      m.discovery?.status !== "ok" ? discoveryLabels[m.discovery?.status] : "";
    return {value: m.ref, label: m.description,
      description: [m.ref, formatTokens(m.api?.context_window || m.context_window_tokens),
        m.api?.input_modalities?.includes("image") && "图文", status].filter(Boolean).join(" · ")};
  });
}

function responseLabel(session) {
  const last = session?.last_model_response;
  if (!last) return "暂无记录";
  if (!last.response_model_id) return "API 未返回模型 ID";
  const id = last.provider_id + "/" + last.response_model_id;
  return id + (last.reasoning_effort ? " · " + last.reasoning_effort : "");
}

function renderModelDetails() {
  const m = selectedModel();
  if (!m) return;
  const source = m.discovery;
  const time = source?.updated_at ? formatTime(source.updated_at * 1000) : "";
  elements.modelSource.textContent = [discoveryLabels[source?.status] || "本地配置",
    time && (source.status === "ok" ? time : "上次 " + time)].filter(Boolean).join(" · ");
  const rows = [
    ["请求模型", m.model_id],
    ["最近响应", responseLabel(state.selectedSession)],
    ["构建版本", m.api?.version || (m.api?.name ? "目录仅返回展示名" : "未提供")],
    ["输出上限", [m.api?.max_output_tokens && "API " + formatTokens(m.api.max_output_tokens),
      "本地 " + formatTokens(m.max_output_tokens)].filter(Boolean).join(" · ")],
  ];
  if (m.release_note) rows.splice(3, 0, ["官方记录", m.release_note]);
  elements.modelDetails.replaceChildren(...rows.flatMap(([label, value]) => {
    const term = document.createElement("dt"), detail = document.createElement("dd");
    term.textContent = label;
    detail.textContent = value;
    return [term, detail];
  }));
}

async function refreshModels(force = false) {
  if (!state.discoveryEnabled || state.checkingModels) return;
  state.checkingModels = true;
  elements.refreshModels.disabled = true;
  try {
    const result = await rpc("model.list", {refresh: force ? "force" : "due"});
    const focus = elements.modelOptions.contains(document.activeElement) ? document.activeElement.dataset.value : null;
    state.models = result.models;
    renderModelCatalog();
    updateControls();
    if (focus) [...elements.modelOptions.children].find(b => b.dataset.value === focus)?.focus();
  } catch (error) {
    if (force) showToast("模型目录刷新失败，保留当前列表：" + error.message);
  } finally {
    elements.refreshModels.disabled = false;
    state.checkingModels = false;
  }
}

function modeChoices() {
  const choices = state.modes.map(m => ({
    value: m.mode_id, label: m.mode_id, description: modeDescriptions[m.mode_id] || m.description,
  }));
  if (sideClient) {
    const order = ["ask", "plan", "build"];
    choices.sort((a, b) => order.indexOf(a.value) - order.indexOf(b.value));
  }
  return choices;
}

function permissionChoices() {
  return state.permissionProfiles.map(p => ({
    value: p.profile_id, label: permissionLabels[p.profile_id] || p.profile_id,
    description: permissionDescriptions[p.profile_id] || p.description,
  }));
}

function sandboxChoices() {
  return state.sandboxProfiles.map(p => ({
    value: p.mode, label: sandboxLabels[p.mode] || p.mode, disabled: !p.available,
    description: (p.dangerous ? "高风险：" : "") + (p.description || "")
      + (p.available ? "" : " 不可用：" + (p.unavailable_reason || "缺少 backend")),
  }));
}

function fillChoices(menu, options, onSelect) {
  menu.replaceChildren(...options.map(option => createChoiceOption({ ...option, onSelect })));
}

async function selectForComposer(select, value) {
  const session = state.selectedSession;
  const control = document.activeElement;
  await select(value);
  const active = document.activeElement;
  if (session === state.selectedSession && (active === document.body || active === control)) {
    elements.promptInput.focus({preventScroll: true});
  }
}

function renderModelCatalog() {
  fillChoices(elements.modelOptions, modelChoices(), value => selectForComposer(switchModel, value));
  elements.refreshModels.hidden = !state.discoveryEnabled;
  if (!elements.modelMenuTrigger.dataset.value && state.models[0]) {
    setChoiceMenuValue(
      elements.modelMenuTrigger,
      elements.modelMenuValue,
      elements.modelMenu,
      state.models[0].ref,
      state.models[0].model_id || state.models[0].ref,
    );
  }
}

function renderModeCatalog() {
  const fragment = document.createDocumentFragment();
  for (const mode of modeChoices()) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "mode-button";
    button.textContent = mode.label;
    button.title = mode.description || mode.label;
    button.dataset.modeId = mode.value;
    button.setAttribute("aria-pressed", "false");
    button.addEventListener("click", () => selectForComposer(switchMode, mode.value));
    fragment.append(button);
  }
  elements.modeSelector.replaceChildren(fragment);
}

function renderPermissionCatalog() {
  fillChoices(elements.permissionMenu, permissionChoices(), value => selectForComposer(switchPermissionProfile, value));
  if (!elements.permissionMenuTrigger.dataset.value && state.permissionProfiles[0]) {
    const profile = state.permissionProfiles[0];
    setChoiceMenuValue(
      elements.permissionMenuTrigger,
      elements.permissionMenuValue,
      elements.permissionMenu,
      profile.profile_id,
      permissionLabels[profile.profile_id] || profile.profile_id,
    );
  }
}

function renderSandboxCatalog() {
  fillChoices(elements.sandboxMenu, sandboxChoices(), switchSandbox);
  if (!elements.sandboxMenuTrigger.dataset.value) {
    const profile = state.sandboxProfiles[0];
    if (profile) {
      setChoiceMenuValue(
        elements.sandboxMenuTrigger,
        elements.sandboxMenuValue,
        elements.sandboxMenu,
        profile.mode,
        sandboxLabels[profile.mode] || profile.mode,
      );
    }
  }
}

function createChoiceOption({ value, label, description, disabled = false, onSelect }) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "choice-menu-option";
  button.dataset.value = value;
  button.setAttribute("role", "option");
  button.setAttribute("aria-selected", "false");
  button.disabled = disabled;

  const copy = document.createElement("span");
  copy.className = "choice-menu-option-copy";
  const primary = document.createElement("strong");
  primary.textContent = label;
  copy.append(primary);
  if (description) {
    const secondary = document.createElement("span");
    secondary.textContent = description;
    copy.append(secondary);
  }
  const check = document.createElement("span");
  check.className = "choice-menu-check";
  check.textContent = "✓";
  check.setAttribute("aria-hidden", "true");
  button.append(copy, check);
  button.addEventListener("click", () => {
    closeChoiceMenus();
    onSelect(value);
  });
  return button;
}

function setChoiceMenuValue(trigger, valueElement, menu, value, label) {
  trigger.dataset.value = value || "";
  valueElement.textContent = label || "未选择";
  valueElement.title = value || "";
  for (const option of menu.querySelectorAll(".choice-menu-option")) {
    const selected = option.dataset.value === value;
    option.setAttribute("aria-selected", String(selected));
  }
}

function closeChoiceMenus(except = null) {
  for (const [trigger, menu] of [
    [elements.sandboxMenuTrigger, elements.sandboxMenu],
    [elements.modelMenuTrigger, elements.modelMenu],
    [elements.effortMenuTrigger, elements.effortMenu],
    [elements.permissionMenuTrigger, elements.permissionMenu],
  ]) {
    if (menu === except) continue;
    menu.hidden = true;
    trigger.setAttribute("aria-expanded", "false");
  }
}

function openChoiceMenu(trigger, menu, direction = 1) {
  if (trigger.disabled) return;
  closeCommandMenu();
  closeChoiceMenus(menu);
  menu.hidden = false;
  if (menu === elements.modelMenu) renderModelDetails();
  if (menu === elements.effortMenu) {
    fillChoices(menu, effortChoices(), value => selectForComposer(switchEffort, value));
    const current = [...menu.children].find(option => option.dataset.value === currentEffort());
    current?.setAttribute("aria-selected", "true");
  }
  trigger.setAttribute("aria-expanded", "true");
  const options = [...menu.querySelectorAll(".choice-menu-option:not(:disabled)")];
  const selected = options.find((option) => option.getAttribute("aria-selected") === "true");
  const target = selected || (direction < 0 ? options.at(-1) : options[0]);
  target?.focus();
}

function openCommandChoices(command) {
  const menu = elements.commandChoices;
  const options = command.choices();
  if (!options.length) {
    showToast("暂无可选项：" + command.name);
    return;
  }
  closeChoiceMenus();
  fillChoices(menu, options, value => {
    closeCommandMenu();
    elements.promptInput.focus();
    command.select(value);
  });
  menu.setAttribute("aria-label", command.description);
  menu.dataset.command = command.name;
  const current = [...menu.children].find(option => option.dataset.value === command.current());
  current?.setAttribute("aria-selected", "true");
  menu.hidden = false;
  const target = current && !current.disabled ? current : menu.querySelector("button:not(:disabled)");
  (target || menu).focus();
}

function bindChoiceMenu(trigger, menu) {
  trigger.parentElement.addEventListener("focusout", event => {
    if (!menu.hidden && event.relatedTarget && !trigger.parentElement.contains(event.relatedTarget)) {
      closeChoiceMenus();
    }
  });
  trigger.addEventListener("click", () => {
    if (menu.hidden) openChoiceMenu(trigger, menu);
    else closeChoiceMenus();
  });
  trigger.addEventListener("keydown", (event) => {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      openChoiceMenu(trigger, menu, event.key === "ArrowUp" ? -1 : 1);
    }
  });
  bindChoiceKeys(menu, () => {
    closeChoiceMenus();
    trigger.focus();
  });
}

function bindChoiceKeys(menu, cancel) {
  menu.addEventListener("keydown", (event) => {
    const options = [...menu.querySelectorAll(".choice-menu-option:not(:disabled)")];
    const index = options.indexOf(document.activeElement);
    if (event.key === "Escape") {
      event.preventDefault();
      cancel();
    } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const offset = event.key === "ArrowDown" ? 1 : -1;
      options[(index + offset + options.length) % options.length]?.focus();
    } else if (event.key === "Home" || event.key === "End") {
      event.preventDefault();
      options[event.key === "Home" ? 0 : options.length - 1]?.focus();
    }
  });
}

function updateControls() {
  const session = state.selectedSession;
  const sessionID = selectedSessionID();
  if (dockParent && sessionID !== dockParent) {
    setDockView(false);
    closeSideFrame();
    renderSideThreads();
  }
  elements.dockChat.disabled = elements.sideToggle.disabled =
    sideClient || !sessionID || !supportedMethods.has("session.side.inspect");
  elements.sideToggle.title = !sessionID ? "主对话发送首条消息后可打开侧聊" : "展开或收纳侧聊";
  const compacting = isCompacting(sessionID);
  const busy = state.sending || compacting || state.busySessions.has(sessionID);
  const pending = Boolean(session?.pending_turn_id);
  const storageFailure = session?.persistence_error;
  const credentialNeeded = Boolean(
    pending && state.credentialRequest?.sessionID === sessionID,
  );
  const enabled = Boolean(session) && !storageFailure;

  elements.sessionTitleText.textContent = session ? sessionDisplayName(session) : "未选择会话";
  elements.sessionTitle.title = session ? `重命名“${sessionDisplayName(session)}”` : "重命名会话";
  elements.manualCompactionStatus.hidden = !compacting;
  const operation = state.manualCompactions.get(sessionID)?.operation;
  const cancelling = operation?.cancel_requested || state.pendingCompactionCancels.has(operation?.operation_id);
  const compactLabel = cancelling ? "正在取消压缩" : "正在压缩历史";
  elements.manualCompactionLabel.textContent = compacting ? compactLabel + "…" : "";
  elements.cancelCompaction.hidden = !compacting || !operation?.operation_id || !supportedMethods.has("context.compact.cancel");
  elements.cancelCompaction.disabled = Boolean(cancelling);
  elements.sessionTitle.disabled = !enabled || state.sending || compacting;
  elements.newSession.disabled = state.sending;
  elements.promptInput.disabled = !enabled || busy || pending;
  if (elements.promptInput.disabled) closeCommandMenu();
  for (const checkbox of elements.skillsView.querySelectorAll('input[type="checkbox"]')) {
    checkbox.disabled = !enabled || busy || pending || checkbox.dataset.manual === "false";
  }
  elements.sendPrompt.disabled = !enabled || busy || pending;
  elements.stopTurn.hidden = compacting || !sessionID || !state.busySessions.has(sessionID);
  elements.modelMenuTrigger.disabled = elements.promptInput.disabled;
  elements.permissionMenuTrigger.disabled = !enabled || busy || pending;
  elements.sandboxMenuTrigger.disabled = busy || pending || !state.sandboxProfiles.length;

  if (session?.provider_id && session?.model_id) {
    const modelRef = `${session.provider_id}/${session.model_id}`;
    const model = state.models.find((item) => item.ref === modelRef);
    const hasEffort = Boolean(model?.effort_levels?.length);
    if (elements.modelMenuTrigger.disabled || elements.modelMenuTrigger.dataset.value !== modelRef ||
        (!hasEffort && !elements.effortMenu.hidden)) closeChoiceMenus();
    setChoiceMenuValue(
      elements.modelMenuTrigger,
      elements.modelMenuValue,
      elements.modelMenu,
      modelRef,
      hasEffort ? model.description.replace(/^DeepSeek-(.+)-(.+)$/, "DeepSeek $1 $2") : session.model_id,
    );
    elements.modelMenuTrigger.title = "选择模型：" + modelRef;
    elements.effortMenuTrigger.parentElement.hidden = !hasEffort;
    elements.effortMenuTrigger.disabled = elements.modelMenuTrigger.disabled || !hasEffort;
    if (hasEffort) {
      const effort = currentEffort();
      const label = effortLabels[effort] || effort || "默认";
      setChoiceMenuValue(elements.effortMenuTrigger, elements.effortMenuValue, elements.effortMenu, effort, label);
      elements.effortMenuTrigger.title = "推理强度：" + label;
    }
    if (!elements.modelMenu.hidden) renderModelDetails();
  }
  if (session?.permission_profile_id) {
    setChoiceMenuValue(
      elements.permissionMenuTrigger,
      elements.permissionMenuValue,
      elements.permissionMenu,
      session.permission_profile_id,
      permissionLabels[session.permission_profile_id] || session.permission_profile_id,
    );
  }
  if (session?.sandbox_mode) {
    setChoiceMenuValue(
      elements.sandboxMenuTrigger,
      elements.sandboxMenuValue,
      elements.sandboxMenu,
      session.sandbox_mode,
      sandboxLabels[session.sandbox_mode] || session.sandbox_mode,
    );
  }
  for (const button of elements.modeSelector.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.modeId === session?.mode_id));
    button.disabled = !enabled || busy || pending;
  }

  const proposed = session?.proposed_plan_status === "proposed";
  const continuationRequired = session?.pending_turn_pause_reason === "step_budget";
  const recoveryRequired = session?.pending_turn_pause_reason === "recovery_required";
  const pauseDetails = session?.pending_turn_pause_details || {};
  elements.planPanel.hidden = !proposed || busy;
  elements.recoveryPanel.hidden = (!pending && !storageFailure) || busy || credentialNeeded;
  elements.recoveryLabel.textContent = recoveryRequired ? "上次运行意外中断" : continuationRequired ? "需要你的决定" : "Turn 未完成";
  elements.recoveryTitle.textContent = recoveryRequired ? "检查工作区后恢复"
    : continuationRequired
    ? `已完成 ${pauseDetails.steps_completed || 0} 个模型步骤`
    : "重试或放弃当前 turn";
  const unknownAttempts = pauseDetails.unknown_attempts || [];
  elements.recoveryError.textContent = recoveryRequired
    ? unknownAttempts.length
      ? `${unknownAttempts.length} 个工具的执行结果未知，工作区可能已经被修改。原调用不会自动重放。`
      : "上次运行未正常结束。已完成的修改不会撤销，请确认工作区现状。"
    : continuationRequired
    ? "模型仍希望继续调用工具。当前状态已保存，是否继续执行？"
    : session?.pending_turn_error || "";
  const confirmationKey = `${sessionID}:${session?.pending_turn_id}`;
  if (!recoveryRequired || elements.recoveryConfirmed.dataset.turn !== confirmationKey) {
    elements.recoveryConfirmed.checked = false;
    elements.recoveryConfirmed.dataset.turn = confirmationKey;
  }
  elements.recoveryConfirmation.hidden = !recoveryRequired;
  elements.recoveryAttempts.hidden = !recoveryRequired || !unknownAttempts.length;
  elements.recoveryAttempts.replaceChildren(...unknownAttempts.map((attempt) => {
    const item = document.createElement("li");
    const details = document.createElement("details");
    const label = document.createElement("summary");
    label.textContent = `${attempt.tool_name} · ${attempt.call_id}`;
    const argumentsView = document.createElement("pre");
    argumentsView.textContent = JSON.stringify(attempt.arguments, null, 2);
    details.append(label, argumentsView);
    item.append(details);
    return item;
  }));
  elements.retryTurn.disabled = busy || (recoveryRequired && !elements.recoveryConfirmed.checked);
  elements.retryTurn.textContent = recoveryRequired ? "确认恢复" : continuationRequired
    ? `继续 ${pauseDetails.step_budget || 0} 步`
    : "重试";
  elements.retryTurn.hidden = Boolean(storageFailure);
  elements.abortTurn.hidden = Boolean(storageFailure);
  if (storageFailure) {
    elements.recoveryLabel.textContent = "存储故障";
    elements.recoveryTitle.textContent = "修复存储后重启服务";
    elements.recoveryError.textContent = storageFailure;
    elements.recoveryConfirmation.hidden = true;
  }
  elements.credentialPanel.hidden = !credentialNeeded || busy;
  elements.credentialTitle.textContent = credentialNeeded
    ? `配置 ${state.credentialRequest.providerID} API Key`
    : "配置 Provider API Key";
  elements.credentialError.textContent = credentialNeeded
    ? state.credentialRequest.error
    : "";
  elements.credentialPath.textContent = state.credentialsPath
    ? `将安全保存到 ${state.credentialsPath}`
    : "将安全保存到 Agent 凭据文件";
  elements.credentialKey.disabled = state.credentialSaving;
  elements.credentialSave.disabled = state.credentialSaving;
  elements.credentialAbort.disabled = state.credentialSaving;
  renderGoal();
  const status = storageFailure ? "存储故障" : compacting ? compactLabel :
    state.pendingApprovals.has(sessionID) ? "等待审批" : busy ? "运行中" : pending ? "等待处理" : sessionID ? "空闲" : "草稿";
  const rows = [
    ["会话", session ? sessionDisplayName(session) : "未选择"],
    ["状态", session ? status : "未选择"],
    ["模型", session?.model_id && `${session.provider_id}/${session.model_id}`],
    ["推理强度", currentEffort() || "未指定"],
    ["最近响应", responseLabel(session)],
    ["模式", session?.mode_id],
    ["权限", permissionLabels[session?.permission_profile_id] || session?.permission_profile_id],
    ["沙箱", sandboxLabels[session?.sandbox_mode] || session?.sandbox_mode],
  ];
  elements.statusValues.replaceChildren(...rows.flatMap(([label, value]) => {
    const key = document.createElement("dt");
    const detail = document.createElement("dd");
    key.textContent = label;
    detail.textContent = value || "未选择";
    return [key, detail];
  }));
}

function syncCredentialRequest(session) {
  const details = session?.pending_turn_error_details || {};
  if (
    session?.pending_turn_id &&
    details.action_required === "configure_api_key" &&
    details.provider_id
  ) {
    state.credentialRequest = {
      sessionID: session.session_id,
      providerID: details.provider_id,
      error: session.pending_turn_error || "API Key 无效或缺失",
    };
    return;
  }
  if (state.credentialRequest?.sessionID === session?.session_id) {
    state.credentialRequest = null;
  }
}

function conversationRoot() {
  let root = elements.conversation.querySelector(".conversation-inner");
  if (!root) {
    root = document.createElement("div");
    root.className = "conversation-inner";
    elements.conversation.replaceChildren(root);
  }
  return root;
}

function appendMessage(role, content, reasoning = "", itemKey = "") {
  const article = document.createElement("article");
  article.className = `message message-${role}`;
  if (itemKey) article.dataset.itemKey = itemKey;

  const header = document.createElement("div");
  header.className = "message-header";
  header.textContent = role === "user" ? "你" : "Agent";
  article.append(header);

  let reasoningBody = null;
  if (role === "assistant") {
    const details = document.createElement("details");
    details.className = "reasoning";
    details.hidden = !reasoning;
    const summary = document.createElement("summary");
    summary.textContent = "Thinking";
    reasoningBody = document.createElement("div");
    reasoningBody.className = "reasoning-body";
    reasoningBody.textContent = reasoning;
    details.append(summary, reasoningBody);
    article.append(details);
  }

  const body = document.createElement("div");
  body.className = "message-body";
  if (role === "assistant") {
    renderMarkdown(body, content);
  } else {
    appendSourceText(body, content, 0);
  }
  article.append(body);
  conversationRoot().append(article);
  return { article, body, reasoningBody, reasoningDetails: reasoningBody?.parentElement || null };
}

function appendSourceText(parent, text, start) {
  if (!text) return;
  const node = document.createTextNode(text);
  sourceOffsets.set(node, start);
  parent.append(node);
}

function appendInline(parent, text, start) {
  const pattern = /(`[^`\n]+`|\*\*[^*\n]+\*\*|\[[^\]\n]+\]\(https?:\/\/[^)\s]+\))/g;
  let cursor = 0;
  for (const match of text.matchAll(pattern)) {
    appendSourceText(parent, text.slice(cursor, match.index), start + cursor);
    const token = match[0];
    if (token.startsWith("`")) {
      const code = document.createElement("code");
      appendSourceText(code, token.slice(1, -1), start + match.index + 1);
      parent.append(code);
    } else if (token.startsWith("**")) {
      const strong = document.createElement("strong");
      appendSourceText(strong, token.slice(2, -2), start + match.index + 2);
      parent.append(strong);
    } else {
      const split = token.lastIndexOf("](");
      const link = document.createElement("a");
      appendSourceText(link, token.slice(1, split), start + match.index + 1);
      link.href = token.slice(split + 2, -1);
      link.target = "_blank";
      link.rel = "noreferrer noopener";
      parent.append(link);
    }
    cursor = match.index + token.length;
  }
  appendSourceText(parent, text.slice(cursor), start + cursor);
}

function tableCells(line) {
  let value = line.trim();
  if (value.startsWith("|")) value = value.slice(1);
  if (value.endsWith("|")) value = value.slice(0, -1);
  return value.split("|").map((cell) => cell.trim());
}

function isTableDivider(line) {
  const cells = tableCells(line);
  return cells.length > 1 && cells.every((cell) => /^:?-{3,}:?$/.test(cell));
}

function renderMarkdown(container, markdown) {
  container.classList.add("rendered-markdown");
  const lines = String(markdown || "").split("\n");
  let position = 0;
  const starts = lines.map(line => {
    const start = position;
    position += line.length + 1;
    return start;
  });
  const fragment = document.createDocumentFragment();
  let index = 0;

  while (index < lines.length) {
    const line = lines[index];
    const lineStart = starts[index];
    if (!line.trim()) {
      index += 1;
      continue;
    }
    if (line.startsWith("```")) {
      const codeLines = [];
      index += 1;
      while (index < lines.length && !lines[index].startsWith("```")) {
        codeLines.push(lines[index]);
        index += 1;
      }
      if (index < lines.length) index += 1;
      const pre = document.createElement("pre");
      const code = document.createElement("code");
      appendSourceText(code, codeLines.join("\n"), lineStart + line.length + 1);
      pre.append(code);
      fragment.append(pre);
      continue;
    }
    const heading = line.match(/^(#{1,4})\s+(.+)$/);
    if (heading) {
      const element = document.createElement(`h${heading[1].length}`);
      appendInline(element, heading[2], lineStart + line.length - heading[2].length);
      fragment.append(element);
      index += 1;
      continue;
    }
    if (line.includes("|") && index + 1 < lines.length && isTableDivider(lines[index + 1])) {
      const rowAt = (i, tag) => {
        const row = document.createElement("tr");
        let offset = 0;
        for (const value of tableCells(lines[i])) {
          const cell = document.createElement(tag);
          const start = lines[i].indexOf(value, offset);
          appendInline(cell, value, starts[i] + start);
          row.append(cell);
          offset = start + value.length;
        }
        return row;
      };
      const headerRow = rowAt(index, "th");
      const rows = [];
      index += 2;
      while (index < lines.length && lines[index].includes("|") && lines[index].trim()) {
        rows.push(rowAt(index, "td"));
        index += 1;
      }
      const wrap = document.createElement("div");
      wrap.className = "table-wrap";
      const table = document.createElement("table");
      const thead = document.createElement("thead");
      thead.append(headerRow);
      const tbody = document.createElement("tbody");
      tbody.append(...rows);
      table.append(thead, tbody);
      wrap.append(table);
      fragment.append(wrap);
      continue;
    }
    const unordered = line.match(/^\s*[-*]\s+(.+)$/);
    const ordered = line.match(/^\s*\d+[.]\s+(.+)$/);
    if (unordered || ordered) {
      const list = document.createElement(unordered ? "ul" : "ol");
      const matcher = unordered ? /^\s*[-*]\s+(.+)$/ : /^\s*\d+[.]\s+(.+)$/;
      while (index < lines.length) {
        const item = lines[index].match(matcher);
        if (!item) break;
        const li = document.createElement("li");
        appendInline(li, item[1], starts[index] + lines[index].length - item[1].length);
        list.append(li);
        index += 1;
      }
      fragment.append(list);
      continue;
    }
    if (line.startsWith("> ")) {
      const quote = document.createElement("blockquote");
      while (index < lines.length && lines[index].startsWith("> ")) {
        if (quote.childNodes.length) appendSourceText(quote, "\n", starts[index] - 1);
        appendInline(quote, lines[index].slice(2), starts[index] + 2);
        index += 1;
      }
      fragment.append(quote);
      continue;
    }
    if (/^---+$/.test(line.trim())) {
      fragment.append(document.createElement("hr"));
      index += 1;
      continue;
    }

    const paragraphLines = [line];
    index += 1;
    while (
      index < lines.length &&
      lines[index].trim() &&
      !/^(#{1,4})\s+/.test(lines[index]) &&
      !lines[index].startsWith("```") &&
      !/^\s*[-*]\s+/.test(lines[index]) &&
      !/^\s*\d+[.]\s+/.test(lines[index]) &&
      !lines[index].startsWith("> ") &&
      !(lines[index].includes("|") && index + 1 < lines.length && isTableDivider(lines[index + 1]))
    ) {
      paragraphLines.push(lines[index]);
      index += 1;
    }
    const paragraph = document.createElement("p");
    appendInline(paragraph, paragraphLines.join("\n"), lineStart);
    fragment.append(paragraph);
  }
  container.replaceChildren(fragment);
}

function renderMessages(messages) {
  state.itemElements.clear();
  const root = document.createElement("div");
  root.className = "conversation-inner";
  elements.conversation.replaceChildren(root);

  const historicalActivities = [];
  if (sideClient && forkBoundary !== null) {
    const origin = document.createElement("div");
    origin.className = "fork-origin";
    origin.textContent = sourceAnchor ? "引用原文" : "主聊分支";
    if (sourceAnchor) {
      const quote = document.createElement("blockquote");
      quote.textContent = window.frameElement?.dataset.quote || sourceQuote;
      const back = document.createElement("button");
      back.type = "button";
      back.className = "text-button";
      back.textContent = "回到原文";
      back.onclick = () => parent.postMessage({ type: "side.source" }, location.origin);
      origin.append(quote, back);
    }
    root.append(origin);
    messages = messages.slice(forkBoundary);
  }
  for (const [index, message] of messages.entries()) {
    if (message.role === "tool") {
      historicalActivities.push({
        title: `${message.tool_name || "tool"} 已完成`,
        detail: message.content || "",
        tone: "success",
      });
      continue;
    }
    if (message.role === "assistant" && !message.content && !message.reasoning_content) {
      for (const call of message.tool_calls || []) {
        historicalActivities.push({
          title: `${call.name} 已请求`,
          detail: compactJSON(call.arguments),
          tone: "neutral",
        });
      }
      continue;
    }
    const view = appendMessage(message.role, message.content || "", message.reasoning_content || "");
    if (!sideClient && message.content?.trim() && index < state.selectedSession.finished_message_count) {
      view.article.dataset.messageIndex = index;
      sourceTexts.set(view.article, message.content);
      const group = document.createElement("div");
      group.className = "message-followups";
      view.article.append(group);
    }
  }

  state.activities = historicalActivities.slice(-30);
  renderSideThreads();
  renderActivities();

  renderLiveItems(selectedSessionID());
  chatView.restorePosition();
}

function isCompacting(sessionID) {
  return state.manualCompactions.get(sessionID)?.active === true;
}

function applyManualCompaction(sessionID, active, sequence, operation) {
  // A session.read response can arrive after a newer live event.
  if (sequence < (state.manualCompactions.get(sessionID)?.sequence || 0)) return;
  state.manualCompactions.set(sessionID, { active: active === true, sequence, operation: active ? operation : null });
}

async function reconcileManualCompaction() {
  const { projection } = await rpc("session.read", { session_id: selectedSessionID() });
  applyManualCompaction(projection.session_id, projection.manual_compacting, projection.latest_sequence, projection.manual_compaction);
  updateControls();
  renderSessionList();
}

function loadProjection(projection) {
  if (!projection?.session_id) return;
  const sessionID = projection.session_id;
  const sequence = Number(projection.latest_sequence || 0);
  applyManualCompaction(sessionID, projection.manual_compacting, sequence, projection.manual_compaction);
  // Do not resurrect a request already resolved while session.read was in flight.
  if (sequence < (state.lastSequence.get(sessionID) || 0)) {
    renderApproval();
    return;
  }
  state.lastSequence.set(sessionID, sequence);
  setApproval(sessionID, projection.pending_approval);
  const turns = projection.turns || [];
  const activeTurn = [...turns]
    .reverse()
    .find((turn) => !["completed", "aborted"].includes(turn.status));
  const items = new Map();
  for (const item of activeTurn?.items || []) items.set(item.item_id, { ...item });
  state.liveItems.set(sessionID, items);
  const runtimeBusy = ["running_model", "waiting_approval", "running_tool"].includes(
    state.selectedSession?.runtime_state,
  );
  if (runtimeBusy || state.pendingApprovals.has(sessionID)) state.busySessions.add(sessionID);
  else state.busySessions.delete(sessionID);
}

function liveItemsFor(sessionID) {
  let items = state.liveItems.get(sessionID);
  if (!items) {
    items = new Map();
    state.liveItems.set(sessionID, items);
  }
  return items;
}

function renderLiveItems(sessionID) {
  if (!sessionID || sessionID !== selectedSessionID()) return;
  const groups = new Map();
  for (const item of liveItemsFor(sessionID).values()) {
    if (!["assistant_message", "reasoning", "plan"].includes(item.item_type)) continue;
    const key = `${item.turn_id}:step:${item.step}`;
    const group = groups.get(key) || { key, step: item.step };
    if (item.item_type === "reasoning") group.reasoning = item;
    else if (item.item_type === "plan") group.plan = item;
    else group.assistant = item;
    groups.set(key, group);
  }

  for (const group of [...groups.values()].sort((left, right) => left.step - right.step)) {
    let view = state.itemElements.get(group.key);
    if (!view) {
      view = appendMessage("assistant", "", "", group.key);
      state.itemElements.set(group.key, view);
    }
    const answerItem = group.plan || group.assistant;
    let content = answerItem?.content || "";
    if (!group.plan && state.selectedSession?.mode_id === "plan") {
      content = visiblePlanContent(content);
    }
    const streaming = [group.assistant, group.reasoning, group.plan].some(
      (item) => item?.status === "in_progress",
    );
    if (streaming) {
      view.body.classList.remove("rendered-markdown");
      view.body.textContent = content;
      view.body.classList.add("stream-caret");
    } else {
      view.body.classList.remove("stream-caret");
      renderMarkdown(view.body, content);
    }
    const reasoning = group.reasoning?.content || "";
    view.reasoningBody.textContent = reasoning;
    view.reasoningDetails.hidden = !reasoning;
  }
}

function compactJSON(value) {
  try {
    const text = JSON.stringify(value);
    return text.length > 240 ? `${text.slice(0, 237)}...` : text;
  } catch {
    return String(value);
  }
}

function addActivity(title, detail = "", tone = "neutral") {
  state.activities.push({ title, detail, tone });
  if (state.activities.length > 60) state.activities.splice(0, state.activities.length - 60);
  renderActivities();
}

function renderActivities() {
  const fragment = document.createDocumentFragment();
  for (const activity of [...state.activities].reverse()) {
    const item = document.createElement("div");
    item.className = "activity-item";
    item.dataset.tone = activity.tone;
    const dot = document.createElement("span");
    dot.className = "activity-dot";
    const content = document.createElement("div");
    const title = document.createElement("div");
    title.className = "activity-title";
    title.textContent = activity.title;
    content.append(title);
    if (activity.detail) {
      const detail = document.createElement("div");
      detail.className = "activity-detail";
      detail.textContent = activity.detail;
      detail.title = activity.detail;
      content.append(detail);
    }
    item.append(dot, content);
    fragment.append(item);
  }
  elements.activityList.replaceChildren(fragment);
}

function renderContext(context) {
  renderProjectRules(context.project_rules);
  renderLoadedSkills(context.skills);
  const total = Number(context.context_window_tokens || 0);
  const used = Number(context.estimated_tokens || 0);
  const percent = total > 0 ? Math.min(100, (used / total) * 100) : 0;
  elements.contextPercent.textContent = `${Math.round(percent)}%`;
  elements.contextTokens.textContent = `${formatTokens(used)} / ${formatTokens(total)} tokens`;
  elements.usageFill.style.width = `${percent}%`;

  const breakdown = context.breakdown || {};
  const categories = [
    ["System prompt", breakdown.system_prompt_tokens, "#70787c"],
    ["Tool definitions", breakdown.tool_definition_tokens, "#286f9e"],
    ["Project rules", breakdown.project_rules_tokens, "#7556a8"],
    ["Project memory", breakdown.project_memory_tokens, "#368486"],
    ["Skill catalog", breakdown.skill_catalog_tokens, "#336e87"],
    ["Loaded skills", breakdown.skill_body_tokens, "#986a14"],
    ["Conversation summary", breakdown.summary_tokens, "#9a6500"],
    ["Conversation", breakdown.conversation_tokens, "#168153"],
    ["Protocol overhead", breakdown.protocol_tokens, "#a63c3c"],
  ];
  const fragment = document.createDocumentFragment();
  for (const [label, value, color] of categories) {
    const row = document.createElement("div");
    row.className = "context-row";
    const swatch = document.createElement("span");
    swatch.className = "context-swatch";
    swatch.style.setProperty("--swatch", color);
    const name = document.createElement("span");
    name.textContent = label;
    const count = document.createElement("span");
    count.className = "context-value";
    count.textContent = formatTokens(value);
    row.append(swatch, name, count);
    fragment.append(row);
  }
  elements.contextBreakdown.replaceChildren(fragment);
  document.querySelector("#memory-snapshot").textContent =
    (context.project_memories || []).map(note => note.text).join("\n") || "本轮没有注入项目记忆";
  elements.contextMeta.textContent = [
    `Input budget ${formatTokens(context.input_budget)}`,
    `Reserved output ${formatTokens(context.reserve_output_tokens)}`,
    `Active ${context.active_messages || 0} · Summarized ${context.summarized_messages || 0}`,
  ].join("\n");
}

function resetContext() {
  renderContext({ breakdown: {} });
}

function closeHistorySummary() {
  state.historySummaryRequest++;
  elements.historySummary.open = false;
  elements.historySummaryText.textContent = "";
}

async function refreshHistorySummary() {
  const request = ++state.historySummaryRequest;
  const sessionID = selectedSessionID();
  const view = elements.historySummaryText;
  if (!elements.historySummary.open) { view.textContent = ""; return; }
  if (!sessionID) { view.textContent = "尚无历史压缩摘要"; return; }
  if (!supportedMethods.has("context.summary")) {
    view.textContent = "请重启服务并刷新页面，以查看已保存的摘要";
    return;
  }
  view.textContent = "正在读取摘要…";
  let text;
  try {
    const { summary } = await rpc("context.summary", { session_id: sessionID });
    text = summary.text ? `覆盖最早的 ${summary.summarized_messages} 条消息\n\n${summary.text}` : "尚无历史压缩摘要";
  } catch (error) {
    text = "无法读取摘要：" + error.message;
  }
  if (request === state.historySummaryRequest && sessionID === selectedSessionID() && elements.historySummary.open) {
    view.textContent = text;
  }
}

function renderProjectRules(rules) {
  const labels = { loaded: "已加载", empty: "文件为空", missing: "未找到文件", error: "加载失败" };
  elements.rulesView.dataset.status = rules?.status || "not_recorded";
  elements.rulesView.textContent = rules ? [
    `${rules.source} · ${labels[rules.status] || rules.status}`,
    `作用域 ${rules.scope} · ${rules.size_bytes} bytes`,
    rules.sha256 ? `SHA-256 ${rules.sha256}` : "",
    rules.error || "",
  ].filter(Boolean).join("\n") : "尚无规则快照";
}

function renderSkills(catalog) {
  state.skillCatalog = catalog;
  const fragment = document.createDocumentFragment();
  const summary = document.createElement("p");
  summary.className = "skills-summary";
  const skills = catalog.skills || [];
  summary.textContent = catalog.status === "error" ? "目录读取失败" :
    catalog.status === "missing" ? "未发现 Skill" : `${skills.length} 项可用 · 下轮已选 ${state.selectedSkills.size} 项`;
  fragment.append(summary);
  const list = document.createElement("ul");
  for (const skill of skills) {
    const item = document.createElement("li");
    const name = document.createElement("strong");
    name.textContent = skill.name;
    const label = document.createElement("label");
    label.className = "skill-choice";
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.dataset.manual = String(skill.user_invocable);
    checkbox.value = skill.name;
    checkbox.checked = state.selectedSkills.has(skill.name);
    checkbox.setAttribute("aria-label", `下轮使用 ${skill.name}`);
    checkbox.addEventListener("change", () => {
      if (checkbox.checked && state.selectedSkills.size >= 8) {
        checkbox.checked = false;
        showToast("每轮最多选择 8 个 Skill");
        return;
      }
      if (checkbox.checked) state.selectedSkills.add(skill.name);
      else state.selectedSkills.delete(skill.name);
      summary.textContent = `${skills.length} 项可用 · 下轮已选 ${state.selectedSkills.size} 项`;
    });
    label.append(checkbox, name);
    const description = document.createElement("p");
    description.textContent = skill.description;
    const source = document.createElement("small");
    source.textContent = skill.path;
    source.title = `Frontmatter SHA-256: ${skill.frontmatter_sha256}`;
    if (!skill.automatic || !skill.user_invocable) {
      name.textContent += !skill.automatic && !skill.user_invocable ? " · 不可调用" : !skill.automatic ? " · 仅手动" : " · 仅自动";
    }
    item.append(label, description, source);
    list.append(item);
  }
  fragment.append(list);
  for (const issue of catalog.diagnostics || []) {
    const diagnostic = document.createElement("p");
    diagnostic.className = `skills-diagnostic ${issue.severity === "warning" ? "warning" : "error"}`;
    diagnostic.textContent = `${issue.path}: ${issue.message}`;
    fragment.append(diagnostic);
  }
  elements.skillsView.replaceChildren(fragment);
  updateControls();
}

function renderLoadedSkills(snapshot) {
  const fragment = document.createDocumentFragment();
  const heading = document.createElement("strong");
  heading.textContent = "最近 Turn · 已加载";
  fragment.append(heading);
  const loaded = snapshot?.loaded || [];
  if (!loaded.length) {
    const empty = document.createElement("p");
    empty.textContent = snapshot ? "未加载正文" : "尚无 Skill 快照";
    fragment.append(empty);
  }
  for (const skill of loaded) {
    const entry = document.createElement("details");
    const title = document.createElement("summary");
    title.textContent = `${skill.name} · ${skill.reason === "manual" ? "手动" : "模型选择"}`;
    const source = document.createElement("p");
    source.textContent = `${skill.path}\n${skill.scope} · ${skill.size_bytes} bytes\nSHA-256 ${skill.sha256}`;
    entry.append(title, source);
    fragment.append(entry);
  }
  if (snapshot?.error) {
    const error = document.createElement("p");
    error.className = "skills-diagnostic error";
    error.textContent = snapshot.error;
    fragment.append(error);
  }
  elements.loadedSkills.replaceChildren(fragment);
}

async function refreshSkills() {
  if (elements.refreshSkills.disabled) return;
  elements.refreshSkills.disabled = true;
  elements.skillsView.setAttribute("aria-busy", "true");
  try {
    const result = await rpc("skills.list");
    const available = new Set(result.catalog.skills.map(skill => skill.name));
    for (const name of state.selectedSkills) {
      if (!available.has(name)) {
        state.selectedSkills.delete(name);
        showToast(`Skill 已不可用，移除下轮选择：${name}`);
      }
    }
    renderSkills(result.catalog);
  } catch (error) {
    elements.skillsView.textContent = `Skills 目录暂不可用：${error.message}`;
  } finally {
    elements.skillsView.removeAttribute("aria-busy");
    elements.refreshSkills.disabled = false;
  }
}

function renderGoal() {
  const fragment = document.createDocumentFragment();
  const sessionID = selectedSessionID();
  const busy = sessionID ? state.busySessions.has(sessionID) : false;
  const pending = Boolean(state.selectedSession?.pending_turn_id);
  elements.clearGoal.disabled = !state.currentGoal || busy || pending;
  if (!state.selectedSession || !state.currentGoal) {
    const empty = document.createElement("div");
    empty.className = "goal-empty";
    empty.textContent = state.selectedSession ? "没有当前目标" : "选择会话后显示";
    fragment.append(empty);
  } else {
    const objective = document.createElement("strong");
    objective.className = "goal-objective";
    objective.textContent = state.currentGoal.objective;
    const status = document.createElement("span");
    status.className = "goal-status";
    status.dataset.status = state.currentGoal.status;
    status.textContent = state.currentGoal.status === "completed" ? "已完成" : "进行中";
    const steps = document.createElement("div");
    steps.className = "goal-steps";
    for (const goalStep of state.currentGoal.steps || []) {
      const step = document.createElement("div");
      step.className = "goal-step";
      step.dataset.status = goalStep.status;
      step.textContent = goalStep.description;
      steps.append(step);
    }
    fragment.append(objective, status, steps);
  }
  elements.goalView.replaceChildren(fragment);
}

function renderPermissionGrants() {
  const fragment = document.createDocumentFragment();
  elements.clearPermissionGrants.disabled = !state.selectedSession || !state.permissionGrants.length;
  if (!state.selectedSession || !state.permissionGrants.length) {
    const empty = document.createElement("div");
    empty.className = "permission-grant-empty";
    empty.textContent = state.selectedSession ? "没有本次运行授权" : "选择会话后显示";
    fragment.append(empty);
  } else {
    for (const grant of state.permissionGrants) {
      const row = document.createElement("div");
      row.className = "permission-grant-row";
      const copy = document.createElement("div");
      copy.className = "permission-grant-copy";
      const action = document.createElement("strong");
      action.textContent = grant.action;
      const resource = document.createElement("span");
      resource.textContent = grant.resource;
      resource.title = grant.description || grant.resource;
      copy.append(action, resource);
      const revoke = document.createElement("button");
      revoke.className = "icon-button permission-grant-revoke";
      revoke.type = "button";
      revoke.textContent = "×";
      revoke.title = `撤销 ${grant.action} ${grant.resource}`;
      revoke.setAttribute("aria-label", revoke.title);
      revoke.addEventListener("click", () => revokePermissionGrant(grant));
      row.append(copy, revoke);
      fragment.append(row);
    }
  }
  elements.permissionGrantList.replaceChildren(fragment);
}

async function refreshContext() {
  const sessionID = selectedSessionID();
  if (!sessionID) return resetContext();
  try {
    const result = await rpc("context.inspect", { session_id: sessionID });
    if (sessionID === selectedSessionID()) renderContext(result.context || {});
  } catch (error) {
    addActivity("上下文读取失败", error.message, "warning");
  }
}

function renderVerification(evidence = null) {
  const labels = {
    no_evidence: "暂无修改或验证记录", unverified: "未验证或有检查未执行",
    checks_passed: "已记录成功检查 · 非任务验收", failed: "检查失败",
    stale: "检查后又发生修改", unknown: "执行结果未知",
  };
  const status = document.createElement("p");
  status.className = "verification-status";
  status.dataset.status = evidence?.status || "no_evidence";
  status.textContent = labels[status.dataset.status] || status.dataset.status;
  const list = document.createElement("ul");
  for (const change of evidence?.changed_files || []) {
    const row = document.createElement("li");
    row.textContent = `修改：${change.path}`;
    list.append(row);
  }
  const results = { passed: "成功", failed: "失败", unknown: "未知", not_run: "未执行" };
  for (const check of evidence?.checks || []) {
    const row = document.createElement("li");
    const command = document.createElement("code");
    command.textContent = check.argv.map(arg => /[\s"']/.test(arg) ? JSON.stringify(arg) : arg).join(" ");
    const detail = document.createElement("small");
    detail.textContent = `${results[check.status] || check.status} · exit ${check.exit_code ?? "未知"} · ${check.cwd}`;
    const time = document.createElement("small");
    time.textContent = `${check.finished_at ? `记录于 ${formatTime(check.finished_at)}` : "时间未记录"}${check.freshness === "stale" ? " · 此后有修改" : ""}`;
    row.append(command, detail, time);
    list.append(row);
  }
  for (const attempt of evidence?.unknown_attempts || []) {
    const row = document.createElement("li");
    row.textContent = `结果未确认：${attempt.tool_name} · ${attempt.call_id}`;
    list.append(row);
  }
  const scope = document.createElement("small");
  scope.textContent = evidence?.turn_id
    ? `Turn ${evidence.turn_id.split(":").pop()} · 仅本轮已追踪的 patch；外部、命令内修改及测试覆盖未知。` : "";
  elements.verificationView.replaceChildren(status, list, scope);
}

async function refreshVerification() {
  const sessionID = selectedSessionID();
  const request = ++state.verificationRequest;
  if (!sessionID) return renderVerification();
  try {
    const result = await rpc("verification.read", { session_id: sessionID });
    if (sessionID === selectedSessionID() && request === state.verificationRequest) renderVerification(result.verification);
  } catch (error) {
    addActivity("验证证据读取失败", error.message, "warning");
  }
}

async function refreshPermissionGrants() {
  const sessionID = selectedSessionID();
  if (!sessionID) {
    state.permissionGrants = [];
    renderPermissionGrants();
    return;
  }
  try {
    const result = await rpc("permission.grants.list", { session_id: sessionID });
    if (sessionID === selectedSessionID()) {
      state.permissionGrants = result.grants || [];
      renderPermissionGrants();
    }
  } catch (error) {
    addActivity("运行时授权读取失败", error.message, "warning");
  }
}

async function refreshGoal() {
  const sessionID = selectedSessionID();
  if (!sessionID) {
    state.currentGoal = null;
    renderGoal();
    return;
  }
  try {
    const result = await rpc("goal.read", { session_id: sessionID });
    if (sessionID === selectedSessionID()) {
      state.currentGoal = result.goal || null;
      renderGoal();
    }
  } catch (error) {
    addActivity("目标读取失败", error.message, "warning");
  }
}

async function clearGoal() {
  const sessionID = selectedSessionID();
  if (!sessionID || !state.currentGoal) return;
  try {
    await rpc("goal.clear", { session_id: sessionID });
    await refreshGoal();
  } catch (error) {
    showToast(`无法清除目标：${error.message}`);
  }
}

async function revokePermissionGrant(grant) {
  const sessionID = selectedSessionID();
  if (!sessionID) return;
  try {
    await rpc("permission.grant.revoke", {
      session_id: sessionID,
      action: grant.action,
      resource: grant.resource,
    });
    await refreshPermissionGrants();
  } catch (error) {
    showToast(`无法撤销授权：${error.message}`);
  }
}

async function clearPermissionGrants() {
  const sessionID = selectedSessionID();
  if (!sessionID || !state.permissionGrants.length) return;
  try {
    await rpc("permission.grants.clear", { session_id: sessionID });
    await refreshPermissionGrants();
  } catch (error) {
    showToast(`无法清空授权：${error.message}`);
  }
}

let sessionListRevision = 0;
async function refreshSessions() {
  const revision = ++sessionListRevision;
  const opened = dockSession;
  const result = await rpc("session.list");
  if (revision !== sessionListRevision) return;
  state.sessions = result.sessions || [];
  if (opened && opened === dockSession && (!sessionSummary(opened) || sessionSummary(opened).archived)) {
    closeSideFrame();
  }
  renderSideThreads();
  renderSessionList();
}

async function selectSession(sessionID) {
  if (state.sending) return;
  closeCommandMenu();
  const summary = sessionSummary(sessionID);
  if (!summary) return;
  const navigation = ++state.navigationRevision;
  state.renamingSessionID = null;
  closeSessionMenu();
  cancelSessionRename();
  try {
    if (!summary.active) {
      await rpc("session.resume", { session_id: sessionID });
      summary.active = true;
    }
    const result = await rpc("session.read", { session_id: sessionID });
    if (navigation !== state.navigationRevision) return;
    closeHistorySummary();
    state.selectedSession = result.session;
    chatView.open(sessionID);
    if (sideClient) {
      forkBoundary = result.session.fork_message_count;
      if (sourceAnchor) {
        const raw = result.messages[sourceAnchor.message_index]?.content || "";
        sourceQuote = [...raw].slice(sourceAnchor.start, sourceAnchor.start + sourceAnchor.length).join("");
      }
    }
    state.draftCreation = null;
    state.selectedSkills.clear();
    if (state.skillCatalog) renderSkills(state.skillCatalog);
    state.verificationRequest += 1;
    renderVerification(result.verification);
    state.currentGoal = null;
    renderGoal();
    state.permissionGrants = [];
    renderPermissionGrants();
    loadProjection(result.projection);
    syncCredentialRequest(state.selectedSession);
    state.attentionSessions.delete(sessionID);
    renderMessages(result.messages || []);
    updateControls();
    renderSessionList();
    closeOverlays();
    await refreshContext();
    await refreshGoal();
    await refreshPermissionGrants();
  } catch (error) {
    showToast(`无法打开会话：${error.message}`);
  }
}

function createSession() {
  if (state.sending) return;
  closeCommandMenu();
  // Repeated clicks on New must not discard an unsent draft.
  if (state.selectedSession && !selectedSessionID()) {
    closeOverlays();
    elements.promptInput.focus();
    return;
  }
  state.navigationRevision += 1;
  closeHistorySummary();
  const model = state.models.find((item) => item.ref === elements.modelMenuTrigger.dataset.value) || state.models[0];
  const previous = state.selectedSession;
  state.selectedSession = {
    session_id: null, title: "", message_count: 0,
    provider_id: model?.provider_id, model_id: model?.model_id,
    reasoning_effort: previous?.reasoning_effort || model?.default_effort,
    mode_id: previous?.mode_id || "build",
    permission_profile_id: elements.permissionMenuTrigger.dataset.value,
    sandbox_mode: elements.sandboxMenuTrigger.dataset.value,
  };
  state.draftCreation = null;
  state.currentGoal = null;
  state.selectedSkills.clear();
  if (state.skillCatalog) renderSkills(state.skillCatalog);
  state.permissionGrants = [];
  renderApproval();
  state.credentialRequest = null;
  state.renamingSessionID = null;
  chatView.open(null);
  cancelSessionRename();
  closeSessionMenu();
  renderMessages([]);
  resetContext();
  state.verificationRequest += 1;
  renderVerification();
  renderGoal();
  renderPermissionGrants();
  updateControls();
  renderSessionList();
  closeOverlays();
  elements.promptInput.focus();
}

function beginSessionRename() {
  const session = state.selectedSession;
  if (!session) return;
  closeChoiceMenus();
  elements.sessionTitleInput.value = session.title || sessionDisplayName(session);
  elements.sessionTitle.hidden = true;
  elements.sessionRenameForm.hidden = false;
  elements.sessionTitleInput.focus();
  elements.sessionTitleInput.select();
}

async function beginSidebarRename(sessionID) {
  closeSessionMenu();
  const summary = sessionSummary(sessionID);
  if (!summary) return;
  try {
    if (!summary.active) {
      await rpc("session.resume", { session_id: sessionID });
      summary.active = true;
    }
    state.renamingSessionID = sessionID;
    renderSessionList();
    const input = elements.sessionList.querySelector(".session-inline-rename input");
    input?.focus();
    input?.select();
  } catch (error) {
    showToast(`无法重命名会话：${error.message}`);
  }
}

function cancelSidebarRename() {
  const sessionID = state.renamingSessionID;
  state.renamingSessionID = null;
  renderSessionList();
  elements.sessionList
    .querySelector(`.session-row[data-session-id="${sessionID}"] .session-actions`)
    ?.focus();
}

function validateSessionTitle(title) {
  if (!title) return "会话名称不能为空";
  if (title.length > 80) return "会话名称最多 80 个字符";
  return "";
}

async function saveSessionTitle(sessionID, title) {
  await rpc("session.rename", { session_id: sessionID, title });
  updateSessionSummary(sessionID, { title });
  if (sessionID === selectedSessionID()) {
    state.selectedSession.title = title;
    updateControls();
  }
}

async function renameSidebarSession(event, sessionID, input, saveButton) {
  event.preventDefault();
  const title = input.value.trim();
  const error = validateSessionTitle(title);
  if (error) {
    showToast(error);
    input.focus();
    return;
  }
  if (title === sessionSummary(sessionID)?.title) {
    cancelSidebarRename();
    return;
  }
  input.disabled = true;
  saveButton.disabled = true;
  try {
    await saveSessionTitle(sessionID, title);
    state.renamingSessionID = null;
    renderSessionList();
  } catch (rpcError) {
    input.disabled = false;
    saveButton.disabled = false;
    input.focus();
    showToast(`重命名失败：${rpcError.message}`);
  }
}

function cancelSessionRename() {
  elements.sessionRenameForm.hidden = true;
  elements.sessionTitle.hidden = false;
  elements.sessionTitleInput.disabled = false;
  elements.sessionRenameSave.disabled = false;
}

async function renameSession(event) {
  event.preventDefault();
  const sessionID = selectedSessionID();
  const title = elements.sessionTitleInput.value.trim();
  const error = validateSessionTitle(title);
  if (!state.selectedSession || error) {
    showToast(error || "未选择会话");
    elements.sessionTitleInput.focus();
    return;
  }
  if (title === state.selectedSession.title) {
    cancelSessionRename();
    return;
  }
  if (!sessionID) {
    state.selectedSession.title = title;
    cancelSessionRename();
    updateControls();
    return;
  }

  elements.sessionTitleInput.disabled = true;
  elements.sessionRenameSave.disabled = true;
  try {
    await saveSessionTitle(sessionID, title);
    cancelSessionRename();
  } catch (error) {
    elements.sessionTitleInput.disabled = false;
    elements.sessionRenameSave.disabled = false;
    elements.sessionTitleInput.focus();
    showToast(`重命名失败：${error.message}`);
  }
}

function visiblePlanContent(raw) {
  const startTag = "<proposed_plan>";
  const endTag = "</proposed_plan>";
  const start = raw.indexOf(startTag);
  if (start < 0) return "";
  let body = raw.slice(start + startTag.length);
  const end = body.indexOf(endTag);
  if (end >= 0) return body.slice(0, end);
  for (let length = Math.min(endTag.length - 1, body.length); length > 0; length -= 1) {
    if (endTag.startsWith(body.slice(-length))) return body.slice(0, -length);
  }
  return body;
}

async function startTurn(userInput) {
  let sessionID = selectedSessionID();
  if (!state.selectedSession || state.sending || isCompacting(sessionID) || state.busySessions.has(sessionID) || state.selectedSession.pending_turn_id || !userInput.trim()) return;
  const text = userInput.trim();
  const token = text.split(/\s/u, 1)[0].toLowerCase();
  const command = composerCommands.find(item => item.name === token);
  closeCommandMenu();
  const reason = unavailableReason(command);
  if (reason) {
    showToast(reason);
    return;
  }
  if (!command && /^\/[a-z0-9_-]*$/iu.test(token)) {
    showToast("未知快捷命令：" + token);
    return;
  }
  if (command?.run || command?.choices) {
    if (sideClient && command.name === "/new") { showToast("请在主聊选中原文新建侧聊"); return; }
    if (text.length !== token.length) {
      showToast(command.name + " 不接受参数");
      return;
    }
    chatView.setText("");
    if (command.choices) openCommandChoices(command);
    else command.run();
    return;
  }
  const compact = command?.name === "/compact";
  const {mode_id, provider_id, model_id, reasoning_effort} = state.selectedSession;
  const skills = [...state.selectedSkills];
  state.navigationRevision += 1;
  state.sending = true;
  let optimisticMessage = null;
  updateControls();
  try {
    if (compact) {
      if (!sessionID) {
        showToast("还没有可压缩的对话历史");
        return;
      }
      const focus = text.slice("/compact".length).trim();
      showToast("正在用当前模型压缩历史…");
      const { context } = await rpc(command.method, { session_id: sessionID, focus });
      if (selectedSessionID() === sessionID) {
        if (elements.promptInput.value.trim() === text) chatView.setText("");
        await refreshContext();
      }
      showToast(context.compacted_messages
        ? `已压缩：约 ${context.estimated_tokens_before_compaction} → ${context.estimated_tokens} tokens`
        : "没有新的已完成历史可压缩");
      return;
    }
    if (!sessionID) {
      const draft = state.selectedSession;
      state.draftCreation ||= { id: requestID(), params: {
        title: draft.title || Array.from(text.replace(/\s+/g, " ")).slice(0, 60).join(""),
        model_ref: `${draft.provider_id}/${draft.model_id}`,
        reasoning_effort: draft.reasoning_effort || undefined,
        mode_id: draft.mode_id, permission_profile_id: draft.permission_profile_id,
        sandbox_mode: draft.sandbox_mode,
        ...(sideClient ? { parent_session_id: sideParent, through: forkBoundary, anchor: sourceAnchor } : {}),
      }};
      const result = await rpc("session.create", state.draftCreation.params, state.draftCreation.id);
      closeHistorySummary();
      state.selectedSession = result.session;
      sessionID = result.session.session_id;
      chatView.adopt(sessionID);
      if (sideClient) parent.postMessage({ type: "side.created", sessionID }, location.origin);
      state.draftCreation = null;
      await refreshSessions();
    }
    optimisticMessage = appendMessage("user", text).article;
    state.liveItems.set(sessionID, new Map());
    state.itemElements.clear();
    state.credentialRequest = null;
    state.busySessions.add(sessionID);
    state.verificationRequest += 1;
    renderVerification();
    updateControls();
    renderSessionList();
    await rpc("turn.start", {
      session_id: sessionID, user_input: text, skills, expected_mode_id: mode_id,
      expected_model_ref: `${provider_id}/${model_id}`,
      expected_reasoning_effort: reasoning_effort || undefined,
    });
    chatView.accepted();
    state.selectedSkills.clear();
    if (state.skillCatalog) renderSkills(state.skillCatalog);
  } catch (error) {
    if (compact) {
      if (error.code === "compaction_cancelled") {
        showToast("本次压缩已取消，原上下文未变");
        return;
      }
      addActivity(eventLabel(sessionID, "上下文压缩失败"), error.message, "danger");
      showToast(`压缩失败：${error.message}`);
      return;
    }
    state.busySessions.delete(sessionID);
    if (!sessionID && error.code === "invalid_params") state.draftCreation = null;
    optimisticMessage?.remove();
    addActivity("Turn 启动失败", error.message, "danger");
    showToast(error.message);
  } finally {
    state.sending = false;
    updateControls();
    renderSessionList();
  }
}

async function switchMode(modeID) {
  const sessionID = selectedSessionID();
  if (!sessionID && state.selectedSession) {
    state.selectedSession.mode_id = modeID;
    updateControls();
    return;
  }
  if (!sessionID || modeID === state.selectedSession.mode_id) return;
  state.sending = true;
  updateControls();
  try {
    await rpc("mode.switch", { session_id: sessionID, mode_id: modeID });
  } catch (error) {
    showToast(`模式切换失败：${error.message}`);
  } finally {
    state.sending = false;
    updateControls();
  }
}

async function switchModel(modelRef, effort) {
  const sessionID = selectedSessionID();
  const model = state.models.find((item) => item.ref === modelRef);
  if (!model || state.sending || (model.ref === elements.modelMenuTrigger.dataset.value && !effort)) return;
  if (!sessionID && state.selectedSession) {
    Object.assign(state.selectedSession, {provider_id: model.provider_id, model_id: model.model_id,
      reasoning_effort: effort || model.default_effort});
    updateControls();
    return;
  }
  if (!sessionID) return;
  state.sending = true;
  updateControls();
  try {
    await rpc("model.switch", {session_id: sessionID, model_ref: modelRef, reasoning_effort: effort});
  } catch (error) {
    showToast(`模型切换失败：${error.message}`);
  } finally {
    state.sending = false;
    updateControls();
  }
}

async function switchPermissionProfile(profileID) {
  const sessionID = selectedSessionID();
  if (!sessionID && state.selectedSession) {
    state.selectedSession.permission_profile_id = profileID;
    updateControls();
    return;
  }
  if (!sessionID || profileID === state.selectedSession.permission_profile_id) return;
  state.sending = true;
  updateControls();
  try {
    await rpc("permission.switch", { session_id: sessionID, profile_id: profileID });
  } catch (error) {
    showToast(`权限切换失败：${error.message}`);
  } finally {
    state.sending = false;
    updateControls();
  }
}

async function switchSandbox(mode) {
  const sessionID = selectedSessionID();
  if (!sessionID) {
    if (state.selectedSession) state.selectedSession.sandbox_mode = mode;
    setChoiceMenuValue(
      elements.sandboxMenuTrigger,
      elements.sandboxMenuValue,
      elements.sandboxMenu,
      mode,
      sandboxLabels[mode] || mode,
    );
    updateControls();
    return;
  }
  if (mode === state.selectedSession.sandbox_mode) return;
  try {
    await rpc("sandbox.switch", { session_id: sessionID, mode });
  } catch (error) {
    updateControls();
    showToast(`沙箱切换失败：${error.message}`);
  }
}

async function resolveApproval(decision) {
  const sessionID = selectedSessionID();
  const approval = state.pendingApprovals.get(sessionID);
  if (!approval || approval.submitting) return;
  approval.submitting = true;
  renderApproval();
  try {
    await rpc("approval.resolve", {
      session_id: sessionID,
      approval_request_id: approval.payload.request_id,
      decision,
    });
    if (state.pendingApprovals.get(sessionID) === approval) setApproval(sessionID, null);
  } catch (error) {
    if (state.pendingApprovals.get(sessionID) !== approval) return;
    approval.submitting = false;
    if (sessionID !== selectedSessionID()) return;
    showToast(`审批失败：${error.message}`);
    renderApproval();
    await selectSession(sessionID);
  }
}

function setApproval(sessionID, payload) {
  const current = state.pendingApprovals.get(sessionID);
  if (!payload?.request_id) state.pendingApprovals.delete(sessionID);
  else if (current?.payload.request_id !== payload.request_id) {
    state.pendingApprovals.set(sessionID, { payload, submitting: false });
  }
  if (sessionID === selectedSessionID()) renderApproval();
}

function renderApproval() {
  const approval = state.pendingApprovals.get(selectedSessionID());
  if (!approval) {
    elements.approvalPanel.hidden = true;
    elements.approvalTitle.textContent = "";
    elements.approvalDetails.textContent = "";
    return;
  }
  const { payload } = approval;
  elements.approvalTitle.textContent = payload.description || `${payload.tool_name}: ${payload.action}`;
  const details = payload.details || {};
  if (details.patch_preview) {
    elements.approvalDetails.textContent = details.patch_preview;
  } else if (details.argv) {
    const lines = [compactJSON(details.argv), `cwd: ${details.cwd || "."}`];
    if (details.sandbox) {
      lines.push(
        `sandbox: ${details.sandbox.mode}`,
        `write: ${details.sandbox.filesystem_write}; network: ${details.sandbox.network}`,
      );
    }
    elements.approvalDetails.textContent = lines.join("\n");
  } else {
    elements.approvalDetails.textContent = payload.resource || "";
  }
  for (const button of elements.approvalPanel.querySelectorAll("button")) button.disabled = approval.submitting;
  elements.approvalPanel.hidden = false;
}

async function executePlan() {
  const sessionID = selectedSessionID();
  if (!sessionID) return;
  try {
    elements.planPanel.hidden = true;
    state.busySessions.add(sessionID);
    updateControls();
    renderSessionList();
    await rpc("plan.execute", { session_id: sessionID });
  } catch (error) {
    state.busySessions.delete(sessionID);
    updateControls();
    renderSessionList();
    showToast(`计划执行失败：${error.message}`);
  }
}

async function revisePlan() {
  const sessionID = selectedSessionID();
  if (!sessionID) return;
  try {
    await rpc("plan.revise", { session_id: sessionID });
    elements.planPanel.hidden = true;
    state.selectedSession.proposed_plan_status = "revising";
    updateControls();
    elements.promptInput.focus();
  } catch (error) {
    showToast(`计划修改失败：${error.message}`);
  }
}

async function retryTurn() {
  const sessionID = selectedSessionID();
  if (!sessionID) return;
  const recoveryRequired = state.selectedSession?.pending_turn_pause_reason === "recovery_required";
  if (recoveryRequired && !elements.recoveryConfirmed.checked) return;
  try {
    state.busySessions.add(sessionID);
    state.liveItems.set(sessionID, new Map());
    state.itemElements.clear();
    updateControls();
    renderSessionList();
    await rpc(recoveryRequired ? "turn.recover" : "turn.retry", { session_id: sessionID });
  } catch (error) {
    state.busySessions.delete(sessionID);
    updateControls();
    renderSessionList();
    showToast(`重试失败：${error.message}`);
  }
}

async function saveCredential(event) {
  event.preventDefault();
  const request = state.credentialRequest;
  const apiKey = elements.credentialKey.value.trim();
  if (!request || request.sessionID !== selectedSessionID() || !apiKey) return;
  state.credentialSaving = true;
  updateControls();
  try {
    const result = await rpc("provider.credential.set", {
      session_id: request.sessionID,
      api_key: apiKey,
    });
    elements.credentialKey.value = "";
    state.credentialRequest = null;
    state.selectedSession = result.session;
    if (result.credentials_path) state.credentialsPath = result.credentials_path;
    void refreshModels(true);
    addActivity(
      `${result.provider_id} 凭据已保存`,
      result.credentials_path || "Agent 凭据文件",
      "success",
    );
    showToast("API Key 已保存，正在重试当前 Turn");
  } catch (error) {
    showToast(`API Key 保存失败：${error.message}`);
    return;
  } finally {
    state.credentialSaving = false;
    updateControls();
  }
  await retryTurn();
}

async function abortTurn() {
  const sessionID = selectedSessionID();
  if (!sessionID) return;
  try {
    await rpc("turn.abort", { session_id: sessionID });
  } catch (error) {
    showToast(`放弃失败：${error.message}`);
  }
}

async function cancelManualCompaction() {
  const sessionID = selectedSessionID();
  const op = state.manualCompactions.get(sessionID)?.operation;
  const id = op?.operation_id;
  if (!id || op.cancel_requested || state.pendingCompactionCancels.has(id) || !supportedMethods.has("context.compact.cancel")) return;
  state.pendingCompactionCancels.add(id);
  updateControls();
  try {
    await rpc("context.compact.cancel", { session_id: sessionID, operation_id: id });
    // Acknowledgement is not completion; read the live state, including if the ID already expired.
    if (selectedSessionID() === sessionID) await reconcileManualCompaction();
  } catch (error) {
    if (selectedSessionID() === sessionID) showToast(`取消请求失败：${error.message}`);
  } finally {
    state.pendingCompactionCancels.delete(id);
    updateControls();
  }
}

async function interruptTurn() {
  const sessionID = selectedSessionID();
  if (!sessionID) return;
  try {
    await rpc("turn.interrupt", { session_id: sessionID });
    addActivity("已请求停止", shortSessionID(sessionID), "warning");
  } catch (error) {
    showToast(`停止失败：${error.message}`);
  }
}

function eventLabel(sessionID, label) {
  return sessionID === selectedSessionID() ? label : `${shortSessionID(sessionID)} · ${label}`;
}

function applyItemEvent(event, status) {
  const sessionID = event.session_id;
  const payload = event.payload || {};
  const items = liveItemsFor(sessionID);
  const current = items.get(payload.item_id) || {
    item_id: payload.item_id,
    turn_id: event.turn_id,
    item_type: payload.item_type,
    step: Number(payload.step || 0),
    status: "in_progress",
    content: "",
    data: {},
  };
  current.status = status;
  current.data = { ...current.data, ...(payload.data || {}) };
  if (event.type === "item.delta") current.content += payload.delta || "";
  if (event.type === "item.completed") current.content = payload.content || "";
  if (event.type === "item.failed") current.data.error = payload.error || "";
  items.set(current.item_id, current);

  if (current.item_type === "tool_call") {
    const name = current.data.name || "tool";
    if (event.type === "item.started") {
      addActivity(eventLabel(sessionID, `${name} 已提出`), compactJSON(current.data.arguments), "neutral");
    } else if (event.type === "item.delta" && current.data.phase === "running") {
      addActivity(eventLabel(sessionID, `${name} 运行中`), compactJSON(current.data.arguments), "neutral");
    } else if (event.type === "item.completed") {
      const ok = Boolean(current.data.ok);
      const duration = current.data.duration_ms;
      addActivity(
        eventLabel(sessionID, `${name} ${ok ? "已完成" : "失败"}`),
        duration == null ? current.data.status || "completed" : `${current.data.status} · ${duration}ms`,
        ok ? "success" : "danger",
      );
    } else if (event.type === "item.failed") {
      addActivity(eventLabel(sessionID, `${name} 已中断`), current.data.error || "", "warning");
    }
  }
  renderLiveItems(sessionID);
  if (sessionID === selectedSessionID()) chatView.follow();
}

async function handleTerminalEvent(event, tone, detail) {
  const sessionID = event.session_id;
  state.busySessions.delete(sessionID);
  setApproval(sessionID, null);
  addActivity(eventLabel(sessionID, detail), "", tone);
  updateControls();
  renderSessionList();

  if (sessionID === selectedSessionID()) {
    try {
      const result = await rpc("session.read", { session_id: sessionID });
      if (sessionID !== selectedSessionID()) return;
      state.selectedSession = result.session;
      loadProjection(result.projection);
      state.verificationRequest += 1;
      renderVerification(result.verification);
      syncCredentialRequest(state.selectedSession);
      renderMessages(result.messages || []);
      updateControls();
      await refreshContext();
    } catch (error) {
      addActivity("会话刷新失败", error.message, "warning");
    }
  }
  await refreshSessions().catch(() => {});
}

async function handleEvent(event) {
  if (event.channel !== "event" || event.protocol_version !== bootstrap.protocolVersion) return;
  const sessionID = event.session_id;
  if (sessionID !== selectedSessionID()) {
    if (sideClient) return;
    if (!sessionSummary(sessionID) && event.type === "turn.started") await refreshSessions();
    if (sessionSummary(sessionID)?.parent_session_id) {
      if (event.type.startsWith("turn.") || event.type.startsWith("approval.") ||
          event.type === "session.renamed" || event.type === "context.manual_compaction_status") {
        await refreshSessions();
      }
      return;
    }
  }
  const payload = event.payload || {};
  const previous = state.lastSequence.get(sessionID) || 0;
  if (event.sequence <= previous) return;
  state.lastSequence.set(sessionID, event.sequence);

  switch (event.type) {
    case "turn.started": {
      state.liveItems.set(sessionID, new Map());
      state.busySessions.add(sessionID);
      if (sessionID === selectedSessionID()) {
        renderProjectRules(payload.project_rules);
        await refreshContext();
      }
      addActivity(eventLabel(sessionID, "Turn 已开始"), event.turn_id || "", "neutral");
      break;
    }
    case "turn.resumed":
      state.busySessions.add(sessionID);
      addActivity(eventLabel(sessionID, "Turn 已恢复"), `step ${payload.step}`, "neutral");
      break;
    case "context.compacted":
      addActivity(eventLabel(sessionID, "上下文已压缩"), payload.snapshot?.trigger === "manual" ? "手动压缩" : `step ${payload.step}`, "warning");
      if (sessionID === selectedSessionID() && elements.historySummary.open) void refreshHistorySummary();
      if (sessionID === selectedSessionID() && payload.snapshot?.trigger === "manual") await refreshContext();
      break;
    case "context.manual_compaction_status":
      applyManualCompaction(sessionID, payload.active, event.sequence, payload);
      if (!payload.active && payload.cancel_requested) {
        addActivity(eventLabel(sessionID, "本次历史压缩已取消"), "", "neutral");
      }
      break;
    case "model.started":
      addActivity(eventLabel(sessionID, "模型请求"), `step ${payload.step}`, "neutral");
      break;
    case "item.started":
      applyItemEvent(event, "in_progress");
      break;
    case "item.delta":
      applyItemEvent(event, "in_progress");
      break;
    case "item.completed":
      applyItemEvent(event, "completed");
      if (sessionID === selectedSessionID() && payload.item_type === "tool_call") await refreshVerification();
      break;
    case "item.failed":
      applyItemEvent(event, payload.status || "failed");
      break;
    case "provider.retry":
      addActivity(
        eventLabel(sessionID, `Provider 重试 ${payload.attempt}`),
        `${payload.delay_seconds}s · ${payload.error}`,
        "warning",
      );
      break;
    case "approval.requested":
      state.busySessions.add(sessionID);
      setApproval(sessionID, payload);
      addActivity(eventLabel(sessionID, "等待审批"), payload.description || payload.tool_name, "warning");
      break;
    case "approval.resolved":
      if (state.pendingApprovals.get(sessionID)?.payload.request_id === payload.request_id) {
        setApproval(sessionID, null);
      }
      addActivity(eventLabel(sessionID, "审批已处理"), payload.decision, "neutral");
      break;
    case "turn.error":
      if (
        sessionID === selectedSessionID() &&
        payload.details?.action_required === "configure_api_key"
      ) {
        state.selectedSession.pending_turn_error = payload.error;
        state.selectedSession.pending_turn_retryable = payload.retryable;
        state.selectedSession.pending_turn_error_details = payload.details;
        syncCredentialRequest(state.selectedSession);
      }
      addActivity(eventLabel(sessionID, "模型错误"), payload.error, payload.retryable ? "warning" : "danger");
      break;
    case "turn.continuation_required":
      state.busySessions.delete(sessionID);
      state.attentionSessions.add(sessionID);
      if (sessionID === selectedSessionID()) {
        state.selectedSession.pending_turn_id = event.turn_id;
        state.selectedSession.pending_turn_pause_reason = "step_budget";
        state.selectedSession.pending_turn_pause_details = payload;
        state.liveItems.delete(sessionID);
        updateControls();
      }
      addActivity(
        eventLabel(sessionID, "等待是否继续"),
        `已完成 ${payload.steps_completed} 步`,
        "warning",
      );
      if (sessionID === selectedSessionID()) await selectSession(sessionID);
      break;
    case "turn.completed":
      if (payload.plan_id && sessionID === selectedSessionID()) {
        state.selectedSession.proposed_plan_id = payload.plan_id;
        state.selectedSession.proposed_plan_status = "proposed";
      }
      await handleTerminalEvent(event, "success", payload.plan_id ? "计划已生成" : "Turn 已完成");
      break;
    case "turn.failed":
      await handleTerminalEvent(event, "danger", `Turn 失败：${payload.error}`);
      break;
    case "turn.interrupted":
      await handleTerminalEvent(event, "warning", `Turn 已中断：${payload.reason}`);
      break;
    case "session.renamed":
      updateSessionSummary(sessionID, { title: payload.title });
      if (sessionID === selectedSessionID()) {
        state.selectedSession.title = payload.title;
        updateControls();
      }
      addActivity(eventLabel(sessionID, "会话已重命名"), payload.title, "success");
      break;
    case "model.changed":
      if (sessionID === selectedSessionID()) {
        state.selectedSession.provider_id = payload.provider_id;
        state.selectedSession.model_id = payload.model_id;
        state.selectedSession.reasoning_effort = payload.reasoning_effort;
        updateControls();
        refreshContext();
      }
      addActivity(eventLabel(sessionID, "模型已切换"), `${payload.provider_id}/${payload.model_id}`, "success");
      break;
    case "mode.changed":
      if (sessionID === selectedSessionID()) {
        state.selectedSession.mode_id = payload.mode_id;
        updateControls();
        refreshContext();
      }
      addActivity(eventLabel(sessionID, "模式已切换"), payload.mode_id, "success");
      break;
    case "permission.changed":
      if (sessionID === selectedSessionID()) {
        state.selectedSession.permission_profile_id = payload.profile_id;
        updateControls();
      }
      addActivity(eventLabel(sessionID, "权限已切换"), payload.profile_id, "success");
      break;
    case "permission.grants.changed":
      if (sessionID === selectedSessionID()) {
        state.permissionGrants = payload.grants || [];
        renderPermissionGrants();
      }
      addActivity(
        eventLabel(
          sessionID,
          payload.reason === "granted" ? "已添加本次运行授权" : "本次运行授权已更新",
        ),
        `${(payload.grants || []).length} active`,
        "neutral",
      );
      break;
    case "goal.updated":
      if (sessionID === selectedSessionID()) {
        state.currentGoal = payload.goal || null;
        renderGoal();
        refreshContext();
      }
      addActivity(eventLabel(sessionID, "目标进度已更新"), payload.goal?.objective || "", "neutral");
      break;
    case "goal.cleared":
      if (sessionID === selectedSessionID()) {
        state.currentGoal = null;
        renderGoal();
        refreshContext();
      }
      addActivity(eventLabel(sessionID, "目标已清除"), payload.goal_id || "", "warning");
      break;
    case "sandbox.changed":
      if (sessionID === selectedSessionID()) {
        state.selectedSession.sandbox_mode = payload.mode;
        updateControls();
      }
      addActivity(eventLabel(sessionID, "沙箱已切换"), payload.mode, "success");
      break;
    case "plan.approved":
      if (sessionID === selectedSessionID()) {
        state.selectedSession.mode_id = payload.mode_id;
        state.selectedSession.proposed_plan_status = "approved";
        elements.planPanel.hidden = true;
      }
      addActivity(eventLabel(sessionID, "计划已批准"), payload.plan_id, "success");
      break;
    case "plan.revision_requested":
      addActivity(eventLabel(sessionID, "等待计划修改"), payload.plan_id, "warning");
      break;
    case "turn.aborted":
      setApproval(sessionID, null);
      state.busySessions.delete(sessionID);
      if (sessionID === selectedSessionID()) {
        state.selectedSession.pending_turn_id = null;
        state.liveItems.delete(sessionID);
        state.credentialRequest = null;
        updateControls();
      }
      addActivity(eventLabel(sessionID, "Turn 已放弃"), payload.turn_id, "warning");
      if (sessionID === selectedSessionID()) await selectSession(sessionID);
      break;
    default:
      addActivity(eventLabel(sessionID, event.type), "", "neutral");
  }
  renderSessionList();
  updateControls();
}

async function subscribeEvents({ replay = false } = {}) {
  const params = {};
  if (replay) {
    const active = new Set(state.sessions.filter((session) => session.active).map((session) => session.session_id));
    const cursors = {};
    for (const [sessionID, sequence] of state.lastSequence.entries()) {
      if (active.has(sessionID)) cursors[sessionID] = sequence;
    }
    if (Object.keys(cursors).length) params.after_sequences = cursors;
  }
  const result = await rpc("events.subscribe", params);
  state.subscriptionID = result.subscription_id || "";
  if (!state.subscriptionID) throw new Error("server did not create an event subscription");
}

async function pollEvents() {
  let failures = 0;
  while (!state.stopped) {
    try {
      if (!state.subscriptionID) await subscribeEvents({ replay: true });
      // Live compaction events are not replayed: reconcile a lost response without touching the draft.
      if (failures && selectedSessionID()) await reconcileManualCompaction();
      const query = new URLSearchParams({
        timeout: "20",
        subscription_id: state.subscriptionID,
      });
      const response = await fetch(`/api/events?${query}`, {
        headers: { "X-My-Agent-Token": bootstrap.token },
        cache: "no-store",
      });
      verifyServerInstance(response);
      if (response.status === 204) {
        setConnection("已连接", "online");
        failures = 0;
        continue;
      }
      if (response.status === 410) {
        state.subscriptionID = "";
        await subscribeEvents({ replay: true });
        if (state.sending && selectedSessionID()) await reconcileManualCompaction();
        else if (selectedSessionID()) await selectSession(selectedSessionID());
        continue;
      }
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      setConnection("已连接", "online");
      failures = 0;
      await handleEvent(await response.json());
    } catch (error) {
      failures += 1;
      setConnection("连接中断", "offline");
      if (failures === 1) showToast(`事件连接中断：${error.message}`);
      await new Promise((resolve) => window.setTimeout(resolve, Math.min(5000, failures * 500)));
    }
  }
}

function resizePrompt() {
  elements.promptInput.style.height = "auto";
  elements.promptInput.style.height = `${Math.min(elements.promptInput.scrollHeight, 180)}px`;
}

function closeOverlays() {
  elements.body.classList.remove("sidebar-open", "inspector-open");
  elements.backdrop.hidden = true;
}

function openOverlay(name) {
  closeOverlays();
  elements.body.classList.add(name);
  elements.backdrop.hidden = false;
}

function bindUI() {
  elements.workspacePath.textContent = bootstrap.workspace;
  elements.workspacePath.title = bootstrap.workspace;
  elements.newSession.addEventListener("click", createSession);
  elements.composer.addEventListener("submit", (event) => {
    event.preventDefault();
    startTurn(elements.promptInput.value);
  });
  elements.promptInput.addEventListener("input", event => {
    resizePrompt();
    if (event.isComposing) closeCommandMenu();
    else renderCommandMenu();
  });
  elements.promptInput.addEventListener("blur", event => {
    if (!elements.commandMenu.contains(event.relatedTarget) && !elements.commandChoices.contains(event.relatedTarget)) closeCommandMenu();
  });
  bindChoiceKeys(elements.commandChoices, () => {
    const name = elements.commandChoices.dataset.command;
    closeCommandMenu();
    chatView.setText("/");
    elements.promptInput.focus();
    renderCommandMenu();
    const option = [...elements.commandMenu.children].find(item => item.dataset.command === name);
    if (option) selectCommandOption(option);
  });
  elements.commandChoices.addEventListener("focusout", event => {
    if (!elements.commandChoices.contains(event.relatedTarget)) elements.commandChoices.hidden = true;
  });
  elements.commandChoices.addEventListener("keydown", event => {
    if (event.key === "Tab" && !event.shiftKey) {
      const option = event.target.closest("button:not(:disabled)");
      if (option) {
        event.preventDefault();
        option.click();
      }
    }
  });
  elements.commandMenu.addEventListener("mousedown", event => event.preventDefault());
  elements.commandMenu.addEventListener("click", event => {
    const option = event.target.closest("[data-command]");
    if (option && !elements.commandMenu.hidden) acceptCommand(option.dataset.command, false);
  });
  elements.promptInput.addEventListener("keydown", (event) => {
    if (event.isComposing || event.keyCode === 229) return;
    if (event.key === "Tab" && !event.shiftKey && atCommandEnd()
        && composerCommands.some(c => (c.editArguments || c.choices) && c.name === elements.promptInput.value.toLowerCase())) {
      event.preventDefault();
      acceptCommand(elements.promptInput.value.toLowerCase(), true);
      return;
    }
    if (!elements.commandMenu.hidden && !event.shiftKey && !event.ctrlKey && !event.metaKey && !event.altKey) {
      const options = [...elements.commandMenu.children];
      const index = options.findIndex(option => option.getAttribute("aria-selected") === "true");
      if (!atCommandEnd() || ["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) {
        closeCommandMenu();
      } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault();
        selectCommandOption(options[(index + (event.key === "ArrowDown" ? 1 : -1) + options.length) % options.length]);
        return;
      } else if (event.key === "Escape") {
        event.preventDefault();
        closeCommandMenu();
        return;
      } else if (event.key === "Tab" || event.key === "Enter") {
        event.preventDefault();
        acceptCommand(options[index].dataset.command, event.key === "Tab");
        return;
      }
    }
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      elements.composer.requestSubmit();
    }
  });
  elements.sessionTitle.addEventListener("click", beginSessionRename);
  elements.sessionRenameForm.addEventListener("submit", renameSession);
  elements.sessionRenameCancel.addEventListener("click", cancelSessionRename);
  elements.sessionTitleInput.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      cancelSessionRename();
      elements.sessionTitle.focus();
    }
  });
  elements.sessionMenuRename.addEventListener("click", () => {
    const sessionID = state.sessionMenuSessionID;
    if (sessionID) beginSidebarRename(sessionID);
  });
  elements.sessionContextMenu.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      const sessionID = state.sessionMenuSessionID;
      closeSessionMenu();
      elements.sessionList
        .querySelector(`.session-row[data-session-id="${sessionID}"] .session-actions`)
        ?.focus();
    }
  });
  bindChoiceMenu(elements.modelMenuTrigger, elements.modelMenu);
  bindChoiceMenu(elements.effortMenuTrigger, elements.effortMenu);
  elements.refreshModels.addEventListener("click", () => refreshModels(true));
  bindChoiceMenu(elements.permissionMenuTrigger, elements.permissionMenu);
  bindChoiceMenu(elements.sandboxMenuTrigger, elements.sandboxMenu);
  document.addEventListener("pointerdown", (event) => {
    if (!event.target.closest(".choice-menu")) closeChoiceMenus();
    if (
      !event.target.closest("#session-context-menu") &&
      !event.target.closest(".session-actions")
    ) {
      closeSessionMenu();
    }
  });
  elements.sessionList.addEventListener("scroll", closeSessionMenu);
  window.addEventListener("resize", closeSessionMenu);
  elements.stopTurn.addEventListener("click", interruptTurn);
  elements.cancelCompaction.addEventListener("click", cancelManualCompaction);
  elements.executePlan.addEventListener("click", executePlan);
  elements.revisePlan.addEventListener("click", revisePlan);
  elements.retryTurn.addEventListener("click", retryTurn);
  elements.recoveryConfirmed.addEventListener("change", updateControls);
  elements.abortTurn.addEventListener("click", abortTurn);
  elements.credentialPanel.addEventListener("submit", saveCredential);
  elements.credentialAbort.addEventListener("click", abortTurn);
  elements.clearActivity.addEventListener("click", () => {
    state.activities = [];
    renderActivities();
  });
  elements.clearPermissionGrants.addEventListener("click", clearPermissionGrants);
  elements.clearGoal.addEventListener("click", clearGoal);
  elements.refreshSkills.addEventListener("click", refreshSkills);
  elements.historySummary.addEventListener("toggle", refreshHistorySummary);
  elements.projectMemory.addEventListener("toggle", refreshMemories);
  elements.memoryForm.addEventListener("submit", event => {
    event.preventDefault();
    const text = elements.memoryInput.value.trim();
    if (text) void changeMemory("memory.add", { text });
  });
  for (const button of elements.approvalPanel.querySelectorAll("[data-approval]")) {
    button.addEventListener("click", () => resolveApproval(button.dataset.approval));
  }
  elements.sidebarToggle.addEventListener("click", () => openOverlay("sidebar-open"));
  elements.sideToggle.addEventListener("click", () => setDockView(elements.sidePanel.hidden ||
    (elements.inspectorToggle.getClientRects().length && !elements.body.classList.contains("inspector-open"))));
  if (!sideClient) bindSelection();
  sideChanges?.addEventListener("message", event => {
    if (event.data === selectedSessionID()) void refreshSessions().catch(error => showToast(error.message));
  });
  window.addEventListener("message", event => {
    const frame = document.querySelector("#side-frame iframe");
    if (!frame || event.origin !== location.origin || event.source !== frame.contentWindow ||
        dockParent !== selectedSessionID()) return;
    if (event.data?.type === "side.created") {
      dockSession = event.data.sessionID;
      void refreshSessions().catch(error => showToast(error.message));
    }
    if (event.data?.type === "side.drafts") renderSideThreads();
    if (event.data?.type === "side.source" && dockAnchor) {
      closeOverlays();
      jumpToSource(dockAnchor);
    }
  });
  elements.dockChat.addEventListener("click", () => setDockView(true));
  elements.dockContext.addEventListener("click", () => setDockView(false));
  elements.inspectorToggle.addEventListener("click", () => { setDockView(false); openOverlay("inspector-open"); });
  elements.inspectorClose.addEventListener("click", closeOverlays);
  elements.backdrop.addEventListener("click", closeOverlays);
  window.matchMedia("(max-width: 1040px)").addEventListener("change", event => {
    if (!event.matches) closeOverlays();
  });
  window.addEventListener("beforeunload", () => {
    state.stopped = true;
  });
  window.addEventListener("pagehide", event => {
    if (!event.persisted && state.subscriptionID) {
      state.stopped = true;
      void rpc("events.unsubscribe", { subscription_id: state.subscriptionID }).catch(() => {});
    }
  });
}

async function initialize() {
  if (!bootstrap?.token || !bootstrap?.instanceID) {
    setConnection("初始化失败", "offline");
    showToast("Agent 服务版本已过期，请重启服务并刷新页面");
    return;
  }
  bindUI();
  resetContext();
  renderGoal();
  renderPermissionGrants();
  try {
    const [models, modes, permissions, sandboxes, sessions] = await Promise.all([
      rpc("model.list"),
      rpc("mode.list"),
      rpc("permission.list"),
      rpc("sandbox.list"),
      rpc("session.list"),
    ]);
    state.models = models.models || [];
    state.discoveryEnabled = models.discovery_enabled;
    state.credentialsPath = models.credentials_path || "";
    state.modes = modes.modes || [];
    state.permissionProfiles = permissions.profiles || [];
    state.sandboxProfiles = sandboxes.profiles || [];
    state.sessions = sessions.sessions || [];
    renderModelCatalog();
    renderModeCatalog();
    renderPermissionCatalog();
    renderSandboxCatalog();
    renderSessionList();
    updateControls();
    await subscribeEvents();
    pollEvents();
    setConnection("已连接", "online");
    if (sideClient) {
      const existing = sideParams.get("session");
      if (existing) {
        const entry = sessionSummary(existing);
        if (!sideParent || entry?.parent_session_id !== sideParent || entry.archived) throw new Error("未找到可用侧聊");
        sourceAnchor = entry.fork_anchor;
        await selectSession(existing);
      } else {
        const source = await rpc("session.side.inspect", { session_id: sideParent, anchor: sourceAnchor });
        if (source.end_offset !== sourceAnchor.start + sourceAnchor.length) {
          throw new Error("请重启服务以按选区末尾截断上下文");
        }
        if (source.mode_id !== "ask" || !state.modes.some(m => m.mode_id === "ask")) {
          throw new Error("请重启 Agent 服务并刷新页面，以启用只读侧聊");
        }
        forkBoundary = source.through;
        sourceQuote = source.quote;
        createSession();
        state.selectedSession.mode_id = source.mode_id;
        if (state.models.some(m => m.provider_id === source.provider_id && m.model_id === source.model_id)) {
          Object.assign(state.selectedSession, { provider_id: source.provider_id, model_id: source.model_id,
            reasoning_effort: source.reasoning_effort || undefined });
        }
        updateControls();
      }
      elements.promptInput.placeholder = "继续追问";
      elements.promptInput.focus();
    } else {
      const first = state.sessions.find(session => !session.parent_session_id);
      if (first) await selectSession(first.session_id);
      else createSession();
    }
    if (state.discoveryEnabled) {
      void refreshModels();
      window.setInterval(() => { if (!document.hidden) void refreshModels(); }, 6 * 60 * 60 * 1000);
      document.addEventListener("visibilitychange", () => { if (!document.hidden) void refreshModels(); });
    }
    await refreshSkills();
  } catch (error) {
    setConnection("初始化失败", "offline");
    showToast(`初始化失败：${error.message}`);
  }
}

initialize();
