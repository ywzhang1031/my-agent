from __future__ import annotations

import argparse
import copy
import json
import shlex
import sys
from pathlib import Path
from queue import Empty

from .agent_loop import AgentLoop
from .app_server import AppServer
from .config import RuntimeConfig, load_runtime_config, save_provider_credential
from .model_catalog import ModelCatalog
from .control import ApprovalDecision, ApprovalGrant
from .database import StorageError
from .event_store import EventStore
from .model_invoker import ModelInvoker
from .modes import BUILD_MODE, COLLABORATION_MODES, CollaborationMode, get_mode
from .permissions import PERMISSION_PROFILES, PermissionPolicy, get_permission_profile
from .project_memory import ProjectMemoryStore
from .providers.factory import (
    SUPPORTED_PROVIDER_IDS,
    ProviderConfig,
    create_provider_adapter,
)
from .protocol import (
    AbortTurnCommand,
    ApprovalRequestedEvent,
    ClearGoalCommand,
    ClearPermissionGrantsCommand,
    ContextCompactedEvent,
    ManualCompactionStatusEvent,
    ExecutePlanCommand,
    GoalClearedEvent,
    InterruptTurnCommand,
    ModeChangedEvent,
    ModelChangedEvent,
    PlanApprovedEvent,
    PlanRevisionRequestedEvent,
    PermissionProfileChangedEvent,
    PermissionGrantsChangedEvent,
    RevokePermissionGrantCommand,
    ResolveApprovalCommand,
    RevisePlanCommand,
    SandboxChangedEvent,
    StartTurnCommand,
    SwitchModeCommand,
    SwitchModelCommand,
    SwitchPermissionProfileCommand,
    SwitchSandboxCommand,
    TurnAbortedEvent,
    TurnCompletedEvent,
    TurnContinuationRequiredEvent,
    TurnFailedEvent,
    TurnInterruptedEvent,
)
from .runtime import AgentRuntime
from .sandbox import (
    SANDBOX_MODES,
    SANDBOX_PROFILES,
    SandboxPolicy,
    sandbox_availability,
)
from .service import AgentService
from .goals import GoalState
from .session import SessionState, SessionStore
from .verification import read_verification
from .skills import SkillCatalog, discover_skills
from .server_instance import ServerInstanceLease
from .terminal import (
    LineEditor,
    SelectionOption,
    SlashCommand,
    StreamRenderer,
    format_context_status,
    render_context_usage,
)
from .transport import JsonlAppServer
from .tools import (
    ApplyPatchTool,
    ExecCommandTool,
    GitDiffTool,
    ListFilesTool,
    LoadSkillTool,
    ReadFileTool,
    ReadToolOutputTool,
    SearchTool,
    ToolRegistry,
    UpdateGoalTool,
)
from .trace import TraceRecorder
from .trajectory import make_trajectory, read_jsonl_trace, write_trajectory_json
from .workspace import Workspace
from .web_server import LocalWebServer


SLASH_COMMANDS = (
    SlashCommand("/new", "Start a new session"),
    SlashCommand("/sessions", "List saved sessions"),
    SlashCommand("/summary", "Show current session state"),
    SlashCommand("/context", "Show detailed context usage"),
    SlashCommand("/compact", "Summarize finished history with the model: /compact [focus]", edit_arguments=True),
    SlashCommand("/rules", "Show the latest turn's frozen project rules"),
    SlashCommand("/memory", "List, save or delete a project memory"),
    SlashCommand("/skills", "Choose skills for the next turn; list sources and validation issues"),
    SlashCommand("/verification", "Show committed changes and validation evidence"),
    SlashCommand("/model", "Choose the model"),
    SlashCommand("/effort", "Choose the current model's reasoning effort"),
    SlashCommand("/mode", "Choose Build, Plan or Ask mode"),
    SlashCommand("/permissions", "Choose the permission profile"),
    SlashCommand("/grants", "Review runtime permission grants"),
    SlashCommand("/goal", "Show or clear the current goal"),
    SlashCommand("/sandbox", "Choose the command sandbox"),
    SlashCommand("/approve", "Approve the proposed plan and execute it"),
    SlashCommand("/config", "Show provider configuration"),
    SlashCommand("/retry", "Resume the pending model step"),
    SlashCommand("/recover", "Confirm crash recovery after inspecting the workspace"),
    SlashCommand("/abort", "Discard the pending turn"),
    SlashCommand("/trace", "Show the raw trace path"),
    SlashCommand("/tools", "List available tools"),
    SlashCommand("/help", "Show slash commands"),
    SlashCommand("/exit", "Save and exit"),
)

PLAN_ACTIONS = (
    SelectionOption("Execute plan", "Approve, switch to Build, and execute now"),
    SelectionOption("Revise plan", "Stay in Plan mode and describe changes"),
)

CONTINUATION_ACTIONS = (
    SelectionOption("Continue", "Run another model/tool step batch"),
    SelectionOption("Stop turn", "Discard the pending turn and keep completed filesystem changes"),
)

TerminalEvent = (
    TurnCompletedEvent
    | TurnContinuationRequiredEvent
    | TurnFailedEvent
    | TurnInterruptedEvent
    | TurnAbortedEvent
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a minimal coding agent.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    migrate = subparsers.add_parser("migrate", help="Back up and migrate stopped legacy session storage to SQLite.")
    migrate.add_argument("--sessions-dir", required=True)

    memory = subparsers.add_parser("memory", help="Manage workspace memories without starting a session.")
    memory.add_argument("--workspace", default=".")
    memory.add_argument("--sessions-dir")
    memory.add_argument("action", choices=("list", "add", "delete"), nargs="?", default="list")
    memory.add_argument("value", nargs="?", help="Note text or memory ID.")

    ask = subparsers.add_parser("ask", help="Run one persisted conversation turn.")
    _add_runtime_options(ask)
    ask.add_argument("prompt", nargs="*", help="Task for the agent. Reads stdin if omitted.")

    chat = subparsers.add_parser("chat", help="Start a new interactive session.")
    _add_runtime_options(chat)

    resume = subparsers.add_parser("resume", help="Resume an existing interactive session.")
    resume.add_argument("session_id", help="Session identifier printed by ask or chat.")
    _add_runtime_options(resume)

    serve = subparsers.add_parser(
        "serve",
        help="Run a multi-session JSONL app server over stdin/stdout.",
    )
    _add_runtime_options(serve, terminal_ui=False)

    ui = subparsers.add_parser(
        "ui",
        help="Run the local multi-session web interface.",
    )
    _add_runtime_options(ui, terminal_ui=False)
    ui.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Loopback HTTP port. Use 0 to select an available port.",
    )
    ui.add_argument(
        "--open-browser",
        action="store_true",
        help="Open the web interface in the default browser.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    lease = None
    try:
        if args.command == "migrate":
            from .migration import migrate_sessions
            print(json.dumps(migrate_sessions(args.sessions_dir), ensure_ascii=False, indent=2))
            return 0
        if args.command == "memory":
            workspace = Workspace(args.workspace)
            store = _session_store(args, workspace)
            _manage_memory(ProjectMemoryStore(store.database, workspace.root), args.action, args.value)
            return 0
        args.runtime_config = load_runtime_config(args.config, args.credentials)
        args.model_catalog = ModelCatalog(args.runtime_config, base_url=args.base_url,
                                          thinking=args.thinking, reasoning_effort=args.reasoning_effort)
        if args.command in {"ask", "chat", "resume"}:
            root = Path(args.sessions_dir) if args.sessions_dir else Path(args.workspace) / ".my-agent" / "sessions"
            lease = ServerInstanceLease.acquire(root, instance_id="cli", workspace=args.workspace)
        if args.command == "ask":
            return _run_ask(args)
        if args.command == "chat":
            return _run_new_chat(args)
        if args.command == "resume":
            return _run_resume(args)
        if args.command == "serve":
            return _run_serve(args)
        if args.command == "ui":
            return _run_ui(args)
        raise ValueError(f"unknown command: {args.command}")
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        if lease is not None:
            lease.release()


def _add_runtime_options(
    parser: argparse.ArgumentParser,
    *,
    terminal_ui: bool = True,
) -> None:
    _add_provider_options(parser)
    parser.add_argument("--workspace", default=".", help="Workspace root the agent may inspect.")
    parser.add_argument(
        "--sessions-dir",
        default=None,
        help="Session storage root. Defaults to <workspace>/.my-agent/sessions.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=12,
        help="Model/tool steps to run before asking whether to continue.",
    )
    parser.add_argument(
        "--mode",
        choices=[mode.mode_id for mode in COLLABORATION_MODES],
        default=None,
        help="Collaboration mode. New main sessions default to build; side chats default to ask.",
    )
    parser.add_argument(
        "--permission-profile",
        choices=[profile.profile_id for profile in PERMISSION_PROFILES],
        default=None,
        help="Permission profile. New sessions default to supervised.",
    )
    parser.add_argument(
        "--sandbox",
        choices=SANDBOX_MODES,
        default=None,
        help="Command sandbox. New sessions default to workspace-write.",
    )
    if terminal_ui:
        parser.add_argument(
            "--stream",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Stream model text and tool progress. Enabled by default.",
        )
        parser.add_argument(
            "--show-thinking",
            action="store_true",
            help="Display streamed reasoning_content before answer content.",
        )
    parser.add_argument(
        "--context-window-tokens",
        type=int,
        default=None,
        help="Override the provider context window used by the context manager.",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=None,
        help="Maximum model output tokens reserved from the context window.",
    )


def _add_provider_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--provider",
        default=None,
        help="Provider ID. Uses config default when omitted.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Provider model ID. Uses the selected provider's default when omitted.",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Override the selected provider's API base URL.",
    )
    parser.add_argument(
        "--thinking",
        choices=["enabled", "disabled"],
        default=None,
        help="DeepSeek thinking mode. Uses provider config when omitted.",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=["none", "low", "medium", "high", "xhigh", "max"],
        default=None,
        help="Reasoning effort. DeepSeek: none, low, high, max. OpenAI also supports medium and xhigh.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Provider config path. Defaults to ~/.config/my-agent/config.json.",
    )
    parser.add_argument(
        "--credentials",
        default=None,
        help="Credentials path. Defaults beside the provider config.",
    )


def _run_ask(args: argparse.Namespace) -> int:
    prompt = _read_prompt(args.prompt)
    workspace = Workspace(args.workspace)
    store = _session_store(args, workspace)
    state = store.create(workspace.root)
    _restore_session_mode(args, state)
    _restore_session_permission_profile(args, state)
    _restore_session_sandbox(args, state)
    print(f"session: {state.session_id}", file=sys.stderr)
    loop, _ = _build_runtime(args, workspace, state.trace_path)
    _sync_session_model(state, loop)
    _sync_session_mode(state, loop)
    _sync_session_permission_profile(state, loop)
    _sync_session_sandbox(state, loop)
    service = _build_agent_service(
        args,
        store,
        state,
        loop,
        interactive_approvals=False,
    )
    renderer = StreamRenderer(
        answer_prefix="",
        show_thinking=args.show_thinking,
        hide_plan_protocol=loop.mode.produces_plan,
    )
    try:
        service.dispatch(StartTurnCommand(session_id=state.session_id, user_input=prompt))
        terminal_event = _consume_service_events(args, service, state.session_id, renderer)
        if not isinstance(terminal_event, TurnCompletedEvent):
            raise RuntimeError(_terminal_event_message(terminal_event))
    finally:
        service.close()
        _export_session_artifacts(state)
        _report_verification(store, state.session_id, file=sys.stderr)
    if args.stream:
        renderer.finish(terminal_event.answer)
    else:
        print(terminal_event.answer)
    return 0


def _run_new_chat(args: argparse.Namespace) -> int:
    workspace = Workspace(args.workspace)
    store = _session_store(args, workspace)
    state = store.create(workspace.root)
    return _chat(args, store, state)


def _run_resume(args: argparse.Namespace) -> int:
    requested_workspace = Workspace(args.workspace)
    store = _session_store(args, requested_workspace)
    state = store.load(args.session_id)
    if Path(state.workspace).resolve() != requested_workspace.root:
        raise ValueError("session belongs to a different workspace; use its original --workspace")
    return _chat(args, store, state)


def _run_serve(args: argparse.Namespace) -> int:
    app_server = _build_app_server(args)
    JsonlAppServer(app_server).serve(sys.stdin, sys.stdout)
    return 0


def _run_ui(args: argparse.Namespace) -> int:
    app_server = _build_app_server(args)
    try:
        server = LocalWebServer(app_server, port=args.port)
    except Exception:
        app_server.close()
        raise
    print(f"My Agent UI: {server.url}", file=sys.stderr)
    if args.open_browser:
        import webbrowser

        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def _build_app_server(args: argparse.Namespace) -> AppServer:
    workspace = Workspace(args.workspace)
    store = _session_store(args, workspace)
    service = AgentService(
        tool_registry_factory=build_tool_registry,
        model_resolver=lambda ref, effort: _build_model(args, model_ref=ref, effort=effort),
        save_session=store.save,
        after_turn=_export_session_artifacts,
        event_store=EventStore(store.root),
    )

    def runtime_factory(
        state: SessionState,
        model_ref: str | None,
        mode_id: str | None,
        permission_profile_id: str | None,
        sandbox_mode: str | None,
    ) -> AgentRuntime:
        return _build_server_runtime(
            args,
            state,
            model_ref=model_ref,
            mode_id=mode_id,
            permission_profile_id=permission_profile_id,
            sandbox_mode=sandbox_mode,
        )

    try:
        return AppServer(
            workspace=workspace.root,
            session_store=store,
            agent_service=service,
            runtime_factory=runtime_factory,
            model_catalog=args.model_catalog,
            models=(
                model
                for model in args.runtime_config.models()
                if model.provider_id in SUPPORTED_PROVIDER_IDS
            ),
            modes=COLLABORATION_MODES,
            credentials_path=args.runtime_config.credentials_path,
            skill_settings=args.runtime_config.skills,
            credential_setter=lambda provider_id, api_key: _store_provider_credential(
                args,
                provider_id,
                api_key,
            ),
        )
    except Exception:
        service.close()
        raise


def _store_provider_credential(
    args: argparse.Namespace,
    provider_id: str,
    api_key: str,
) -> dict[str, str]:
    provider = args.runtime_config.providers.get(provider_id)
    if provider is None:
        raise ValueError(f"unknown provider in config: {provider_id}")
    args.runtime_config = save_provider_credential(
        args.runtime_config,
        provider_id,
        api_key,
    )
    # Keep the running process aligned with the credential the user just selected.
    # This also supersedes a stale environment value until the process restarts.
    import os

    os.environ[provider.api_key_env] = api_key
    args.model_catalog.credentials_changed(args.runtime_config, provider_id)
    return {"credentials_path": str(args.runtime_config.credentials_path)}


def _chat(args: argparse.Namespace, store: SessionStore, state: SessionState) -> int:
    _restore_session_model(args, state)
    _restore_session_mode(args, state)
    _restore_session_permission_profile(args, state)
    _restore_session_sandbox(args, state)
    workspace = Workspace(state.workspace)
    loop, _ = _build_runtime(args, workspace, state.trace_path)
    _sync_session_model(state, loop)
    _sync_session_mode(state, loop)
    _sync_session_permission_profile(state, loop)
    _sync_session_sandbox(state, loop)
    store.save(state)
    service = _build_agent_service(
        args,
        store,
        state,
        loop,
        interactive_approvals=True,
    )
    print(f"session: {state.session_id}")
    if state.pending_turn and state.pending_turn.pause_reason == "recovery_required":
        print("Previous process stopped unexpectedly. Inspect the workspace, then /recover or /abort.")
        for attempt in state.pending_turn.pause_details.get("unknown_attempts", []):
            print(f"unknown tool outcome: {attempt['tool_name']} ({attempt['call_id']})")

    history_path = store.root.parent / "history"
    toolbar = []
    selected_skills: tuple[str, ...] = ()

    def current_toolbar():
        return toolbar

    try:
        with LineEditor(
            history_path,
            commands=SLASH_COMMANDS,
            status_provider=current_toolbar,
        ) as editor:
            while True:
                view = service.session_view(state.session_id)
                snapshot = service.inspect_context(state.session_id)
                toolbar = format_context_status(
                    snapshot,
                    provider_id=view.provider_id,
                    model_id=view.model_id,
                    mode_id=view.mode_id,
                    permission_profile_id=view.permission_profile_id,
                    sandbox_mode=view.sandbox_mode,
                    pending=view.pending_turn_id is not None,
                )
                try:
                    user_input = editor.read("you> ").strip()
                except KeyboardInterrupt:
                    print("^C")
                    continue
                except EOFError:
                    print()
                    _export_session_artifacts(state)
                    return 0

                if not user_input:
                    continue
                if user_input == "/exit":
                    _export_session_artifacts(state)
                    return 0
                if user_input == "/new":
                    selected_skills = ()
                    service.close()
                    state = store.create(state.workspace)
                    workspace = Workspace(state.workspace)
                    loop, _ = _build_runtime(args, workspace, state.trace_path)
                    service = _build_agent_service(
                        args,
                        store,
                        state,
                        loop,
                        interactive_approvals=True,
                    )
                    _sync_session_model(state, loop)
                    _sync_session_mode(state, loop)
                    _sync_session_permission_profile(state, loop)
                    _sync_session_sandbox(state, loop)
                    store.save(state)
                    print(f"session: {state.session_id}")
                    continue
                if user_input == "/sessions":
                    for summary in store.list_sessions():
                        print(
                            f"{summary.session_id}  messages={summary.message_count}  "
                            f"updated={summary.updated_at}"
                        )
                    continue
                if user_input == "/summary":
                    pending = state.pending_turn.turn_id if state.pending_turn else "none"
                    plan = (
                        f"{state.proposed_plan.status}:{state.proposed_plan.plan_id}"
                        if state.proposed_plan is not None
                        else "none"
                    )
                    goal = (
                        f"{state.goal.status}:{state.goal.goal_id}"
                        if state.goal is not None
                        else "none"
                    )
                    print(
                        f"session={state.session_id} workspace={state.workspace} "
                        f"model={view.provider_id}/{view.model_id} "
                        f"effort={state.reasoning_effort or 'default'} "
                        f"last_response_model={(state.last_model_response or {}).get('response_model_id') or 'unknown'} "
                        f"mode={view.mode_id} "
                        f"permissions={view.permission_profile_id} "
                        f"sandbox={view.sandbox_mode} "
                        f"messages={len(state.messages)} summarized="
                        f"{state.summarized_message_count} pending={pending} plan={plan}"
                        f" goal={goal}"
                    )
                    continue
                if user_input in {"/model", "/effort"}:
                    if state.pending_turn is not None:
                        print("pending turn exists; use /retry or /abort before switching model")
                        continue
                    current_model_ref = f"{view.provider_id}/{view.model_id}"
                    if sys.stdin.isatty():
                        args.model_catalog.refresh()
                    entries = args.model_catalog.entries()
                    if not entries:
                        print(f"no selectable models for {view.provider_id}")
                        continue
                    if not editor.supports_interactive_selection:
                        _print_model_catalog(entries, current_model_ref)
                        print("interactive model selection requires a TTY")
                        continue
                    effort = None
                    if user_input == "/effort":
                        entry = next(m for m in entries if m["ref"] == current_model_ref)
                        effort = editor.select("effort> ", (SelectionOption(level, entry["description"])
                                               for level in entry["effort_levels"]),
                                               current_value=state.reasoning_effort)
                        if effort is None or effort == state.reasoning_effort:
                            continue
                        requested_model = current_model_ref
                    else:
                        requested_model = editor.select(
                            "model> ", (SelectionOption(m["ref"], _model_label(m)) for m in entries),
                            current_value=current_model_ref,
                        )
                    if requested_model is None:
                        print("model selection cancelled")
                        continue
                    if requested_model == current_model_ref and effort is None:
                        print(
                            f"already using {view.provider_id}/{view.model_id}"
                        )
                        continue
                    service.dispatch(
                        SwitchModelCommand(
                            session_id=state.session_id,
                            model_ref=requested_model,
                            reasoning_effort=effort,
                        )
                    )
                    changed = service.next_event(timeout=1)
                    if not isinstance(changed, ModelChangedEvent):
                        raise RuntimeError(
                            f"expected model.changed, got {changed.event_type.value}"
                        )
                    args.provider = changed.provider_id
                    args.model = changed.model_id
                    args.session_effort = changed.reasoning_effort
                    print(f"model: {changed.provider_id}/{changed.model_id} effort={changed.reasoning_effort}")
                    continue
                if user_input == "/mode":
                    if state.pending_turn is not None:
                        print("pending turn exists; use /retry or /abort before switching mode")
                        continue
                    if not editor.supports_interactive_selection:
                        _print_mode_catalog(view.mode_id)
                        print("interactive mode selection requires a TTY")
                        continue
                    requested_mode = editor.select(
                        "mode> ",
                        (
                            SelectionOption(mode.mode_id, mode.description)
                            for mode in COLLABORATION_MODES
                        ),
                        current_value=view.mode_id,
                    )
                    if requested_mode is None:
                        print("mode selection cancelled")
                        continue
                    if requested_mode == view.mode_id:
                        print(f"already using mode: {requested_mode}")
                        continue
                    service.dispatch(
                        SwitchModeCommand(
                            session_id=state.session_id,
                            mode_id=requested_mode,
                        )
                    )
                    changed = service.next_event(timeout=1)
                    if not isinstance(changed, ModeChangedEvent):
                        raise RuntimeError(
                            f"expected mode.changed, got {changed.event_type.value}"
                        )
                    args.mode = changed.mode_id
                    print(f"mode: {changed.mode_id}")
                    continue
                if user_input == "/permissions":
                    if state.pending_turn is not None:
                        print(
                            "pending turn exists; use /retry or /abort before switching permissions"
                        )
                        continue
                    if not editor.supports_interactive_selection:
                        _print_permission_catalog(view.permission_profile_id)
                        print("interactive permission selection requires a TTY")
                        continue
                    requested_profile = editor.select(
                        "permissions> ",
                        (
                            SelectionOption(profile.profile_id, profile.description)
                            for profile in PERMISSION_PROFILES
                        ),
                        current_value=view.permission_profile_id,
                    )
                    if requested_profile is None:
                        print("permission selection cancelled")
                        continue
                    if requested_profile == view.permission_profile_id:
                        print(f"already using permissions: {requested_profile}")
                        continue
                    service.dispatch(
                        SwitchPermissionProfileCommand(
                            session_id=state.session_id,
                            profile_id=requested_profile,
                        )
                    )
                    changed = service.next_event(timeout=1)
                    if not isinstance(changed, PermissionProfileChangedEvent):
                        raise RuntimeError(
                            f"expected permission.changed, got {changed.event_type.value}"
                        )
                    args.permission_profile = changed.profile_id
                    print(f"permissions: {changed.profile_id}")
                    continue
                if user_input == "/grants":
                    grants = service.permission_grants(state.session_id)
                    _print_permission_grants(grants)
                    if not grants:
                        continue
                    if not editor.supports_interactive_selection:
                        print("interactive grant revocation requires a TTY")
                        continue
                    labels = {
                        f"{grant.action} {grant.resource}": grant for grant in grants
                    }
                    clear_label = "Clear all grants"
                    selected = editor.select(
                        "grants> ",
                        (
                            *(
                                SelectionOption(label, grant.description)
                                for label, grant in labels.items()
                            ),
                            SelectionOption(
                                clear_label,
                                "Revoke every runtime grant",
                            ),
                        ),
                    )
                    if selected is None:
                        print("grant selection cancelled")
                        continue
                    if selected == clear_label:
                        service.dispatch(
                            ClearPermissionGrantsCommand(session_id=state.session_id)
                        )
                    else:
                        grant = labels[selected]
                        service.dispatch(
                            RevokePermissionGrantCommand(
                                session_id=state.session_id,
                                action=grant.action,
                                resource=grant.resource,
                            )
                        )
                    changed = service.next_event(timeout=1)
                    if not isinstance(changed, PermissionGrantsChangedEvent):
                        raise RuntimeError(
                            "expected permission.grants.changed, got "
                            f"{changed.event_type.value}"
                        )
                    print(
                        f"revoked {changed.removed_count} runtime permission "
                        f"grant{'s' if changed.removed_count != 1 else ''}"
                    )
                    continue
                if user_input == "/goal":
                    goal = service.current_goal(state.session_id)
                    _print_goal(goal)
                    if goal is None:
                        continue
                    if state.pending_turn is not None:
                        print("pending turn exists; use /retry or /abort before clearing goal")
                        continue
                    if not editor.supports_interactive_selection:
                        print("interactive goal clearing requires a TTY")
                        continue
                    selected = editor.select(
                        "goal> ",
                        (
                            SelectionOption(
                                "Clear current goal",
                                "Remove the persisted goal and step state",
                            ),
                        ),
                    )
                    if selected is None:
                        print("goal action cancelled")
                        continue
                    service.dispatch(ClearGoalCommand(session_id=state.session_id))
                    cleared = service.next_event(timeout=1)
                    if not isinstance(cleared, GoalClearedEvent):
                        raise RuntimeError(
                            f"expected goal.cleared, got {cleared.event_type.value}"
                        )
                    print(f"cleared goal: {cleared.goal_id}")
                    continue
                if user_input == "/sandbox":
                    if state.pending_turn is not None:
                        print(
                            "pending turn exists; use /retry or /abort before switching sandbox"
                        )
                        continue
                    available_profiles = tuple(
                        profile
                        for profile in SANDBOX_PROFILES
                        if sandbox_availability(profile.mode).available
                    )
                    if not editor.supports_interactive_selection:
                        _print_sandbox_catalog(view.sandbox_mode)
                        print("interactive sandbox selection requires a TTY")
                        continue
                    requested_sandbox = editor.select(
                        "sandbox> ",
                        (
                            SelectionOption(profile.mode, profile.description)
                            for profile in available_profiles
                        ),
                        current_value=view.sandbox_mode,
                    )
                    if requested_sandbox is None:
                        print("sandbox selection cancelled")
                        continue
                    if requested_sandbox == view.sandbox_mode:
                        print(f"already using sandbox: {requested_sandbox}")
                        continue
                    service.dispatch(
                        SwitchSandboxCommand(
                            session_id=state.session_id,
                            mode=requested_sandbox,
                        )
                    )
                    changed = service.next_event(timeout=1)
                    if not isinstance(changed, SandboxChangedEvent):
                        raise RuntimeError(
                            f"expected sandbox.changed, got {changed.event_type.value}"
                        )
                    args.sandbox = changed.mode
                    print(f"sandbox: {changed.mode}")
                    continue
                if user_input == "/approve":
                    if state.pending_turn is not None:
                        print("pending turn exists; use /retry or /abort before approving a plan")
                        continue
                    try:
                        _approve_and_execute_plan(
                            args,
                            store,
                            state,
                            service,
                            editor,
                        )
                    except ValueError as exc:
                        print(str(exc))
                    continue
                if user_input == "/config":
                    _print_runtime_config(args.runtime_config)
                    continue
                if user_input == "/verification":
                    _print_verification(read_verification(store.database, state.session_id))
                    continue
                if user_input == "/rules":
                    _print_project_rules(service.inspect_context(state.session_id))
                    continue
                if user_input.split(maxsplit=1)[0] == "/memory":
                    _, *parts = user_input.split(maxsplit=2)
                    try:
                        _manage_memory(ProjectMemoryStore(store.database, workspace.root), *parts, editor=editor)
                    except (ValueError, OSError, StorageError) as exc:
                        print(f"Memory: {exc}")
                    continue
                if user_input == "/skills" or user_input.startswith("/skills "):
                    catalog = discover_skills(workspace.root, args.runtime_config.skills)
                    _print_skill_catalog(catalog)
                    current_skills = service.inspect_context(state.session_id).skills or {}
                    for loaded in current_skills.get("loaded", []):
                        print(f"Loaded this turn: {loaded['name']} ({loaded['reason']}) | {loaded['path']}")
                        print(f"  SHA-256: {loaded['sha256']}")
                    if state.pending_turn is not None:
                        print("pending turn uses frozen skills; retry or abort before changing selection")
                        continue
                    selection = user_input.removeprefix("/skills").strip()
                    if not selection and editor.supports_interactive_selection:
                        selection = editor.select("skills> ", [SelectionOption("--clear", "Clear next-turn skill selection")] + [
                            SelectionOption(skill.name, f"{'[selected] ' if skill.name in selected_skills else ''}{' '.join(skill.description.split())}")
                            for skill in catalog.skills if skill.user_invocable
                        ])
                    if selection == "--clear":
                        selected_skills = ()
                    elif selection in selected_skills:
                        selected_skills = tuple(name for name in selected_skills if name != selection)
                    elif selection:
                        if selection not in {skill.name for skill in catalog.skills}:
                            print(f"unknown skill: {selection}")
                            continue
                        if not next(skill for skill in catalog.skills if skill.name == selection).user_invocable:
                            print("skill does not allow manual invocation")
                            continue
                        if len(selected_skills) >= 8:
                            print("at most 8 skills can be selected")
                            continue
                        selected_skills += (selection,)
                    print(f"Next turn skills: {', '.join(selected_skills) or '(automatic selection only)'}")
                    continue
                if user_input == "/context":
                    snapshot = service.inspect_context(state.session_id)
                    print(
                        render_context_usage(
                            snapshot,
                            last_provider_input=state.last_input_tokens,
                            color=sys.stdout.isatty(),
                        )
                    )
                    continue
                if user_input.split(maxsplit=1)[0] == "/compact":
                    focus = user_input[len("/compact"):].strip()
                    print("Compacting finished history with the current model...", flush=True)
                    try:
                        snapshot = service.compact_context(state.session_id, focus)
                        if snapshot.compacted_messages:
                            print(f"Context: ~{snapshot.estimated_tokens_before_compaction} -> ~{snapshot.estimated_tokens} tokens")
                        else:
                            print("No eligible finished history to compact.")
                    except (RuntimeError, ValueError, OSError) as exc:
                        print(f"Compaction failed: {exc}")
                    except KeyboardInterrupt:
                        print("Compaction interrupted.")
                    finally:
                        # This synchronous CLI owns the session; consume the notifications for this operation.
                        while True:
                            try:
                                event = service.next_event(timeout=0)
                            except Empty:
                                break
                            if not isinstance(event, (ManualCompactionStatusEvent, ContextCompactedEvent)):
                                raise RuntimeError(f"unexpected event during manual compaction: {event.event_type.value}")
                    continue
                if user_input in {"/retry", "/recover"}:
                    if state.pending_turn is None:
                        print("no pending turn to retry")
                        continue
                    if state.pending_turn.pause_reason == "recovery_required":
                        if user_input != "/recover":
                            print("Recovery requires confirmation. Inspect the workspace, then /recover or /abort.")
                            continue
                        action = editor.select("recover> ", (
                            SelectionOption("Keep paused", "Do not resume this turn"),
                            SelectionOption("Confirm recovery", "Workspace inspected; continue without replaying old calls"),
                        ), current_value="Keep paused")
                        if action != "Confirm recovery":
                            continue
                    elif user_input == "/recover":
                        print("This turn does not require crash recovery; use /retry.")
                        continue
                    terminal_event = _run_chat_turn(
                        args, store, state, service, editor, retry=True,
                        recovery_confirmed=user_input == "/recover",
                    )
                    terminal_event = _offer_continuation_action(
                        args, store, state, service, editor, terminal_event
                    )
                    _offer_plan_action(
                        args, store, state, service, editor, terminal_event
                    )
                    continue
                if user_input == "/abort":
                    if state.pending_turn is None:
                        print("no pending turn to abort")
                        continue
                    service.dispatch(AbortTurnCommand(session_id=state.session_id))
                    aborted = service.next_event(timeout=1)
                    if not isinstance(aborted, TurnAbortedEvent):
                        raise RuntimeError(
                            f"expected turn.aborted, got {aborted.event_type.value}"
                        )
                    warning = (
                        " Filesystem changes from completed tools were not reverted."
                        if aborted.tool_calls_executed
                        else ""
                    )
                    print(f"aborted {aborted.turn_id}.{warning}")
                    continue
                if user_input == "/trace":
                    print(state.trace_path)
                    continue
                if user_input == "/tools":
                    print("\n".join(service.tool_names(state.session_id)))
                    continue
                if user_input == "/help":
                    print("Commands")
                    for command in SLASH_COMMANDS:
                        print(f"  {command.name:<12}{command.description}")
                    print("\nType / to open the menu; use Up/Down and Enter to run.")
                    print("Tab remains available for completion and quick execution.")
                    print("/model uses Up/Down to choose, Enter to switch, and Esc to cancel.")
                    print("/mode uses the same selector.")
                    print("/permissions selects supervised, accept_edits, or trusted.")
                    print("/grants reviews exact allow-session grants for this runtime.")
                    print("/goal shows or clears persisted multi-step progress.")
                    print("/sandbox selects the operating-system command boundary.")
                    print("Completed plans open Execute/Revise; /approve runs a saved proposal.")
                    continue
                if user_input.startswith("/"):
                    print(f"unknown command: {user_input}")
                    continue

                if state.pending_turn is not None:
                    print("pending turn exists; use /retry or /abort before sending a new message")
                    continue
                terminal_event = _run_chat_turn(
                    args, store, state, service, editor, user_input=user_input, skills=selected_skills
                )
                selected_skills = ()
                terminal_event = _offer_continuation_action(
                    args, store, state, service, editor, terminal_event
                )
                _offer_plan_action(
                    args, store, state, service, editor, terminal_event
                )
    finally:
        service.close()


def _manage_memory(store: ProjectMemoryStore, action: str = "", value: str | None = None,
                   *, editor: LineEditor | None = None) -> None:
    notes = store.list()
    if action in ("", "list"):
        if value is not None:
            raise ValueError("list takes no argument")
        print(f"Project memories: {store.workspace}")
        for note in notes:
            print(f"  {note.memory_id}  {note.created_at}\n    {note.text}")
        if not notes:
            print("  (none)")
        if action or not editor or not editor.supports_interactive_selection:
            return
        choice = editor.select("memory> ", [SelectionOption("add", "Save a new note")] + [
            SelectionOption(note.memory_id, f"Delete: {note.text}") for note in notes
        ])
        if not choice:
            return
        action, value = ("add", None) if choice == "add" else ("delete", choice)
    try:
        if action == "add":
            body = value if value is not None else input("Note: ")
            print(body)
            if input("Save this project memory? [y/N] ").strip().lower() == "y":
                print(f"Saved: {store.add(body)}")
        elif action == "delete":
            note = next((note for note in notes if note.memory_id == value), None)
            if not note:
                raise ValueError("memory not found in this workspace")
            print(note.text)
            if input("Delete this project memory? [y/N] ").strip().lower() == "y":
                store.delete(note.memory_id)
                print("Deleted.")
        else:
            raise ValueError("usage: /memory [list | add <text> | delete <memory_id>]")
    except (EOFError, KeyboardInterrupt):
        print("Cancelled.")


def _approve_and_execute_plan(
    args: argparse.Namespace,
    store: SessionStore,
    state: SessionState,
    service: AgentService,
    editor: LineEditor,
) -> TerminalEvent:
    service.dispatch(ExecutePlanCommand(session_id=state.session_id))
    approved = service.next_event(timeout=1)
    if not isinstance(approved, PlanApprovedEvent):
        raise RuntimeError(
            f"expected plan.approved, got {approved.event_type.value}"
        )
    args.mode = approved.mode_id
    print(f"plan approved: {approved.plan_id}; mode: {approved.mode_id}")
    renderer = StreamRenderer(show_thinking=args.show_thinking)
    terminal_event = _consume_service_events(
        args,
        service,
        state.session_id,
        renderer,
        editor,
    )
    _export_session_artifacts(state)
    _render_terminal_event(args, renderer, terminal_event)
    _report_verification(store, state.session_id, terminal_event.turn_id)
    return _offer_continuation_action(
        args, store, state, service, editor, terminal_event
    )


def _offer_continuation_action(
    args: argparse.Namespace,
    store: SessionStore,
    state: SessionState,
    service: AgentService,
    editor: LineEditor,
    terminal_event: TerminalEvent,
) -> TerminalEvent:
    while isinstance(terminal_event, TurnContinuationRequiredEvent):
        if not editor.supports_interactive_selection:
            print("turn paused; use /retry to continue or /abort to stop")
            return terminal_event
        action = editor.select(
            "continue> ",
            CONTINUATION_ACTIONS,
            current_value="Continue",
        )
        if action == "Continue":
            terminal_event = _run_chat_turn(
                args,
                store,
                state,
                service,
                editor,
                retry=True,
            )
            continue
        service.dispatch(AbortTurnCommand(session_id=state.session_id))
        aborted = service.next_event(timeout=1)
        if not isinstance(aborted, TurnAbortedEvent):
            raise RuntimeError(
                f"expected turn.aborted, got {aborted.event_type.value}"
            )
        warning = (
            " Filesystem changes from completed tools were not reverted."
            if aborted.tool_calls_executed
            else ""
        )
        print(f"aborted {aborted.turn_id}.{warning}")
        return aborted
    return terminal_event


def _offer_plan_action(
    args: argparse.Namespace,
    store: SessionStore,
    state: SessionState,
    service: AgentService,
    editor: LineEditor,
    terminal_event: TerminalEvent,
) -> None:
    if (
        not isinstance(terminal_event, TurnCompletedEvent)
        or terminal_event.stopped_by != "proposed_plan"
    ):
        return
    if not editor.supports_interactive_selection:
        print("plan ready; use /approve to execute or continue in Plan mode to revise it")
        return

    action = editor.select(
        "plan> ",
        PLAN_ACTIONS,
        current_value="Execute plan",
    )
    if action == "Execute plan":
        try:
            _approve_and_execute_plan(args, store, state, service, editor)
        except ValueError as exc:
            print(str(exc))
        return
    if action == "Revise plan":
        try:
            service.dispatch(RevisePlanCommand(session_id=state.session_id))
            revised = service.next_event(timeout=1)
            if not isinstance(revised, PlanRevisionRequestedEvent):
                raise RuntimeError(
                    f"expected plan.revision_requested, got {revised.event_type.value}"
                )
        except ValueError as exc:
            print(str(exc))
            return
        print("plan marked for revision; describe the changes you want")
        return
    print("plan kept as proposed; use /approve to execute it later")


def _run_chat_turn(
    args: argparse.Namespace,
    store: SessionStore,
    state: SessionState,
    service: AgentService,
    editor: LineEditor,
    *,
    user_input: str | None = None,
    retry: bool = False,
    recovery_confirmed: bool = False,
    skills: tuple[str, ...] = (),
) -> TerminalEvent:
    mode = get_mode(service.session_view(state.session_id).mode_id)
    renderer = StreamRenderer(
        show_thinking=args.show_thinking,
        hide_plan_protocol=mode.produces_plan,
    )
    try:
        service.dispatch(
            StartTurnCommand(
                session_id=state.session_id,
                user_input=user_input or "",
                retry=retry,
                recovery_confirmed=recovery_confirmed,
                skills=skills,
            )
        )
        terminal_event = _consume_service_events(
            args,
            service,
            state.session_id,
            renderer,
            editor,
        )
    finally:
        _export_session_artifacts(state)
    _render_terminal_event(args, renderer, terminal_event)
    _report_verification(store, state.session_id, terminal_event.turn_id)
    return terminal_event


def _consume_service_events(
    args: argparse.Namespace,
    service: AgentService,
    session_id: str,
    renderer: StreamRenderer,
    editor: LineEditor | None = None,
) -> TerminalEvent:
    interrupt_requested = False
    while True:
        try:
            event = service.next_event(timeout=0.1)
        except Empty:
            continue
        except KeyboardInterrupt:
            if not interrupt_requested:
                service.dispatch(InterruptTurnCommand(session_id=session_id))
                print("interrupt requested", file=sys.stderr)
                interrupt_requested = True
            continue

        if args.stream:
            renderer.handle(event)
        if isinstance(event, ApprovalRequestedEvent):
            if args.stream:
                renderer.finish("")
            if editor is None:
                raise RuntimeError("non-interactive runtime requested approval")
            decision = _prompt_for_approval(editor, event)
            if decision is None:
                service.dispatch(InterruptTurnCommand(session_id=session_id))
                interrupt_requested = True
            else:
                service.dispatch(
                    ResolveApprovalCommand(
                        session_id=session_id,
                        request_id=event.request_id,
                        decision=decision,
                    )
                )
        if isinstance(
            event,
            (
                TurnCompletedEvent,
                TurnContinuationRequiredEvent,
                TurnFailedEvent,
                TurnInterruptedEvent,
            ),
        ):
            if args.stream and not isinstance(event, TurnCompletedEvent):
                renderer.finish("")
            service.wait(session_id)
            return event


def _render_terminal_event(
    args: argparse.Namespace,
    renderer: StreamRenderer,
    event: TerminalEvent,
) -> None:
    if isinstance(event, TurnCompletedEvent):
        if args.stream:
            renderer.finish(event.answer)
        else:
            print(f"assistant> {event.answer}")
        return
    renderer.finish("")
    if isinstance(event, TurnContinuationRequiredEvent):
        print(
            f"step budget reached after {event.steps_completed} steps; "
            f"continue to run the next {event.step_budget} steps or stop the turn"
        )
        return
    if isinstance(event, TurnAbortedEvent):
        return
    if isinstance(event, TurnInterruptedEvent):
        print("generation interrupted; use /retry to continue or /abort to discard the turn")
    else:
        if not args.stream:
            print(f"error: {event.error}")
        print("use /retry to continue or /abort to discard the pending turn")


def _terminal_event_message(event: TerminalEvent) -> str:
    if isinstance(event, TurnCompletedEvent):
        return event.answer
    if isinstance(event, TurnContinuationRequiredEvent):
        return "turn requires a user decision before continuing"
    if isinstance(event, TurnAbortedEvent):
        return "turn aborted"
    if isinstance(event, TurnInterruptedEvent):
        return event.reason
    return event.error


def _prompt_for_approval(
    editor: LineEditor,
    event: ApprovalRequestedEvent,
) -> ApprovalDecision | None:
    details = event.details
    print(f"approval> {event.description or event.action}")
    if details.get("argv"):
        print(f"  argv: {details['argv']}")
        print(f"  cwd: {details.get('cwd', '.')}")
        sandbox = details.get("sandbox")
        if isinstance(sandbox, dict):
            print(
                "  sandbox: "
                f"{sandbox.get('mode')} "
                f"write={sandbox.get('filesystem_write')} "
                f"network={sandbox.get('network')}"
            )
    if details.get("patch_preview"):
        print(details["patch_preview"])
        if details.get("preview_truncated"):
            print("...[approval preview truncated]")

    choices = {
        "y": ApprovalDecision.ALLOW_ONCE,
        "once": ApprovalDecision.ALLOW_ONCE,
        "a": ApprovalDecision.ALLOW_SESSION,
        "session": ApprovalDecision.ALLOW_SESSION,
        "n": ApprovalDecision.DENY,
        "deny": ApprovalDecision.DENY,
    }
    while True:
        try:
            value = editor.read(
                "approve [y] once / [a] session / [n] deny> "
            ).strip().lower()
        except KeyboardInterrupt:
            print("^C")
            return None
        except EOFError:
            return ApprovalDecision.DENY
        decision = choices.get(value)
        if decision is not None:
            return decision
        print("enter y, a, or n")


def _build_runtime(
    args: argparse.Namespace,
    workspace: Workspace,
    trace_path: str | Path,
) -> tuple[AgentLoop, ToolRegistry]:
    mode = get_mode(args.mode)
    registry = build_tool_registry(mode)
    model = _build_model(args)
    loop = AgentLoop(
        workspace=workspace,
        model=model,
        tools=registry,
        permissions=PermissionPolicy(args.permission_profile),
        trace=TraceRecorder(trace_path),
        max_steps=args.max_steps,
        mode=mode,
        sandbox_policy=SandboxPolicy(mode=args.sandbox, workspace=workspace.root),
        skill_settings=args.runtime_config.skills,
    )
    return loop, registry


def _build_server_runtime(
    args: argparse.Namespace,
    state: SessionState,
    *,
    model_ref: str | None,
    mode_id: str | None,
    permission_profile_id: str | None,
    sandbox_mode: str | None,
) -> AgentRuntime:
    session_args = copy.copy(args)
    is_new = state.provider_id is None and state.model_id is None
    session_args.provider = args.provider if is_new else None
    session_args.model = args.model if is_new else None
    session_args.mode = args.mode if is_new else None
    if model_ref is not None:
        session_args.provider = None
        session_args.model = model_ref
    if mode_id is not None:
        session_args.mode = mode_id
    if permission_profile_id is not None:
        session_args.permission_profile = permission_profile_id
    if sandbox_mode is not None:
        session_args.sandbox = sandbox_mode
    _restore_session_model(session_args, state)
    _restore_session_mode(session_args, state)
    _restore_session_permission_profile(session_args, state)
    _restore_session_sandbox(session_args, state)
    workspace = Workspace(state.workspace)
    loop, _ = _build_runtime(session_args, workspace, state.trace_path)
    _sync_session_model(state, loop)
    _sync_session_mode(state, loop)
    _sync_session_permission_profile(state, loop)
    _sync_session_sandbox(state, loop)
    return AgentRuntime(loop, state, interactive_approvals=True)


def _build_agent_service(
    args: argparse.Namespace,
    store: SessionStore,
    state: SessionState,
    loop: AgentLoop,
    *,
    interactive_approvals: bool,
) -> AgentService:
    runtime = AgentRuntime(loop, state, interactive_approvals=interactive_approvals)
    service = AgentService(
        tool_registry_factory=build_tool_registry,
        model_resolver=lambda ref, effort: _build_model(args, model_ref=ref, effort=effort),
        save_session=store.save,
        after_turn=_export_session_artifacts,
        event_store=EventStore(store.root),
    )
    service.register(runtime)
    service.open_default_event_stream(session_ids=(state.session_id,))
    return service


def _build_model(
    args: argparse.Namespace,
    *,
    provider_id: str | None = None,
    model_id: str | None = None,
    model_ref: str | None = None,
    effort: str | None = None,
) -> ModelInvoker:
    catalog = getattr(args, "model_catalog", None)
    config = catalog.config() if catalog else args.runtime_config
    resolved = config.resolve_model(
        provider_id=provider_id if provider_id is not None else args.provider,
        model_id=model_id if model_id is not None else args.model,
        model_ref=model_ref,
    )
    selected_provider = resolved.model.provider_id
    options = dict(resolved.options)
    if selected_provider == "deepseek" and args.thinking is not None:
        options["thinking"] = args.thinking
    if model_ref is None:
        effort = effort or getattr(args, "session_effort", None)
    if effort is not None:
        options["reasoning_effort"] = effort
        if selected_provider == "deepseek":
            options["thinking"] = "disabled" if effort == "none" else "enabled"
    elif args.reasoning_effort is not None:
        options["reasoning_effort"] = args.reasoning_effort
    if catalog:
        entry = next(m for m in catalog.entries() if m["ref"] == resolved.model.ref)
        options.setdefault("reasoning_effort", entry["default_effort"])
        if options["reasoning_effort"] not in entry["effort_levels"]:
            raise ValueError(f"unsupported reasoning effort for {resolved.model.ref}")
    adapter = create_provider_adapter(
        ProviderConfig(
            provider_id=selected_provider,
            api_key=resolved.api_key,
            model_id=resolved.model.model_id,
            base_url=args.base_url or resolved.base_url,
            context_window_tokens=(
                args.context_window_tokens
                if args.context_window_tokens is not None
                else resolved.model.context_window_tokens
            ),
            max_output_tokens=(
                args.max_output_tokens
                if args.max_output_tokens is not None
                else resolved.model.max_output_tokens
            ),
            options=options,
        )
    )
    return ModelInvoker(adapter)


def _restore_session_model(args: argparse.Namespace, state: SessionState) -> None:
    if state.provider_id and state.model_id and hasattr(args, "model_catalog"):
        args.model_catalog.restore(state.provider_id, state.model_id, state.model_limits)
    explicit_override = any(value is not None for value in (
        args.model, args.provider, args.reasoning_effort, args.thinking,
    ))
    if state.reasoning_effort and (state.model_id is None or not explicit_override):
        args.session_effort = state.reasoning_effort
    if args.model is not None and "/" in args.model:
        return
    if args.provider is None and state.provider_id:
        args.provider = state.provider_id
    if args.model is None and state.model_id and state.provider_id == args.provider:
        args.model = state.model_id


def _restore_session_mode(args: argparse.Namespace, state: SessionState) -> None:
    required_mode = (
        state.pending_turn.mode_id if state.pending_turn is not None else state.mode_id
    )
    if state.pending_turn is not None and args.mode not in {None, required_mode}:
        raise ValueError(
            f"pending turn requires mode {required_mode}; requested mode is {args.mode}"
        )
    args.mode = args.mode or required_mode
    get_mode(args.mode)


def _sync_session_model(state: SessionState, loop: AgentLoop) -> None:
    state.select_model(loop.model.profile)


def _sync_session_mode(state: SessionState, loop: AgentLoop) -> None:
    state.mode_id = loop.mode.mode_id


def _restore_session_permission_profile(
    args: argparse.Namespace,
    state: SessionState,
) -> None:
    selected = args.permission_profile or state.permission_profile_id
    args.permission_profile = get_permission_profile(selected).profile_id


def _sync_session_permission_profile(state: SessionState, loop: AgentLoop) -> None:
    state.permission_profile_id = loop.permissions.profile.profile_id


def _restore_session_sandbox(args: argparse.Namespace, state: SessionState) -> None:
    if state.pending_turn is not None and args.sandbox not in {None, state.sandbox_mode}:
        raise ValueError(
            f"pending turn requires sandbox {state.sandbox_mode}; "
            f"requested sandbox is {args.sandbox}"
        )
    args.sandbox = args.sandbox or state.sandbox_mode
    if args.sandbox not in SANDBOX_MODES:
        raise ValueError(f"unknown sandbox mode: {args.sandbox}")


def _sync_session_sandbox(state: SessionState, loop: AgentLoop) -> None:
    state.sandbox_mode = loop.sandbox_policy.mode


def _model_label(entry: dict) -> str:
    levels = "/".join(entry["effort_levels"])
    return f'{entry["description"]} · {entry["context_window_tokens"]:,} ctx · {levels} · {entry["discovery"]["status"]}'


def _print_model_catalog(entries: list[dict], current_model_ref: str) -> None:
    print(f"Current model: {current_model_ref}")
    print("Available models")
    for model in entries:
        marker = "*" if model["ref"] == current_model_ref else " "
        print(f'  {marker} {model["ref"]:<32}{_model_label(model)}')


def _print_mode_catalog(current_mode_id: str) -> None:
    print(f"Current mode: {current_mode_id}")
    print("Available modes")
    for mode in COLLABORATION_MODES:
        marker = "*" if mode.mode_id == current_mode_id else " "
        print(f"  {marker} {mode.mode_id:<12}{mode.description}")


def _print_permission_catalog(current_profile_id: str) -> None:
    print(f"Current permissions: {current_profile_id}")
    print("Available permission profiles")
    for profile in PERMISSION_PROFILES:
        marker = "*" if profile.profile_id == current_profile_id else " "
        print(f"  {marker} {profile.profile_id:<16}{profile.description}")


def _print_permission_grants(grants: tuple[ApprovalGrant, ...]) -> None:
    if not grants:
        print("No runtime permission grants.")
        return
    print("Runtime permission grants (cleared when the runtime stops)")
    for grant in grants:
        print(f"  {grant.action:<16}{grant.resource} ({grant.description})")


def _report_verification(store: SessionStore, session_id: str, turn_id: str | None = None, *, file=None) -> None:
    try:
        evidence = read_verification(store.database, session_id, turn_id)
    except (StorageError, OSError) as exc:
        print(f"verification unavailable: {exc}", file=file or sys.stderr)
        return
    if evidence["status"] != "no_evidence":
        _print_verification(evidence, file=file)


def _print_verification(evidence: dict, *, file=None) -> None:
    print(f"verification: {evidence['status']} (command evidence, not task acceptance)", file=file)
    for change in evidence["changed_files"]:
        print(f"  changed: {change['path']}", file=file)
    for check in evidence["checks"]:
        command = shlex.join(check["argv"])
        print(f"  {check['status']} / {check['freshness']}: {command} "
              f"(cwd={check['cwd']}, exit={check['exit_code']}, recorded={check['finished_at'] or 'unknown'})", file=file)
    for attempt in evidence["unknown_attempts"]:
        print(f"  unknown: {attempt['tool_name']} ({attempt['call_id']})", file=file)
    print("  Scope: this turn's tracked patches only; external and command-side edits are not observed.", file=file)


def _print_skill_catalog(catalog: SkillCatalog, *, file=None) -> None:
    print(f"Skills: {len(catalog.skills)} discovered | {catalog.status} | metadata only", file=file)
    for skill in catalog.skills:
        print(f"  {skill.name}: {' '.join(skill.description.split())}", file=file)
        print(f"    {skill.path}", file=file)
    for issue in catalog.diagnostics:
        print(f"  {issue.severity}: {issue.path!r}: {issue.message}", file=file)


def _print_project_rules(snapshot, *, file=None) -> None:
    rules = snapshot.project_rules
    if rules is None:
        print("Project rules: no recorded snapshot (new or pre-rules session).", file=file)
        return
    print(f"Project rules: {rules['status']} | {rules['source']} | workspace scope {rules['scope']}", file=file)
    print(f"Frozen at turn start | {rules['size_bytes']} bytes | ~{snapshot.breakdown.project_rules_tokens} tokens", file=file)
    if rules.get("sha256"):
        print(f"SHA-256: {rules['sha256']}", file=file)
    if rules.get("error"):
        print(rules["error"], file=file)


def _print_goal(goal: GoalState | None) -> None:
    if goal is None:
        print("No current goal.")
        return
    print(f"Goal [{goal.status}] {goal.objective}")
    markers = {"pending": " ", "in_progress": ">", "completed": "x"}
    for step in goal.steps:
        print(f"  [{markers[step.status]}] {step.description}")


def _print_sandbox_catalog(current_mode: str) -> None:
    print(f"Current sandbox: {current_mode}")
    print("Available sandbox profiles")
    for profile in SANDBOX_PROFILES:
        availability = sandbox_availability(profile.mode)
        marker = "*" if profile.mode == current_mode else " "
        status = (
            f"backend={availability.backend}"
            if availability.available
            else f"unavailable: {availability.unavailable_reason}"
        )
        print(f"  {marker} {profile.mode:<20}{profile.description} ({status})")


def _print_runtime_config(config: RuntimeConfig) -> None:
    config_status = "loaded" if config.config_path.exists() else "built-in defaults"
    credentials_status = "loaded" if config.credentials_path.exists() else "not found"
    print("Provider Configuration")
    print(f"  config:      {config.config_path} ({config_status})")
    print(f"  credentials: {config.credentials_path} ({credentials_status})")
    print(f"  default:     {config.default_model}")
    print(f"  providers:   {', '.join(config.providers)}")


def build_tool_registry(mode: CollaborationMode = BUILD_MODE) -> ToolRegistry:
    tools = {
        tool.name: tool
        for tool in (
            ApplyPatchTool(),
            GitDiffTool(),
            ListFilesTool(),
            LoadSkillTool(),
            ReadFileTool(),
            ReadToolOutputTool(),
            SearchTool(),
            ExecCommandTool(),
            UpdateGoalTool(),
        )
    }
    return ToolRegistry([tools[name] for name in mode.tool_names])


def _session_store(args: argparse.Namespace, workspace: Workspace) -> SessionStore:
    root = Path(args.sessions_dir) if args.sessions_dir else workspace.root / ".my-agent" / "sessions"
    return SessionStore(root)


def _export_session_artifacts(state: SessionState) -> None:
    if not state.trace_path.exists():
        return
    try:
        events = read_jsonl_trace(state.trace_path)
        trajectory = make_trajectory(events, source_path=state.trace_path)
        write_trajectory_json(trajectory, state.trajectory_path)
    except (OSError, ValueError) as exc:
        print(f"warning: trajectory export failed: {exc}", file=sys.stderr)


def _read_prompt(parts: list[str]) -> str:
    prompt = " ".join(parts).strip() or sys.stdin.read().strip()
    if not prompt:
        raise ValueError("prompt is required")
    return prompt
