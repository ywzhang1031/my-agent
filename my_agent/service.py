from __future__ import annotations

import threading
import copy
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Mapping
from uuid import uuid4

from .control import ApprovalDecision, ApprovalGrant
from .database import StorageError
from .attempt_store import AttemptStore
from .event_broker import EventBroker
from .event_store import EventStore
from .messages import UserMessage
from .goals import GoalState
from .skills import validate_skill_names
from .model_invoker import ModelInvoker
from .modes import BUILD_MODE, CollaborationMode, get_mode
from .protocol import (
    AbortTurnCommand,
    AgentCommandType,
    AgentEventType,
    AgentState,
    ApprovalRequestedEvent,
    ApprovalResolvedEvent,
    ClearGoalCommand,
    ClearPermissionGrantsCommand,
    ContextCompactedEvent,
    ManualCompactionStatusEvent,
    ExecutePlanCommand,
    GoalClearedEvent,
    GoalUpdatedEvent,
    InterruptTurnCommand,
    ItemCompletedEvent,
    ItemDeltaEvent,
    ItemFailedEvent,
    ItemStartedEvent,
    ModeChangedEvent,
    ModelChangedEvent,
    ModelStartedEvent,
    PlanApprovedEvent,
    PlanRevisionRequestedEvent,
    PermissionProfileChangedEvent,
    PermissionGrantsChangedEvent,
    ProviderRetryEvent,
    RenameSessionCommand,
    RevokePermissionGrantCommand,
    ResolveApprovalCommand,
    RevisePlanCommand,
    SandboxChangedEvent,
    StartTurnCommand,
    SessionRenamedEvent,
    SwitchModeCommand,
    SwitchModelCommand,
    SwitchPermissionProfileCommand,
    SwitchSandboxCommand,
    TurnAbortedEvent,
    TurnCompletedEvent,
    TurnContinuationRequiredEvent,
    TurnErrorEvent,
    TurnFailedEvent,
    TurnInterruptedEvent,
    TurnResumedEvent,
    TurnStartedEvent,
)
from .projection import SessionProjection
from .runtime import (
    AgentRuntime,
    InterruptTurn,
    ResolveApproval,
    RuntimeEvent,
    RuntimeState,
    StartTurn,
)
from .session import SessionState, normalize_session_title
from .tools import ToolRegistry


EXECUTE_APPROVED_PLAN_PROMPT = (
    "Execute the approved plan from the previous assistant message. "
    "Re-check the current workspace state, implement it, and validate the result."
)

ModelResolver = Callable[[str, str | None], ModelInvoker]
ToolRegistryFactory = Callable[[CollaborationMode], ToolRegistry]
SessionSaver = Callable[[SessionState], None]


@dataclass(frozen=True)
class ServiceSessionView:
    session_id: str
    title: str
    workspace: str
    provider_id: str
    model_id: str
    reasoning_effort: str | None
    last_model_response: dict[str, str | None] | None
    mode_id: str
    permission_profile_id: str
    sandbox_mode: str
    goal: dict[str, Any] | None
    runtime_state: str
    pending_turn_id: str | None
    proposed_plan_id: str | None
    proposed_plan_status: str | None
    persistence_error: str | None


@dataclass
class _ManualCompaction:
    operation_id: str = field(default_factory=lambda: uuid4().hex)
    cancel: threading.Event = field(default_factory=threading.Event)


class ManualCompactionCancelled(RuntimeError):
    pass


@dataclass
class _SessionHandle:
    runtime: AgentRuntime
    projection: SessionProjection
    sequence: int = 0
    current_turn_id: str | None = None
    active_items: dict[str, tuple[str, int, str]] = field(default_factory=dict)
    completed_items: set[str] = field(default_factory=set)
    forwarding: bool = False
    forwarder: threading.Thread | None = None
    lock: threading.RLock = field(default_factory=threading.RLock)
    operation_lock: threading.Lock = field(default_factory=threading.Lock)
    manual_compaction: _ManualCompaction | None = None
    closed: bool = False
    staged_events: list[AgentEventType] | None = None
    persistence_error: str | None = None
    reserved_through: int = 0


class AgentService:
    """Application boundary shared by CLI and future remote transports."""

    def __init__(
        self,
        *,
        tool_registry_factory: ToolRegistryFactory,
        model_resolver: ModelResolver | None = None,
        save_session: SessionSaver | None = None,
        event_store: EventStore | None = None,
        after_turn: SessionSaver | None = None,
    ) -> None:
        self._tool_registry_factory = tool_registry_factory
        self._model_resolver = model_resolver
        self._save_session = save_session or (lambda state: None)
        self._event_store = event_store
        self._after_turn = after_turn
        self._sessions: dict[str, _SessionHandle] = {}
        self._event_broker = EventBroker()
        self._default_subscription_id: str | None = None
        self._lock = threading.Lock()

    def register(self, runtime: AgentRuntime) -> None:
        if runtime.session.archived:
            raise RuntimeError("restore the archived side chat before resuming it")
        runtime.checkpointing = True
        session_id = runtime.session.session_id
        with self._lock:
            if session_id in self._sessions:
                raise ValueError(f"session already registered: {session_id}")
            projection = SessionProjection(session_id)
            persisted_events = (
                self._event_store.replay(session_id)
                if self._event_store is not None
                else []
            )
            for event in persisted_events:
                projection.apply(event)
            sequence = self._event_store.reserved_sequence(session_id) if self._event_store else projection.latest_sequence
            self._sessions[session_id] = _SessionHandle(
                runtime=runtime,
                projection=projection,
                sequence=sequence,
                reserved_through=sequence,
            )

    def has_session(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._sessions

    def registered_session_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._sessions)

    def session_activity(self, session_id: str) -> str:
        with self._lock:
            handle = self._sessions.get(session_id)
            if handle is None:
                return "inactive"
            if handle.persistence_error:
                return "storage_error"
            if handle.manual_compaction:
                return "compacting"
            return handle.runtime.state.value

    def unregister(self, session_id: str, timeout: float = 5.0, *, only_if_idle: bool = False) -> None:
        with self._lock:
            handle = self._sessions.get(session_id)
            if handle is None:
                raise ValueError(f"session is not registered: {session_id}")
            with handle.operation_lock:
                # Check under the same lock as turn.start, before detaching the runtime.
                if only_if_idle and (handle.forwarding or handle.manual_compaction or
                                     handle.runtime.session.pending_turn or handle.persistence_error):
                    raise RuntimeError("请先结束侧聊中的任务或处理未完成的回合")
                handle.closed = True
                if handle.manual_compaction:
                    handle.manual_compaction.cancel.set()
                del self._sessions[session_id]
        self._close_handle(handle, timeout)

    def dispatch(self, command: AgentCommandType) -> None:
        handle = self._handle(command.session_id)
        admission = None
        with handle.operation_lock:
            if handle.closed:
                raise ValueError(f"session is not registered: {command.session_id}")
            if handle.manual_compaction:
                raise RuntimeError("session is compacting history")
            if handle.persistence_error and not isinstance(command, InterruptTurnCommand):
                raise StorageError("session storage failed; restart and recover before continuing")
            try:
                with self._checkpoint(handle):
                    self._dispatch_to_handle(handle, command)
                if isinstance(command, (StartTurnCommand, ExecutePlanCommand)) and isinstance(handle.runtime, AgentRuntime):
                    admission = handle.runtime.admission_receipt
            except (StorageError, OSError) as exc:
                handle.persistence_error = str(exc)
                handle.runtime.send(InterruptTurn())
                raise
        if admission is not None:
            try:
                handle.runtime.wait_for_admission(admission)
            except StorageError as exc:
                handle.persistence_error = str(exc)
                handle.runtime.send(InterruptTurn())
                raise

    def _dispatch_to_handle(
        self,
        handle: _SessionHandle,
        command: AgentCommandType,
    ) -> None:
        runtime = handle.runtime
        if isinstance(command, RenameSessionCommand):
            self._rename_session(handle, command.title)
            return
        if isinstance(command, StartTurnCommand):
            # Validate under operation_lock so a concurrent mode.switch cannot slip in.
            if command.expected_mode_id is not None and command.expected_mode_id != runtime.loop.mode.mode_id:
                raise RuntimeError("会话模式已变化，请确认当前模式后重新发送")
            profile = runtime.loop.model.profile
            model_changed = command.expected_model_ref not in (None, f"{profile.provider_id}/{profile.model_id}")
            if model_changed or (command.expected_reasoning_effort is not None
                                 and command.expected_reasoning_effort != profile.reasoning_effort):
                raise RuntimeError("模型或推理强度已变化，请确认后重新发送")
            self._start_turn(
                handle,
                StartTurn(
                    user_input=command.user_input,
                    skills=command.skills,
                    retry=command.retry,
                    approved_plan_id=command.approved_plan_id,
                    recovery_confirmed=command.recovery_confirmed,
                ),
            )
            return
        if isinstance(command, InterruptTurnCommand):
            runtime.send(InterruptTurn())
            return
        if isinstance(command, ResolveApprovalCommand):
            runtime.send(
                ResolveApproval(
                    request_id=command.request_id,
                    decision=command.decision,
                )
            )
            return
        if isinstance(command, SwitchModelCommand):
            self._switch_model(handle, command.model_ref, command.reasoning_effort)
            return
        if isinstance(command, SwitchModeCommand):
            self._switch_mode(handle, command.mode_id)
            return
        if isinstance(command, SwitchPermissionProfileCommand):
            self._switch_permission_profile(handle, command.profile_id)
            return
        if isinstance(command, RevokePermissionGrantCommand):
            self._revoke_permission_grant(handle, command.action, command.resource)
            return
        if isinstance(command, ClearPermissionGrantsCommand):
            self._clear_permission_grants(handle)
            return
        if isinstance(command, ClearGoalCommand):
            self._clear_goal(handle)
            return
        if isinstance(command, SwitchSandboxCommand):
            self._switch_sandbox(handle, command.mode)
            return
        if isinstance(command, ExecutePlanCommand):
            self._execute_plan(handle)
            return
        if isinstance(command, RevisePlanCommand):
            self._revise_plan(handle)
            return
        if isinstance(command, AbortTurnCommand):
            self._abort_turn(handle)
            return
        raise TypeError(f"unsupported service command: {type(command).__name__}")

    def subscribe_events(
        self,
        *,
        session_ids: Iterable[str] | None = None,
        after_sequences: Mapping[str, int] | None = None,
    ) -> tuple[str, dict[str, int]]:
        selected = (
            tuple(sorted(session_ids))
            if session_ids is not None
            else self.registered_session_ids()
        )
        handles = [(session_id, self._handle(session_id)) for session_id in selected]
        for _, handle in handles:
            handle.lock.acquire()
        try:
            subscription_id = self._event_broker.subscribe(
                None if session_ids is None else selected
            )
            if after_sequences and self._event_store is not None:
                for session_id, after_sequence in after_sequences.items():
                    if session_id not in dict(handles):
                        raise ValueError(
                            f"event replay session is not subscribed: {session_id}"
                        )
                    for event in self._event_store.replay(
                        session_id,
                        after_sequence=after_sequence,
                    ):
                        self._event_broker.deliver(subscription_id, event)
            cursors = {session_id: handle.sequence for session_id, handle in handles}
        except Exception:
            if "subscription_id" in locals():
                self._event_broker.unsubscribe(subscription_id)
            raise
        finally:
            for _, handle in reversed(handles):
                handle.lock.release()
        return subscription_id, cursors

    def unsubscribe_events(self, subscription_id: str) -> bool:
        return self._event_broker.unsubscribe(subscription_id)

    def open_default_event_stream(
        self,
        *,
        session_ids: Iterable[str] | None = None,
    ) -> str:
        if self._default_subscription_id is not None:
            raise RuntimeError("default event stream is already open")
        subscription_id, _ = self.subscribe_events(session_ids=session_ids)
        self._default_subscription_id = subscription_id
        return subscription_id

    def next_event(
        self,
        subscription_id: str | None = None,
        timeout: float | None = None,
    ) -> AgentEventType:
        if subscription_id is None:
            subscription_id = self._default_subscription_id
        if subscription_id is None:
            raise RuntimeError("event subscription is required")
        return self._event_broker.next_event(subscription_id, timeout=timeout)

    def projection(self, session_id: str) -> dict:
        with self._lock:
            handle = self._sessions.get(session_id)
        # A durable approval.requested event is history, not a live authorization.
        pending = None
        if handle is not None:
            with handle.lock:
                snapshot = handle.projection.to_dict()
                if not handle.closed and handle.runtime.state == RuntimeState.WAITING_APPROVAL:
                    pending = handle.runtime.pending_approval()
        else:
            projection = SessionProjection(session_id)
            if self._event_store is not None:
                for event in self._event_store.replay(session_id):
                    projection.apply(event)
            snapshot = projection.to_dict()
        snapshot["pending_approval"] = copy.deepcopy(pending.to_dict()) if pending else None
        return snapshot

    def inspect_context(self, session_id: str):
        handle = self._handle(session_id)
        return handle.runtime.loop.inspect_context(handle.runtime.session)

    def _publish_compaction_status(self, handle: _SessionHandle, op: _ManualCompaction, *, active: bool) -> None:
        self._publish(handle, ManualCompactionStatusEvent, AgentState.IDLE, turn_id=None, durable=False,
                      active=active, operation_id=op.operation_id, cancel_requested=op.cancel.is_set())

    def cancel_compaction(self, session_id: str, operation_id: str) -> str:
        handle = self._handle(session_id)
        with handle.operation_lock:
            op = handle.manual_compaction
            if handle.closed or op is None or op.operation_id != operation_id:
                return "not_active"
            if not op.cancel.is_set():
                op.cancel.set()
                self._publish_compaction_status(handle, op, active=True)
            return "cancelling"

    def compact_context(self, session_id: str, focus: str = ""):
        handle = self._handle(session_id)
        state = handle.runtime.session
        with handle.operation_lock:
            if handle.closed or handle.persistence_error:
                raise RuntimeError("session unavailable; reopen it before compacting")
            if handle.forwarding or state.pending_turn or handle.manual_compaction:
                raise RuntimeError("finish or recover the pending operation before manual compaction")
            trial = replace(state)
            # Include cancellation so failure cleanup never needs another sequence reservation.
            last = handle.sequence + 4
            if self._event_store and last > handle.reserved_through:
                handle.reserved_through = self._event_store.reserve_sequences(session_id, last)
            op = _ManualCompaction()
            self._publish_compaction_status(handle, op, active=True)
            handle.manual_compaction = op
        try:
            # Never hold a SQLite write transaction during model I/O.
            snapshot = handle.runtime.loop.prepare_context(trial, manual_focus=focus, cancel_event=op.cancel)
        except BaseException as exc:
            with handle.operation_lock:
                handle.manual_compaction = None
                self._publish_compaction_status(handle, op, active=False)
                if isinstance(exc, Exception) and op.cancel.is_set():
                    raise ManualCompactionCancelled("compaction cancelled; original context unchanged") from exc
            raise
        with handle.operation_lock:
            try:
                if handle.closed or op.cancel.is_set():
                    raise ManualCompactionCancelled("compaction cancelled; original context unchanged")
                if snapshot.compacted_messages:
                    try:
                        with self._checkpoint(handle):
                            self._save_session(trial)
                            self._publish(handle, ContextCompactedEvent, AgentState.IDLE, turn_id=None,
                                          step=0, snapshot={**snapshot.to_dict(), "trigger": "manual"})
                    except (OSError, StorageError) as exc:
                        handle.persistence_error = str(exc)
                        raise
                    state.context_summary, state.summarized_message_count = trial.context_summary, trial.summarized_message_count
                    state.revision, state.updated_at = trial.revision, trial.updated_at
                return snapshot
            finally:
                # Retire the ID under the commit lock, before a late cancel can claim success.
                handle.manual_compaction = None
                self._publish_compaction_status(handle, op, active=False)

    def permission_grants(self, session_id: str) -> tuple[ApprovalGrant, ...]:
        return self._handle(session_id).runtime.permission_grants()

    def current_goal(self, session_id: str) -> GoalState | None:
        return self._handle(session_id).runtime.session.goal

    def session_view(self, session_id: str) -> ServiceSessionView:
        handle = self._handle(session_id)
        runtime = handle.runtime
        state = runtime.session
        plan = state.proposed_plan
        return ServiceSessionView(
            persistence_error=handle.persistence_error,
            session_id=state.session_id,
            title=state.title,
            workspace=state.workspace,
            provider_id=runtime.loop.model.profile.provider_id,
            model_id=runtime.loop.model.profile.model_id,
            reasoning_effort=state.reasoning_effort,
            last_model_response=state.last_model_response,
            mode_id=runtime.loop.mode.mode_id,
            permission_profile_id=state.permission_profile_id,
            sandbox_mode=state.sandbox_mode,
            goal=state.goal.to_dict() if state.goal is not None else None,
            runtime_state=runtime.state.value,
            pending_turn_id=(state.pending_turn.turn_id if state.pending_turn else None),
            proposed_plan_id=(plan.plan_id if plan else None),
            proposed_plan_status=(plan.status if plan else None),
        )

    def tool_names(self, session_id: str) -> list[str]:
        return self._handle(session_id).runtime.loop.tools.names()

    def wait(self, session_id: str, timeout: float = 5.0) -> None:
        handle = self._handle(session_id)
        handle.runtime.wait(timeout)
        forwarder = handle.forwarder
        if forwarder is not None:
            forwarder.join(timeout)
            if forwarder.is_alive():
                raise RuntimeError("service event forwarder did not finish")

    def close(self, timeout: float = 5.0) -> None:
        with self._lock:
            handles = list(self._sessions.values())
            for handle in handles:
                with handle.operation_lock:
                    handle.closed = True
                    if handle.manual_compaction:
                        handle.manual_compaction.cancel.set()
            self._sessions.clear()
        for handle in handles:
            self._close_handle(handle, timeout)
        self._event_broker.close()

    def _close_handle(self, handle: _SessionHandle, timeout: float) -> None:
        handle.runtime.close(timeout)
        if handle.forwarder is not None:
            handle.forwarder.join(timeout)
            if handle.forwarder.is_alive():
                raise RuntimeError("service event forwarder did not finish")
        if handle.persistence_error is None:
            self._save_session(handle.runtime.session)

    def _handle(self, session_id: str) -> _SessionHandle:
        with self._lock:
            handle = self._sessions.get(session_id)
        if handle is None:
            raise ValueError(f"session is not registered: {session_id}")
        return handle

    def _start_turn(self, handle: _SessionHandle, command: StartTurn) -> None:
        validate_skill_names(command.skills)
        if command.retry and command.skills:
            raise ValueError("retry uses frozen skills; start a new turn to change selection")
        with handle.lock:
            if handle.forwarding:
                raise RuntimeError("session already has an active event stream")
            if command.retry and handle.runtime.session.pending_turn is not None:
                handle.current_turn_id = handle.runtime.session.pending_turn.turn_id
            elif not command.retry:
                turn_number = (
                    max(handle.runtime.session.turn_counter, sum(
                        isinstance(message, UserMessage)
                        for message in handle.runtime.session.messages
                    ))
                    + 1
                )
                handle.current_turn_id = (
                    f"{handle.runtime.session.session_id}:{turn_number}"
                )
            handle.runtime.send(command)
            handle.forwarding = True
            handle.forwarder = threading.Thread(
                target=self._forward_runtime_events,
                args=(handle,),
                name=f"agent-service-{handle.runtime.session.session_id}",
                daemon=True,
            )
            handle.forwarder.start()

    def _forward_runtime_events(self, handle: _SessionHandle) -> None:
        try:
            while True:
                event = handle.runtime.next_event()
                terminal = event.kind in {
                    "turn_completed",
                    "turn_continuation_required",
                    "turn_failed",
                    "turn_interrupted",
                }
                try:
                    if handle.persistence_error is not None:
                        if not terminal:
                            raise StorageError(handle.persistence_error)
                    elif event.kind in {"content_delta", "reasoning_delta", "tool_call_delta"}:
                        with handle.operation_lock:
                            self._publish_runtime_event(handle, event)
                    else:
                        with handle.operation_lock, self._checkpoint(handle):
                            if event.receipt is not None or terminal:
                                handle.runtime.session.checkpoint_status = "stopped" if terminal else "running"
                                self._save_session(handle.runtime.session)
                            self._publish_runtime_event(handle, event)
                except Exception as exc:
                    first_failure = handle.persistence_error is None
                    handle.persistence_error = str(exc)
                    handle.runtime.send(InterruptTurn())
                    if event.receipt is not None and not terminal:
                        event.receipt.error = f"Persistence failed: {exc}"
                    if first_failure:
                        self._publish_storage_failure(handle, str(exc))
                finally:
                    if event.receipt is not None:
                        event.receipt.ready.set()
                if terminal:
                    if self._after_turn is not None:
                        self._after_turn(handle.runtime.session)
                    break
        finally:
            with handle.lock:
                handle.forwarding = False

    @contextmanager
    def _checkpoint(self, handle: _SessionHandle):
        with handle.lock:
            if handle.staged_events is not None:
                yield
                return
            projection = copy.deepcopy(handle.projection)
            sequence, turn_id = handle.sequence, handle.current_turn_id
            reserved_through = handle.reserved_through
            active_items, completed_items = dict(handle.active_items), set(handle.completed_items)
            handle.staged_events = []
            try:
                transaction = self._event_store.database.transaction() if self._event_store else nullcontext()
                with transaction:
                    yield
                events = handle.staged_events
            except BaseException:
                handle.projection = projection
                handle.sequence, handle.current_turn_id = sequence, turn_id
                handle.reserved_through = reserved_through
                handle.active_items, handle.completed_items = active_items, completed_items
                raise
            finally:
                handle.staged_events = None
            for event in events:
                self._event_broker.publish(event)

    def _publish_storage_failure(self, handle: _SessionHandle, error: str) -> None:
        # This notification cannot claim durability when the store itself failed.
        with handle.lock:
            handle.sequence += 1
            event = TurnFailedEvent(
                session_id=handle.runtime.session.session_id,
                turn_id=handle.current_turn_id,
                sequence=handle.sequence, state=AgentState.FAILED, durable=False,
                error=f"Persistence failed; restart and recover this session: {error}",
            )
            handle.projection.apply(event)
        self._event_broker.publish(event)

    def _switch_model(self, handle: _SessionHandle, model_ref: str, effort: str | None) -> None:
        if self._model_resolver is None:
            raise RuntimeError("agent service has no model resolver")
        model = self._model_resolver(model_ref, effort)
        handle.runtime.switch_model(model)
        state = handle.runtime.session
        state.select_model(model.profile)
        self._save_session(state)
        self._publish(
            handle,
            ModelChangedEvent,
            AgentState.IDLE,
            turn_id=None,
            provider_id=model.profile.provider_id,
            model_id=model.profile.model_id,
            reasoning_effort=model.profile.reasoning_effort,
        )

    def _rename_session(self, handle: _SessionHandle, title: str) -> None:
        state = handle.runtime.session
        state.title = normalize_session_title(title)
        self._save_session(state)
        self._publish(
            handle,
            SessionRenamedEvent,
            AgentState.IDLE,
            turn_id=None,
            title=state.title,
        )

    def _switch_mode(self, handle: _SessionHandle, mode_id: str) -> None:
        mode = get_mode(mode_id)
        tools = self._tool_registry_factory(mode)
        handle.runtime.switch_mode(mode, tools)
        handle.runtime.session.mode_id = mode.mode_id
        self._save_session(handle.runtime.session)
        self._publish(
            handle,
            ModeChangedEvent,
            AgentState.IDLE,
            turn_id=None,
            mode_id=mode.mode_id,
        )

    def _switch_permission_profile(
        self,
        handle: _SessionHandle,
        profile_id: str,
    ) -> None:
        handle.runtime.switch_permission_profile(profile_id)
        profile = handle.runtime.loop.permissions.profile
        handle.runtime.session.permission_profile_id = profile.profile_id
        self._save_session(handle.runtime.session)
        self._publish(
            handle,
            PermissionProfileChangedEvent,
            AgentState.IDLE,
            turn_id=None,
            profile_id=profile.profile_id,
        )

    def _switch_sandbox(self, handle: _SessionHandle, mode: str) -> None:
        handle.runtime.switch_sandbox(mode)
        selected_mode = handle.runtime.loop.sandbox_policy.mode
        handle.runtime.session.sandbox_mode = selected_mode
        self._save_session(handle.runtime.session)
        self._publish(
            handle,
            SandboxChangedEvent,
            AgentState.IDLE,
            turn_id=None,
            mode=selected_mode,
        )

    def _revoke_permission_grant(
        self,
        handle: _SessionHandle,
        action: str,
        resource: str,
    ) -> None:
        removed = handle.runtime.revoke_permission_grant(action, resource)
        self._publish_permission_grants_changed(
            handle,
            reason="revoked",
            removed_count=int(removed),
        )

    def _clear_permission_grants(self, handle: _SessionHandle) -> None:
        removed_count = handle.runtime.clear_permission_grants()
        self._publish_permission_grants_changed(
            handle,
            reason="cleared",
            removed_count=removed_count,
        )

    def _clear_goal(self, handle: _SessionHandle) -> None:
        goal_id = handle.runtime.clear_goal()
        self._save_session(handle.runtime.session)
        self._publish(
            handle,
            GoalClearedEvent,
            AgentState.IDLE,
            turn_id=None,
            goal_id=goal_id,
        )

    def _publish_permission_grants_changed(
        self,
        handle: _SessionHandle,
        *,
        reason: str,
        removed_count: int = 0,
        turn_id: str | None = None,
        state: AgentState | None = None,
    ) -> None:
        self._publish(
            handle,
            PermissionGrantsChangedEvent,
            state or AgentState(handle.runtime.state.value),
            turn_id=turn_id,
            durable=False,
            grants=[grant.to_dict() for grant in handle.runtime.permission_grants()],
            reason=reason,
            removed_count=removed_count,
        )

    def _execute_plan(self, handle: _SessionHandle) -> None:
        runtime = handle.runtime
        plan = runtime.loop.approve_plan(runtime.session)
        tools = self._tool_registry_factory(BUILD_MODE)
        runtime.switch_mode(BUILD_MODE, tools)
        runtime.session.mode_id = BUILD_MODE.mode_id
        self._save_session(runtime.session)
        self._publish(
            handle,
            PlanApprovedEvent,
            AgentState.IDLE,
            turn_id=plan.source_turn_id,
            plan_id=plan.plan_id,
            mode_id=BUILD_MODE.mode_id,
        )
        self._start_turn(
            handle,
            StartTurn(
                user_input=EXECUTE_APPROVED_PLAN_PROMPT,
                approved_plan_id=plan.plan_id,
            ),
        )

    def _revise_plan(self, handle: _SessionHandle) -> None:
        runtime = handle.runtime
        plan = runtime.loop.request_plan_revision(runtime.session)
        self._save_session(runtime.session)
        self._publish(
            handle,
            PlanRevisionRequestedEvent,
            AgentState.IDLE,
            turn_id=plan.source_turn_id,
            plan_id=plan.plan_id,
        )

    def _abort_turn(self, handle: _SessionHandle) -> None:
        runtime = handle.runtime
        pending = runtime.loop.abort_turn(runtime.session)
        self._save_session(runtime.session)
        self._publish(
            handle,
            TurnAbortedEvent,
            AgentState.IDLE,
            turn_id=pending.turn_id,
            tool_calls_executed=pending.tool_calls_executed,
        )

    def _publish_runtime_event(
        self,
        handle: _SessionHandle,
        event: RuntimeEvent,
    ) -> None:
        data = event.data
        state = AgentState(event.state.value)
        if event.kind == "turn_started":
            turn_id = str(data["turn_id"])
            handle.current_turn_id = turn_id
            self._publish(
                handle,
                TurnStartedEvent,
                state,
                turn_id=turn_id,
                task=str(data["task"]),
                project_rules=dict(data.get("project_rules", {})),
                skills=data.get("skills"),
            )
            user_item_id = f"{turn_id}:user"
            self._ensure_item(
                handle,
                turn_id=turn_id,
                item_id=user_item_id,
                item_type="user_message",
                step=0,
                state=state,
            )
            self._complete_item(
                handle,
                turn_id=turn_id,
                item_id=user_item_id,
                item_type="user_message",
                step=0,
                state=state,
                content=str(data["task"]),
            )
        elif event.kind == "turn_resumed":
            turn_id = self._current_turn_id(handle)
            self._publish(
                handle,
                TurnResumedEvent,
                state,
                turn_id=turn_id,
                step=int(data["step"]),
            )
        elif event.kind == "context_compacted":
            self._publish(
                handle,
                ContextCompactedEvent,
                state,
                turn_id=self._current_turn_id(handle),
                step=int(data["step"]),
                snapshot={key: value for key, value in data.items() if key != "step"},
            )
        elif event.kind == "model_started":
            self._publish(
                handle,
                ModelStartedEvent,
                state,
                turn_id=self._current_turn_id(handle),
                step=int(data["step"]),
            )
        elif event.kind == "content_delta":
            self._publish_item_delta(
                handle,
                turn_id=self._current_turn_id(handle),
                item_type="assistant_message",
                step=int(data["step"]),
                delta=event.text,
                state=state,
            )
        elif event.kind == "reasoning_delta":
            self._publish_item_delta(
                handle,
                turn_id=self._current_turn_id(handle),
                item_type="reasoning",
                step=int(data["step"]),
                delta=event.text,
                state=state,
            )
        elif event.kind == "model_completed":
            turn_id = self._current_turn_id(handle)
            step = int(data["step"])
            for item_type, content in (
                ("reasoning", str(data.get("reasoning") or "")),
                ("assistant_message", str(data.get("content") or "")),
            ):
                item_id = self._model_item_id(turn_id, step, item_type)
                if content or item_id in handle.active_items:
                    self._ensure_item(
                        handle,
                        turn_id=turn_id,
                        item_id=item_id,
                        item_type=item_type,
                        step=step,
                        state=state,
                    )
                    self._complete_item(
                        handle,
                        turn_id=turn_id,
                        item_id=item_id,
                        item_type=item_type,
                        step=step,
                        state=state,
                        content=content,
                        data={
                            "finish_reason": data.get("finish_reason"),
                            "usage": data.get("usage"),
                            "metadata": data.get("metadata"),
                        },
                    )
        elif event.kind == "provider_retry":
            self._publish(
                handle,
                ProviderRetryEvent,
                state,
                turn_id=self._current_turn_id(handle),
                step=int(data["step"]),
                error=event.text,
                attempt=int(data["attempt"]),
                delay_seconds=float(data["delay_seconds"]),
                details=dict(data),
            )
        elif event.kind == "tool_proposed":
            turn_id = self._current_turn_id(handle)
            self._ensure_item(
                handle,
                turn_id=turn_id,
                item_id=self._tool_item_id(turn_id, str(data["call_id"])),
                item_type="tool_call",
                step=int(data["step"]),
                state=state,
                data={
                    "call_id": str(data["call_id"]),
                    "name": str(data["name"]),
                    "arguments": dict(data["arguments"]),
                    "phase": "proposed",
                },
            )
        elif event.kind == "tool_started":
            turn_id = self._current_turn_id(handle)
            if self._event_store is not None and data.get("attempt_id"):
                AttemptStore(self._event_store.database).start(handle.runtime.session.session_id, turn_id, data)
            item_id = self._tool_item_id(turn_id, str(data["call_id"]))
            self._ensure_item(
                handle,
                turn_id=turn_id,
                item_id=item_id,
                item_type="tool_call",
                step=int(data["step"]),
                state=state,
                data={
                    "call_id": str(data["call_id"]),
                    "name": str(data["name"]),
                    "arguments": dict(data["arguments"]),
                },
            )
            self._publish(
                handle,
                ItemDeltaEvent,
                state,
                turn_id=turn_id,
                durable=False,
                item_id=item_id,
                item_type="tool_call",
                step=int(data["step"]),
                delta="",
                data={"phase": "running", "attempt_id": data.get("attempt_id")},
            )
        elif event.kind == "tool_finished":
            turn_id = self._current_turn_id(handle)
            if self._event_store is not None and data.get("attempt_id"):
                AttemptStore(self._event_store.database).finish(handle.runtime.session.session_id, turn_id, data)
            item_id = self._tool_item_id(turn_id, str(data["call_id"]))
            self._ensure_item(
                handle,
                turn_id=turn_id,
                item_id=item_id,
                item_type="tool_call",
                step=int(data["step"]),
                state=state,
                data={
                    "call_id": str(data["call_id"]),
                    "name": str(data["name"]),
                },
            )
            self._complete_item(
                handle,
                turn_id=turn_id,
                item_id=item_id,
                item_type="tool_call",
                step=int(data["step"]),
                state=state,
                data={
                    "call_id": str(data["call_id"]),
                    "name": str(data["name"]),
                    "arguments": dict(data.get("arguments", {})),
                    "ok": bool(data["ok"]),
                    "status": str(data["status"]),
                    "duration_ms": data.get("duration_ms"),
                    "result": dict(data.get("result", {})),
                    "attempt_id": data.get("attempt_id"),
                    "phase": "completed",
                },
            )
        elif event.kind == "approval_requested":
            self._publish(
                handle,
                ApprovalRequestedEvent,
                state,
                turn_id=self._current_turn_id(handle),
                step=int(data["step"]),
                call_id=str(data["call_id"]),
                tool_name=str(data["tool_name"]),
                request_id=str(data["request_id"]),
                action=str(data["action"]),
                resource=str(data["resource"]),
                description=str(data["description"]),
                details=dict(data.get("details", {})),
            )
        elif event.kind == "goal_updated":
            goal = dict(data["goal"])
            self._save_session(handle.runtime.session)
            self._publish(
                handle,
                GoalUpdatedEvent,
                state,
                turn_id=self._current_turn_id(handle),
                goal=goal,
            )
        elif event.kind == "approval_resolved":
            self._publish(
                handle,
                ApprovalResolvedEvent,
                state,
                turn_id=self._current_turn_id(handle),
                step=int(data["step"]),
                call_id=str(data["call_id"]),
                tool_name=str(data["tool_name"]),
                request_id=str(data["request_id"]),
                decision=str(data["decision"]),
                prompted=bool(data["prompted"]),
                source=str(data["source"]),
            )
            if (
                str(data["decision"]) == ApprovalDecision.ALLOW_SESSION.value
                and str(data["source"]) == "prompt"
            ):
                self._publish_permission_grants_changed(
                    handle,
                    reason="granted",
                    turn_id=self._current_turn_id(handle),
                    state=state,
                )
        elif event.kind == "turn_error":
            self._publish(
                handle,
                TurnErrorEvent,
                state,
                turn_id=self._current_turn_id(handle),
                step=int(data["step"]),
                error=event.text,
                retryable=bool(data["retryable"]),
                details=dict(data.get("details", {})),
            )
        elif event.kind == "turn_continuation_required":
            self._publish(
                handle,
                TurnContinuationRequiredEvent,
                state,
                turn_id=self._current_turn_id(handle),
                steps_completed=int(data["steps_completed"]),
                step_budget=int(data["step_budget"]),
                next_step=int(data["next_step"]),
            )
        elif event.kind == "turn_completed":
            turn_id = self._current_turn_id(handle)
            if data.get("plan_id"):
                plan_item_id = str(data["plan_id"])
                self._ensure_item(
                    handle,
                    turn_id=turn_id,
                    item_id=plan_item_id,
                    item_type="plan",
                    step=int(data["steps"]),
                    state=state,
                )
                self._complete_item(
                    handle,
                    turn_id=turn_id,
                    item_id=plan_item_id,
                    item_type="plan",
                    step=int(data["steps"]),
                    state=state,
                    content=event.text,
                )
            self._publish(
                handle,
                TurnCompletedEvent,
                state,
                turn_id=turn_id,
                answer=event.text,
                steps=int(data["steps"]),
                stopped_by=str(data["stopped_by"]),
                mode_id=str(data["mode_id"]),
                plan_id=data.get("plan_id"),
            )
            handle.current_turn_id = None
        elif event.kind == "turn_failed":
            turn_id = self._current_turn_id(handle)
            self._fail_active_items(handle, turn_id, state, "failed", event.text)
            self._publish(
                handle,
                TurnFailedEvent,
                state,
                turn_id=turn_id,
                error=event.text,
            )
            handle.current_turn_id = None
        elif event.kind == "turn_interrupted":
            turn_id = self._current_turn_id(handle)
            self._fail_active_items(handle, turn_id, state, "interrupted", event.text)
            self._publish(
                handle,
                TurnInterruptedEvent,
                state,
                turn_id=turn_id,
                reason=event.text,
            )
            handle.current_turn_id = None
        else:
            raise ValueError(f"unsupported runtime event: {event.kind}")

    def _publish_item_delta(
        self,
        handle: _SessionHandle,
        *,
        turn_id: str,
        item_type: str,
        step: int,
        delta: str,
        state: AgentState,
    ) -> None:
        item_id = self._model_item_id(turn_id, step, item_type)
        self._ensure_item(
            handle,
            turn_id=turn_id,
            item_id=item_id,
            item_type=item_type,
            step=step,
            state=state,
        )
        self._publish(
            handle,
            ItemDeltaEvent,
            state,
            turn_id=turn_id,
            durable=False,
            item_id=item_id,
            item_type=item_type,
            step=step,
            delta=delta,
        )

    def _ensure_item(
        self,
        handle: _SessionHandle,
        *,
        turn_id: str,
        item_id: str,
        item_type: str,
        step: int,
        state: AgentState,
        data: dict | None = None,
    ) -> None:
        if item_id in handle.active_items or item_id in handle.completed_items:
            return
        handle.active_items[item_id] = (item_type, step, turn_id)
        self._publish(
            handle,
            ItemStartedEvent,
            state,
            turn_id=turn_id,
            durable=False,
            item_id=item_id,
            item_type=item_type,
            step=step,
            data=dict(data or {}),
        )

    def _complete_item(
        self,
        handle: _SessionHandle,
        *,
        turn_id: str,
        item_id: str,
        item_type: str,
        step: int,
        state: AgentState,
        content: str = "",
        data: dict | None = None,
    ) -> None:
        if item_id in handle.completed_items:
            return
        handle.active_items.pop(item_id, None)
        handle.completed_items.add(item_id)
        self._publish(
            handle,
            ItemCompletedEvent,
            state,
            turn_id=turn_id,
            item_id=item_id,
            item_type=item_type,
            step=step,
            content=content,
            data=dict(data or {}),
        )

    def _fail_active_items(
        self,
        handle: _SessionHandle,
        turn_id: str,
        state: AgentState,
        status: str,
        error: str,
    ) -> None:
        active = [
            (item_id, item_type, step)
            for item_id, (item_type, step, item_turn_id) in handle.active_items.items()
            if item_turn_id == turn_id
        ]
        for item_id, item_type, step in active:
            handle.active_items.pop(item_id, None)
            handle.completed_items.add(item_id)
            self._publish(
                handle,
                ItemFailedEvent,
                state,
                turn_id=turn_id,
                item_id=item_id,
                item_type=item_type,
                step=step,
                status=status,
                error=error,
            )

    @staticmethod
    def _model_item_id(turn_id: str, step: int, item_type: str) -> str:
        return f"{turn_id}:step:{step}:{item_type}"

    @staticmethod
    def _tool_item_id(turn_id: str, call_id: str) -> str:
        return f"{turn_id}:tool:{call_id}"

    @staticmethod
    def _current_turn_id(handle: _SessionHandle) -> str:
        if handle.current_turn_id is None:
            pending = handle.runtime.session.pending_turn
            if pending is not None:
                handle.current_turn_id = pending.turn_id
        if handle.current_turn_id is None:
            raise RuntimeError("runtime event is not associated with an active turn")
        return handle.current_turn_id

    def _publish(
        self,
        handle: _SessionHandle,
        event_type,
        state: AgentState,
        *,
        turn_id: str | None,
        durable: bool = True,
        **payload,
    ) -> None:
        with handle.lock:
            handle.sequence += 1
            if self._event_store is not None and handle.sequence > handle.reserved_through:
                handle.reserved_through = self._event_store.reserve_sequences(
                    handle.runtime.session.session_id, handle.sequence
                )
            event = event_type(
                session_id=handle.runtime.session.session_id,
                turn_id=turn_id,
                sequence=handle.sequence,
                state=state,
                durable=durable,
                **payload,
            )
            if durable and self._event_store is not None:
                self._event_store.append(event)
            handle.projection.apply(event)
            if handle.staged_events is not None:
                handle.staged_events.append(event)
            else:
                self._event_broker.publish(event)
