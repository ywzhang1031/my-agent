from __future__ import annotations

import queue
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .agent_loop import AgentEvent, AgentLoop, TurnResult
from .control import (
    ApprovalDecision,
    ApprovalGrant,
    ApprovalNotifier,
    ApprovalOutcome,
    DenyApprovalBroker,
    PermissionRequest,
    TurnInterrupted,
    raise_if_cancelled,
)
from .database import StorageError
from .model_invoker import ModelInvoker
from .modes import CollaborationMode
from .session import SessionState
from .tools import ToolRegistry


class RuntimeState(str, Enum):
    IDLE = "idle"
    RUNNING_MODEL = "running_model"
    WAITING_APPROVAL = "waiting_approval"
    WAITING_USER = "waiting_user"
    RUNNING_TOOL = "running_tool"
    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True)
class StartTurn:
    user_input: str = ""
    skills: tuple[str, ...] = ()
    retry: bool = False
    approved_plan_id: str | None = None
    recovery_confirmed: bool = False


@dataclass(frozen=True)
class InterruptTurn:
    pass


@dataclass(frozen=True)
class ResolveApproval:
    request_id: str
    decision: ApprovalDecision


RuntimeCommand = StartTurn | InterruptTurn | ResolveApproval


@dataclass(frozen=True)
class RuntimeEvent:
    kind: str
    state: RuntimeState
    text: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    result: TurnResult | None = None
    receipt: CheckpointReceipt | None = None


@dataclass
class CheckpointReceipt:
    ready: threading.Event = field(default_factory=threading.Event)
    error: str | None = None


@dataclass
class _PendingApproval:
    request: PermissionRequest
    ready: threading.Event = field(default_factory=threading.Event)
    decision: ApprovalDecision | None = None


class RuntimeApprovalBroker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: _PendingApproval | None = None
        self._session_approvals: dict[tuple[str, str], ApprovalGrant] = {}

    def authorize(
        self,
        request: PermissionRequest,
        *,
        cancel_event: threading.Event | None,
        on_waiting: ApprovalNotifier,
    ) -> ApprovalOutcome:
        raise_if_cancelled(cancel_event)
        with self._lock:
            if request.scope_key in self._session_approvals:
                return ApprovalOutcome(ApprovalDecision.ALLOW_SESSION, "session")
            if self._pending is not None:
                raise RuntimeError("another approval request is already pending")
            pending = _PendingApproval(request=request)
            self._pending = pending

        try:
            on_waiting()
            while not pending.ready.wait(0.05):
                raise_if_cancelled(cancel_event)
            raise_if_cancelled(cancel_event)
        except Exception:
            with self._lock:
                if self._pending is pending:
                    self._pending = None
            raise

        with self._lock:
            decision = pending.decision
            if self._pending is pending:
                self._pending = None
            if decision == ApprovalDecision.ALLOW_SESSION:
                self._session_approvals[request.scope_key] = ApprovalGrant(
                    action=request.action,
                    resource=request.resource,
                    description=request.description,
                )
        if decision is None:
            raise RuntimeError("approval resolved without a decision")
        return ApprovalOutcome(decision, "prompt")

    def pending_request(self) -> PermissionRequest | None:
        with self._lock:
            pending = self._pending
            return pending.request if pending is not None and pending.decision is None else None

    def resolve(self, request_id: str, decision: ApprovalDecision) -> None:
        if not isinstance(decision, ApprovalDecision):
            raise TypeError("approval decision must be an ApprovalDecision")
        with self._lock:
            pending = self._pending
            # The worker may not have woken up yet when another tab responds.
            if pending is None or pending.decision is not None or pending.request.request_id != request_id:
                raise ValueError(f"approval request is not pending: {request_id}")
            pending.decision = decision
            pending.ready.set()

    def grants(self) -> tuple[ApprovalGrant, ...]:
        with self._lock:
            return tuple(
                sorted(
                    self._session_approvals.values(),
                    key=lambda grant: grant.scope_key,
                )
            )

    def revoke(self, action: str, resource: str) -> bool:
        with self._lock:
            return self._session_approvals.pop((action, resource), None) is not None

    def clear(self) -> int:
        with self._lock:
            removed = len(self._session_approvals)
            self._session_approvals.clear()
            return removed


class AgentRuntime:
    def __init__(
        self,
        loop: AgentLoop,
        session: SessionState,
        *,
        interactive_approvals: bool,
    ) -> None:
        self.loop = loop
        self.session = session
        self._events: queue.Queue[RuntimeEvent] = queue.Queue()
        self.checkpointing = False
        self.admission_receipt = CheckpointReceipt()
        self._lock = threading.Lock()
        self._state = RuntimeState.IDLE
        self._worker: threading.Thread | None = None
        self._cancel_event: threading.Event | None = None
        self._approvals = (
            RuntimeApprovalBroker() if interactive_approvals else DenyApprovalBroker()
        )

    @property
    def state(self) -> RuntimeState:
        with self._lock:
            return self._state

    def send(self, command: RuntimeCommand) -> None:
        if isinstance(command, StartTurn):
            self._start_turn(command)
            return
        if isinstance(command, InterruptTurn):
            with self._lock:
                cancel_event = self._cancel_event
            if cancel_event is not None:
                cancel_event.set()
            return
        if isinstance(command, ResolveApproval):
            if not isinstance(self._approvals, RuntimeApprovalBroker):
                raise RuntimeError("runtime does not accept interactive approvals")
            self._approvals.resolve(command.request_id, command.decision)
            return
        raise TypeError(f"unsupported runtime command: {type(command).__name__}")

    def next_event(self, timeout: float | None = None) -> RuntimeEvent:
        return self._events.get(timeout=timeout)

    def switch_model(self, model: ModelInvoker) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                raise RuntimeError("cannot switch model while a turn is running")
        if self.session.pending_turn is not None:
            raise RuntimeError("cannot switch model while a turn is pending")
        self.loop.switch_model(model)

    def switch_mode(self, mode: CollaborationMode, tools: ToolRegistry) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                raise RuntimeError("cannot switch mode while a turn is running")
        if self.session.pending_turn is not None:
            raise RuntimeError("cannot switch mode while a turn is pending")
        self.loop.switch_mode(mode, tools)

    def switch_permission_profile(self, profile_id: str) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                raise RuntimeError("cannot switch permissions while a turn is running")
        if self.session.pending_turn is not None:
            raise RuntimeError("cannot switch permissions while a turn is pending")
        self.loop.permissions.switch_profile(profile_id)

    def switch_sandbox(self, mode: str) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                raise RuntimeError("cannot switch sandbox while a turn is running")
        if self.session.pending_turn is not None:
            raise RuntimeError("cannot switch sandbox while a turn is pending")
        self.loop.switch_sandbox(mode)

    def pending_approval(self) -> PermissionRequest | None:
        if not isinstance(self._approvals, RuntimeApprovalBroker):
            return None
        with self._lock:
            if self._cancel_event is None or self._cancel_event.is_set():
                return None
            return self._approvals.pending_request()

    def permission_grants(self) -> tuple[ApprovalGrant, ...]:
        if not isinstance(self._approvals, RuntimeApprovalBroker):
            return ()
        return self._approvals.grants()

    def revoke_permission_grant(self, action: str, resource: str) -> bool:
        if not isinstance(self._approvals, RuntimeApprovalBroker):
            return False
        return self._approvals.revoke(action, resource)

    def clear_permission_grants(self) -> int:
        if not isinstance(self._approvals, RuntimeApprovalBroker):
            return 0
        return self._approvals.clear()

    def clear_goal(self) -> str | None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                raise RuntimeError("cannot clear goal while a turn is running")
        if self.session.pending_turn is not None:
            raise RuntimeError("cannot clear goal while a turn is pending")
        goal = self.loop.clear_goal(self.session)
        return goal.goal_id if goal is not None else None

    def wait(self, timeout: float = 5.0) -> None:
        with self._lock:
            worker = self._worker
        if worker is None:
            return
        worker.join(timeout)
        if worker.is_alive():
            raise RuntimeError("runtime worker did not finish")

    def wait_for_admission(self, receipt: CheckpointReceipt, timeout: float = 10.0) -> None:
        if not receipt.ready.wait(timeout):
            raise StorageError("turn admission outcome unknown; inspect session before retrying")
        if receipt.error:
            raise StorageError(receipt.error)

    def close(self, timeout: float = 5.0) -> None:
        with self._lock:
            worker = self._worker
            cancel_event = self._cancel_event
        if worker is None or not worker.is_alive():
            return
        if cancel_event is not None:
            cancel_event.set()
        self.wait(timeout)

    def _start_turn(self, command: StartTurn) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                raise RuntimeError("runtime already has an active turn")
            if command.retry:
                if self.session.pending_turn is None:
                    raise ValueError("session has no pending turn to retry")
                if self.session.pending_turn.pause_reason == "recovery_required" and not command.recovery_confirmed:
                    raise ValueError("recovery confirmation required; inspect workspace then use turn.recover or /recover")
                if command.recovery_confirmed and self.session.pending_turn.pause_reason != "recovery_required":
                    raise ValueError("session does not require crash recovery")
            elif not command.user_input.strip():
                raise ValueError("user_input is required for a new turn")
            cancel_event = threading.Event()
            self.admission_receipt = CheckpointReceipt()
            self._cancel_event = cancel_event
            self._state = RuntimeState.RUNNING_MODEL
            self._worker = threading.Thread(
                target=self._run_turn,
                args=(command, cancel_event),
                name=f"agent-turn-{self.session.session_id}",
                daemon=True,
            )
            self._worker.start()

    def _run_turn(self, command: StartTurn, cancel_event: threading.Event) -> None:
        terminal_kind: str
        terminal_state: RuntimeState
        terminal_text: str
        terminal_data: dict[str, Any] = {}
        terminal_result: TurnResult | None = None
        try:
            if command.retry:
                result = self.loop.retry_turn(
                    self.session,
                    event_handler=self._forward_agent_event,
                    cancel_event=cancel_event,
                    approvals=self._approvals,
                    recovery_confirmed=command.recovery_confirmed,
                )
            else:
                result = self.loop.run_turn(
                    self.session,
                    command.user_input,
                    event_handler=self._forward_agent_event,
                    cancel_event=cancel_event,
                    approvals=self._approvals,
                    approved_plan_id=command.approved_plan_id,
                    skills=command.skills,
                )
        except TurnInterrupted as exc:
            terminal_kind = "turn_interrupted"
            terminal_state = RuntimeState.INTERRUPTED
            terminal_text = str(exc)
        except Exception as exc:
            terminal_kind = "turn_failed"
            terminal_state = RuntimeState.FAILED
            terminal_text = str(exc)
        else:
            if result.stopped_by == "continuation_required":
                pending = self.session.pending_turn
                terminal_kind = "turn_continuation_required"
                terminal_state = RuntimeState.WAITING_USER
                terminal_text = "step budget reached; user decision required"
                terminal_data = {
                    "steps_completed": result.steps,
                    "step_budget": self.loop.max_steps,
                    "next_step": pending.step if pending is not None else result.steps + 1,
                }
            else:
                terminal_kind = "turn_completed"
                terminal_state = RuntimeState.COMPLETED
                terminal_text = result.answer
                terminal_data = {
                    "steps": result.steps,
                    "stopped_by": result.stopped_by,
                    "mode_id": result.mode_id,
                    "plan_id": result.plan_id,
                }
            terminal_result = result
        finally:
            with self._lock:
                self._cancel_event = None
        self._publish(
            terminal_kind,
            terminal_state,
            text=terminal_text,
            data=terminal_data,
            result=terminal_result,
        )

    def _forward_agent_event(self, event: AgentEvent) -> None:
        if event.kind == "turn_interrupted":
            return
        state = {
            "model_started": RuntimeState.RUNNING_MODEL,
            "approval_requested": RuntimeState.WAITING_APPROVAL,
            "approval_resolved": RuntimeState.RUNNING_TOOL,
            "tool_started": RuntimeState.RUNNING_TOOL,
        }.get(event.kind)
        if state is None:
            state = self.state
        self._publish(event.kind, state, text=event.text, data=event.data)

    def _publish(
        self,
        kind: str,
        state: RuntimeState,
        *,
        text: str = "",
        data: dict[str, Any] | None = None,
        result: TurnResult | None = None,
    ) -> None:
        with self._lock:
            self._state = state
        receipt = (
            CheckpointReceipt()
            if self.checkpointing and kind not in {"content_delta", "reasoning_delta", "tool_call_delta"}
            else None
        )
        self._events.put(
            RuntimeEvent(
                kind=kind,
                state=state,
                text=text,
                data=data or {},
                result=result,
                receipt=receipt,
            )
        )
        if receipt is not None:
            receipt.ready.wait()
            if kind.startswith("turn_") and not self.admission_receipt.ready.is_set():
                self.admission_receipt.error = receipt.error or (text if kind == "turn_failed" else None)
                self.admission_receipt.ready.set()
            if receipt.error is not None:
                raise StorageError(receipt.error)
