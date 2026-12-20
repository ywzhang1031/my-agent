from __future__ import annotations

import queue
import stat
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

from my_agent.agent_loop import TurnResult
from my_agent.attempt_store import AttemptStore
from my_agent.app_server import AppServer
from my_agent.config import ConfiguredModel
from my_agent.control import ApprovalGrant
from my_agent.event_store import EventStore
from my_agent.goals import GoalState, GoalStep
from my_agent.messages import AssistantMessage, ToolCall, ToolResultMessage, UserMessage
from my_agent.modes import BUILD_MODE, COLLABORATION_MODES, get_mode
from my_agent.permissions import PermissionPolicy
from my_agent.rpc import (
    RequestEnvelope,
    ResponseEnvelope,
    request_from_dict,
    request_to_dict,
    response_from_dict,
    response_to_dict,
)
from my_agent.runtime import RuntimeEvent, RuntimeState, StartTurn
from my_agent.sandbox import DANGER_FULL_ACCESS, WORKSPACE_WRITE, SandboxPolicy
from my_agent.service import AgentService
from my_agent.server_instance import ServerInstanceConflictError, ServerInstanceLease
from my_agent.session import PendingTurn, SessionState, SessionStore
from my_agent.tool_output import ToolOutputStore


class _Profile:
    provider_id = "test"
    model_id = "test-model"


class _Model:
    profile = _Profile()


class _Loop:
    def __init__(self, mode_id: str, sandbox_mode: str, workspace: Path) -> None:
        self.model = _Model()
        self.mode = get_mode(mode_id)
        self.tools = _Tools(self.mode.tool_names)
        self.permissions = PermissionPolicy()
        self.sandbox_policy = SandboxPolicy(sandbox_mode, workspace)

    def inspect_context(self, state):
        return _ContextSnapshot()


class _ContextSnapshot:
    def to_dict(self):
        return {
            "estimated_tokens": 125,
            "context_window_tokens": 10_000,
            "input_budget": 9_000,
            "reserve_output_tokens": 1_000,
            "active_messages": 2,
            "summarized_messages": 0,
            "compacted_messages": 0,
            "breakdown": {
                "system_prompt_tokens": 25,
                "tool_definition_tokens": 50,
                "summary_tokens": 0,
                "conversation_tokens": 34,
                "protocol_tokens": 16,
                "total_tokens": 125,
            },
        }


class _Tools:
    def __init__(self, names) -> None:
        self._names = list(names)

    def names(self):
        return self._names


class _Runtime:
    def __init__(self, state: SessionState, mode_id: str) -> None:
        self.session = state
        self.loop = _Loop(mode_id, state.sandbox_mode, Path(state.workspace))
        self.state = RuntimeState.IDLE
        self.events: queue.Queue[RuntimeEvent] = queue.Queue()
        self.commands = []
        self.closed = False
        self.active = False
        self.grants: list[ApprovalGrant] = []

    def send(self, command) -> None:
        self.commands.append(command)
        if isinstance(command, StartTurn):
            self.active = True

    def next_event(self, timeout=None):
        event = self.events.get(timeout=timeout)
        if event.kind in {
            "turn_completed",
            "turn_continuation_required",
            "turn_failed",
            "turn_interrupted",
        }:
            self.active = False
        return event

    def close(self, timeout=5.0) -> None:
        self.closed = True
        if self.active:
            self.events.put(
                RuntimeEvent(
                    kind="turn_interrupted",
                    state=RuntimeState.INTERRUPTED,
                    text="server closed session",
                )
            )

    def wait(self, timeout=5.0) -> None:
        return None

    def switch_mode(self, mode, tools) -> None:
        self.loop.mode = mode
        self.loop.tools = tools

    def switch_permission_profile(self, profile_id: str) -> None:
        self.loop.permissions.switch_profile(profile_id)

    def switch_sandbox(self, mode: str) -> None:
        self.loop.sandbox_policy = SandboxPolicy(mode, Path(self.session.workspace))

    def permission_grants(self) -> tuple[ApprovalGrant, ...]:
        return tuple(self.grants)

    def revoke_permission_grant(self, action: str, resource: str) -> bool:
        before = len(self.grants)
        self.grants = [
            grant
            for grant in self.grants
            if (grant.action, grant.resource) != (action, resource)
        ]
        return len(self.grants) != before

    def clear_permission_grants(self) -> int:
        removed = len(self.grants)
        self.grants.clear()
        return removed

    def clear_goal(self) -> str | None:
        goal = self.session.goal
        self.session.goal = None
        return goal.goal_id if goal is not None else None


class AppServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tempdir.name, "workspace")
        self.workspace.mkdir()
        self.store = SessionStore(self.workspace / ".my-agent" / "sessions")
        self.service = AgentService(
            tool_registry_factory=lambda mode: _Tools(mode.tool_names),
            save_session=self.store.save,
            event_store=EventStore(self.store.root),
        )
        self.runtimes: dict[str, _Runtime] = {}
        self.saved_credentials: list[tuple[str, str]] = []
        self.credentials_path = self.workspace / "credentials.json"

        def runtime_factory(
            state: SessionState,
            model_ref: str | None,
            mode_id: str | None,
            permission_profile_id: str | None,
            sandbox_mode: str | None,
        ) -> _Runtime:
            if model_ref is not None and model_ref != "test/test-model":
                raise ValueError(f"unknown test model: {model_ref}")
            selected_mode = mode_id or state.mode_id or BUILD_MODE.mode_id
            get_mode(selected_mode)
            state.provider_id = "test"
            state.model_id = "test-model"
            state.mode_id = selected_mode
            if permission_profile_id is not None:
                state.permission_profile_id = permission_profile_id
            if sandbox_mode is not None:
                state.sandbox_mode = sandbox_mode
            runtime = _Runtime(state, selected_mode)
            self.runtimes[state.session_id] = runtime
            return runtime

        self.app = AppServer(
            workspace=self.workspace,
            session_store=self.store,
            agent_service=self.service,
            runtime_factory=runtime_factory,
            models=(
                ConfiguredModel(
                    provider_id="test",
                    model_id="test-model",
                    description="Test Model",
                    context_window_tokens=10_000,
                    max_output_tokens=1_000,
                ),
            ),
            modes=COLLABORATION_MODES,
            credentials_path=self.credentials_path,
            credential_setter=lambda provider_id, api_key: self.saved_credentials.append(
                (provider_id, api_key)
            ),
        )
        self.subscription_id = self.app.subscribe_events()

    def tearDown(self) -> None:
        self.app.close()
        self.tempdir.cleanup()

    def test_session_store_allows_only_one_app_server_instance(self) -> None:
        with self.assertRaisesRegex(
            ServerInstanceConflictError,
            "session store is already in use",
        ):
            ServerInstanceLease.acquire(
                self.store.root,
                instance_id="second-instance",
                workspace=self.workspace,
            )

        self.app.close()
        replacement = ServerInstanceLease.acquire(
            self.store.root,
            instance_id="replacement-instance",
            workspace=self.workspace,
        )
        replacement.release()

    def test_side_chat_defaults_to_ask_but_resumes_its_own_mode(self):
        parent = self.store.create(self.workspace)
        parent.messages = [UserMessage("source")]
        parent.mode_id = "plan"
        parent.permission_profile_id = "trusted"
        parent.sandbox_mode = DANGER_FULL_ACCESS
        parent.provider_id, parent.model_id = "test", "test-model"
        self.store.save(parent)
        anchor = {"message_index": 0, "start": 0, "length": 3}
        draft = self.rpc("session.side.inspect", session_id=parent.session_id, anchor=anchor).result
        self.assertEqual(draft["mode_id"], "ask")
        params = {"parent_session_id": parent.session_id, "through": draft["through"], "anchor": anchor}
        sid = self.create_session(**params)
        child = self.store.load(sid)
        self.assertEqual(child.mode_id, "ask")
        self.assertEqual(child.permission_profile_id, "supervised")
        self.assertEqual(child.sandbox_mode, WORKSPACE_WRITE)
        self.assertEqual(self.runtimes[sid].loop.mode.mode_id, "ask")

        self.assertTrue(self.rpc("mode.switch", session_id=sid, mode_id="build").ok)
        stale = self.rpc("turn.start", session_id=sid, user_input="stale", expected_mode_id="ask")
        self.assertEqual(stale.error.code, "conflict")
        self.assertFalse(self.runtimes[sid].active)
        self.assertTrue(self.rpc("session.close", session_id=sid).ok)
        self.assertTrue(self.rpc("session.resume", session_id=sid).ok)
        self.assertEqual(self.runtimes[sid].loop.mode.mode_id, "build")
        other = self.create_session(**params, mode_id="plan")
        self.assertEqual(self.runtimes[other].loop.mode.mode_id, "plan")
        self.assertEqual(self.store.load(parent.session_id).mode_id, "plan")
        self.assertEqual(self.runtimes[self.create_session()].loop.mode.mode_id, "build")

    def test_fork_freezes_completed_prefix_and_stays_inside_workspace(self):
        parent = self.store.create(self.workspace)
        parent.messages = [UserMessage("source"), AssistantMessage("answer"), UserMessage("pending")]
        parent.pending_turn = PendingTurn("t2", "pending", 2)
        self.store.save(parent)
        anchor = {"message_index": 1, "start": 1, "length": 3}
        key = {"session_id": parent.session_id, "anchor": anchor}
        draft = self.rpc("session.side.inspect", **key).result
        self.assertEqual(draft["end_offset"], 4)
        self.assertEqual((draft["through"], draft["quote"]), (2, "nsw"))
        self.assertEqual(len(self.store.list_sessions()), 1)
        self.assertFalse(self.rpc("session.side.inspect", session_id=parent.session_id,
                                  anchor={**anchor, "message_index": 2}).ok)
        parent.messages.append(AssistantMessage("later"))
        parent.pending_turn = None
        parent.summarized_message_count, parent.context_summary = 4, "too recent"
        self.store.save(parent)
        create = {"parent_session_id": parent.session_id, "through": draft["through"], "anchor": anchor}
        self.assertFalse(self.rpc("session.create", **{**create, "through": 4}).ok)
        sid = self.rpc("session.create", **create).result["session"]["session_id"]
        child = self.store.load(sid)
        self.assertEqual([m.content for m in child.messages], ["source", "answ"])
        self.assertEqual(child.context_summary, "")
        self.assertIsNone(child.pending_turn)
        self.assertIsNone(child.goal)
        replay = RequestEnvelope(method="session.create", params=create)
        second = self.app.handle(replay)
        self.assertTrue(second.ok)
        self.assertEqual(self.app.handle(replay), second)
        self.assertNotEqual(second.result["session"]["session_id"], sid)
        self.assertEqual(len(self.store.list_sessions()), 3)
        self.assertFalse(self.rpc("session.side.inspect", session_id=sid, anchor=anchor).ok)
        other = self.store.create(self.workspace.parent)
        self.assertEqual(self.rpc("session.create", parent_session_id=other.session_id, through=0).error.code,
                         "workspace_mismatch")

    def test_fork_cuts_visible_text_before_hidden_state_tools_and_summary(self):
        parent = self.store.create(self.workspace)
        parent.messages = [
            UserMessage("query ending"), AssistantMessage("step one then two",
                tool_calls=[ToolCall("c", "read_file", {"path": "later"})],
                reasoning_content="hidden", provider_data={"id": "later"}),
            ToolResultMessage("c", "read_file", "observation"), AssistantMessage("answer"),
        ]
        parent.summarized_message_count, parent.context_summary = 4, "answer inside summary"
        self.store.save(parent)
        for index, length, expected in [(0, 5, [UserMessage("query")]),
                                        (1, 8, [UserMessage("query ending"), AssistantMessage("step one")])]:
            anchor = {"message_index": index, "start": 0, "length": length}
            result = self.rpc("session.create", parent_session_id=parent.session_id,
                              through=index + 1, anchor=anchor)
            child = self.store.load(result.result["session"]["session_id"])
            self.assertEqual(child.messages, expected)
            self.assertEqual((child.summarized_message_count, child.context_summary), (0, ""))
        self.assertEqual(self.store.load(parent.session_id).messages, parent.messages)
        for bad in (None, {"message_index": 2, "start": 0, "length": 2},
                    {"message_index": 1, "start": 7, "length": 400}):
            self.assertFalse(self.rpc("session.create", parent_session_id=parent.session_id,
                                      through=3, anchor=bad).ok)

    def side_target(self):
        parent = self.store.create(self.workspace)
        parent.messages = [UserMessage("source")]
        self.store.save(parent)
        sid = self.create_session(parent_session_id=parent.session_id, through=1,
                                  anchor={"message_index": 0, "start": 0, "length": 3})
        return {"session_id": sid, "parent_session_id": parent.session_id}

    def test_side_archive_round_trip_and_guarded_delete(self):
        target = self.side_target()
        sid = target["session_id"]
        self.assertTrue(self.rpc("session.rename", session_id=sid, title="Review").ok)
        original = self.store.load(sid)
        request = RequestEnvelope(method="session.side.archive", params={**target, "archived": True})
        result = self.app.handle(request)
        self.assertTrue(result.ok, result.error)
        self.assertEqual(self.app.handle(request), result)
        self.assertFalse(self.service.has_session(sid))
        self.assertFalse(self.rpc("session.resume", session_id=sid).ok)
        self.assertTrue(SessionStore(self.store.root).load(sid).archived)
        self.assertTrue(self.rpc("session.side.archive", **target, archived=False).ok)
        self.assertTrue(self.rpc("session.resume", session_id=sid).ok)
        restored = self.store.load(sid)
        self.assertEqual((restored.title, restored.messages, restored.fork_anchor),
                         ("Review", original.messages, original.fork_anchor))

        AttemptStore(self.store.database).finish(sid, "t", {
            "attempt_id": "a", "call_id": "c", "name": "read_file", "result": {},
        })
        ToolOutputStore(self.store.root, sid).save(BytesIO(b"data"), BytesIO(), turn_id="t", call_id="c")
        original.trace_path.touch()
        original.trajectory_path.touch()
        unrelated = original.session_dir / "keep.txt"
        unrelated.touch()
        with self.store.database.transaction() as db:
            db.execute("CREATE TRIGGER fail_cleanup BEFORE DELETE ON tool_outputs "
                       "BEGIN SELECT RAISE(ABORT, 'injected failure'); END")
        self.assertFalse(self.rpc("session.side.delete", **target, confirm=True).ok)
        self.assertEqual(self.store.load(sid).title, "Review")
        self.assertTrue(original.trace_path.exists())
        with self.store.database.transaction() as db:
            db.execute("DROP TRIGGER fail_cleanup")

        request = RequestEnvelope(method="session.side.delete", params={**target, "confirm": True})
        result = self.app.handle(request)
        self.assertTrue(result.ok, result.error)
        self.assertEqual(self.app.handle(request), result)
        self.assertEqual(self.rpc("session.read", session_id=sid).error.code, "not_found")
        with self.store.database.transaction() as db:
            for table in ("sessions", "events", "event_cursors", "tool_attempts", "tool_outputs"):
                self.assertIsNone(db.execute(f"SELECT 1 FROM {table} WHERE session_id=?", (sid,)).fetchone())
        self.assertFalse(original.trace_path.exists() or original.trajectory_path.exists())
        self.assertTrue(unrelated.exists())
        self.assertEqual(self.store.load(target["parent_session_id"]).messages, [UserMessage("source")])

    def test_side_management_rejects_wrong_target_and_incomplete_turn(self):
        target = self.side_target()
        sid = target["session_id"]
        self.assertFalse(self.rpc("session.side.delete", **target, confirm=1).ok)
        self.assertFalse(self.rpc("session.side.archive", **target, archived="false").ok)
        self.assertFalse(self.rpc("session.side.delete", session_id=sid, parent_session_id="other", confirm=True).ok)
        self.assertFalse(self.rpc("session.side.delete", session_id=target["parent_session_id"],
                                  parent_session_id=sid, confirm=True).ok)
        other = self.store.create(self.workspace.parent)
        self.assertEqual(self.rpc("session.side.archive", session_id=other.session_id,
                                  parent_session_id=sid, archived=True).error.code, "workspace_mismatch")
        self.assertTrue(self.service.has_session(sid))
        self.assertTrue(self.rpc("turn.start", session_id=sid, user_input="start").ok)
        self.assertEqual(self.rpc("session.side.delete", **target, confirm=True).error.code, "conflict")
        self.assertFalse(self.runtimes[sid].closed)
        self.rpc("session.close", session_id=sid)
        paused = self.store.load(sid)
        paused.pending_turn = PendingTurn("t", "pending", 1)
        self.store.save(paused)
        self.assertEqual(self.rpc("session.side.archive", **target, archived=True).error.code, "conflict")
        self.assertEqual(self.rpc("session.side.delete", **target, confirm=True).error.code, "conflict")
        self.assertFalse(self.store.load(sid).archived)

    def test_app_server_exposes_a_process_instance_id(self) -> None:
        self.assertTrue(self.app.instance_id)
        self.assertEqual(len(self.app.instance_id), 32)
        lock_path = self.store.root / ".app-server.lock"
        self.assertEqual(stat.S_IMODE(lock_path.stat().st_mode), 0o600)

    def rpc(self, method: str, **params) -> ResponseEnvelope:
        return self.app.handle(RequestEnvelope(method=method, params=params))

    def create_session(self, **params) -> str:
        response = self.rpc("session.create", **params)
        self.assertTrue(response.ok, response.error)
        return response.result["session"]["session_id"]

    def test_skill_catalog_is_readonly_and_available_without_a_session(self):
        self.assertEqual(self.rpc("skills.list").result["catalog"]["status"], "missing")
        directory = self.workspace / ".agents" / "skills" / "test-review"
        directory.mkdir(parents=True)
        path = directory / "SKILL.md"
        path.write_text("---\nname: test-review\ndescription: Review tests\n---\nPrivate body")
        response = self.rpc("skills.list")
        self.assertTrue(response.ok, response.error)
        self.assertEqual(response.result["catalog"]["skills"][0]["description"], "Review tests")
        self.assertNotIn("loaded", response.result["catalog"])
        path.write_text("---\nname: test-review\ndescription: Updated\n---\n")
        self.assertEqual(self.rpc("skills.list").result["catalog"]["skills"][0]["description"], "Updated")
        self.assertEqual(self.store.list_sessions(), [])
        self.assertEqual(self.runtimes, {})
        self.assertFalse(self.rpc("skills.list", workspace="/tmp").ok)
        self.assertFalse(self.rpc("skills.list", session_id="unused").ok)

    def test_advertised_methods_are_routed(self):
        methods = self.app.supported_methods
        self.assertIn("context.compact", methods)
        self.assertIn("context.inspect", methods)
        self.assertIn("context.summary", methods)
        self.assertEqual(methods, tuple(sorted(set(methods))))
        # Unknown parameters are rejected by the handler, not by method lookup.
        for method in methods:
            with self.subTest(method=method):
                response = self.rpc(method, unexpected_param=True)
                self.assertFalse(response.ok)
                self.assertEqual(response.error.code, "invalid_params")

    def test_session_create_persists_initial_title(self):
        session_id = self.create_session(title="First task")
        self.assertEqual(self.store.load(session_id).title, "First task")
        self.assertEqual(self.rpc("session.read", session_id=session_id).result["session"]["title"], "First task")

    def test_invalid_initial_title_does_not_create_session(self):
        result = self.rpc("session.create", title="bad\ntitle")
        self.assertFalse(result.ok)
        self.assertEqual(self.store.list_sessions(), [])

    def test_verification_is_available_for_inactive_sessions(self):
        session_id = self.create_session()
        state = self.runtimes[session_id].session
        state.turn_counter = 1
        self.store.save(state)
        data = {"attempt_id": "evidence", "call_id": "check", "name": "exec_command", "arguments": {"argv": ["pytest"]},
                "result": {"ok": False, "exit_code": 1, "metadata": {"category": "test", "status": "nonzero_exit"}}}
        AttemptStore(self.store.database).finish(session_id, session_id + ":1", data)
        self.assertTrue(self.rpc("session.close", session_id=session_id).ok)
        response = self.rpc("verification.read", session_id=session_id)
        self.assertTrue(response.ok)
        self.assertEqual(response.result["verification"]["status"], "failed")
        self.assertEqual(self.rpc("session.read", session_id=session_id).result["verification"], response.result["verification"])
        self.assertFalse(self.rpc("verification.read", session_id=session_id, turn_id="other:1").ok)

    def complete_turn(self, session_id: str, answer: str) -> None:
        self.runtimes[session_id].events.put(
            RuntimeEvent(
                kind="turn_completed",
                state=RuntimeState.COMPLETED,
                text=answer,
                data={
                    "steps": 1,
                    "stopped_by": "final_answer",
                    "mode_id": "build",
                    "plan_id": None,
                },
                result=TurnResult(
                    answer=answer,
                    messages=[],
                    steps=1,
                    stopped_by="final_answer",
                ),
            )
        )

    def test_duplicate_mutation_returns_saved_response_without_running_again(self) -> None:
        request = RequestEnvelope(method="session.create", request_id="create-once")
        first = self.app.handle(request)
        second = self.app.handle(request)
        self.assertTrue(first.ok)
        self.assertEqual(first, second)
        self.assertEqual(len(self.store.list_sessions()), 1)
        session_id = first.result["session"]["session_id"]
        start = RequestEnvelope(method="turn.start", request_id="start-once",
                                params={"session_id": session_id, "user_input": "Hello"})
        accepted = self.app.handle(start)
        self.assertTrue(accepted.ok)
        self.assertEqual(self.app.handle(start), accepted)
        self.assertEqual(len(self.runtimes[session_id].commands), 1)
        self.complete_turn(session_id, "Done")
        self.service.wait(session_id)

    def test_request_id_conflict_and_unknown_outcome_do_not_dispatch(self) -> None:
        from my_agent.request_store import RequestStore
        request = RequestEnvelope(method="session.create", request_id="unfinished-request")
        self.assertIsNone(RequestStore(self.store.database).begin(request))
        result = self.app.handle(request)
        self.assertEqual(result.error.code, "request_outcome_unknown")
        conflict = self.app.handle(RequestEnvelope(method="session.create", request_id=request.request_id,
                                                  params={"mode_id": "plan"}))
        self.assertEqual(conflict.error.code, "idempotency_conflict")
        self.assertEqual(self.store.list_sessions(), [])

    def test_response_replay_survives_reopening_database(self) -> None:
        from my_agent.request_store import RequestStore
        request = RequestEnvelope(method="session.create", request_id="saved-request")
        response = self.app.handle(request)
        reopened = SessionStore(self.store.root)
        self.assertEqual(RequestStore(reopened.database).begin(request), response)

    def test_rpc_envelopes_round_trip_success_and_error(self) -> None:
        request = RequestEnvelope(
            request_id="request-1",
            method="session.list",
            params={},
        )
        self.assertEqual(request_from_dict(request_to_dict(request)), request)

        success = ResponseEnvelope.success("request-1", {"sessions": []})
        failure = ResponseEnvelope.failure(
            "request-2",
            code="not_found",
            message="missing",
            data={"session_id": "missing"},
        )
        self.assertEqual(response_from_dict(response_to_dict(success)), success)
        self.assertEqual(response_from_dict(response_to_dict(failure)), failure)

    def test_context_summary_reads_only_the_selected_committed_handoff(self):
        first, second = self.create_session(), self.create_session()
        state = self.runtimes[first].session
        state.messages.append(UserMessage(content="not included in the summary response"))
        state.context_summary, state.summarized_message_count = "Keep the RPC contract", 1
        self.store.save(state)
        state.context_summary = "uncommitted"
        self.assertEqual(self.rpc("context.summary", session_id=first).result,
                         {"summary": {"text": "Keep the RPC contract", "summarized_messages": 1}})
        self.assertEqual(self.rpc("context.summary", session_id=second).result,
                         {"summary": {"text": "", "summarized_messages": 0}})
        self.assertFalse(self.rpc("context.summary", session_id="unknown").ok)
        self.assertEqual(self.store.load(first).revision, state.revision)

    def test_session_lifecycle_and_catalogs(self) -> None:
        session_id = self.create_session(
            model_ref="test/test-model",
            mode_id="plan",
        )

        listed = self.rpc("session.list")
        read = self.rpc("session.read", session_id=session_id)
        models = self.rpc("model.list")
        modes = self.rpc("mode.list")
        permissions = self.rpc("permission.list")
        sandboxes = self.rpc("sandbox.list")
        context = self.rpc("context.inspect", session_id=session_id)

        self.assertEqual(listed.result["sessions"][0]["session_id"], session_id)
        self.assertTrue(listed.result["sessions"][0]["active"])
        self.assertEqual(read.result["session"]["mode_id"], "plan")
        self.assertEqual(read.result["session"]["sandbox_mode"], "workspace-write")
        self.assertEqual(read.result["session"]["runtime_state"], "idle")
        self.assertEqual(read.result["messages"], [])
        self.assertEqual(read.result["projection"]["turns"], [])
        self.assertEqual(models.result["models"][0]["ref"], "test/test-model")
        self.assertEqual(
            [item["mode_id"] for item in modes.result["modes"]],
            ["build", "plan", "ask"],
        )
        self.assertEqual(
            [item["profile_id"] for item in permissions.result["profiles"]],
            ["supervised", "accept_edits", "trusted"],
        )
        self.assertEqual(
            [item["mode"] for item in sandboxes.result["profiles"]],
            [WORKSPACE_WRITE, DANGER_FULL_ACCESS],
        )
        self.assertFalse(sandboxes.result["profiles"][0]["dangerous"])
        self.assertTrue(sandboxes.result["profiles"][1]["dangerous"])
        self.assertEqual(context.result["context"]["estimated_tokens"], 125)

        renamed = self.rpc(
            "session.rename",
            session_id=session_id,
            title="Provider adapter work",
        )
        self.assertTrue(renamed.ok, renamed.error)
        rename_event = self.app.next_event(self.subscription_id, timeout=1)
        self.assertEqual(rename_event.title, "Provider adapter work")
        self.assertEqual(
            self.rpc("session.list").result["sessions"][0]["title"],
            "Provider adapter work",
        )
        self.assertEqual(
            self.rpc("session.read", session_id=session_id).result["session"]["title"],
            "Provider adapter work",
        )
        self.assertEqual(self.store.load(session_id).title, "Provider adapter work")

        closed = self.rpc("session.close", session_id=session_id)
        closed_again = self.rpc("session.close", session_id=session_id)
        resumed = self.rpc("session.resume", session_id=session_id)

        self.assertTrue(closed.result["closed"])
        self.assertFalse(closed_again.result["closed"])
        self.assertTrue(resumed.result["session"]["active"])
        self.assertEqual(resumed.result["session"]["mode_id"], "plan")

        switched = self.rpc(
            "permission.switch",
            session_id=session_id,
            profile_id="accept_edits",
        )
        self.assertTrue(switched.ok, switched.error)
        event = self.app.next_event(self.subscription_id, timeout=1)
        self.assertEqual(event.profile_id, "accept_edits")
        self.assertEqual(
            self.store.load(session_id).permission_profile_id,
            "accept_edits",
        )

        switched_sandbox = self.rpc(
            "sandbox.switch",
            session_id=session_id,
            mode=DANGER_FULL_ACCESS,
        )
        self.assertTrue(switched_sandbox.ok, switched_sandbox.error)
        sandbox_event = self.app.next_event(self.subscription_id, timeout=1)
        self.assertEqual(sandbox_event.mode, DANGER_FULL_ACCESS)
        self.assertEqual(self.store.load(session_id).sandbox_mode, DANGER_FULL_ACCESS)

    def test_session_create_accepts_sandbox_mode(self) -> None:
        session_id = self.create_session(sandbox_mode=DANGER_FULL_ACCESS)

        self.assertEqual(
            self.rpc("session.read", session_id=session_id).result["session"]["sandbox_mode"],
            DANGER_FULL_ACCESS,
        )
        self.assertEqual(
            self.runtimes[session_id].loop.sandbox_policy.mode,
            DANGER_FULL_ACCESS,
        )

    def test_runtime_permission_grant_rpc_is_explicitly_ephemeral(self) -> None:
        session_id = self.create_session()
        runtime = self.runtimes[session_id]
        runtime.grants = [
            ApprovalGrant("edit", "app.py", "Edit app.py"),
            ApprovalGrant("shell", "pytest", "Run pytest"),
        ]

        listed = self.rpc("permission.grants.list", session_id=session_id)
        self.assertEqual(listed.result["lifetime"], "runtime")
        self.assertFalse(listed.result["persistent"])
        self.assertEqual(len(listed.result["grants"]), 2)

        revoked = self.rpc(
            "permission.grant.revoke",
            session_id=session_id,
            action="edit",
            resource="app.py",
        )
        self.assertTrue(revoked.ok, revoked.error)
        revoked_event = self.app.next_event(self.subscription_id, timeout=1)
        self.assertEqual(revoked_event.reason, "revoked")
        self.assertEqual(revoked_event.removed_count, 1)

        cleared = self.rpc("permission.grants.clear", session_id=session_id)
        self.assertTrue(cleared.ok, cleared.error)
        cleared_event = self.app.next_event(self.subscription_id, timeout=1)
        self.assertEqual(cleared_event.reason, "cleared")
        self.assertEqual(cleared_event.removed_count, 1)
        self.assertEqual(runtime.grants, [])

        runtime.grants = [ApprovalGrant("shell", "pytest", "Run pytest")]
        self.rpc("session.close", session_id=session_id)
        self.rpc("session.resume", session_id=session_id)
        resumed = self.rpc("permission.grants.list", session_id=session_id)
        self.assertEqual(resumed.result["grants"], [])

    def test_goal_rpc_reads_and_clears_persisted_state(self) -> None:
        session_id = self.create_session()
        runtime = self.runtimes[session_id]
        runtime.session.goal = GoalState(
            goal_id="goal-1",
            objective="Update app.py",
            steps=(GoalStep("Edit app.py", "in_progress"),),
            status="active",
            updated_at="2026-10-24T00:00:00+00:00",
        )

        read = self.rpc("goal.read", session_id=session_id)
        self.assertEqual(read.result["goal"]["goal_id"], "goal-1")

        cleared = self.rpc("goal.clear", session_id=session_id)
        self.assertTrue(cleared.ok, cleared.error)
        event = self.app.next_event(self.subscription_id, timeout=1)
        self.assertEqual(event.goal_id, "goal-1")
        self.assertIsNone(self.store.load(session_id).goal)
        self.assertIsNone(
            self.rpc("session.read", session_id=session_id).result["session"]["goal"]
        )

    def test_two_sessions_run_concurrently_but_one_session_rejects_overlap(self) -> None:
        first = self.create_session()
        second = self.create_session()

        first_start = self.rpc("turn.start", session_id=first, user_input="first")
        second_start = self.rpc("turn.start", session_id=second, user_input="second")
        overlap = self.rpc("turn.start", session_id=first, user_input="overlap")

        self.assertTrue(first_start.ok)
        self.assertTrue(second_start.ok)
        self.assertFalse(overlap.ok)
        self.assertEqual(overlap.error.code, "conflict")
        self.assertIsInstance(self.runtimes[first].commands[0], StartTurn)
        self.assertIsInstance(self.runtimes[second].commands[0], StartTurn)

        self.complete_turn(first, "first done")
        self.complete_turn(second, "second done")
        events = [
            self.app.next_event(self.subscription_id, timeout=1),
            self.app.next_event(self.subscription_id, timeout=1),
        ]

        self.assertEqual({event.session_id for event in events}, {first, second})
        self.assertEqual([event.sequence for event in events], [1, 1])
        self.service.wait(first)
        self.service.wait(second)

    def test_agent_command_requires_an_active_session(self) -> None:
        state = self.store.create(self.workspace)

        response = self.rpc(
            "turn.start",
            session_id=state.session_id,
            user_input="hello",
        )

        self.assertFalse(response.ok)
        self.assertEqual(response.error.code, "session_not_active")

    def test_session_read_exposes_pending_continuation_decision(self) -> None:
        session_id = self.create_session()
        state = self.runtimes[session_id].session
        state.pending_turn = PendingTurn(
            turn_id=f"{session_id}:1",
            task="Inspect",
            message_start=0,
            step=13,
            pause_reason="step_budget",
            pause_details={
                "steps_completed": 12,
                "step_budget": 12,
                "next_step": 13,
            },
        )
        self.store.save(state)

        response = self.rpc("session.read", session_id=session_id)

        self.assertTrue(response.ok, response.error)
        session = response.result["session"]
        self.assertEqual(session["pending_turn_pause_reason"], "step_budget")
        self.assertEqual(session["pending_turn_pause_details"]["next_step"], 13)

    def test_provider_credential_set_rebuilds_runtime_without_returning_secret(self) -> None:
        session_id = self.create_session()
        original_runtime = self.runtimes[session_id]

        response = self.rpc(
            "provider.credential.set",
            session_id=session_id,
            api_key="new-secret",
        )

        self.assertTrue(response.ok, response.error)
        self.assertEqual(self.saved_credentials, [("test", "new-secret")])
        self.assertTrue(original_runtime.closed)
        self.assertIsNot(self.runtimes[session_id], original_runtime)
        self.assertEqual(response.result["provider_id"], "test")
        self.assertEqual(
            response.result["credentials_path"],
            str(self.credentials_path.resolve()),
        )
        self.assertNotIn("new-secret", str(response.result))
        persisted_session = self.store.load(session_id)
        self.assertNotIn(b"new-secret", self.store.database.path.read_bytes())

    def test_closing_an_active_session_interrupts_and_flushes_its_event(self) -> None:
        session_id = self.create_session()
        started = self.rpc(
            "turn.start",
            session_id=session_id,
            user_input="long task",
        )

        closed = self.rpc("session.close", session_id=session_id)
        event = self.app.next_event(self.subscription_id, timeout=1)

        self.assertTrue(started.ok)
        self.assertTrue(closed.result["closed"])
        self.assertEqual(event.session_id, session_id)
        self.assertEqual(event.sequence, 1)
        self.assertEqual(event.reason, "server closed session")
        self.assertFalse(self.service.has_session(session_id))

    def test_event_subscription_rpc_creates_independent_consumers(self) -> None:
        session_id = self.create_session()
        first = self.rpc("events.subscribe")
        second = self.rpc("events.subscribe", session_ids=[session_id])

        self.assertTrue(first.ok, first.error)
        self.assertTrue(second.ok, second.error)
        started = self.rpc(
            "turn.start",
            session_id=session_id,
            user_input="test fan-out",
        )
        self.assertTrue(started.ok, started.error)
        self.complete_turn(session_id, "done")
        first_event = self.app.next_event(first.result["subscription_id"], timeout=1)
        second_event = self.app.next_event(second.result["subscription_id"], timeout=1)

        self.assertEqual(first_event.event_id, second_event.event_id)
        unsubscribed = self.rpc(
            "events.unsubscribe",
            subscription_id=first.result["subscription_id"],
        )
        self.assertTrue(unsubscribed.result["unsubscribed"])

    def test_unknown_method_and_invalid_params_are_structured_errors(self) -> None:
        unknown = self.rpc("unknown.method")
        invalid = self.rpc("session.list", unexpected=True)
        invalid_model = self.rpc("session.create", model_ref="test/missing")

        self.assertEqual(unknown.error.code, "method_not_found")
        self.assertEqual(invalid.error.code, "invalid_params")
        self.assertEqual(invalid_model.error.code, "invalid_params")
        self.assertEqual(self.store.list_sessions(), [])


if __name__ == "__main__":
    unittest.main()
