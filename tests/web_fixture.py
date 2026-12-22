"""Offline Web smoke server. All sessions and tools live in a temporary workspace."""
from __future__ import annotations

import os
import signal
import sys
import tempfile
import threading
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from my_agent.agent_loop import AgentLoop
from my_agent.app_server import AppServer
from my_agent.cli import build_tool_registry
from my_agent.config import ConfiguredModel
from my_agent.event_store import EventStore
from my_agent.model_invoker import ModelInvoker
from my_agent.messages import ToolCall
from my_agent.modes import COLLABORATION_MODES, get_mode
from my_agent.permissions import PermissionPolicy
from my_agent.provider import ModelMetadata, ModelResponse, ScriptedProviderAdapter, StopReason
from my_agent.runtime import AgentRuntime
from my_agent.service import AgentService
from my_agent.session import SessionStore
from my_agent.summarization import INSTRUCTIONS
from my_agent.trace import TraceRecorder
from my_agent.web_server import LocalWebServer
from my_agent.workspace import Workspace


def serve_model_catalog(root):
    from my_agent.cli import _build_app_server, build_parser
    from my_agent.config import load_runtime_config
    from my_agent.model_catalog import ModelCatalog
    from my_agent.providers.deepseek import DeepSeekAdapter
    from test_model_catalog import FLASH

    def stream(_self, payload, _cancel):
        text = f"Offline: {payload['model']} / {payload.get('reasoning_effort', 'none')}"
        yield {"model": "flash-fixture-build", "choices": [{"delta": {"content": text}, "finish_reason": "stop"}]}

    with (patch.dict(os.environ, DEEPSEEK_API_KEY="fixture", OPENAI_API_KEY=""),
          patch("my_agent.model_catalog.fetch_models", return_value=[
              FLASH, {**FLASH, "id": "deepseek-v4-pro", "name": "DeepSeek-V4-Pro", "input_modalities": ["text"]}]),
          patch.object(DeepSeekAdapter, "_stream_once", stream)):
        args = build_parser().parse_args(["ui", "--workspace", str(root)])
        args.runtime_config = load_runtime_config(root / "config.json", root / "credentials.json")
        args.model_catalog = ModelCatalog(args.runtime_config)
        server = LocalWebServer(_build_app_server(args), port=0)
        print(server.url, flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    gated = "--gate-compaction" in sys.argv
    restartable = "--restartable" in sys.argv
    approvals = "--approvals" in sys.argv
    release = threading.Semaphore(0)
    if gated:
        def read_release():
            for line in sys.stdin:
                if line.strip() == "release":
                    release.release()
        threading.Thread(target=read_release, daemon=True).start()

    class FixtureAdapter(ScriptedProviderAdapter):
        def stream_once(self, request, cancel_event=None):
            if restartable and "DRAFT_ONLY_" in repr(request):
                raise AssertionError("unsent draft reached the provider")
            if approvals and request.messages[-1].content in {"approval-a", "approval-b", "approval-side"}:
                name = request.messages[-1].content
                patch = f"*** Begin Patch\n*** Add File: {name}.txt\n+{name}\n*** End Patch"
                self._replies.insert(0, ModelResponse.from_parts(
                    tool_calls=[ToolCall(name, "apply_patch", {"patch": patch})],
                    stop_reason=StopReason.TOOL_CALLS,
                    metadata=ModelMetadata(provider_id="scripted", model_id=self.profile.model_id)))
            if request.messages[-1].content == "Compare alpha and beta, then discuss gamma":
                self._replies.insert(0, ModelResponse.from_parts(
                    text="先比较 alpha 和 beta。\n\n𠮷：**beta** 的 `成本` 更低，但需要验证吞吐量。",
                    metadata=ModelMetadata(provider_id="scripted", model_id=self.profile.model_id)))
            if request.messages[-1].content == "成本是怎么算的？":
                contents = [m.content for m in request.messages]
                clean = (any(c.endswith("**beta** 的 `成本") for c in contents)
                         and not any("吞吐量" in c or "later parent message" in c for c in contents))
                self._replies.insert(0, ModelResponse.from_parts(
                    text="只继承到选区末尾。" if clean else "wrong fork",
                    metadata=ModelMetadata(provider_id="scripted", model_id=self.profile.model_id)))
            if request.messages[-1].content == "parent while side running":
                clean = not any("side-only probe" in m.content or "Quoted from the parent" in m.content
                                for m in request.messages)
                self._replies.insert(0, ModelResponse.from_parts(text="main context clean" if clean else "crossed streams",
                    metadata=ModelMetadata(provider_id="scripted", model_id=self.profile.model_id)))
            if request.messages[-1].content == "side-only probe":
                contents = [m.content for m in request.messages]
                result = (self.profile.model_id == "side-model" and "Compare alpha and beta" in contents
                          and any(c.endswith("follow-up:\nbeta") for c in contents)
                          and not any("gamma" in c or "吞吐量" in c for c in contents)
                          and "later parent message" not in contents)
                self._replies.insert(0, ModelResponse.from_parts(text="fork verified" if result else "wrong fork",
                    metadata=ModelMetadata(provider_id="scripted", model_id=self.profile.model_id)))
                if gated and not release.acquire(timeout=30):
                    raise TimeoutError("test did not release side chat")
            if gated and request.system_prompt.startswith(INSTRUCTIONS) and not release.acquire(timeout=30):
                raise TimeoutError("test did not release manual compaction")
            return super().stream_once(request, cancel_event=cancel_event)

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    # For the restart test the JS runner owns the temporary directory across processes.
    port = 0
    if restartable:
        if not Path.cwd().name.startswith("my-agent-web-test-"):
            raise RuntimeError("expected a temporary test directory")
        port = int(sys.argv[sys.argv.index("--restartable") + 1])
    with (nullcontext(Path.cwd() / "workspace") if restartable else
          tempfile.TemporaryDirectory(prefix="my-agent-web-test-")) as temporary:
        root = Path(temporary)
        root.mkdir(exist_ok=True)
        if "--models" in sys.argv:
            return serve_model_catalog(root)
        (root / "AGENTS.md").write_text("Use the offline fixture. Do not call external services.\n", encoding="utf-8")
        skills = root / ".agents" / "skills"
        for name, metadata in (
            ("fixture-review", "description: 'Review tests <img src=x onerror=alert(1)> and collect evidence.'"),
            ("invalid-skill", "license: MIT"),
        ):
            directory = skills / name
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "SKILL.md").write_text(f"---\nname: {name}\n{metadata}\n---\nWorkflow body not loaded.\n", encoding="utf-8")
        store = SessionStore(root / ".my-agent" / "sessions")
        service = AgentService(tool_registry_factory=build_tool_registry, save_session=store.save,
                               event_store=EventStore(store.root))

        def factory(state, model_ref, mode_id, permission_profile_id, sandbox_mode):
            state.provider_id = "scripted"
            state.model_id = model_ref.split("/", 1)[1] if model_ref else state.model_id or "scripted-model"
            state.mode_id = mode_id or state.mode_id
            mode = get_mode(state.mode_id)
            replies = [ModelResponse.from_parts(text="Offline fixture response", metadata=ModelMetadata(
                provider_id="scripted", model_id="scripted-model")) for _ in range(20)]
            if state.title == "Auto-select fixture skill":
                replies.insert(0, ModelResponse.from_parts(tool_calls=[ToolCall("fixture-skill", "load_skill", {"name": "fixture-review"})],
                    stop_reason=StopReason.TOOL_CALLS, metadata=ModelMetadata(provider_id="scripted", model_id="scripted-model")))
            adapter = FixtureAdapter(replies)
            adapter.profile = replace(adapter.profile, model_id=state.model_id)
            loop = AgentLoop(workspace=Workspace(root), model=ModelInvoker(adapter),
                             tools=build_tool_registry(mode), permissions=PermissionPolicy(),
                             trace=TraceRecorder(state.trace_path), mode=mode)
            return AgentRuntime(loop, state, interactive_approvals=approvals)

        app = AppServer(workspace=root, session_store=store, agent_service=service, runtime_factory=factory,
                        models=tuple(ConfiguredModel(provider_id="scripted", model_id=name,
                                     description="Offline fixture", context_window_tokens=10000,
                                     max_output_tokens=1000) for name in ("scripted-model", "side-model")),
                        modes=COLLABORATION_MODES)
        server = LocalWebServer(app, port=port)
        print(server.url, flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
