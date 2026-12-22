import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from my_agent.cli import _build_app_server, build_parser
from my_agent.config import load_runtime_config
from my_agent.model_catalog import ModelCatalog, REFRESH_SECONDS, fetch_models
from my_agent.provider import ModelRequest
from my_agent.providers.deepseek import DeepSeekAdapter
from my_agent.providers.openai import OpenAIAdapter
from my_agent.rpc import RequestEnvelope


FLASH = {
    "id": "deepseek-flash", "name": "DeepSeek-V4.1-Flash",
    "context_window": 1048576, "max_output_tokens": 393216,
    "input_modalities": ["text", "image"],
    "effort": {"supported_levels": ["low", "high", "max"], "default_level": "high"},
}


class ModelCatalogTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, DEEPSEEK_API_KEY="test-secret", OPENAI_API_KEY="")
        env.start()
        self.addCleanup(env.stop)
        self.config = load_runtime_config(self.root / "config.json", self.root / "credentials.json")
        self.catalog = ModelCatalog(self.config)

    @patch("my_agent.model_catalog.fetch_models")
    def test_cache_expiry_failure_and_later_version(self, fetch):
        fetch.side_effect = [[FLASH], PermissionError("test-secret"), [{**FLASH, "version": "next-build"}]]
        with patch("my_agent.model_catalog.time.time", return_value=1000) as clock:
            self.catalog.refresh()
            first = self.catalog.entries()[0]
            self.assertEqual(first["description"], FLASH["name"])
            self.assertEqual(first["api"]["max_output_tokens"], 393216)
            self.assertEqual(first["max_output_tokens"], 64000)
            self.assertIsNone(first["api"]["version"])
            self.assertEqual(first["default_effort"], "high")
            self.assertEqual(first["effort_levels"], ["none", "low", "high", "max"])
            clock.return_value += REFRESH_SECONDS - 1
            self.catalog.refresh()
            fetch.assert_called_once_with("deepseek", "https://api.deepseek.com", "test-secret")
            clock.return_value += 1
            self.catalog.refresh()
            after = self.catalog.entries()[0]
            self.assertEqual(after["discovery"]["status"], "auth_error")
            self.assertEqual(after["discovery"]["updated_at"], 1000)
            self.assertEqual(after["api"], first["api"])
            self.assertNotIn("test-secret", json.dumps(self.catalog.entries()))
            clock.return_value += 10
            self.catalog.refresh(force=True)
            current = self.catalog.entries()[0]
            self.assertEqual(current["api"]["version"], "next-build")
            self.assertIsNone(current["release_note"])

    @patch("my_agent.model_catalog.fetch_models")
    def test_only_official_endpoints_and_known_chat_profiles(self, fetch):
        ModelCatalog(self.config, base_url="https://proxy.invalid/v1").refresh()
        fetch.assert_not_called()
        with patch.dict(os.environ, OPENAI_API_KEY="fake"):
            fetch.side_effect = [
                [FLASH, {**FLASH, "id": "deepseek-new"}, {"id": "deepseek-unknown"}],
                [{"id": "gpt-6.3-astra"}, {"id": "embedding"}, {"id": "audio"}],
            ]
            self.catalog.refresh()
        config = self.catalog.config()
        self.assertEqual(config.default_model, "deepseek/deepseek-flash")
        self.assertEqual(config.resolve_model(model_id="deepseek-new").model.max_output_tokens, 64000)
        models = {m["model_id"]: m for m in self.catalog.entries()}
        self.assertNotIn("none", models["gpt-6.3-astra"]["effort_levels"])
        self.assertFalse(models["gpt-5.6"]["listed"])
        self.assertTrue({"audio", "embedding", "deepseek-unknown"}.isdisjoint(models))

    @patch("my_agent.model_catalog.http.client.HTTPSConnection")
    def test_no_redirect_or_generation_request(self, connect):
        client = connect.return_value
        client.getresponse.return_value.status = 302
        with self.assertRaises(OSError):
            fetch_models("deepseek", "https://api.deepseek.com", "fake")
        self.assertEqual(client.request.call_count, 1)
        self.assertEqual(client.request.call_args.args, ("GET", "/models"))
        client.close.assert_called_once()
        with self.assertRaises(ValueError):
            fetch_models("openai", "https://api.openai.com.invalid/v1", "fake")
        self.assertEqual(connect.call_count, 1)

    def test_effort_request_payloads(self):
        request = ModelRequest(messages=(), tools=())
        for level in ("low", "high", "max"):
            payload = DeepSeekAdapter(reasoning_effort=level).build_payload(request)
            self.assertEqual(payload["model"], "deepseek-flash")
            self.assertEqual(payload["thinking"]["type"], "enabled")
            self.assertEqual(payload["reasoning_effort"], level)
        off = DeepSeekAdapter(reasoning_effort="none").build_payload(request)
        self.assertEqual(off["thinking"]["type"], "disabled")
        self.assertNotIn("reasoning_effort", off)
        with self.assertRaises(ValueError):
            DeepSeekAdapter(reasoning_effort="medium")
        self.assertEqual(OpenAIAdapter(reasoning_effort="none").build_payload(request)["reasoning"],
                         {"effort": "none"})

    @patch("my_agent.model_catalog.fetch_models")
    def test_rpc_effort_is_session_scoped_and_discovered_model_resumes_offline(self, fetch):
        args = build_parser().parse_args(["ui", "--workspace", str(self.root)])
        args.runtime_config = self.config
        args.model_catalog = self.catalog
        app = _build_app_server(args)
        self.addCleanup(app.close)

        def rpc(method, **params):
            reply = app.handle(RequestEnvelope(method=method, params=params))
            self.assertTrue(reply.ok, reply.error)
            return reply.result

        fetch.return_value = [FLASH, {**FLASH, "id": "deepseek-new"}]
        rpc("model.list")
        fetch.assert_not_called()
        rpc("model.list", refresh="due")
        ref = "deepseek/deepseek-new"
        first = rpc("session.create", model_ref=ref, reasoning_effort="max")["session"]
        sid = first["session_id"]
        self.assertEqual(first["reasoning_effort"], "max")
        second = rpc("session.create")["session"]
        self.assertEqual(second["reasoning_effort"], "high")
        rpc("model.switch", session_id=sid, model_ref=ref, reasoning_effort="low")
        for stale in ({"expected_model_ref": "openai/gpt-5.6"}, {"expected_reasoning_effort": "max"}):
            rejected = app.handle(RequestEnvelope(method="turn.start", params={
                "session_id": sid, "user_input": "stale", **stale,
            }))
            self.assertEqual(rejected.error.code, "conflict")
        self.assertEqual(rpc("session.read", session_id=sid)["messages"], [])
        invalid = app.handle(RequestEnvelope(method="model.switch", params={
            "session_id": sid, "model_ref": ref, "reasoning_effort": "xhigh",
        }))
        self.assertFalse(invalid.ok)
        self.assertEqual(rpc("session.read", session_id=sid)["session"]["reasoning_effort"], "low")
        app.close()
        args.model_catalog = ModelCatalog(self.config)
        app = _build_app_server(args)
        self.addCleanup(app.close)
        resumed = rpc("session.resume", session_id=sid)["session"]
        self.assertEqual((resumed["model_id"], resumed["reasoning_effort"]), ("deepseek-new", "low"))
        self.assertEqual(rpc("session.resume", session_id=second["session_id"])["session"]["reasoning_effort"],
                         "high")
        self.assertEqual(fetch.call_count, 1)
