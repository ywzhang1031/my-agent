import io
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from my_agent.app_server import AppServer
from my_agent.cli import main
from my_agent.database import DATABASE_NAME, Database
from my_agent.project_memory import MAX_CHARACTERS, MAX_ENTRIES, ProjectMemoryStore
from my_agent.rpc import RequestEnvelope
from my_agent.service import AgentService
from my_agent.session import SessionStore


class ProjectMemoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a, self.b = self.root / "a", self.root / "b"
        self.a.mkdir()
        self.b.mkdir()
        self.shared = self.root / "shared"

    def server(self, workspace):
        forbidden = Mock(side_effect=AssertionError("memory must not construct a runtime"))
        return closing(AppServer(workspace=workspace, session_store=SessionStore(self.shared),
                                 agent_service=AgentService(tool_registry_factory=forbidden),
                                 runtime_factory=forbidden, models=(), modes=()))

    def cli(self, workspace, *args, answer=None):
        output = io.StringIO()
        with redirect_stdout(output), patch("builtins.input", return_value=answer):
            self.assertEqual(main(["memory", "--workspace", str(workspace),
                                   "--sessions-dir", str(self.shared), *args]), 0)
        return output.getvalue()

    def test_cli_and_rpc_share_notes_but_not_sessions(self):
        self.cli(self.a, "add", "Run offline tests", answer="n")
        self.assertIn("(none)", self.cli(self.a, "list"))
        self.cli(self.a, "add", "Run offline tests", answer="y")
        alias = self.root / "alias"
        alias.symlink_to(self.a, target_is_directory=True)
        with self.server(alias) as app:
            notes = app.handle(RequestEnvelope(method="memory.list")).result["memories"]
            self.assertEqual([n["text"] for n in notes], ["Run offline tests"])
            self.assertTrue(notes[0]["created_at"])
            added = app.handle(RequestEnvelope(method="memory.add", params={"text": "Web note"}))
            self.assertTrue(app.handle(RequestEnvelope(method="memory.delete", params={
                "memory_id": notes[0]["memory_id"]})).ok)
            self.assertEqual(app.handle(RequestEnvelope(method="session.list")).result["sessions"], [])
        self.assertNotIn("Run offline tests", self.cli(self.a, "list"))
        memory_id = added.result["memory_id"]
        self.assertIn("Web note", self.cli(self.a, "delete", memory_id, answer="n"))
        self.assertIn("Web note", self.cli(self.a, "list"))
        self.cli(self.a, "delete", memory_id, answer="y")
        self.assertIn("(none)", self.cli(alias, "list"))

    def test_shared_database_rejects_foreign_list_delete_and_request_replay(self):
        add = RequestEnvelope(method="memory.add", params={"text": "A only"})
        with self.server(self.a) as app:
            memory_id = app.handle(add).result["memory_id"]
            self.assertEqual(app.handle(add).result, {"memory_id": memory_id})
        with self.server(self.b) as app:
            self.assertEqual(app.handle(RequestEnvelope(method="memory.list")).result["memories"], [])
            bad = app.handle(RequestEnvelope(method="memory.list", params={"workspace": str(self.a)}))
            self.assertEqual(bad.error.code, "invalid_params")
            bad = app.handle(RequestEnvelope(method="memory.delete", params={"memory_id": memory_id}))
            self.assertEqual(bad.error.code, "not_found")
            self.assertEqual(app.handle(add).error.code, "idempotency_conflict")
            self.assertTrue(app.handle(RequestEnvelope(method="memory.add", params={"text": "B only"})).ok)
        self.assertEqual(self.cli(self.a, "list").count("A only"), 1)
        self.assertNotIn("B only", self.cli(self.a, "list"))
        self.assertNotIn("A only", self.cli(self.b, "list"))

    def test_invalid_or_full_rejected_without_eviction(self):
        db = Database(self.shared)
        a, b = ProjectMemoryStore(db, self.a), ProjectMemoryStore(db, self.b)
        for text in ("   ", "x" * (MAX_CHARACTERS + 1), "a\x1bb"):
            with self.assertRaises(ValueError):
                a.add(text)
        ids = [a.add(str(i)) for i in range(MAX_ENTRIES)]
        with self.assertRaisesRegex(ValueError, "delete one first"):
            a.add("overflow")
        self.assertCountEqual([n.memory_id for n in a.list()], ids)
        b.add("separate quota")
        a.delete(ids[0])
        a.add("replacement")

    def test_chat_memory_selection_and_foreign_resume(self):
        with patch("my_agent.cli.LineEditor") as line_editor, redirect_stdout(io.StringIO()) as out:
            editor = line_editor.return_value.__enter__.return_value
            editor.read.side_effect = ["/memory", "/memory list", "/exit"]
            editor.select.return_value = "add"
            config = ["--config", str(self.root / "config.json"),
                      "--credentials", str(self.root / "credentials.json"), "--sessions-dir", str(self.shared)]
            with patch("builtins.input", side_effect=["Offline tests only", "y"]):
                self.assertEqual(main(["chat", "--workspace", str(self.a), *config]), 0)
        self.assertIn("Offline tests only", out.getvalue())
        session, = SessionStore(self.shared).list_sessions()
        self.assertEqual(session.message_count, 0)
        self.assertIn("Offline tests only", self.cli(self.a, "list"))
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main(["resume", session.session_id, "--workspace", str(self.b), *config]), 1)
        self.assertIn("different workspace", err.getvalue())

    def test_upgrade_from_v6_preserves_sessions(self):
        self.shared.mkdir()
        with closing(sqlite3.connect(self.shared / DATABASE_NAME)) as db:
            db.execute("PRAGMA user_version=6")
            db.execute("CREATE TABLE sessions (session_id TEXT PRIMARY KEY, revision INTEGER NOT NULL, data TEXT NOT NULL)")
            db.execute("INSERT INTO sessions VALUES ('existing', 3, '{}')")
            db.commit()
        db = Database(self.shared)
        self.assertEqual(ProjectMemoryStore(db, self.a).list(), [])
        with db.transaction() as conn:
            self.assertEqual(conn.execute("SELECT * FROM sessions").fetchall(), [("existing", 3, "{}")])
