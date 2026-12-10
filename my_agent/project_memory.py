from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .database import Database


MAX_ENTRIES = 8
MAX_CHARACTERS = 240


@dataclass(frozen=True)
class ProjectMemory:
    memory_id: str
    text: str
    created_at: str


class ProjectMemoryStore:
    def __init__(self, database: Database, workspace: Path) -> None:
        self.database = database
        self.workspace = str(workspace.expanduser().resolve())

    def list(self) -> list[ProjectMemory]:
        with self.database.transaction() as db:
            return [ProjectMemory(*row) for row in db.execute(
                "SELECT memory_id, body, created_at FROM project_memories "
                "WHERE workspace=? ORDER BY created_at, memory_id", (self.workspace,)
            )]

    def add(self, text: str) -> str:
        text = text.strip()
        if not 0 < len(text) <= MAX_CHARACTERS:
            raise ValueError(f"memory must contain 1 to {MAX_CHARACTERS} characters")
        if any(not char.isprintable() and char not in "\n\t" for char in text):
            raise ValueError("memory contains unsupported control characters")
        memory_id = uuid4().hex
        with self.database.transaction() as db:
            count, = db.execute("SELECT count(*) FROM project_memories WHERE workspace=?",
                                (self.workspace,)).fetchone()
            if count >= MAX_ENTRIES:
                raise ValueError(f"workspace already has {MAX_ENTRIES} memories; delete one first")
            db.execute("INSERT INTO project_memories (workspace, memory_id, body, created_at) VALUES (?,?,?,?)",
                       (self.workspace, memory_id, text, datetime.now(timezone.utc).isoformat()))
        return memory_id

    def delete(self, memory_id: str) -> None:
        with self.database.transaction() as db:
            if not db.execute("DELETE FROM project_memories WHERE workspace=? AND memory_id=?",
                              (self.workspace, memory_id)).rowcount:
                raise FileNotFoundError("memory not found in this workspace")
