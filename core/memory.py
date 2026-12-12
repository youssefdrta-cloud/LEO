"""MAX memory: conversations, messages, and user-controlled long-term memory."""

from __future__ import annotations

import re
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_LOCK = threading.RLock()
_STATE: dict[str, object] = {"connection": None, "memory_enabled": True}
_MEMORY_ENABLED = True

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    archived INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id),
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation
    ON messages(conversation_id, id);
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL DEFAULT 'semantic',
    content TEXT NOT NULL,
    source_conversation_id INTEGER,
    importance REAL NOT NULL DEFAULT 0.5,
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

_FACT_PATTERNS = (
    re.compile(r"my name is (.+?)[.!]?$", re.IGNORECASE),
    re.compile(r"i (?:really )?(?:love|like|hate|enjoy) (.+?)[.!]?$", re.IGNORECASE),
    re.compile(r"i work (?:as|at|on) (.+?)[.!]?$", re.IGNORECASE),
    re.compile(r"remember (?:that )?(.+?)[.!]?$", re.IGNORECASE),
    re.compile(r"i(?:'m| am) (?:a|an) (.+?)[.!]?$", re.IGNORECASE),
)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def configure(db_path: str | Path) -> None:
    with _LOCK:
        if _STATE["connection"] is not None:
            _STATE["connection"].close()
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(db_path), check_same_thread=False)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.executescript(_SCHEMA)
        connection.commit()
        _STATE["connection"] = connection


def get_connection() -> sqlite3.Connection:
    with _LOCK:
        held = _STATE["connection"]
        if held is None:
            raise RuntimeError("memory not configured; call configure() first")
        return held


def set_memory_enabled(enabled: bool) -> None:
    with _LOCK:
        _STATE["memory_enabled"] = enabled


def memory_enabled() -> bool:
    with _LOCK:
        return bool(_STATE["memory_enabled"])


# --------------------------------------------------------------- conversations

def create_conversation(title: str = "") -> int:
    now = _utc_now()
    with _LOCK:
        connection = get_connection()
        cursor = connection.execute(
            "INSERT INTO conversations (title, created_at, updated_at) "
            "VALUES (?, ?, ?)",
            (title, now, now),
        )
        connection.commit()
        return int(cursor.lastrowid)


def list_conversations(limit: int = 100) -> list[dict[str, Any]]:
    with _LOCK:
        connection = get_connection()
        rows = connection.execute(
            "SELECT id, title, created_at, updated_at FROM conversations "
            "WHERE archived = 0 ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def rename_conversation(conversation_id: int, title: str) -> None:
    with _LOCK:
        connection = get_connection()
        connection.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
            (title, _utc_now(), conversation_id),
        )
        connection.commit()


def archive_conversation(conversation_id: int) -> None:
    with _LOCK:
        connection = get_connection()
        connection.execute(
            "UPDATE conversations SET archived = 1 WHERE id = ?",
            (conversation_id,),
        )
        connection.commit()


def search_conversations(query: str, limit: int = 50) -> list[dict[str, Any]]:
    with _LOCK:
        connection = get_connection()
        rows = connection.execute(
            "SELECT DISTINCT c.id, c.title, c.updated_at FROM conversations c "
            "JOIN messages m ON m.conversation_id = c.id "
            "WHERE c.archived = 0 AND m.content LIKE ? "
            "ORDER BY c.updated_at DESC LIMIT ?",
            (f"%{query}%", limit),
        ).fetchall()
    return [dict(row) for row in rows]


# -------------------------------------------------------------------- messages

def add_message(conversation_id: int, role: str, content: str) -> int:
    now = _utc_now()
    with _LOCK:
        connection = get_connection()
        cursor = connection.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at) "
            "VALUES (?, ?, ?, ?)",
            (conversation_id, role, content, now),
        )
        connection.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now, conversation_id),
        )
        connection.commit()
        return int(cursor.lastrowid)


def get_messages(conversation_id: int, limit: int = 200) -> list[dict[str, str]]:
    with _LOCK:
        connection = get_connection()
        rows = connection.execute(
            "SELECT role, content FROM messages WHERE conversation_id = ? "
            "ORDER BY id DESC LIMIT ?",
            (conversation_id, limit),
        ).fetchall()
    return [
        {"role": str(row["role"]), "content": str(row["content"])}
        for row in reversed(rows)
    ]


# -------------------------------------------------------------------- memories

def add_memory(
    content: str,
    kind: str = "semantic",
    conversation_id: int | None = None,
    importance: float = 0.5,
) -> int | None:
    if not memory_enabled() or not content.strip():
        return None
    now = _utc_now()
    with _LOCK:
        connection = get_connection()
        duplicate = connection.execute(
            "SELECT id FROM memories WHERE content = ? AND active = 1",
            (content.strip(),),
        ).fetchone()
        if duplicate is not None:
            return None
        cursor = connection.execute(
            "INSERT INTO memories (kind, content, source_conversation_id, "
            "importance, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (kind, content.strip(), conversation_id, importance, now, now),
        )
        connection.commit()
        return int(cursor.lastrowid)


def list_memories(active_only: bool = True, limit: int = 500) -> list[dict[str, Any]]:
    with _LOCK:
        connection = get_connection()
        query = (
            "SELECT id, kind, content, importance, active, created_at, updated_at "
            "FROM memories"
        )
        if active_only:
            query += " WHERE active = 1"
        query += " ORDER BY importance DESC, updated_at DESC LIMIT ?"
        rows = connection.execute(query, (limit,)).fetchall()
    return [dict(row) for row in rows]


def search_memories(query: str, limit: int = 20) -> list[dict[str, Any]]:
    if not memory_enabled() or not query.strip():
        return []
    terms = list(re.findall(r"\w{3,}", query.lower()))[:8]
    if not terms:
        return []
    with _LOCK:
        connection = get_connection()
        rows = connection.execute(
            "SELECT id, kind, content, importance, created_at FROM memories "
            "WHERE active = 1 ORDER BY updated_at DESC LIMIT 1000"
        ).fetchall()
    scored: list[tuple[float, sqlite3.Row]] = []
    lowered = [term.lower() for term in terms]
    for row in rows:
        text = str(row["content"]).lower()
        hits = sum(1.0 for term in lowered if term in text)
        if hits:
            scored.append((hits * float(row["importance"]), row))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [dict(row) for _score, row in scored[:limit]]


def update_memory(memory_id: int, content: str) -> bool:
    with _LOCK:
        connection = get_connection()
        cursor = connection.execute(
            "UPDATE memories SET content = ?, updated_at = ? WHERE id = ?",
            (content.strip(), _utc_now(), memory_id),
        )
        connection.commit()
        return cursor.rowcount > 0


def set_memory_active(memory_id: int, active: bool) -> bool:
    with _LOCK:
        connection = get_connection()
        cursor = connection.execute(
            "UPDATE memories SET active = ?, updated_at = ? WHERE id = ?",
            (1 if active else 0, _utc_now(), memory_id),
        )
        connection.commit()
        return cursor.rowcount > 0


def delete_memory(memory_id: int) -> bool:
    with _LOCK:
        connection = get_connection()
        cursor = connection.execute(
            "DELETE FROM memories WHERE id = ?", (memory_id,)
        )
        connection.commit()
        return cursor.rowcount > 0


def delete_all_memories() -> int:
    with _LOCK:
        connection = get_connection()
        cursor = connection.execute("DELETE FROM memories")
        connection.commit()
        return int(cursor.rowcount)


def extract_candidate_facts(text: str) -> list[str]:
    facts: list[str] = []
    for pattern in _FACT_PATTERNS:
        match = pattern.search(text)
        if match:
            facts.append(match.group(0).strip())
    return facts


def close() -> None:
    with _LOCK:
        held = _STATE["connection"]
        if held is not None:
            held.close()
            _STATE["connection"] = None
