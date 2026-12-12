"""MAX local server: premium desktop UI + private API, bound to 127.0.0.1.

Run:  python max_server.py     then open http://127.0.0.1:8750
"""

from __future__ import annotations

import json
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from core import brain, memory, settings
from core.conversation import stream_reply
from core.hardware import PERF_MODES, detect_hardware

APP_ROOT = Path(__file__).resolve().parent
WEB_DIR = APP_ROOT / "web"
DATA_DIR = APP_ROOT / "data"
HOST = "127.0.0.1"
PORT = 8750

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


def setup_services() -> None:
    settings.configure(DATA_DIR / "settings.json")
    settings.load()
    memory.configure(DATA_DIR / "max_memory.db")


class MaxHandler(BaseHTTPRequestHandler):
    server_version = "MAX/1.0"

    def log_message(self, fmt: str, *args: object) -> None:
        del fmt, args

    # ------------------------------------------------------------- plumbing

    def _json(self, payload: object, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict[str, object]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def _static(self, name: str) -> None:
        target = (WEB_DIR / name).resolve()
        if not target.is_relative_to(WEB_DIR) or not target.is_file():
            self._json({"error": "not found"}, 404)
            return
        body = target.read_bytes()
        self.send_response(200)
        self.send_header(
            "Content-Type", CONTENT_TYPES.get(target.suffix, "application/octet-stream")
        )
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # ---------------------------------------------------------------- verbs

    def do_GET(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._static("index.html")
            return
        if path == "/api/voice/state":
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            since = int(query.get("since", ["0"])[0])
            from core.voice_session import SESSION

            self._json(SESSION.snapshot(since))
            return
        if path.startswith("/api/"):
            self._api_get(path)
            return
        self._static(path.lstrip("/"))

    def do_POST(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        if path == "/api/chat":
            self._api_chat()
            return
        self._api_post(path)

    def do_PATCH(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        self._api_patch(path)

    def do_DELETE(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        self._api_delete(path)

    # ----------------------------------------------------------- api: reads

    def _api_get(self, path: str) -> None:
        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        if path == "/api/status":
            self._json(
                {
                    "engine_online": brain.ollama_up(),
                    "models": brain.list_models() if brain.ollama_up() else [],
                    "hardware": detect_hardware(),
                    "settings": settings.load(),
                }
            )
            return
        if path == "/api/models":
            try:
                self._json({"models": brain.list_models()})
            except brain.BrainError as error:
                self._json({"models": [], "error": str(error)})
            return
        if path == "/api/conversations":
            self._json(memory.list_conversations())
            return
        if path == "/api/search":
            needle = query.get("q", [""])[0].strip()
            self._json(memory.search_conversations(needle) if needle else [])
            return
        if path == "/api/memories":
            self._json(memory.list_memories())
            return
        parts = path.strip("/").split("/")
        if (
            len(parts) == 4
            and parts[:2] == ["api", "conversations"]
            and parts[3] == "messages"
        ):
            self._json(memory.get_messages(int(parts[2])))
            return
        self._json({"error": "not found"}, 404)

    # ---------------------------------------------------------- api: writes

    def _api_post(self, path: str) -> None:
        data = self._body()
        if path == "/api/voice/start":
            from core.voice_session import SESSION

            self._json(SESSION.start())
            return
        if path == "/api/voice/stop":
            from core.voice_session import SESSION

            self._json(SESSION.stop())
            return
        if path == "/api/voice/mute":
            from core.voice_session import SESSION

            self._json(SESSION.set_muted(bool(data.get("muted", False))))
            return
        if path == "/api/conversations":
            title = str(data.get("title", "")).strip()
            self._json({"id": memory.create_conversation(title)})
            return
        parts = path.strip("/").split("/")
        if (
            len(parts) == 3
            and parts[:2] == ["api", "conversations"]
            and parts[2] == "archive"
        ):
            memory.archive_conversation(int(data.get("id", 0)))
            self._json({"ok": True})
            return
        if path == "/api/memories":
            content = str(data.get("content", "")).strip()
            if not content:
                self._json({"error": "empty memory"}, 400)
                return
            memory_id = memory.add_memory(
                content,
                kind=str(data.get("kind", "semantic")),
                importance=float(data.get("importance", 0.5)),
            )
            self._json({"id": memory_id}, 200 if memory_id else 409)
            return
        if path == "/api/settings":
            mode = data.get("mode")
            if isinstance(mode, str) and mode in PERF_MODES:
                data.setdefault("chat_model", PERF_MODES[mode]["chat_model"])
                data.setdefault("whisper_model", PERF_MODES[mode]["whisper_model"])
            self._json({"settings": settings.save(data)})
            return
        self._json({"error": "not found"}, 404)

    def _api_patch(self, path: str) -> None:
        data = self._body()
        parts = path.strip("/").split("/")
        if len(parts) == 3 and parts[:2] == ["api", "memories"]:
            memory_id = int(parts[2])
            if "content" in data:
                ok = memory.update_memory(memory_id, str(data["content"]))
            else:
                ok = memory.set_memory_active(memory_id, bool(data.get("active", True)))
            self._json({"ok": ok}, 200 if ok else 404)
            return
        self._json({"error": "not found"}, 404)

    def _api_delete(self, path: str) -> None:
        parts = path.strip("/").split("/")
        if parts == ["api", "memories"]:
            self._json({"deleted": memory.delete_all_memories()})
            return
        if len(parts) == 3 and parts[:2] == ["api", "memories"]:
            self._json({"ok": memory.delete_memory(int(parts[2]))})
            return
        self._json({"error": "not found"}, 404)

    # ----------------------------------------------------------- api: chat

    def _api_chat(self) -> None:
        data = self._body()
        text = str(data.get("message", "")).strip()
        if not text:
            self._json({"error": "empty message"}, 400)
            return
        conversation_id = int(data.get("conversation_id") or 0)
        if conversation_id <= 0:
            conversation_id = memory.create_conversation(title=text[:60])
        elif not memory.get_messages(conversation_id, limit=1):
            memory.rename_conversation(conversation_id, text[:60])
        current = settings.load()
        history = memory.get_messages(
            conversation_id, limit=int(current.get("history_limit", 12))
        )
        memory.add_message(conversation_id, "user", text)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def emit(event: dict[str, object]) -> None:
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
            self.wfile.flush()

        emit({"type": "start", "conversation_id": conversation_id})
        for event in stream_reply(
            text,
            conversation_id,
            history=history,
            model=str(current.get("chat_model", "")),
            temperature=float(current.get("temperature", 0.7)),
            num_ctx=int(current.get("num_ctx", 2048)),
        ):
            emit(event)


def main() -> int:
    setup_services()
    server = ThreadingHTTPServer((HOST, PORT), MaxHandler)
    print(f"MAX is running at http://{HOST}:{PORT}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        memory.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
