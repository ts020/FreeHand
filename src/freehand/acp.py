"""ACP v1 over newline-delimited JSON-RPC on stdio; no changes to the agent's tools or loop."""
from __future__ import annotations

import base64
import binascii
import contextlib
import json
import os
import queue
import re
import select
import signal
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from freehand import __version__, acp_mcp, control, mcp, session, ui
from freehand.runtime.agent import image_part

MAX_BYTES = 16 * 1024 * 1024


class RpcError(Exception):
    def __init__(self, code: int, message: str):
        self.code, self.message = code, message


def string(obj: dict[str, Any], key: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value or "\x00" in value:
        raise RpcError(-32602, f"{key} must be a nonempty string.")
    return value


def content(blocks: Any) -> tuple[str, list[tuple[str, bytes]]]:
    if not isinstance(blocks, list) or not blocks:
        raise RpcError(-32602, "prompt must be a nonempty list of content blocks.")
    texts, images = [], []
    for block in blocks:
        if not isinstance(block, dict):
            raise RpcError(-32602, "Content blocks must be objects.")
        kind = block.get("type")
        if kind == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise RpcError(-32602, "Text content must be a string.")
            texts.append(text)
        elif kind == "resource_link":
            texts.append(f"{string(block, 'name')}: {string(block, 'uri')}")
        elif kind in ("image", "resource"):
            resource = block if kind == "image" else block.get("resource")
            if not isinstance(resource, dict):
                raise RpcError(-32602, "resource must be an object.")
            label = "image" if kind == "image" else string(resource, "uri")
            if kind == "resource" and isinstance(resource.get("text"), str):
                texts.append(f"{label}:\n{resource['text']}")
                continue
            try:
                data = base64.b64decode(string(resource, "data" if kind == "image" else "blob"), validate=True)
            except (ValueError, binascii.Error):
                raise RpcError(-32602, "Invalid base64 content.") from None
            mime = resource.get("mimeType", "")
            if isinstance(mime, str) and mime.startswith("image/"):
                part = image_part(data)
                if not part or not part["image_url"].startswith(f"data:{mime};"):
                    raise RpcError(-32602, "Unsupported image format or mismatched MIME type.")
                images.append((label, data))
            elif kind == "resource":
                try:
                    texts.append(f"{label}:\n{data.decode('utf-8')}")
                except UnicodeDecodeError:
                    raise RpcError(-32602, "Binary resources other than images are not supported.") from None
            else:
                raise RpcError(-32602, "Image content requires a supported image MIME type.")
        else:
            raise RpcError(-32602, "Unsupported prompt content type.")
    text = "\n\n".join(texts)
    if len(images) > control.IMAGES_MAX or not (text.strip() or images):
        raise RpcError(-32602, "The prompt is empty or contains too many images (maximum 8).")
    return text, images


class Conversation:
    def __init__(self, ctl: control.Controller, broker: acp_mcp.Broker, write: Callable[[dict], None]):
        self.ctl, self.broker, self.write = ctl, broker, write
        self.lock = threading.RLock()
        self.active = False
        self.models: list[str] = []
        self.cancelled = False
        self.cancel_done = threading.Event()
        self.cancel_done.set()
        self.status = "error"
        self.tool: str | None = None
        self.output = ""
        self.finished: threading.Thread | None = None
        ctl.listeners.append(self.event)

    def update(self, **update: Any) -> None:
        self.write({"jsonrpc": "2.0", "method": "session/update",
                    "params": {"sessionId": self.ctl.dir.name, "update": update}})

    def text(self, kind: str, text: str) -> None:
        if text:
            self.update(sessionUpdate=kind, content={"type": "text", "text": text})

    def start_tool(self, event: dict[str, Any]) -> None:
        self.tool = uuid.uuid4().hex
        self.output = ""
        args = event.get("args") or {}
        name = event.get("name", "tool")
        self.update(sessionUpdate="tool_call", toolCallId=self.tool, title=str(args.get("description") or name),
                    kind="execute" if name == "bash" else "other", status="in_progress", rawInput=args)

    def tool_update(self, text: str, status: str) -> None:
        if self.tool:
            self.update(sessionUpdate="tool_call_update", toolCallId=self.tool, status=status,
                        content=[{"type": "content", "content": {"type": "text", "text": text}}])

    def event(self, event: dict[str, Any]) -> None:
        with self.lock:
            if not self.active:
                return
            kind = event["type"]
            if kind in ("text", "reasoning"):
                self.text("agent_message_chunk" if kind == "text" else "agent_thought_chunk", event.get("delta", ""))
            elif kind in ("retry", "transport_fallback"):
                # ACP chunks cannot be retracted; separate a restarted response from its partial predecessor.
                self.text("agent_message_chunk", "\n\n[Retrying the model request; partial output may repeat.]\n\n")
            elif kind == "tool_start":
                self.start_tool(event)
            elif kind == "tool_output" and self.tool:
                self.output = (self.output + event.get("delta", ""))[:control.OUTPUT_MAX]
                self.tool_update(self.output, "in_progress")
            elif kind == "tool_end":
                self.tool_update(event.get("output", ""), "completed" if event.get("ok") else "failed")
                self.tool = None
            elif kind == "turn_end":
                self.status = event["status"]
                if self.status not in ("replied", "interrupted", "error"):
                    self.text("agent_message_chunk", event.get("summary", ""))

    def prompt(self, rid: Any, blocks: Any, finish: Callable[[Any, dict], None]) -> None:
        text, images = content(blocks)
        with self.lock:
            if self.active:
                raise RpcError(-32000, "A prompt is already running in this session.")
            if session.credentials_problem(self.ctl.agent.cfg):
                raise RpcError(-32000, "Authentication required. Run `freehand login` in a terminal first.")
            self.active, self.cancelled, self.status = True, False, "error"
        try:
            self.ctl.send(text, images)
        except Exception:
            self.active = False
            raise

        def wait() -> None:
            self.ctl.worker.join()
            while True:
                self.cancel_done.wait()
                with self.lock:
                    if not self.cancel_done.is_set():
                        continue
                    if self.tool:
                        self.tool_update(self.output, "failed")
                        self.tool = None
                    reasons = {"replied": "end_turn", "done": "end_turn", "stopped_refusal": "refusal",
                               "stopped_max_turns": "max_turn_requests", "context_full": "max_tokens"}
                    if self.cancelled or self.status == "interrupted":
                        reply = {"result": {"stopReason": "cancelled"}}
                    elif self.status in reasons:
                        reply = {"result": {"stopReason": reasons[self.status]}}
                    else:
                        reply = {"error": {"code": -32603,
                                           "message": "The Freehand turn failed or reached a usage limit."}}
                    self.active = False
                    finish(rid, reply)
                    return

        self.finished = threading.Thread(target=wait, name="freehand-acp-prompt", daemon=True)
        self.finished.start()

    def cancel(self) -> None:
        with self.lock:
            if not self.active:
                return
            self.cancelled = True
            self.cancel_done.clear()
        try:
            self.ctl.interrupt()
            self.broker.cancel()
        finally:
            self.cancel_done.set()

    def replay(self) -> None:
        for event in control.history(self.ctl.dir):
            kind = event["type"]
            if kind in ("user", "assistant", "thought"):
                self.text({"user": "user_message_chunk", "assistant": "agent_message_chunk",
                           "thought": "agent_thought_chunk"}[kind], event.get("text", ""))
                for name in event.get("pictures", []):
                    data, mime = self.ctl.image_file(str(self.ctl.dir / "images" / name))
                    self.update(sessionUpdate="user_message_chunk", content={"type": "image", "mimeType": mime,
                                                                            "data": base64.b64encode(data).decode()})
            elif kind == "tool":
                self.start_tool(event)
                self.tool_update(event.get("output", ""), "completed" if event.get("ok") else "failed")
                self.tool = None

    def close(self) -> None:
        self.cancel()
        self.ctl.closed = True
        self.ctl.suggestions.cancel()
        if self.ctl.tail:
            self.ctl.tail.set()
        if self.finished:
            self.finished.join(10)
        self.broker.close()
        self.ctl.listeners.remove(self.event)


class Server:
    def __init__(self, write: Callable[[dict], None], overrides: dict[str, Any] | None = None):
        self.write, self.overrides = write, overrides or {}
        self.initialized = False
        self.sessions: dict[str, Conversation] = {}
        self.pending: set[Any] = set()
        self.lock = threading.Lock()

    def finish(self, rid: Any, reply: dict[str, Any]) -> None:
        with self.lock:
            self.write({"jsonrpc": "2.0", "id": rid, **reply})
            self.pending.discard(rid)

    def receive(self, raw: bytes) -> None:
        try:
            msg = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self.write({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
            return
        if (not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str)
                or ("id" in msg and type(msg["id"]) not in (int, str, type(None)))):
            self.write({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid request"}})
            return
        method, rid = msg["method"], msg.get("id")
        notification = "id" not in msg
        if notification and method != "session/cancel":
            return
        if not notification:
            with self.lock:
                if rid in self.pending:
                    # Do not send a second response bearing the id of the still-running request.
                    self.write({"jsonrpc": "2.0", "id": None,
                                "error": {"code": -32600, "message": "Duplicate outstanding request id"}})
                    return
                self.pending.add(rid)
        try:
            params = msg.get("params", {})
            if not isinstance(params, dict):
                raise RpcError(-32602, "params must be an object.")
            result = self.dispatch(method, params, rid)
            if method == "session/prompt":
                return
            reply = {"result": result}
        except RpcError as exc:
            reply = {"error": {"code": exc.code, "message": exc.message}}
        except ValueError:
            reply = {"error": {"code": -32602, "message": "Invalid session or MCP configuration."}}
        except control.ControlError:
            reply = {"error": {"code": -32000, "message": "Session is busy or unavailable."}}
        except Exception:
            # Client MCP values and provider errors may carry secrets. Protocol diagnostics must not echo them.
            reply = {"error": {"code": -32603, "message": "Freehand could not complete the request."}}
        if not notification:
            self.finish(rid, reply)

    def dispatch(self, method: str, params: dict[str, Any], rid: Any) -> dict[str, Any]:
        if method == "initialize":
            if self.initialized:
                raise RpcError(-32600, "Already initialized.")
            if type(params.get("protocolVersion")) is not int or params["protocolVersion"] < 1:
                raise RpcError(-32602, "protocolVersion must be a positive integer.")
            if not isinstance(params.get("clientCapabilities", {}), dict):
                raise RpcError(-32602, "clientCapabilities must be an object.")
            self.initialized = True
            return {"protocolVersion": 1, "agentInfo": {"name": "freehand", "version": __version__},
                    "agentCapabilities": {"loadSession": True,
                                          "promptCapabilities": {"image": True, "embeddedContext": True},
                                          "mcpCapabilities": {"http": True, "sse": False}}, "authMethods": []}
        if not self.initialized:
            raise RpcError(-32600, "Initialize the connection first.")
        if method in ("session/new", "session/load"):
            return self.open(params, load=method == "session/load")
        if method not in ("session/prompt", "session/cancel", "session/set_model"):
            raise RpcError(-32601, "Method not found")
        sid = string(params, "sessionId")
        conv = self.sessions.get(sid)
        if conv is None:
            raise RpcError(-32602, "Unknown sessionId; create or load the session first.")
        if method == "session/set_model":
            model = string(params, "modelId")
            if model not in conv.models:
                raise RpcError(-32602, "Model is not available in this session.")
            if conv.active:
                raise RpcError(-32000, "Cannot switch models during a prompt.")
            if model != conv.ctl.agent.cfg["model"]:
                conv.ctl.configure("model", model, save_default=False)
            return {}
        if method == "session/cancel":
            conv.cancel()
        else:
            conv.prompt(rid, params.get("prompt"), self.finish)
        return {}

    def open(self, params: dict[str, Any], *, load: bool) -> dict[str, Any]:
        if len(self.sessions) >= 64 and (not load or params.get("sessionId") not in self.sessions):
            raise RpcError(-32001, "Too many open sessions; start another ACP connection.")
        cwd = Path(string(params, "cwd"))
        if not cwd.is_absolute() or not cwd.is_dir():
            raise RpcError(-32602, "cwd must be an existing absolute directory.")
        cwd = cwd.resolve()
        specs = acp_mcp.validate(params.get("mcpServers"), cwd)
        if load:
            sid = string(params, "sessionId")
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", sid):
                raise RpcError(-32602, "Invalid sessionId.")
            directory = session.sessions_dir() / sid
            if directory.is_symlink() or not (directory / "config.json").is_file():
                raise RpcError(-32602, "Session not found.")
            config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            if Path(config["workdir"]).resolve() != cwd:
                raise RpcError(-32602, "cwd does not match the saved session directory.")
            old = self.sessions.get(sid)
            if old:
                if old.active:
                    raise RpcError(-32000, "Cannot load a session while a prompt is running.")
                old.close()
                del self.sessions[sid]
        else:
            directory = session.create(cwd, interactive=True, overrides=self.overrides)
        broker = acp_mcp.Broker(directory, specs)
        try:
            ctl = control.Controller(directory, cwd)
            if ctl.locked_elsewhere():
                ctl.closed = True
                raise RpcError(-32000, "Session is running in another Freehand process.")
            known = acp_mcp.servers(session.load_settings(), directory)
            names = [name for name, spec in known.items() if not spec.get("_acp_removed")]
            ctl.mcp_names = names
            if load and not ctl.fresh:
                ctl.mcp_refresh = ("<context>\nMCP connections have been refreshed for this session. "
                                   "The current server list replaces the earlier list.\n"
                                   + (mcp.note(names, session.own_command() + " mcp") if names else "No MCP servers.")
                                   + "\n</context>")
            conv = Conversation(ctl, broker, self.write)
            if load:
                conv.replay()
            self.sessions[directory.name] = conv
        except Exception:
            if "ctl" in locals():
                ctl.closed = True
                ctl.suggestions.cancel()
            broker.close()
            raise
        current = ctl.agent.cfg["model"]
        try:
            offered = ui.offered_models(ctl.agent.cfg)
        except Exception:
            # A provider can serve prompts even when its model discovery endpoint is unavailable.
            offered = []
        conv.models = list(dict.fromkeys([*offered, current]))
        result = {"models": {"currentModelId": current, "availableModels": [
            {"modelId": model, "name": model} for model in conv.models]}}
        if not load:
            result["sessionId"] = directory.name
        return result

    def close(self) -> None:
        for conv in self.sessions.values():
            conv.cancel()
        for conv in self.sessions.values():
            conv.close()


class Stdio:
    """Bounded output, so a client that stops reading cannot block cancellation or exhaust memory."""
    def __init__(self):
        self.queue: queue.Queue[bytes] = queue.Queue(maxsize=128)
        self.stopped = threading.Event()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.write, name="freehand-acp-stdout", daemon=True)
        self.thread.start()

    def send(self, msg: dict[str, Any]) -> None:
        if self.stopped.is_set():
            return
        try:
            self.queue.put_nowait((json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8"))
        except queue.Full:
            self.stopped.set()

    def write(self) -> None:
        fd = sys.stdout.fileno()
        os.set_blocking(fd, False)
        try:
            while not self.stopped.is_set():
                try:
                    data = memoryview(self.queue.get(timeout=.1))
                except queue.Empty:
                    if self.done.is_set():
                        return
                    continue
                deadline = time.monotonic() + 5
                while data and not self.stopped.is_set():
                    if time.monotonic() > deadline:
                        self.stopped.set()
                        break
                    if select.select([], [fd], [], .1)[1]:
                        try:
                            data = data[os.write(fd, data):]
                        except BlockingIOError:
                            continue
        except OSError:
            self.stopped.set()


def run(overrides: dict[str, Any] | None = None) -> int:
    wire = Stdio()
    server = Server(wire.send, overrides)
    buffer = b""
    previous = signal.getsignal(signal.SIGTERM)

    def stop(*_: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        fd = sys.stdin.fileno()
        while not wire.stopped.is_set():
            if not select.select([fd], [], [], .1)[0]:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            buffer += chunk
            while b"\n" in buffer:
                raw, buffer = buffer.split(b"\n", 1)
                if len(raw) > MAX_BYTES:
                    raise RpcError(-32600, "ACP message exceeds 16 MiB.")
                server.receive(raw)
            if len(buffer) > MAX_BYTES:
                raise RpcError(-32600, "ACP message exceeds 16 MiB.")
    except RpcError as exc:
        wire.send({"jsonrpc": "2.0", "id": None, "error": {"code": exc.code, "message": exc.message}})
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    finally:
        with contextlib.suppress(KeyboardInterrupt):
            server.close()
        wire.done.set()
        wire.thread.join(6)
        signal.signal(signal.SIGTERM, previous)
    return 0
