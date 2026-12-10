"""Zero-dependency OpenAI-compatible local HTTP server for OwlCompute GGUF models.

Usage:
    python examples/serve_gguf.py model.gguf --port 8000
    python examples/serve_gguf.py model.gguf --lora adapter.gguf --speculative --port 8000

Endpoints:
    GET  /v1/models
    POST /v1/chat/completions   (supports stream=false and SSE stream=true)
    POST /v1/completions        (supports stream=false and SSE stream=true)
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional

import owlcompute as owl
from owlcompute.gguf import GGUFModel
from owlcompute.speculative import DraftModelDrafter, NgramDrafter, generate_speculative
from run_gguf import SimpleGGUFTokenizer


def _format_messages(model: GGUFModel, tok: SimpleGGUFTokenizer,
                     messages: List[Dict[str, str]], no_think: bool = False) -> tuple[List[int], List[int]]:
    im_start = tok.tok_to_id.get("<|im_start|>")
    im_end = tok.tok_to_id.get("<|im_end|>")
    if im_start is not None and im_end is not None:
        ids: List[int] = []
        for idx, msg in enumerate(messages):
            role = msg.get("role", "user")
            content = msg.get("content", "") or ""
            if (no_think and idx == len(messages) - 1 and role == "user"
                    and model.arch in ("qwen3", "qwen3moe")):
                content = content + " /no_think"
            ids += [im_start] + tok.encode(f"{role}\n{content}") + [im_end] + tok.encode("\n")
        ids += [im_start] + tok.encode("assistant\n")
        if no_think and model.arch.startswith("qwen3"):
            ids += tok.encode("<think>\n\n</think>\n\n")
        return ids, [im_end, model.eos_id]
    text = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages) + "\nassistant:"
    ids = ([model.bos_id] if model.bos_id < len(model.tokens) else []) + tok.encode(text)
    return ids, [model.eos_id]


class ServerState:
    def __init__(self, model: GGUFModel, model_id: str, drafter=None, draft_len: int = 5,
                 no_think: bool = True):
        self.model = model
        self.tok = SimpleGGUFTokenizer(model)
        self.model_id = model_id
        self.drafter = drafter
        self.draft_len = int(draft_len)
        self.no_think = no_think
        self.lock = threading.Lock()


def make_handler(state: ServerState):
    class OpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/") == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": state.model_id, "object": "model", "owned_by": "owlcompute"}],
                })
            elif self.path.rstrip("/") == "/health":
                self._send_json(200, {"status": "ok", "model": state.model_id})
            else:
                self._send_json(404, {"error": {"message": f"Unknown endpoint {self.path}"}})

        def do_POST(self):
            is_chat = self.path.rstrip("/") == "/v1/chat/completions"
            is_comp = self.path.rstrip("/") == "/v1/completions"
            if not (is_chat or is_comp):
                self._send_json(404, {"error": {"message": f"Unknown endpoint {self.path}"}})
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            req = json.loads(raw.decode("utf-8"))
            max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 256)
            temp = float(req.get("temperature", 0.0))
            top_p = float(req.get("top_p", 0.9))
            stream = bool(req.get("stream", False))

            with state.lock:
                state.tok._buf.clear()
                if is_chat:
                    msgs = req.get("messages") or [{"role": "user", "content": ""}]
                    prompt_ids, stop_ids = _format_messages(state.model, state.tok, msgs,
                                                            no_think=state.no_think)
                else:
                    prompt_text = str(req.get("prompt", ""))
                    prompt_ids = state.tok.encode(prompt_text)
                    stop_ids = [state.model.eos_id]

                cid = f"cmpl-{uuid.uuid4().hex[:12]}"
                created = int(time.time())

                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True

                    def emit_sse(tid: int) -> None:
                        piece = state.tok.decode_piece(tid)
                        if not piece:
                            return
                        if is_chat:
                            chunk = {
                                "id": cid, "object": "chat.completion.chunk", "created": created,
                                "model": state.model_id,
                                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                            }
                        else:
                            chunk = {
                                "id": cid, "object": "text_completion", "created": created,
                                "model": state.model_id,
                                "choices": [{"index": 0, "text": piece, "finish_reason": None}],
                            }
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()

                    out_ids = self._run_gen(prompt_ids, max_tokens, temp, top_p, stop_ids, emit_sse)
                    end_choice = (
                        {"index": 0, "delta": {}, "finish_reason": "stop"}
                        if is_chat else
                        {"index": 0, "text": "", "finish_reason": "stop"}
                    )
                    end_obj = {
                        "id": cid,
                        "object": "chat.completion.chunk" if is_chat else "text_completion",
                        "created": created,
                        "model": state.model_id,
                        "choices": [end_choice],
                    }
                    self.wfile.write(f"data: {json.dumps(end_obj)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                pieces: List[str] = []
                out_ids = self._run_gen(
                    prompt_ids, max_tokens, temp, top_p, stop_ids,
                    lambda tid: pieces.append(state.tok.decode_piece(tid)),
                )
                text = "".join(pieces)
                usage = {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": len(out_ids),
                    "total_tokens": len(prompt_ids) + len(out_ids),
                }
                if is_chat:
                    resp = {
                        "id": cid, "object": "chat.completion", "created": created,
                        "model": state.model_id,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                     "finish_reason": "stop"}],
                        "usage": usage,
                    }
                else:
                    resp = {
                        "id": cid, "object": "text_completion", "created": created,
                        "model": state.model_id,
                        "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
                        "usage": usage,
                    }
                self._send_json(200, resp)

        def _run_gen(self, prompt_ids: List[int], max_tokens: int, temp: float, top_p: float,
                     stop_ids: List[int], on_token) -> List[int]:
            if state.drafter is not None and temp <= 0.0:
                out_ids, _ = generate_speculative(
                    state.model, prompt_ids, max_new_tokens=max_tokens, drafter=state.drafter,
                    draft_len=state.draft_len, stop_ids=stop_ids, on_token=on_token,
                )
                return out_ids
            out_ids, _, _ = state.model.generate(
                prompt_ids, max_new_tokens=max_tokens, temperature=temp, top_p=top_p,
                stop_ids=stop_ids, on_token=on_token,
            )
            return out_ids

    return OpenAIHandler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", help="Path to .gguf model file")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-seq", type=int, default=2048)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--speculative", action="store_true")
    ap.add_argument("--draft", default=None)
    ap.add_argument("--draft-len", type=int, default=5)
    ap.add_argument("--think", action="store_true")
    a = ap.parse_args()

    ctx = owl.Context()
    model = GGUFModel(ctx, a.gguf, max_seq=a.max_seq)
    if a.lora:
        n = model.load_lora(a.lora)
        print(f"[owl-serve] applied LoRA to {n} projections", flush=True)
    drafter = None
    if a.draft:
        drafter = DraftModelDrafter(GGUFModel(ctx, a.draft, max_seq=a.max_seq))
    elif a.speculative:
        drafter = NgramDrafter()

    state = ServerState(model, Path(a.gguf).name, drafter=drafter, draft_len=a.draft_len,
                        no_think=not a.think)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(state))
    print(f"[owl-serve] listening on http://{a.host}:{a.port}/v1 (model={state.model_id})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
