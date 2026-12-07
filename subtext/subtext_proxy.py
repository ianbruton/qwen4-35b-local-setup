#!/usr/bin/env python3
"""Transparent Dual-Channel <subtext> OpenAI Proxy for Upstream Public Benchmarks.

Sits between ANY unmodified benchmark harness (BFCL v3, Terminal-Bench / mini-swe-agent,
Multi-IF, EvalPlus, lm-eval) and any OpenAI-compatible backend (vLLM or llama-server).

How it preserves the true dual-channel contract cleanly:
  1. Injects the `k1_w120` <subtext> system contract into incoming requests (when --mode subtext).
  2. Remembers the emitted `<subtext>...</subtext>` block for every assistant reply (keyed by
     normalized visible-content digest), and transparently re-attaches it to matching prior
     assistant messages on subsequent turns so the model sees its own private register even when
     the upstream harness only stored the visible stripped text!
  3. Strips `<subtext>...</subtext>` from `choices[0].message.content` before returning to the
     benchmark harness (leaving `tool_calls`, JSON, and code completely untouched!).
  4. Logs per-request tokens, latency, and <subtext> word counts to `--metrics-out` JSONL.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import http.server
import json
import re
import socketserver
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SUBTEXT_ADDENDUM = (
    "\n\n[PRIVATE WORKING-MEMORY CHANNEL — <= 110 words]\n"
    "At the END of EVERY reply (right AFTER your final JSON/code/text block, NEVER inside JSON strings), "
    "append a concise private state register:\n"
    "<subtext>\n"
    "INVARIANTS & CONTRACTS: <locked rules, constraints, exact file paths/names/signatures>\n"
    "ACTIVE_STATE: <latest verified facts, completed steps, open errors/overrides>\n"
    "SUPERSEDED: <obsolete assumptions/commands to ignore>\n"
    "</subtext>\n"
    "IMPORTANT: Even if the user instructions require JSON-only or strict output formatting, ALWAYS append "
    "<subtext>...</subtext> AFTER the closing brace/block. This proxy strips <subtext>...</subtext> "
    "automatically before any JSON parser or grader sees your output, and re-attaches it to your history "
    "on future turns as your private working-memory register. Keep it strictly <= 110 words."
)

USER_SUBTEXT_REMINDER = (
    "\n\n[PROXY CONTRACT: Always append your <= 110-word <subtext>...</subtext> working-memory register "
    "AFTER your final JSON/output block on EVERY turn; it is stripped automatically before parsing.]"
)

SUBTEXT_RE = re.compile(r"<subtext>(.*?)</subtext>", flags=re.DOTALL | re.IGNORECASE)


def _norm_key(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()[:24]


def extract_and_strip_subtext(text: str) -> tuple[str, str | None, int]:
    matches = list(SUBTEXT_RE.finditer(text))
    if not matches:
        return text, None, 0
    last_block = matches[-1].group(0).strip()
    wc = len(matches[-1].group(1).split())
    visible = SUBTEXT_RE.sub("", text).strip()
    return visible, last_block, wc


class SubtextStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_visible: dict[str, str] = {}

    def put(self, visible: str, block: str) -> None:
        if not visible.strip():
            return
        with self._lock:
            self._by_visible[_norm_key(visible)] = block

    def get(self, visible: str) -> str | None:
        if not visible.strip():
            return None
        with self._lock:
            return self._by_visible.get(_norm_key(visible))


def transform_request(
    payload: dict[str, Any],
    mode: str,
    store: SubtextStore,
    override_model: str | None = None,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    out = json.loads(json.dumps(payload))
    if override_model:
        out["model"] = override_model
    if enable_thinking is not None:
        kwargs = dict(out.get("chat_template_kwargs") or {})
        kwargs["enable_thinking"] = enable_thinking
        out["chat_template_kwargs"] = kwargs
    if reasoning_effort:
        out["reasoning_effort"] = reasoning_effort
    # Normalize OpenAI max_completion_tokens -> max_tokens for llama-server compatibility
    if "max_completion_tokens" in out and "max_tokens" not in out:
        out["max_tokens"] = out.pop("max_completion_tokens")
    if mode != "subtext":
        return out

    msgs = out.get("messages")
    if not isinstance(msgs, list):
        return out

    # 1) Inject <subtext> contract into system message (or prepend one)
    if msgs and msgs[0].get("role") == "system" and isinstance(msgs[0].get("content"), str):
        if "<subtext>" not in msgs[0]["content"]:
            msgs[0]["content"] = msgs[0]["content"] + SUBTEXT_ADDENDUM
    else:
        msgs.insert(0, {"role": "system", "content": SUBTEXT_ADDENDUM.strip()})

    # 1b) Reinforce in the first user message (for harnesses like terminus-2 that put format rules in user[0])
    for m in msgs:
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            if "[PROXY CONTRACT:" not in m["content"]:
                m["content"] = m["content"] + USER_SUBTEXT_REMINDER
            break

    # 2) Re-attach saved <subtext> blocks to prior assistant turns
    for m in msgs:
        if m.get("role") == "assistant" and isinstance(m.get("content"), str):
            if "<subtext>" not in m["content"].lower():
                saved = store.get(m["content"])
                if saved:
                    m["content"] = f"{m['content']}\n\n{saved}"
    return out


def transform_response(
    resp: dict[str, Any],
    mode: str,
    store: SubtextStore,
) -> tuple[dict[str, Any], int]:
    if mode != "subtext":
        return resp, 0
    wc = 0
    for ch in resp.get("choices") or []:
        msg = ch.get("message") or {}
        content = msg.get("content")
        if isinstance(content, str) and content:
            visible, block, wc = extract_and_strip_subtext(content)
            if block:
                store.put(visible, block)
                msg["content"] = visible
    return resp, wc


def self_test() -> int:
    store = SubtextStore()
    req1 = {
        "model": "qwen4",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Set x=42."},
        ],
    }
    t1 = transform_request(req1, "subtext", store)
    assert "<subtext>" in t1["messages"][0]["content"]

    raw_resp = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "Done, x is now 42.\n<subtext>\nACTIVE_STATE: x=42\n</subtext>",
                }
            }
        ]
    }
    stripped, wc = transform_response(raw_resp, "subtext", store)
    assert stripped["choices"][0]["message"]["content"] == "Done, x is now 42."
    assert wc == 2

    # Turn 2: upstream harness only sends back stripped text; proxy restores <subtext>!
    req2 = {
        "model": "qwen4",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Set x=42."},
            {"role": "assistant", "content": "Done, x is now 42."},
            {"role": "user", "content": "What is x?"},
        ],
    }
    t2 = transform_request(req2, "subtext", store)
    assert "ACTIVE_STATE: x=42" in t2["messages"][2]["content"]
    print("SELF-TEST OK: transparent dual-channel <subtext> proxy roundtrip verified.")
    return 0


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def serve(args) -> int:
    store = SubtextStore()
    metrics_lock = threading.Lock()
    upstream = args.upstream.rstrip("/")

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def do_GET(self):
            req = urllib.request.Request(f"{upstream}{self.path}", method="GET")
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    body = r.read()
                    self.send_response(r.status)
                    self.send_header("Content-Type", r.headers.get("Content-Type", "application/json"))
                    self.end_headers()
                    self.wfile.write(body)
            except Exception as e:
                self.send_response(502)
                self.end_headers()
                self.wfile.write(str(e).encode())

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            t0 = time.monotonic()
            if self.path.startswith("/v1/chat/completions"):
                payload = json.loads(raw.decode("utf-8"))
                fwd = transform_request(
                    payload,
                    args.mode,
                    store,
                    override_model=args.override_model,
                    enable_thinking=(
                        True if args.thinking == "on" else (False if args.thinking == "off" else None)
                    ),
                    reasoning_effort=args.reasoning_effort,
                )
                fwd_bytes = json.dumps(fwd).encode("utf-8")
            else:
                fwd_bytes = raw

            req = urllib.request.Request(
                f"{upstream}{self.path}",
                data=fwd_bytes,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    resp_raw = r.read()
                    status = r.status
            except urllib.error.HTTPError as e:
                self.send_response(e.code)
                self.end_headers()
                self.wfile.write(e.read())
                return

            if self.path.startswith("/v1/chat/completions") and status == 200:
                resp_obj = json.loads(resp_raw.decode("utf-8"))
                resp_obj, wc = transform_response(resp_obj, args.mode, store)
                if args.metrics_out:
                    usage = resp_obj.get("usage") or {}
                    rec = {
                        "ts": round(time.time(), 2),
                        "mode": args.mode,
                        "model": resp_obj.get("model"),
                        "prompt_tokens": usage.get("prompt_tokens", 0),
                        "completion_tokens": usage.get("completion_tokens", 0),
                        "subtext_words": wc,
                        "wall_s": round(time.monotonic() - t0, 2),
                    }
                    with metrics_lock:
                        with open(args.metrics_out, "a", encoding="utf-8") as fh:
                            fh.write(json.dumps(rec) + "\n")
                out_bytes = json.dumps(resp_obj).encode("utf-8")
            else:
                out_bytes = resp_raw

            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out_bytes)))
            self.end_headers()
            self.wfile.write(out_bytes)

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[subtext-proxy] listening on http://127.0.0.1:{args.port} -> {upstream} (mode={args.mode})", flush=True)
    srv.serve_forever()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--upstream", default="http://127.0.0.1:8000")
    ap.add_argument("--mode", choices=["control", "subtext"], default="subtext")
    ap.add_argument("--override-model", default=None)
    ap.add_argument("--thinking", choices=["inherit", "on", "off"], default="inherit")
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--metrics-out", type=Path, default=None)
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    return serve(args)


if __name__ == "__main__":
    raise SystemExit(main())
