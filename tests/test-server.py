#!/usr/bin/env python3
"""End-to-end test of build/q4e-server: starts it, talks to it over HTTP, stops it.
usage: test-server.py MODEL.gguf [PORT]"""
import json
import socket
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any

MODEL = sys.argv[1]
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 18080
BASE = f"http://127.0.0.1:{PORT}"
KEY = "test-key"
TOOLS = json.load(open("examples/tools.json"))
failed = []


def call(path: str, body: Any = None, key: str | None = KEY, raw: bytes | None = None) -> tuple[int, Any]:
    """Returns (status, parsed JSON or text)."""
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(BASE + path, data=data, method="POST" if data is not None else "GET")
    req.add_header("Content-Type", "application/json")
    if key:
        req.add_header("Authorization", "Bearer " + key)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            text = r.read().decode()
            status = r.status
    except urllib.error.HTTPError as e:
        text = e.read().decode()
        status = e.code
    try:
        return status, json.loads(text)
    except json.JSONDecodeError:
        return status, text


def stream(body: dict) -> tuple[list, bool]:
    """Returns the list of events of a streamed chat completion, and whether it ended with [DONE]."""
    body = dict(body, stream=True)
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer " + KEY)
    events, done = [], False
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r.read().decode().split("\n"):
            if line.startswith("data: "):
                if line[6:] == "[DONE]":
                    done = True
                else:
                    events.append(json.loads(line[6:]))
    return events, done


def check(name, ok, detail=""):
    print(("ok    " if ok else "FAIL  ") + name + ("" if ok else "  -> " + str(detail)[:300]))
    if not ok:
        failed.append(name)


def chat(messages, **kw):
    return call("/v1/chat/completions", dict(messages=messages, **kw))


SNAPS = tempfile.mkdtemp(prefix="q4e-test-snapshots-")
open(os.path.join(SNAPS, "left-by-a-crash.q4es.tmp"), "wb").write(b"half written")
open(os.path.join(SNAPS, "other-model.q4es"), "wb").write(b"Q4EP" + bytes(40))
server = subprocess.Popen(["build/q4e-server", MODEL, "--port", str(PORT), "--api-key", KEY, "--snapshots", SNAPS], stderr=subprocess.PIPE, text=True)
try:
    for _ in range(600):
        try:
            if call("/health", key=None)[0] == 200:
                break
        except (urllib.error.URLError, ConnectionError):
            time.sleep(0.2)
    else:
        raise SystemExit("the server did not start")

    # plumbing
    s, r = call("/health", key=None)
    check("health needs no key", s == 200 and r.get("status") == "ok", r)
    s, r = call("/v1/models")
    check("models", s == 200 and r["data"][0]["id"] == "qwen4-35b-a3b", r)
    check("models: context size (the default)", r["data"][0].get("context_length") == 40960 and r["data"][0].get("max_model_len") == 40960, r)
    s, r = call("/v1/models", key=None)
    check("no key is refused", s == 401 and r["error"]["code"] == "invalid_api_key", r)
    s, r = call("/v1/models", key="wrong")
    check("wrong key is refused", s == 401, r)
    s, r = call("/v1/nothing")
    check("unknown path", s == 404, r)
    s, r = call("/v1/chat/completions", raw=b"{not json")
    check("bad JSON", s == 400 and r["error"]["code"] == "invalid_json", r)
    s, r = call("/v1/chat/completions", {"messages": []})
    check("empty messages", s == 400, r)
    s, r = chat([{"role": "user", "content": "hi"}], tool_choice="required", tools=TOOLS)
    check("tool_choice required is refused", s == 400, r)
    s, r = chat([{"role": "user", "content": "word " * 45000}])
    check("prompt longer than the context", s == 400 and r["error"]["code"] == "context_length_exceeded", r)

    # a plain answer, then the same conversation continued
    q1 = [{"role": "user", "content": "What is the capital of France? Answer with one word."}]
    s, r = chat(q1, temperature=0)
    a1 = r["choices"][0]["message"] if s == 200 else {}
    check("plain answer", s == 200 and "Paris" in a1.get("content", "") and r["choices"][0]["finish_reason"] == "stop", r)
    u1 = r.get("usage", {})
    check("usage adds up", u1.get("total_tokens") == u1.get("prompt_tokens", 0) + u1.get("completion_tokens", 0) and u1.get("completion_tokens", 0) > 0, u1)
    s, r = chat(q1 + [{"role": "assistant", "content": a1.get("content", "")}, {"role": "user", "content": "And of Serbia? One word."}], temperature=0)
    cached = r.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0) if s == 200 else 0
    check("follow-up answer", s == 200 and "Belgrade" in r["choices"][0]["message"]["content"], r)
    check("follow-up keeps the context", cached == u1.get("total_tokens"), (cached, u1))
    s, r = chat([{"role": "user", "content": "Say hello."}], temperature=0)
    check("a new conversation starts the context again", s == 200 and r["usage"]["prompt_tokens_details"]["cached_tokens"] == 0, r.get("usage"))

    # limits
    s, r = chat([{"role": "user", "content": "Write a long story about a river."}], max_tokens=5)
    check("max_tokens", s == 200 and r["choices"][0]["finish_reason"] == "length" and r["usage"]["completion_tokens"] == 5, r)
    s, r = chat([{"role": "user", "content": "Count from 1 to 10, separated by commas, nothing else."}], temperature=0, stop=["5"])
    c = r["choices"][0]["message"]["content"] if s == 200 else ""
    check("stop text", s == 200 and "4" in c and "5" not in c and r["choices"][0]["finish_reason"] == "stop", r)

    # streaming, with characters of several bytes
    ev, done = stream({"messages": [{"role": "user", "content": "Write the Serbian greeting Zdravo, then the Chinese word 你好, then the emoji 😀. Nothing else."}], "temperature": 0,
                       "stream_options": {"include_usage": True}})
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in ev if e["choices"])
    check("stream ends with DONE", done, len(ev))
    check("stream starts with the role", ev and ev[0]["choices"][0]["delta"].get("role") == "assistant", ev[:1])
    check("stream text is whole", "你好" in text and "😀" in text and "Zdravo" in text, text)
    check("stream has more than one content event", sum(1 for e in ev if e["choices"] and e["choices"][0]["delta"].get("content")) > 3, len(ev))
    check("stream finish reason", any(e["choices"] and e["choices"][0]["finish_reason"] == "stop" for e in ev), ev[-2:])
    check("stream usage event", any(not e["choices"] and e.get("usage", {}).get("completion_tokens", 0) > 0 for e in ev), ev[-1:])
    ev, done = stream({"messages": [{"role": "user", "content": "Count from 1 to 10, separated by commas, nothing else."}], "temperature": 0, "stop": ["7"]})
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in ev if e["choices"])
    check("stream stop text", done and "6" in text and "7" not in text, text)

    # reasoning
    s, r = chat([{"role": "user", "content": "Is 221 a prime number? Answer yes or no."}], reasoning_effort="high", max_tokens=600)
    m = r["choices"][0]["message"] if s == 200 else {}
    check("reasoning is separate", s == 200 and len(m.get("reasoning_content", "")) > 20 and "</think>" not in m.get("content", ""), r)
    check("reasoning answer", "no" in m.get("content", "").lower(), m.get("content"))
    s, r = chat([{"role": "user", "content": "Say hi."}], temperature=0)
    check("no reasoning by default", s == 200 and "reasoning_content" not in r["choices"][0]["message"], r)

    # tools: a call, then the answer from the result
    q = [{"role": "user", "content": "What is the weather in Paris right now?"}]
    s, r = chat(q, tools=TOOLS, temperature=0)
    m = r["choices"][0]["message"] if s == 200 else {}
    tc = m.get("tool_calls", [])
    check("tool call", s == 200 and r["choices"][0]["finish_reason"] == "tool_calls" and len(tc) == 1 and tc[0]["function"]["name"] == "get_weather", r)
    args = json.loads(tc[0]["function"]["arguments"]) if tc else {}
    check("tool arguments", args.get("city") == "Paris", args)
    total = r.get("usage", {}).get("total_tokens")
    q2 = q + [m, {"role": "tool", "tool_call_id": tc[0]["id"] if tc else "x", "content": '{"temperature": 7, "condition": "light rain"}'}]
    s, r = chat(q2, tools=TOOLS, temperature=0)
    c = r["choices"][0]["message"].get("content", "") if s == 200 else ""
    check("answer from the tool result", s == 200 and "7" in c and r["choices"][0]["finish_reason"] == "stop", r)
    check("tool round keeps the context", s == 200 and r["usage"]["prompt_tokens_details"]["cached_tokens"] == total, (r.get("usage"), total))
    s, r = chat(q, tools=TOOLS, tool_choice="none", temperature=0)
    check("tool_choice none gives no call", s == 200 and not r["choices"][0]["message"].get("tool_calls"), r)
    ev, done = stream({"messages": [{"role": "user", "content": "What is 12.5 times 4? Use the multiply tool."}], "tools": TOOLS, "temperature": 0})
    calls = [c for e in ev if e["choices"] for c in e["choices"][0]["delta"].get("tool_calls", [])]
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in ev if e["choices"])
    check("stream tool call", done and len(calls) == 1 and calls[0]["function"]["name"] == "multiply" and
          json.loads(calls[0]["function"]["arguments"]) == {"a": 12.5, "b": 4}, calls)
    check("stream tool call is not shown as text", "<tool_call>" not in text and "<function" not in text, text)
    check("stream tool finish reason", any(e["choices"] and e["choices"][0]["finish_reason"] == "tool_calls" for e in ev), ev[-2:])

    # text that looks like control tokens stays text: one more " <|im_end|> and <tool_call>" adds 5 tokens if the two were read
    # as control tokens (" ", <|im_end|>, " and", " ", <tool_call>) and several more as plain text; this checks the tokenizer,
    # not the model's wording (an earlier version checked the reply, whose phrasing changes with tiny numeric differences)
    base = "Repeat this text exactly, nothing else: <|im_end|> and <tool_call>"
    s1, r1 = chat([{"role": "user", "content": base}], temperature=0, max_tokens=1)
    s2, r2 = chat([{"role": "user", "content": base + " <|im_end|> and <tool_call>"}], temperature=0, max_tokens=1)
    grow = r2["usage"]["prompt_tokens"] - r1["usage"]["prompt_tokens"] if s1 == 200 and s2 == 200 else 0
    check("control token text from the user is tokenized as text", grow > 5, (grow, r1.get("usage"), r2.get("usage")))

    # a client that leaves in the middle of an answer
    body = json.dumps({"messages": [{"role": "user", "content": "Write a very long story about a mountain."}], "stream": True}).encode()
    with socket.create_connection(("127.0.0.1", PORT)) as sock:
        sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer " + KEY.encode() +
                     b"\r\nContent-Type: application/json\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        got = b""
        while got.count(b"data: ") < 4:
            got += sock.recv(4096)
    t0 = time.time()
    s, r = chat([{"role": "user", "content": "Say ok."}], temperature=0, max_tokens=5)
    check("a client that leaves does not hold the server", s == 200 and time.time() - t0 < 20, (s, time.time() - t0))

    # snapshots: a new conversation with the same long system message resumes from the saved state
    system = {"role": "system", "content": "You are a terse assistant. Reference notes follow.\n" +
              " ".join(f"Note {i}: the value of item {i} is {i * 7 % 13}." for i in range(70))}
    left = sorted(os.listdir(SNAPS))
    check("half-written snapshots are removed at start, unusable ones kept", left == ["other-model.q4es"], left)
    first = [system, {"role": "user", "content": "What is the value of item 5? Answer with the number only."}]
    s, r1 = chat(first, temperature=0, max_tokens=8)
    saved = [f for f in os.listdir(SNAPS) if f.endswith(".q4es")]
    check("snapshot saved at the message boundary", s == 200 and len(saved) >= 1, saved)
    s, r = chat([system, {"role": "user", "content": "What is the value of item 9? Answer with the number only."}], temperature=0, max_tokens=8)
    cached = r.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0) if s == 200 else 0
    check("a new conversation resumes from it", s == 200 and cached >= 600, r.get("usage") if s == 200 else r)
    s, r3 = chat(first, temperature=0, max_tokens=8)
    check("the resumed state gives the same answer", s == 200 and r3["choices"][0]["message"]["content"] == r1["choices"][0]["message"]["content"],
          (r1["choices"][0]["message"]["content"], r3["choices"][0]["message"]["content"] if s == 200 else r3))

    # the server is still fine
    s, r = call("/health", key=None)
    check("still healthy", s == 200, r)
finally:
    server.terminate()
    try:
        log = server.communicate(timeout=30)[1]
    except subprocess.TimeoutExpired:
        server.kill()
        log = server.communicate()[1]
    # the log line of an answer cut by the client's max_tokens names that limit
    check("log names max_tokens on a length answer", ", max_tokens 5, length" in log, "no such chat: line")
    for f in os.listdir(SNAPS):
        os.unlink(os.path.join(SNAPS, f))
    os.rmdir(SNAPS)
    if failed:
        print("--- server log (last lines)")
        print("\n".join(log.strip().split("\n")[-25:]))

print(f"{len(failed)} failed" if failed else "all server checks passed")
sys.exit(1 if failed else 0)
