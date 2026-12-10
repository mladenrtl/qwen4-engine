#!/usr/bin/env python3
"""Checks build/q4e-server with the official openai Python package (pip install openai).
usage: test-openai-client.py MODEL.gguf [PORT]"""
import json
import subprocess
import sys
import time
import urllib.request

from openai import OpenAI

MODEL = sys.argv[1]
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 18082
TOOLS = json.load(open("examples/tools.json"))
server = subprocess.Popen(["build/q4e-server", MODEL, "--port", str(PORT), "--snapshot-gb", "0"], stderr=subprocess.DEVNULL)
ok = True


def check(name: str, good: bool, detail: object = "") -> None:
    global ok
    ok = ok and good
    print(("ok    " if good else "FAIL  ") + name + ("" if good else f"  -> {detail}"))


try:
    for _ in range(600):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            break
        except OSError:
            time.sleep(0.2)
    client = OpenAI(base_url=f"http://127.0.0.1:{PORT}/v1", api_key="none")

    check("models.list", client.models.list().data[0].id == "qwen4-35b-a3b")

    r = client.chat.completions.create(model="qwen4-35b-a3b", messages=[{"role": "user", "content": "Capital of Italy? One word."}], temperature=0)
    check("chat", "Rome" in (r.choices[0].message.content or "") and r.usage is not None and r.usage.total_tokens > 0, r)

    text = ""
    for chunk in client.chat.completions.create(model="qwen4-35b-a3b", messages=[{"role": "user", "content": "Count from 1 to 5."}], temperature=0, stream=True):
        if chunk.choices and chunk.choices[0].delta.content:
            text += chunk.choices[0].delta.content
    check("stream", "3" in text and "5" in text, text)

    msgs: list = [{"role": "user", "content": "What is 12.5 times 4? Use the multiply tool."}]
    r = client.chat.completions.create(model="qwen4-35b-a3b", messages=msgs, tools=TOOLS, temperature=0)
    calls = r.choices[0].message.tool_calls or []
    check("tool call", r.choices[0].finish_reason == "tool_calls" and len(calls) == 1 and json.loads(calls[0].function.arguments) == {"a": 12.5, "b": 4}, r)
    if calls:
        msgs += [r.choices[0].message.model_dump(exclude_none=True), {"role": "tool", "tool_call_id": calls[0].id, "content": "50.0"}]
        r = client.chat.completions.create(model="qwen4-35b-a3b", messages=msgs, tools=TOOLS, temperature=0)
        check("answer after the tool result", "50" in (r.choices[0].message.content or ""), r)
finally:
    server.terminate()
    server.wait(timeout=30)
print("all client checks passed" if ok else "FAILED")
sys.exit(0 if ok else 1)
