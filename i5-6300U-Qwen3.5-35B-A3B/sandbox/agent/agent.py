#!/usr/bin/env python3
"""Minimal tool-using agent for `ik serve`, meant to run inside the sandbox container.

The model gets one tool, run_shell, which runs a bash command in /work. The
container, not this script, is what limits what such a command can do.

    agent.py                 interactive (commands: /reset, /exit)
    agent.py "some task"     run one task and exit
    agent.py --confirm ...   ask before running each command

Environment: OPENAI_BASE_URL (default http://engine:8080/v1), IK_MODEL_NAME,
AGENT_WORKDIR (/work), AGENT_CMD_TIMEOUT (120 s), AGENT_MAX_STEPS (25),
AGENT_THINK=1 to enable thinking. Standard library only.
"""
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

BASE = os.environ.get("OPENAI_BASE_URL", "http://engine:8080/v1").rstrip("/")
MODEL = os.environ.get("IK_MODEL_NAME", "qwen3.5-35b-a3b")
WORKDIR = os.environ.get("AGENT_WORKDIR", "/work")
CMD_TIMEOUT = int(os.environ.get("AGENT_CMD_TIMEOUT", "120"))
MAX_STEPS = int(os.environ.get("AGENT_MAX_STEPS", "25"))
THINK = os.environ.get("AGENT_THINK", "0") == "1"
MAX_OUTPUT = 8000  # characters of command output handed back to the model

SYSTEM = f"""You are an assistant working inside an isolated Linux sandbox. You can run \
shell commands with the run_shell tool. Your working directory is {WORKDIR}; it is the only \
place where files persist. The rest of the filesystem is read-only, and /tmp is scratch space. \
Internet access goes through a proxy that allows only a short list of domains; anything else \
fails with HTTP 403. You cannot install system packages. Use short, non-interactive commands."""

TOOLS = [{
    "type": "function",
    "function": {
        "name": "run_shell",
        "description": "Run a bash command in the sandbox. Returns the exit code, stdout and stderr.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "The bash command to run."}},
            "required": ["command"],
        },
    },
}]


def post(path, body):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    # Long answers at ~7 tok/s take minutes; don't time out mid-generation.
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)


def wait_for_engine():
    url = BASE.rsplit("/v1", 1)[0] + "/health"
    for i in range(300):
        try:
            urllib.request.urlopen(url, timeout=5).read()
            return
        except (urllib.error.URLError, OSError):
            if i == 0:
                print("waiting for the engine to load the model...", file=sys.stderr)
            time.sleep(2)
    sys.exit(f"engine at {url} did not become ready")


def run_shell(cmd):
    # Own process group, so a timeout kills everything the command started.
    p = subprocess.Popen(["bash", "-c", cmd], cwd=WORKDIR, stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    try:
        out, err = p.communicate(timeout=CMD_TIMEOUT)
        head = f"exit code: {p.returncode}"
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, err = p.communicate()
        head = f"killed after {CMD_TIMEOUT} s timeout"
    text = head
    for name, data in (("stdout", out), ("stderr", err)):
        s = data.decode("utf-8", "replace")
        if s:
            text += f"\n{name}:\n{s}"
    if len(text) > MAX_OUTPUT:
        text = text[:MAX_OUTPUT // 2] + "\n[... output truncated ...]\n" + text[-MAX_OUTPUT // 2:]
    return text


def tool_args(call):
    args = call.get("function", {}).get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return {}
    return args if isinstance(args, dict) else {}


def turn(messages, confirm):
    """Run model steps until it answers without calling a tool."""
    for _ in range(MAX_STEPS):
        resp = post("/chat/completions", {
            "model": MODEL,
            "messages": messages,
            "tools": TOOLS,
            "chat_template_kwargs": {"enable_thinking": THINK},
        })
        msg = resp["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        entry = {"role": "assistant", "content": msg.get("content") or ""}
        if calls:
            entry["tool_calls"] = calls
        messages.append(entry)
        if msg.get("content"):
            print(f"\nassistant> {msg['content'].strip()}", flush=True)
        if not calls:
            return
        for call in calls:
            name = call.get("function", {}).get("name")
            cmd = tool_args(call).get("command")
            if name != "run_shell" or not isinstance(cmd, str):
                result = f"error: unknown tool or missing 'command' argument ({name})"
            else:
                print(f"\n$ {cmd}", flush=True)
                if confirm and input("run it? [y/N] ").strip().lower() != "y":
                    result = "The user declined to run this command."
                else:
                    result = run_shell(cmd)
                shown = result if len(result) <= 1500 else result[:1500] + "\n[...]"
                print(shown, flush=True)
            messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": result})
    print(f"\n(stopped after {MAX_STEPS} tool steps)")


def main():
    argv = sys.argv[1:]
    confirm = "--confirm" in argv
    task = " ".join(a for a in argv if a != "--confirm").strip()
    wait_for_engine()
    messages = [{"role": "system", "content": SYSTEM}]
    if task:
        messages.append({"role": "user", "content": task})
        turn(messages, confirm)
        return
    print(f"agent ready (workdir {WORKDIR}). /reset clears the conversation, /exit or Ctrl-D leaves.")
    while True:
        try:
            line = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        if line in ("/exit", "/quit"):
            return
        if line == "/reset":
            messages = messages[:1]
            print("(conversation cleared)")
            continue
        start = len(messages)
        messages.append({"role": "user", "content": line})
        try:
            turn(messages, confirm)
        except (KeyboardInterrupt, urllib.error.URLError, OSError, KeyError, ValueError) as e:
            # Drop the half-finished exchange (it may end in an unanswered tool call).
            del messages[start:]
            why = "interrupted" if isinstance(e, KeyboardInterrupt) else f"request failed: {e}"
            print(f"\n({why}; that message was dropped from the conversation)")


if __name__ == "__main__":
    main()
