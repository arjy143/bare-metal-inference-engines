#!/usr/bin/env python3
"""Line-by-line Python transcription of the Qwen3.5 chat template (from the
official tokenizer_config.json) used to check the C renderer in server.c.
Reads a chat request JSON on stdin, prints the rendered prompt."""
import json, sys

def tojson(x):  # HF's tojson: json.dumps(ensure_ascii=False) with default separators
    return json.dumps(x, ensure_ascii=False)

def render_content(c):
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(it.get("text", "") for it in c if "text" in it)
    return ""

def jstr(v):  # Jinja |string
    if isinstance(v, bool): return "True" if v else "False"
    if v is None: return "None"
    return str(v)

def render(messages, tools, enable_thinking):
    out = ""
    if tools:
        out += "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>"
        for t in tools:
            out += "\n" + tojson(t)
        out += "\n</tools>"
        out += ('\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>')
        if messages[0]["role"] == "system":
            content = render_content(messages[0]["content"]).strip()
            if content:
                out += "\n\n" + content
        out += "<|im_end|>\n"
    else:
        if messages[0]["role"] == "system":
            content = render_content(messages[0]["content"]).strip()
            out += "<|im_start|>system\n" + content + "<|im_end|>\n"
    multi_step_tool, last_query_index = True, len(messages) - 1
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if multi_step_tool and message["role"] == "user":
            content = render_content(message["content"]).strip()
            if not (content.startswith("<tool_response>") and content.endswith("</tool_response>")):
                multi_step_tool = False
                last_query_index = index
    for i, message in enumerate(messages):
        content = render_content(message.get("content")).strip()
        if message["role"] == "system":
            pass
        elif message["role"] == "user":
            out += "<|im_start|>" + message["role"] + "\n" + content + "<|im_end|>" + "\n"
        elif message["role"] == "assistant":
            reasoning_content = ""
            if isinstance(message.get("reasoning_content"), str):
                reasoning_content = message["reasoning_content"]
            else:
                if "</think>" in content:
                    reasoning_content = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                    content = content.split("</think>")[-1].lstrip("\n")
            reasoning_content = reasoning_content.strip()
            if i > last_query_index:
                out += "<|im_start|>" + message["role"] + "\n<think>\n" + reasoning_content + "\n</think>\n\n" + content
            else:
                out += "<|im_start|>" + message["role"] + "\n" + content
            for j, tc in enumerate(message.get("tool_calls") or []):
                if "function" in tc: tc = tc["function"]
                if j == 0:
                    out += ("\n\n<tool_call>\n<function=" if content.strip() else "<tool_call>\n<function=") + tc["name"] + ">\n"
                else:
                    out += "\n<tool_call>\n<function=" + tc["name"] + ">\n"
                args = tc.get("arguments")
                if isinstance(args, str): args = json.loads(args)  # as vLLM does before templating
                for k, v in (args or {}).items():
                    out += "<parameter=" + k + ">\n"
                    out += tojson(v) if isinstance(v, (dict, list)) else jstr(v)
                    out += "\n</parameter>\n"
                out += "</function>\n</tool_call>"
            out += "<|im_end|>\n"
        elif message["role"] == "tool":
            if i > 0 and messages[i - 1]["role"] != "tool":
                out += "<|im_start|>user"
            out += "\n<tool_response>\n" + content + "\n</tool_response>"
            if i + 1 < len(messages) and messages[i + 1]["role"] != "tool":
                out += "<|im_end|>\n"
            elif i + 1 == len(messages):
                out += "<|im_end|>\n"
    out += "<|im_start|>assistant\n"
    out += "<think>\n\n</think>\n\n" if enable_thinking is False else "<think>\n"
    return out

req = json.load(sys.stdin)
think = req.get("chat_template_kwargs", {}).get("enable_thinking", False)
sys.stdout.write(render(req["messages"], req.get("tools"), think))
