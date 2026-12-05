# ==========================================================================
#  LocalMind
#  Author  : Jahidul Islam Zim  (https://github.com/jahidulislamzim)
#  Project : https://github.com/jahidulislamzim/LocalMind
#  Guide   : https://jahidulislamzim.github.io/LocalMind/
#
#  Runs a local Qwen 3.5 model (Ollama) behind an Anthropic-compatible API,
#  so Claude Code and Claude Desktop can use it from Windows, macOS or Linux.
#
#  Run in ONE Google Colab cell. A GPU runtime (T4 or better) is recommended;
#  without a GPU the model runs on the CPU and uses the free system RAM.
#
#  Highlights
#   - Google Drive cache : model, Ollama runtime, cloudflared, API key and the
#                          measured context size are stored once and reused.
#   - Auto device        : GPU when present, otherwise CPU + system RAM.
#   - Memory auto-fit    : picks the largest context window that fits in VRAM
#                          (or in free RAM on CPU), then remembers the result.
#   - Claude Code aware  : client settings make Claude Code compact its own
#                          context before the local window is full.
#   - Cross-platform     : detects the client OS and shell on every request and
#                          fixes Bash / PowerShell syntax for that client.
#   - Shell syntax check : every Bash command is checked with `bash -n`; broken
#                          commands are sent back to the model for correction.
#   - Tool-call repair, auto-nudge, schema checks, path guard, retries.
#   - Clean console      : one live, self-updating line per setup step.
# ==========================================================================
import contextlib
import html
import importlib.util
import io
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import traceback

import requests

# ============================== CONFIG ====================================
PROFILE = "balanced"            # "fast" = qwen3.5:4b (about 2x faster) | "balanced" = qwen3.5:9b
PROFILES = {"fast": "qwen3.5:4b", "balanced": "qwen3.5:9b"}

# Context window. Sizes are tried from largest to smallest; the first one that
# fits 100% in GPU memory is used. The result is saved, so later runs skip the test.
CONTEXT_CANDIDATES = [131072, 98304, 65536, 49152, 32768]
MAX_CONTEXT        = 131072
REFIT_CONTEXT      = False      # True = ignore the saved size and measure again

KV_CACHE_TYPE  = "f16"          # "f16" = fastest | "q8_0" = half the KV memory, larger context
NUM_BATCH      = 1024           # prompt processing batch (2048 = faster prefill, more VRAM)
THINKING       = False          # True = deeper reasoning, much slower
TEMPERATURE    = 0.4            # lower = more reliable tool calls
TOP_P          = 0.9
TOP_K          = 20
MAX_OUT_TOKENS = 16384          # capped at 1/4 of the context window

# CPU fallback - used automatically when no GPU is found. The model then runs in system RAM.
CPU_PROFILE            = "fast"     # model on CPU: "fast" (4B) is about 2x faster than "balanced" (9B); None = keep PROFILE
CPU_CONTEXT_CANDIDATES = [65536, 49152, 32768, 24576]
CPU_KV_CACHE_TYPE      = "q8_0"     # half the KV memory, so a larger context fits in RAM
CPU_NUM_BATCH          = 512
CPU_MAX_OUT_TOKENS     = 8192       # CPU writes about 3-8 tokens/s, so very long replies are capped
CPU_TOOL_DESC_MAX      = 300        # shorter tool descriptions = shorter prompt = faster on CPU
RAM_RESERVE_GB         = 1.5        # RAM kept free for Colab, the gateway and the tunnel

# Google Drive cache
USE_DRIVE      = True
DRIVE_DIR      = "/content/drive/MyDrive/LocalMind"
UPDATE_MODEL   = False          # True = check the Ollama registry for a newer model build
UPDATE_RUNTIME = False          # True = reinstall the latest Ollama and refresh the Drive copy

# Access key. Empty = Colab secret GATEWAY_API_KEY, else the key saved in Drive, else a new key.
API_KEY = ""

# Stable public URL (optional). Leave both empty for a free *.trycloudflare.com URL
# that changes on every run. Values can also come from Colab secrets with the same names.
CF_TUNNEL_TOKEN = ""            # Cloudflare named-tunnel token
PUBLIC_HOSTNAME = ""            # hostname routed to http://localhost:8000, e.g. "claude.example.com"

# Gateway behaviour
TOOL_DESC_MAX    = 800
KEEP_FULL        = ["Write", "Edit", "Read", "MultiEdit"]
DROP_TOOLS       = ["NotebookEdit", "WebFetch", "WebSearch", "SlashCommand", "Skill"]
REPAIR_TOOLCALLS = True
NUDGE_RETRIES    = 2
PATH_GUARD       = True
SHELL_CHECK      = True         # validate Bash commands with `bash -n` before the client runs them
WATCHDOG         = True         # restart Ollama, gateway or tunnel if one of them stops

SYSTEM_HINT = (
    "IMPORTANT: Do not write plans or announce what you will do - start immediately by calling a tool. "
    "To create or modify files you MUST call the Write/Edit tools. "
    "Never print code in chat as a substitute. Never say a file was created unless a tool result confirms it. "
    "Emit exactly one tool call per step in the proper tool-call format. "
    "FILE PATHS: always work inside the current working directory shown in the environment info. "
    "Use relative paths (e.g. index.html, src/app.js) or absolute paths that start with that working directory. "
    "NEVER use paths like /Downloads, /Desktop or /project at the filesystem root."
)
OS_HINTS = {  # chosen per request from the client's environment block and available tools
    "win32": ("The user's computer runs Windows. Create and edit files only with the Write and Edit tools - "
              "never with echo, cat, heredocs (<<EOF), redirects or Set-Content."),
    "win32_bash": ("The Bash tool runs Git Bash on Windows: write POSIX bash only (mkdir -p, &&, export NAME=value) "
                   "and use forward slashes in paths, e.g. C:/Users/name/project. "
                   "Never put PowerShell syntax in a Bash command."),
    "win32_powershell": ("The PowerShell tool runs Windows PowerShell: chain commands with ';', create folders with "
                         "'New-Item -ItemType Directory -Force <path>', read variables with $env:NAME. "
                         "Never put bash syntax in a PowerShell command."),
    "darwin": ("The user's computer runs macOS with zsh and BSD tools (use sed -i '' instead of sed -i). "
               "Prefer the Write and Edit tools for files."),
    "linux": "The user's computer runs Linux with bash. Prefer the Write and Edit tools for files.",
    "default": "Prefer the Write and Edit tools for files and keep shell commands simple and portable.",
    "shell_rules": ("Every shell command must be complete and valid: close all quotes, brackets and blocks "
                    "(if/fi, for/done). Run one short command per call."),
}
FAKE_IDS = ["claude-sonnet-4-5-20250929", "claude-opus-4-1-20250805", "claude-haiku-4-5-20251001"]
# ==========================================================================

MODEL_NAME       = PROFILES[PROFILE]
SERVE_MODEL      = "localmind"          # tuned variant with context, batch and sampling baked in
OLLAMA           = "http://127.0.0.1:11434"
PROXY_PORT       = 8000
LOCAL_MODELS_DIR = "/tmp/ollama_models"
DRIVE_MODELS_DIR = f"{DRIVE_DIR}/models"
DRIVE_BIN_DIR    = f"{DRIVE_DIR}/bin"
RUNTIME_TAR      = f"{DRIVE_BIN_DIR}/ollama-runtime.tar"
SETUP_LOG        = "/tmp/setup.log"
OLLAMA_LOG       = "/tmp/ollama.log"
GATEWAY_LOG      = "/tmp/gateway.log"
UVICORN_LOG      = "/tmp/gateway_uvicorn.log"
TUNNEL_LOG       = "/tmp/cloudflared.log"
CLOUDFLARED_URL  = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"

# Runtime state shared by the setup, the watchdog and the helper functions.
RT = {"drive": False, "state": {}, "key": "", "url": None, "named": False, "hostname": "", "cf_token": "",
      "gpu": None, "device": "gpu", "kv": KV_CACHE_TYPE, "batch": NUM_BATCH, "threads": os.cpu_count() or 2,
      "ctx": None, "max_out": None, "tps": None, "fits": True,
      "backup_model": False, "backup_runtime": False}


# ============================== GATEWAY SOURCE ============================
GATEWAY_SRC = r'''"""Anthropic Messages API gateway for a local Ollama model.

Endpoints : /v1/messages, /v1/messages/count_tokens, /v1/models, /health, /status,
            /connect/{sh|ps1|cmd} (client setup scripts), passthrough to Ollama.
Pipeline  : sanitize -> fit to context -> call Ollama -> repair tool calls ->
            fix shell syntax for the client OS -> validate -> retry with feedback.
"""
import asyncio
import json
import logging
import re
import subprocess
import time
import uuid

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

CFG = json.load(open("/tmp/gateway_config.json"))
API_KEY = CFG["api_key"]
OLLAMA = CFG["ollama_url"]
MODEL = CFG["serve_model"]
IDS = CFG["fake_ids"]
DISPLAY_NAME = CFG["display_name"]
MAX_OUT = CFG["max_out_tokens"]
BUDGET = CFG["prompt_budget"]
THINKING = CFG["thinking"]
REPAIR = CFG["repair_toolcalls"]
NUDGE_RETRIES = CFG["nudge_retries"]
PATH_GUARD = CFG["path_guard"]
SHELL_CHECK = CFG["shell_check"]
TOOL_DESC_MAX = CFG["tool_desc_max"]
DROP_TOOLS = set(CFG["drop_tools"])
KEEP_FULL = set(CFG["keep_full"])
SYSTEM_HINT = CFG["system_hint"]
OS_HINTS = CFG["os_hints"]
CLIENT_ENV = CFG["client_env"]

logging.basicConfig(filename="/tmp/gateway.log", level=logging.INFO,
                    format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("gateway")

STATS = {"started": time.time(), "requests": 0, "tool_repairs": 0, "nudges": 0, "path_fixes": 0,
         "shell_fixes": 0, "syntax_retries": 0, "upstream_errors": 0, "in_tokens": 0, "out_tokens": 0}

app = FastAPI(title="LocalMind Gateway")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

HDRS = {"content-type": "application/json", "anthropic-version": "2023-06-01"}
SSE_HDRS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


# ---------------------------------------------------------------- helpers
def err(status, msg, typ="invalid_request_error"):
    return JSONResponse({"type": "error", "error": {"type": typ, "message": msg}}, status_code=status)


def authorized(req: Request):
    k = req.headers.get("x-api-key", "")
    a = req.headers.get("authorization", "")
    b = a[7:].strip() if a.lower().startswith("bearer ") else ""
    return API_KEY in (k, b)


def sse(ev, data):
    return ("event: " + ev + "\ndata: " + json.dumps(data, ensure_ascii=False) + "\n\n").encode()


def est(p):
    """Conservative token estimate (characters / 3)."""
    return len(json.dumps(p, ensure_ascii=False)) // 3


def model_obj(i):
    return {"type": "model", "id": i, "display_name": DISPLAY_NAME, "created_at": "2026-03-01T00:00:00Z"}


# ---------------------------------------------------------------- prompt shaping
def strip_cache(o):
    if isinstance(o, dict):
        return {k: strip_cache(v) for k, v in o.items() if k != "cache_control"}
    if isinstance(o, list):
        return [strip_cache(x) for x in o]
    return o


def clip(s, n):
    return s if len(s) <= n else s[: n // 2] + "\n...[truncated]...\n" + s[-n // 2:]


def shrink_results(msgs, limit):
    for m in msgs:
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for b in c:
            if not isinstance(b, dict) or b.get("type") != "tool_result":
                continue
            cc = b.get("content")
            if isinstance(cc, str):
                b["content"] = clip(cc, limit)
            elif isinstance(cc, list):
                for x in cc:
                    if isinstance(x, dict) and x.get("type") == "text":
                        x["text"] = clip(x.get("text", ""), limit)


def valid_start(m):
    if m.get("role") != "user":
        return False
    c = m.get("content")
    return not (isinstance(c, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in c))


def fit(p):
    """Keep the prompt inside the context window. Deterministic, so Ollama's prefix cache stays valid."""
    if DROP_TOOLS and p.get("tools"):
        p["tools"] = [t for t in p["tools"] if t.get("name") not in DROP_TOOLS]
        if not p["tools"]:
            p.pop("tools", None)
    before = est(p)
    if TOOL_DESC_MAX:
        for t in p.get("tools") or []:
            d = t.get("description")
            if t.get("name") not in KEEP_FULL and isinstance(d, str) and len(d) > TOOL_DESC_MAX:
                t["description"] = d[:TOOL_DESC_MAX]
    msgs = p.get("messages", [])
    shrink_results(msgs, 12000)
    for limit in (4000, 1500):
        if est(p) <= BUDGET:
            break
        shrink_results(msgs, limit)
    dropped = 0
    target = BUDGET if est(p) <= BUDGET else int(BUDGET * 0.7)
    while est(p) > target and len(msgs) > 1:
        msgs.pop(0)
        dropped += 1
        while len(msgs) > 1 and not valid_start(msgs[0]):
            msgs.pop(0)
            dropped += 1
    log.info("fit est %s -> %s budget %s dropped %s", before, est(p), BUDGET, dropped)
    return p


# ---------------------------------------------------------------- client environment
def text_of(v):
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        return " ".join(b.get("text", "") for b in v if isinstance(b, dict) and isinstance(b.get("text"), str))
    return ""


def find_env(body):
    """Detect the client's working directory, OS and shell from Claude Code's environment block."""
    text = text_of(body.get("system"))
    for m in (body.get("messages") or [])[:2]:
        if isinstance(m, dict):
            text += "\n" + text_of(m.get("content"))

    def grab(label):
        m = re.search(label + r":[ \t]*([^\n<]+)", text)
        return m.group(1).strip() if m else ""

    cwd = grab("Working directory") or None
    plat = (grab("Platform").split() or [""])[0].lower()
    shell = grab("Shell").lower() or None
    osv = grab("OS Version").lower()
    drive_path = bool(cwd and re.match(r"^[A-Za-z]:[\\/]", cwd))
    if plat.startswith("win") or drive_path or "windows" in osv or "mingw" in osv:
        plat = "win32"
    elif not plat:
        if "darwin" in osv or (cwd or "").startswith("/Users/"):
            plat = "darwin"
        elif "linux" in osv or (cwd or "").startswith("/home/"):
            plat = "linux"
    return {"cwd": cwd, "plat": plat or None, "shell": shell, "win": plat == "win32"}


def build_hint(env, tool_names):
    names = {n.lower() for n in tool_names}
    plat = env.get("plat") or "default"
    parts = [SYSTEM_HINT]
    if plat == "win32":
        parts.append(OS_HINTS.get("win32", ""))
        if "bash" in names:
            parts.append(OS_HINTS.get("win32_bash", ""))
        if "powershell" in names:
            parts.append(OS_HINTS.get("win32_powershell", ""))
    else:
        parts.append(OS_HINTS.get(plat, OS_HINTS.get("default", "")))
    parts.append(OS_HINTS.get("shell_rules", ""))
    return " ".join(p for p in parts if p).strip()


def add_hint(sysv, hint):
    if not hint:
        return sysv
    if isinstance(sysv, str):
        return sysv + "\n\n" + hint
    if isinstance(sysv, list):
        return sysv + [{"type": "text", "text": hint}]
    return hint


DROP_FIELDS = {"context_management", "container", "mcp_servers", "output_config",
               "service_tier", "metadata", "speed", "betas"}


def sanitize(p, env):
    p = strip_cache(p)
    for k in DROP_FIELDS:
        p.pop(k, None)
    p["model"] = MODEL
    if isinstance(p.get("max_tokens"), int):
        p["max_tokens"] = min(p["max_tokens"], MAX_OUT)
    p["thinking"] = {"type": "enabled", "budget_tokens": 4096} if THINKING else {"type": "disabled"}
    if p.get("tools"):
        names = [t.get("name", "") for t in p["tools"] if isinstance(t, dict) and t.get("name") not in DROP_TOOLS]
        p["system"] = add_hint(p.get("system"), build_hint(env, names))
    return fit(p)


# ---------------------------------------------------------------- tool-call repair
CALL_RE = re.compile(
    r"(?:<tool_call>\s*)?(?:<function=([^>\s]+)>(.*?)(?:</function>|(?=<tool_call>)|\Z)|(\{.*?\})\s*(?=</tool_call>))\s*(?:</tool_call>)?",
    re.S)
PARAM_RE = re.compile(
    r"<parameter=([^>\s]+)>(.*?)(?=</parameter>|<parameter=|</function>|</tool_call>|\Z)", re.S)


def coerce(v, typ):
    if typ in ("integer", "number", "boolean", "array", "object"):
        try:
            return json.loads(v.strip())
        except Exception:
            return v.strip()
    return v


def parse_calls(text, schemas, names, truncated):
    calls, out, pos = [], [], 0
    for m in CALL_RE.finditer(text):
        name, args = None, None
        if m.group(1):
            if truncated and "</function>" not in m.group(0):
                continue  # never execute a half-written call
            name = m.group(1).strip()
            props = schemas.get(names.get(name.lower(), ""), {})
            args = {}
            for k, v in PARAM_RE.findall(m.group(2)):
                k = k.strip()
                v = re.sub(r"^\n", "", v)
                v = re.sub(r"\n$", "", v)
                args[k] = coerce(v, (props.get(k) or {}).get("type"))
        else:
            try:
                j = json.loads(m.group(3))
                name = j.get("name")
                args = j.get("arguments") or j.get("input") or j.get("parameters") or {}
                if isinstance(args, str):
                    args = json.loads(args)
            except Exception:
                continue
        real = names.get((name or "").lower())
        if not real or not isinstance(args, dict):
            continue
        calls.append((real, args))
        out.append(text[pos:m.start()])
        pos = m.end()
    return ("".join(out) + text[pos:]).strip(), calls


def raw_json_call(text, names):
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", t).strip()
    if not (t.startswith("{") and t.endswith("}")):
        return None
    try:
        j = json.loads(t)
        real = names.get(str(j.get("name", "")).lower())
        args = j.get("arguments") or j.get("input") or j.get("parameters")
        if isinstance(args, str):
            args = json.loads(args)
        if real and isinstance(args, dict):
            return (real, args)
    except Exception:
        pass
    return None


def repair(msg, tools):
    schemas = {t["name"]: (t.get("input_schema") or {}).get("properties", {})
               for t in (tools or []) if isinstance(t, dict) and t.get("name")}
    names = {k.lower(): k for k in schemas}
    if not schemas:
        return msg, 0
    truncated = msg.get("stop_reason") == "max_tokens"
    new, n = [], 0
    for b in msg.get("content", []):
        if b.get("type") == "text":
            text = b.get("text", "")
            rc = raw_json_call(text, names)
            left, calls = ("", [rc]) if rc else parse_calls(text, schemas, names, truncated)
            if calls:
                if left:
                    new.append({"type": "text", "text": left})
                for name, args in calls:
                    new.append({"type": "tool_use", "id": "toolu_" + uuid.uuid4().hex[:24],
                                "name": name, "input": args})
                    n += 1
                continue
        new.append(b)
    msg["content"] = new
    if n:
        msg["stop_reason"] = "tool_use"
        STATS["tool_repairs"] += n
    return msg, n


# ---------------------------------------------------------------- shell syntax (Bash / PowerShell)
PS_MKDIR_RE = re.compile(r"\bmkdir\s+-Force\b", re.I)
PS_NEW_DIR_RE = re.compile(r"\bNew-Item((?:\s+-(?:ItemType\s+Directory|Force|Path))+)\s+", re.I)
BASH_MKDIR_RE = re.compile(r"\bmkdir\s+-p\b")
WIN_QUOTED_PATH_RE = re.compile(r"([\"'])([A-Za-z]):\\([^\"']*)\1")
WIN_BARE_PATH_RE = re.compile(r"(?<![\w/\\\"'])([A-Za-z]):\\([^\s\"'|;&<>()]*)")
WIN_FILE_RE = re.compile(r"<<-?\s*['\"]?\w+|\bcat\s+[^|\n]*>\s*\S|\bSet-Content\b|\bOut-File\b|\bAdd-Content\b", re.I)


def replace_outside_quotes(s, old, new):
    out, quote, i = [], None, 0
    while i < len(s):
        c = s[i]
        if quote:
            out.append(c)
            if c == quote:
                quote = None
            i += 1
        elif c in "\"'":
            quote = c
            out.append(c)
            i += 1
        elif s.startswith(old, i):
            out.append(new)
            i += len(old)
        else:
            out.append(c)
            i += 1
    return "".join(out)


def fix_bash(cmd, env):
    """Normalise a Bash command: CRLF line endings, PowerShell habits, Windows backslash paths."""
    new = cmd.replace("\r\n", "\n").replace("\r", "\n")
    new = PS_MKDIR_RE.sub("mkdir -p", new)
    new = PS_NEW_DIR_RE.sub(lambda m: "mkdir -p " if "directory" in m.group(1).lower() else m.group(0), new)
    if env.get("win"):
        new = WIN_QUOTED_PATH_RE.sub(lambda m: m.group(1) + m.group(2) + ":/" + m.group(3).replace("\\", "/") + m.group(1), new)
        new = WIN_BARE_PATH_RE.sub(lambda m: m.group(1) + ":/" + m.group(2).replace("\\", "/"), new)
    return new


def fix_powershell(cmd):
    """Windows PowerShell 5.1 has no '&&' and no 'mkdir -p'."""
    new = replace_outside_quotes(cmd, "&&", ";")
    return BASH_MKDIR_RE.sub("mkdir -Force", new)


def bash_syntax_error(cmd):
    """Return bash's parse error for a command, or None. `bash -n` parses without executing anything."""
    try:
        r = subprocess.run(["bash", "-O", "extglob", "-n", "-c", cmd], capture_output=True, text=True, timeout=3)
    except Exception:
        return None
    if r.returncode == 0:
        return None
    lines = [re.sub(r"^bash: (?:-c: )?", "", ln).strip() for ln in (r.stderr or "").splitlines() if ln.strip()]
    return " | ".join(lines)[:300] or "syntax error"


# ---------------------------------------------------------------- path guard (Windows / macOS / Linux)
SYSTEM_ROOTS = {"bin", "boot", "dev", "etc", "home", "lib", "lib64", "mnt", "opt", "proc", "root", "run",
                "sbin", "srv", "sys", "tmp", "usr", "var", "Users", "Volumes", "Applications", "Library",
                "System", "private", "snap", "media", "content", "workspace", "app", "c", "d"}
WIN_ROOTS = {"Windows", "Users", "Program Files", "Program Files (x86)", "ProgramData", "Temp"}
PATH_KEYS = ("file_path", "path", "notebook_path")
SHELL_PATH_RE = re.compile(
    r"(?<![\w.\-/\\])(mkdir(?:\s+-(?:p|Force))?|md|cd|touch|Set-Location|sl)\s+([\"']?)(/[^\s;&|\"']+)")


def guard_path(val, env):
    """Rewrite root-level fantasy paths (/Downloads/x) into the working directory."""
    cwd = env.get("cwd")
    if not (isinstance(val, str) and cwd):
        return val
    if not env.get("win") and not cwd.startswith("/"):
        return val
    base = cwd.replace("\\", "/").rstrip("/")
    v = val.replace("\\", "/") if env.get("win") else val
    if not v.startswith("/"):
        return val  # relative or drive-absolute: leave alone
    if v == base or v.startswith(base + "/"):
        return val
    parts = v.split("/")
    top = parts[1] if len(parts) > 1 else ""
    if top == "" or top in SYSTEM_ROOTS:
        return val
    if env.get("win") and (top in WIN_ROOTS or len(top) == 1):  # Git Bash drive form: /c/Users/...
        return val
    return base + v


def fix_calls(msg, env):
    for b in msg.get("content", []):
        if b.get("type") != "tool_use":
            continue
        inp = b.get("input") or {}
        if PATH_GUARD and env.get("cwd"):
            for k in PATH_KEYS:
                if isinstance(inp.get(k), str):
                    new = guard_path(inp[k], env)
                    if new != inp[k]:
                        log.info("path_guard %s -> %s", inp[k], new)
                        inp[k] = new
                        STATS["path_fixes"] += 1
        cmd = inp.get("command")
        if not isinstance(cmd, str):
            continue
        name = b["name"].lower()
        fixed = fix_bash(cmd, env) if name == "bash" else fix_powershell(cmd) if name == "powershell" else cmd

        def fix(m):
            new = guard_path(m.group(3), env) if PATH_GUARD else m.group(3)
            if new != m.group(3):
                STATS["path_fixes"] += 1
                log.info("path_guard cmd %s -> %s", m.group(3), new)
            if " " in new and not m.group(2):
                new = '"' + new + '"'  # unquoted path with spaces, e.g. C:/Users/me/My Project
            return m.group(1) + " " + m.group(2) + new

        fixed = SHELL_PATH_RE.sub(fix, fixed)
        if fixed != cmd:
            STATS["shell_fixes"] += 1
            log.info("shell_fix %r -> %r", cmd[:200], fixed[:200])
            inp["command"] = fixed


def check_calls(msg, tools, env):
    """Return (tool_use_id, feedback) for the first call that should be corrected, else None."""
    req = {t["name"]: (t.get("input_schema") or {}).get("required", [])
           for t in (tools or []) if isinstance(t, dict) and t.get("name")}
    for b in msg.get("content", []):
        if b.get("type") != "tool_use":
            continue
        name, inp = b["name"], b.get("input") or {}
        missing = [k for k in req.get(name, []) if k not in inp]
        if missing:
            return b["id"], ("Your %s call is missing required parameter(s): %s. "
                             "Call %s again with all required parameters." % (name, ", ".join(missing), name))
        cmd = inp.get("command")
        if not isinstance(cmd, str):
            continue
        low = name.lower()
        if env.get("win") and low in ("bash", "powershell") and WIN_FILE_RE.search(cmd):
            return b["id"], ("On Windows, do not create or edit files with heredocs, redirects or Set-Content. "
                             "Use the Write tool with file_path and content instead.")
        if SHELL_CHECK and low == "bash":
            problem = bash_syntax_error(cmd)
            if problem:
                STATS["syntax_retries"] += 1
                log.info("bash syntax error: %s", problem)
                return b["id"], ("Bash rejected this command: %s. Send one corrected, complete command "
                                 "(close every quote and block). Create files with the Write tool, not the shell."
                                 % problem)
    return None


# ---------------------------------------------------------------- upstream calls
INTENT_RE = re.compile(r"\b(I'll|I will|Let me|Let's|I am going to|I'm going to|Now I'll|First, I'll|I need to)\b(?!\s+know)", re.I)
NUDGE = ("Do it now. Call the appropriate tool (Write, Edit or Bash) immediately with the full content. "
         "Do not describe or plan - output only the tool call.")


def msg_text(msg):
    return " ".join(b.get("text", "") for b in msg.get("content", []) if b.get("type") == "text").strip()


def needs_nudge(msg):
    if msg.get("stop_reason") not in ("end_turn", None):
        return False
    if any(b.get("type") == "tool_use" for b in msg.get("content", [])):
        return False
    t = msg_text(msg)
    return bool(t) and len(t) < 4000 and bool(INTENT_RE.search(t)) and not t.endswith("?")


async def post(client, payload):
    last = None
    for attempt in range(3):
        try:
            r = await client.post(f"{OLLAMA}/v1/messages", headers=HDRS, json=payload)
            if r.status_code < 500:
                return r
            last = r
        except httpx.HTTPError as e:
            last = e
        STATS["upstream_errors"] += 1
        log.warning("upstream attempt %s failed: %s", attempt + 1, getattr(last, "status_code", repr(last)))
        await asyncio.sleep(1 + attempt * 2)
    if isinstance(last, httpx.Response):
        return last
    raise last


async def call_repair(client, p2, tools, env):
    r = await post(client, p2)
    if r.status_code != 200:
        return r, None, 0
    msg, n = repair(r.json(), tools)
    fix_calls(msg, env)
    tries = 0
    while tries < NUDGE_RETRIES:
        bad = check_calls(msg, tools, env)
        if bad:
            bad_id, feedback = bad
            blocks = [b for b in msg["content"] if b.get("type") in ("text", "tool_use")]
            results = [{"type": "tool_result", "tool_use_id": b["id"], "is_error": True,
                        "content": feedback if b["id"] == bad_id else "Not executed. Fix the rejected call first."}
                       for b in blocks if b.get("type") == "tool_use"]
            follow = [{"role": "assistant", "content": blocks}, {"role": "user", "content": results}]
        elif needs_nudge(msg):
            follow = [{"role": "assistant", "content": msg_text(msg) or "Calling tool."},
                      {"role": "user", "content": NUDGE}]
        else:
            break
        tries += 1
        STATS["nudges"] += 1
        p3 = dict(p2)
        p3["messages"] = list(p2["messages"]) + follow
        r = await post(client, p3)
        if r.status_code != 200:
            return r, None, 0
        msg, n2 = repair(r.json(), tools)
        fix_calls(msg, env)
        n += n2
        log.info("retry %s -> %s", tries, [b.get("type") for b in msg["content"]])
    u = msg.get("usage") or {}
    STATS["in_tokens"] += u.get("input_tokens", 0)
    STATS["out_tokens"] += u.get("output_tokens", 0)
    return r, msg, n


# ---------------------------------------------------------------- endpoints
@app.get("/health")
async def health():
    return {"ok": True, "model": MODEL}


@app.get("/status")
async def status(req: Request):
    if not authorized(req):
        return err(401, "Invalid API key", "authentication_error")
    d = dict(STATS)
    d["uptime_s"] = int(time.time() - STATS["started"])
    d["model"] = MODEL
    return d


@app.get("/connect/{shell}")
async def connect(shell: str, req: Request):
    """Client setup script: sets Claude Code's environment variables in the current shell."""
    if req.query_params.get("key") != API_KEY and not authorized(req):
        return PlainTextResponse("echo Invalid gateway key\n", status_code=401)
    host = req.headers.get("x-forwarded-host") or req.headers.get("host", "")
    proto = req.headers.get("x-forwarded-proto") or ("http" if host.startswith(("127.", "localhost")) else "https")
    env = {"ANTHROPIC_BASE_URL": proto + "://" + host, "ANTHROPIC_AUTH_TOKEN": API_KEY}
    env.update(CLIENT_ENV)
    note = "Claude Code now uses LocalMind: " + env["ANTHROPIC_BASE_URL"]
    if shell == "sh":
        body = "".join("export %s='%s'\n" % kv for kv in env.items()) + "echo '%s'\n" % note
    elif shell == "ps1":
        body = "".join('$env:%s = "%s"\n' % kv for kv in env.items()) + 'Write-Host "%s" -ForegroundColor Green\n' % note
    elif shell == "cmd":
        body = "@echo off\r\n" + "".join('set "%s=%s"\r\n' % kv for kv in env.items()) + "echo %s\r\n" % note
    else:
        return PlainTextResponse("Unknown shell. Use sh, ps1 or cmd.\n", status_code=404)
    return PlainTextResponse(body)


@app.get("/v1/models")
async def list_models(req: Request):
    if not authorized(req):
        return err(401, "Invalid API key", "authentication_error")
    return {"data": [model_obj(i) for i in IDS], "has_more": False, "first_id": IDS[0], "last_id": IDS[-1]}


@app.get("/v1/models/{mid}")
async def get_model(mid: str, req: Request):
    if not authorized(req):
        return err(401, "Invalid API key", "authentication_error")
    return model_obj(mid)


@app.post("/v1/messages/count_tokens")
async def count_tokens(req: Request):
    if not authorized(req):
        return err(401, "Invalid API key", "authentication_error")
    try:
        body = await req.json()
    except Exception:
        return err(400, "Invalid JSON")
    text = json.dumps([body.get("system", ""), body.get("messages", []), body.get("tools", [])])
    return {"input_tokens": max(1, len(text) // 3)}


@app.post("/v1/messages")
async def messages(req: Request):
    if not authorized(req):
        return err(401, "Invalid API key", "authentication_error")
    rid = "req_" + uuid.uuid4().hex[:12]
    try:
        body = await req.json()
        orig = body.get("model", MODEL)
        env = find_env(body)
        p = sanitize(body, env)
    except Exception:
        return err(400, "Invalid JSON body")
    STATS["requests"] += 1
    stream = bool(p.get("stream"))
    tools = p.get("tools") or []
    log.info("%s stream=%s msgs=%s tools=%s est=%s plat=%s cwd=%s", rid, stream, len(p.get("messages", [])),
             len(tools), est(p), env["plat"], env["cwd"])

    if REPAIR and tools:
        p2 = dict(p)
        p2["stream"] = False

        if not stream:
            try:
                async with httpx.AsyncClient(timeout=None) as c:
                    r, msg, n = await call_repair(c, p2, tools, env)
            except Exception as e:
                return err(502, "Upstream failure: %s" % e, "api_error")
            if r.status_code != 200:
                log.info("%s ERR %s %s", rid, r.status_code, r.text[:300])
                return Response(r.content, status_code=r.status_code, media_type="application/json")
            log.info("%s ok repaired=%s stop=%s", rid, n, msg.get("stop_reason"))
            return JSONResponse(msg, headers={"request-id": rid})

        async def gen_repair():
            mid = "msg_" + uuid.uuid4().hex[:24]
            yield sse("message_start", {"type": "message_start", "message": {
                "id": mid, "type": "message", "role": "assistant", "model": orig, "content": [],
                "stop_reason": None, "stop_sequence": None,
                "usage": {"input_tokens": est(p), "output_tokens": 0}}})
            client = httpx.AsyncClient(timeout=None)
            try:
                task = asyncio.create_task(call_repair(client, p2, tools, env))
                while not task.done():
                    await asyncio.wait({task}, timeout=8)
                    if not task.done():
                        yield sse("ping", {"type": "ping"})
                r, msg, n = task.result()
                if r.status_code != 200:
                    log.info("%s ERR %s %s", rid, r.status_code, r.text[:300])
                    yield sse("error", {"type": "error", "error": {"type": "api_error", "message": r.text[:500]}})
                    return
                log.info("%s ok blocks=%s repaired=%s stop=%s", rid,
                         [b.get("type") for b in msg["content"]], n, msg.get("stop_reason"))
                for i, b in enumerate(msg["content"]):
                    t = b.get("type")
                    if t == "text":
                        yield sse("content_block_start", {"type": "content_block_start", "index": i,
                                                          "content_block": {"type": "text", "text": ""}})
                        yield sse("content_block_delta", {"type": "content_block_delta", "index": i,
                                                          "delta": {"type": "text_delta", "text": b.get("text", "")}})
                    elif t == "tool_use":
                        yield sse("content_block_start", {"type": "content_block_start", "index": i,
                                                          "content_block": {"type": "tool_use", "id": b["id"],
                                                                            "name": b["name"], "input": {}}})
                        yield sse("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {
                            "type": "input_json_delta", "partial_json": json.dumps(b.get("input", {}), ensure_ascii=False)}})
                    elif t == "thinking":
                        yield sse("content_block_start", {"type": "content_block_start", "index": i,
                                                          "content_block": {"type": "thinking", "thinking": ""}})
                        yield sse("content_block_delta", {"type": "content_block_delta", "index": i,
                                                          "delta": {"type": "thinking_delta", "thinking": b.get("thinking", "")}})
                        yield sse("content_block_delta", {"type": "content_block_delta", "index": i,
                                                          "delta": {"type": "signature_delta", "signature": b.get("signature", "")}})
                    else:
                        continue
                    yield sse("content_block_stop", {"type": "content_block_stop", "index": i})
                u = msg.get("usage") or {}
                yield sse("message_delta", {"type": "message_delta",
                                            "delta": {"stop_reason": msg.get("stop_reason") or "end_turn", "stop_sequence": None},
                                            "usage": {"input_tokens": u.get("input_tokens", 0),
                                                      "output_tokens": u.get("output_tokens", 0)}})
                yield sse("message_stop", {"type": "message_stop"})
            except Exception as e:
                log.exception("%s stream failure", rid)
                yield sse("error", {"type": "error", "error": {"type": "api_error", "message": str(e)}})
            finally:
                await client.aclose()

        return StreamingResponse(gen_repair(), media_type="text/event-stream",
                                 headers=dict(SSE_HDRS, **{"request-id": rid}))

    # No tools: plain passthrough.
    if not stream:
        try:
            async with httpx.AsyncClient(timeout=None) as c:
                r = await post(c, p)
        except Exception as e:
            return err(502, "Upstream failure: %s" % e, "api_error")
        return Response(r.content, status_code=r.status_code, media_type="application/json")

    async def gen():
        client = httpx.AsyncClient(timeout=None)
        try:
            task = asyncio.create_task(client.send(
                client.build_request("POST", f"{OLLAMA}/v1/messages", headers=HDRS, json=p), stream=True))
            while not task.done():
                await asyncio.wait({task}, timeout=8)
                if not task.done():
                    yield sse("ping", {"type": "ping"})
            r = task.result()
            if r.status_code != 200:
                b = (await r.aread()).decode()[:500]
                yield sse("error", {"type": "error", "error": {"type": "api_error", "message": b}})
                await r.aclose()
                return
            async for chunk in r.aiter_bytes():
                yield chunk
            await r.aclose()
        except Exception as e:
            log.exception("%s passthrough failure", rid)
            yield sse("error", {"type": "error", "error": {"type": "api_error", "message": str(e)}})
        finally:
            await client.aclose()

    return StreamingResponse(gen(), media_type="text/event-stream", headers=SSE_HDRS)


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
async def passthrough(path: str, req: Request):
    if not authorized(req):
        return err(401, "Invalid API key", "authentication_error")
    body = await req.body()
    if body and req.method == "POST" and path.startswith("v1/"):
        try:
            j = json.loads(body)
            j["model"] = MODEL
            body = json.dumps(j).encode()
        except Exception:
            pass
    hdrs = {k: v for k, v in req.headers.items() if k.lower() in ("content-type", "accept", "anthropic-version")}
    try:
        async with httpx.AsyncClient(timeout=None) as c:
            r = await c.request(req.method, f"{OLLAMA}/{path}", headers=hdrs, params=req.query_params, content=body)
    except httpx.HTTPError as e:
        return err(502, "Ollama unreachable: %s" % e, "api_error")
    return Response(r.content, status_code=r.status_code,
                    media_type=r.headers.get("content-type", "application/json"))
'''


# ============================== CONSOLE ===================================
try:
    from IPython import get_ipython
    from IPython.display import HTML, display
    _RICH = get_ipython() is not None
except Exception:
    _RICH = False

C_OK, C_RUN, C_WARN, C_ERR, C_DIM = "#16a34a", "#2563eb", "#d97706", "#dc2626", "#8b8b8b"
_MONO = ("margin:0;padding:0;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;"
         "font-size:13px;line-height:1.6;white-space:pre")


def _esc(s):
    return html.escape(str(s), quote=False)


def _clip(s, n):
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


class SetupError(Exception):
    """A setup step failed. `details` holds log lines that explain why."""

    def __init__(self, message, details=""):
        super().__init__(message)
        self.message, self.details = message, details


class Line:
    """One console line that is rewritten in place (Colab / Jupyter), or printed once elsewhere."""

    def __init__(self, markup, text):
        self._handle = display(HTML(markup), display_id=True) if _RICH else None

    def set(self, markup, text, final=False):
        if self._handle is not None:
            self._handle.update(HTML(markup))
        elif final:
            print(text, flush=True)


class Step:
    """A setup step shown as a single live line: spinner, title, detail and elapsed time."""

    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    ICONS = {"ok": ("✔", C_OK), "warn": ("▲", C_WARN), "fail": ("✖", C_ERR)}

    def __init__(self, console, title, tag=None):
        if tag is None:
            console.index += 1
            tag = f"[{console.index}/{console.total}]"
        self.tag, self.title, self.detail = tag, title, ""
        self.state, self.frame = "run", 0
        self.t0, self.t1 = time.time(), None
        self._lock, self._stop = threading.Lock(), threading.Event()
        self.line = Line(*self._render())
        threading.Thread(target=self._spin, daemon=True).start()

    def _render(self):
        if self.state == "run":
            icon, color = self.FRAMES[self.frame % len(self.FRAMES)], C_RUN
        else:
            icon, color = self.ICONS[self.state]
        elapsed = f"{(self.t1 or time.time()) - self.t0:6.1f}s"
        title = self.title.ljust(16)
        detail = _clip(self.detail, 66).ljust(66)
        markup = (f'<pre style="{_MONO}"><span style="color:{color};font-weight:700">{icon}</span> '
                  f'<span style="color:{C_DIM}">{_esc(self.tag.ljust(5))}</span> <b>{_esc(title)}</b> {_esc(detail)} '
                  f'<span style="color:{C_DIM}">{elapsed}</span></pre>')
        return markup, f"{icon} {self.tag.ljust(5)} {title} {detail} {elapsed}"

    def _draw(self, final=False):
        with self._lock:
            self.line.set(*self._render(), final=final)

    def _spin(self):
        while not self._stop.wait(0.25):
            self.frame += 1
            self._draw()

    def update(self, detail):
        self.detail = str(detail)

    def _finish(self, state, detail):
        if self.state != "run":
            return
        if detail is not None:
            self.detail = str(detail)
        self.state, self.t1 = state, time.time()
        self._stop.set()
        self._draw(final=True)

    def ok(self, detail=None):
        self._finish("ok", detail)

    def warn(self, detail=None):
        self._finish("warn", detail)

    def fail(self, detail=None):
        self._finish("fail", detail)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type:
            msg = getattr(exc, "message", None) or str(exc) or exc_type.__name__
            self.fail(msg.splitlines()[0])
        else:
            self._finish("ok", None)
        return False


class Console:
    def __init__(self, total):
        self.total, self.index = total, 0

    def step(self, title, tag=None):
        return Step(self, title, tag)

    def header(self, title, subtitle):
        if _RICH:
            display(HTML(f'<div style="{_MONO};white-space:normal;margin:2px 0 8px">'
                         f'<b style="font-size:15px">{_esc(title)}</b>'
                         f'<span style="color:{C_DIM}"> &nbsp;·&nbsp; {_esc(subtitle)}</span></div>'))
        else:
            print(f"{title}  ·  {subtitle}\n" + "-" * 72, flush=True)

    def event(self, msg, level="info"):
        color = {"info": C_RUN, "ok": C_OK, "warn": C_WARN, "err": C_ERR}.get(level, C_DIM)
        stamp = time.strftime("%H:%M:%S")
        if _RICH:
            display(HTML(f'<pre style="{_MONO}"><span style="color:{C_DIM}">{stamp}</span> '
                         f'<span style="color:{color};font-weight:700">●</span> {_esc(msg)}</pre>'))
        else:
            print(f"{stamp} * {msg}", flush=True)

    def panel(self, title, message, details="", color=C_ERR):
        if _RICH:
            body = f'<div style="margin:4px 0">{_esc(message)}</div>'
            if details:
                body += (f'<pre style="{_MONO};white-space:pre-wrap;background:rgba(127,127,127,.12);'
                         f'border-radius:6px;padding:8px 10px;margin-top:6px">{_esc(details.strip())}</pre>')
            display(HTML(f'<div style="font-family:ui-monospace,Menlo,Consolas,monospace;font-size:13px;'
                         f'border-left:4px solid {color};padding:8px 12px;margin:10px 0">'
                         f'<b style="color:{color}">{_esc(title)}</b>{body}</div>'))
        else:
            print(f"\n== {title} ==\n{message}\n{details}", flush=True)


CON = Console(total=9)


# ============================== UTILITIES =================================
def sh(cmd, timeout=None):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)


def fmt_bytes(n):
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024


def version_tuple(v):
    nums = [int(x) for x in re.findall(r"\d+", v or "")[:3]]
    return tuple(nums + [0] * (3 - len(nums)))


def log_tail(path, n=15):
    try:
        with open(path, errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return ""


def _last_section(path, size=4000):
    """Tail of the log, limited to output of the most recent command."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - size))
            text = f.read().decode(errors="replace")
    except OSError:
        return ""
    return text.rsplit("\n$ ", 1)[-1]


def dir_size(path):
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def run_logged(cmd, step=None, label="", probe=None):
    """Run a shell command quietly (output goes to the setup log) and show live progress on the step line."""
    with open(SETUP_LOG, "ab") as f:
        f.write(f"\n$ {cmd}\n".encode())
        p = subprocess.Popen(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT)
    while p.poll() is None:
        if step is not None:
            if probe is not None:
                step.update(probe())
            else:
                pct = re.findall(r"(\d{1,3}(?:\.\d+)?)%", _last_section(SETUP_LOG))
                step.update(f"{label} {min(100.0, float(pct[-1])):.0f}%" if pct else label)
        time.sleep(0.4)
    if p.returncode != 0:
        raise SetupError(f"{label or 'command'} failed (exit code {p.returncode})", _last_section(SETUP_LOG)[-2500:])


def colab_secret(name):
    try:
        from google.colab import userdata
        return userdata.get(name) or ""
    except Exception:
        return ""


def gpu_info():
    r = sh("nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits")
    if r.returncode != 0 or not r.stdout.strip():
        return None
    name, total, used = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
    return name, int(float(total)), int(float(used))


def ram_info():
    """System RAM in MiB: (total, available)."""
    info = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k] = int(v.split()[0]) // 1024
    except OSError:
        return 0, 0
    return info.get("MemTotal", 0), info.get("MemAvailable", 0)


def device_summary():
    """One line describing where the model runs and how much memory it uses."""
    if RT["device"] == "gpu":
        g = gpu_info() or (RT["gpu"][0], RT["gpu"][1], 0)
        return f"{g[0]} · {g[2] / 1024:.1f} / {g[1] / 1024:.1f} GB VRAM in use"
    total, avail = ram_info()
    return f"CPU · {RT['threads']} threads · {(total - avail) / 1024:.1f} / {total / 1024:.1f} GB RAM in use"


# ============================== STATE (Drive) =============================
def state_path():
    return f"{DRIVE_DIR}/state.json" if RT["drive"] else "/content/localmind_state.json"


def load_state():
    try:
        with open(state_path()) as f:
            st = json.load(f)
    except (OSError, ValueError):
        st = {}
    st.setdefault("fit", {})
    return st


def save_state():
    path = state_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(RT["state"], f, indent=2)
    os.replace(path + ".tmp", path)


def mount_drive():
    if os.path.isdir("/content/drive/MyDrive"):
        return True
    try:
        from google.colab import drive
        with contextlib.redirect_stdout(io.StringIO()):
            drive.mount("/content/drive")
        return os.path.isdir("/content/drive/MyDrive")
    except Exception:
        return False


# ============================== MODEL FILES ===============================
def manifest_rel(model):
    name, _, tag = model.partition(":")
    ns, repo = name.split("/", 1) if "/" in name else ("library", name)
    return os.path.join("manifests", "registry.ollama.ai", ns, repo, tag or "latest")


def model_files(root, model):
    """Relative paths of one model's blobs and manifest (manifest last), or None if not present."""
    mrel = manifest_rel(model)
    try:
        with open(os.path.join(root, mrel)) as f:
            m = json.load(f)
    except (OSError, ValueError):
        return None
    digests = [m["config"]["digest"]] + [layer["digest"] for layer in m.get("layers", [])]
    blobs = [os.path.join("blobs", d.replace(":", "-")) for d in digests]
    if not all(os.path.exists(os.path.join(root, b)) for b in blobs):
        return None
    return blobs + [mrel]


def copy_files(src_root, dst_root, rels, step, label):
    """Copy files that are missing or differ in size, with byte-level progress on the step line."""
    todo = []
    for rel in rels:
        s, d = os.path.join(src_root, rel), os.path.join(dst_root, rel)
        if not (os.path.exists(d) and os.path.getsize(d) == os.path.getsize(s)):
            todo.append((s, d, os.path.getsize(s)))
    total, done, t0 = sum(x[2] for x in todo) or 1, 0, time.time()
    for s, d, _ in todo:
        os.makedirs(os.path.dirname(d), exist_ok=True)
        with open(s, "rb") as fi, open(d + ".part", "wb") as fo:
            while True:
                chunk = fi.read(16 << 20)
                if not chunk:
                    break
                fo.write(chunk)
                done += len(chunk)
                speed = done / max(time.time() - t0, 0.1)
                step.update(f"{label} {fmt_bytes(done)} / {fmt_bytes(total)}  {100 * done / total:3.0f}%  "
                            f"{fmt_bytes(speed)}/s")
        os.replace(d + ".part", d)
    return done if todo else 0


def have_model(name):
    try:
        tags = requests.get(f"{OLLAMA}/api/tags", timeout=10).json().get("models", [])
    except Exception:
        return False
    return any(m.get("name") == name or m.get("model") == name for m in tags)


def pull_model(name, step):
    """Pull from the Ollama registry with one aggregated progress line. Returns True if anything changed."""
    mpath = os.path.join(LOCAL_MODELS_DIR, manifest_rel(name))
    before = open(mpath).read() if os.path.exists(mpath) else None
    r = requests.post(f"{OLLAMA}/api/pull", json={"model": name, "stream": True}, stream=True, timeout=None)
    totals, done, t0 = {}, {}, time.time()
    for raw in r.iter_lines():
        if not raw:
            continue
        d = json.loads(raw)
        if "error" in d:
            raise SetupError("Model download failed: " + d["error"])
        if d.get("digest") and d.get("total"):
            totals[d["digest"]], done[d["digest"]] = d["total"], d.get("completed", 0)
            t, c = sum(totals.values()), sum(done.values())
            step.update(f"downloading {fmt_bytes(c)} / {fmt_bytes(t)}  {100 * c / t:3.0f}%  "
                        f"{fmt_bytes(c / max(time.time() - t0, 0.1))}/s")
        elif d.get("status"):
            step.update(d["status"])
    after = open(mpath).read() if os.path.exists(mpath) else None
    return after != before


# ============================== SERVICES ==================================
def start_ollama():
    os.environ.update({
        "OLLAMA_MODELS": LOCAL_MODELS_DIR, "OLLAMA_HOST": "127.0.0.1:11434", "OLLAMA_ORIGINS": "*",
        "OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": RT["kv"],
        "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_MAX_LOADED_MODELS": "1", "OLLAMA_KEEP_ALIVE": "-1",
    })
    sh('pkill -f "ollama serve"')
    time.sleep(1)
    with open(OLLAMA_LOG, "a") as f:
        subprocess.Popen(["/usr/local/bin/ollama", "serve"], stdout=f, stderr=f)
    for _ in range(40):
        try:
            if requests.get(OLLAMA, timeout=2).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


def unload(name):
    try:
        requests.post(f"{OLLAMA}/api/generate", json={"model": name, "keep_alive": 0}, timeout=60)
    except Exception:
        pass


def warm():
    """Load the tuned model into GPU memory and keep it there."""
    return requests.post(f"{OLLAMA}/api/generate", json={"model": SERVE_MODEL, "keep_alive": -1}, timeout=900)


def load_variant(ctx):
    """Create the tuned variant with this context size and load it.

    GPU mode: True when the model is 100% in VRAM.
    CPU mode: True when the model loaded and at least RAM_RESERVE_GB of RAM is still free.
    """
    unload(SERVE_MODEL)
    params = {"num_ctx": ctx, "num_batch": RT["batch"], "temperature": TEMPERATURE, "top_p": TOP_P, "top_k": TOP_K}
    if RT["device"] == "cpu":
        params["num_thread"] = RT["threads"]
    r = requests.post(f"{OLLAMA}/api/create", json={
        "model": SERVE_MODEL, "from": MODEL_NAME, "stream": False, "parameters": params}, timeout=300)
    if r.status_code != 200:
        raise SetupError("Could not create the tuned model variant", r.text[:500])
    if warm().status_code != 200:  # Ollama refuses a load that does not fit in memory
        return False
    for m in requests.get(f"{OLLAMA}/api/ps", timeout=10).json().get("models", []):
        if SERVE_MODEL in (m.get("name", "") + m.get("model", "")):
            if RT["device"] == "cpu":
                return ram_info()[1] >= RAM_RESERVE_GB * 1024
            return m.get("size_vram", 0) >= m.get("size", 1)
    return False


def fit_context(step):
    """Find the largest context window that fits the device (VRAM or RAM); reuse the saved answer when possible."""
    if RT["device"] == "gpu":
        hw, cands = RT["gpu"][0], CONTEXT_CANDIDATES
    else:
        hw, cands = f"cpu{RT['threads']}-{round(ram_info()[0] / 1024)}GB", CPU_CONTEXT_CANDIDATES
    key = f"{MODEL_NAME}|{RT['kv']}|{RT['batch']}|{hw}"
    saved = RT["state"]["fit"].get(key)
    cands = sorted({c for c in cands if c <= MAX_CONTEXT}, reverse=True) or [32768]
    if saved and not REFIT_CONTEXT:
        cands = [saved] + [c for c in cands if c < saved]
    for ctx in cands:
        source = "saved size" if (ctx == saved and not REFIT_CONTEXT) else "testing"
        step.update(f"{source}: loading with context {ctx:,}")
        if load_variant(ctx):
            RT["state"]["fit"][key] = ctx
            save_state()
            return ctx, True
    return cands[-1], False  # nothing fits fully: keep the smallest (partly on CPU)


def benchmark():
    try:
        b = requests.post(f"{OLLAMA}/api/generate", json={
            "model": SERVE_MODEL, "think": False, "stream": False, "keep_alive": -1,
            "prompt": "Write a short paragraph about the sea.",
            "options": {"num_predict": 120 if RT["device"] == "gpu" else 40}}, timeout=600).json()
        return b["eval_count"] / (b["eval_duration"] / 1e9)
    except Exception:
        return None


def client_env_extra():
    """Claude Code settings tuned to the local context window (everything except URL and key)."""
    ctx, max_out = RT["ctx"], RT["max_out"]
    trigger = int((ctx - max_out - 3000) * 0.85)          # compact well before the gateway must trim
    window = max(100000, min(ctx, 1000000))              # Claude Code accepts 100K..1M
    pct = max(10, min(90, trigger * 100 // window))
    return {
        "ANTHROPIC_MODEL": FAKE_IDS[0],
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": FAKE_IDS[0],
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(max_out),
        "CLAUDE_CODE_AUTO_COMPACT_WINDOW": str(window),
        "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE": str(pct),
        "API_TIMEOUT_MS": "1800000" if RT["device"] == "gpu" else "3600000",  # CPU prompts take much longer
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }


def client_env(url):
    env = {"ANTHROPIC_BASE_URL": url, "ANTHROPIC_AUTH_TOKEN": RT["key"]}
    env.update(client_env_extra())
    return env


def write_gateway():
    cfg = {
        "api_key": RT["key"], "ollama_url": OLLAMA, "serve_model": SERVE_MODEL, "fake_ids": FAKE_IDS,
        "display_name": f"LocalMind {MODEL_NAME} (Colab)",
        "max_out_tokens": RT["max_out"], "prompt_budget": RT["ctx"] - RT["max_out"] - 3000,
        "thinking": THINKING, "repair_toolcalls": REPAIR_TOOLCALLS, "nudge_retries": NUDGE_RETRIES,
        "path_guard": PATH_GUARD, "shell_check": SHELL_CHECK,
        "tool_desc_max": TOOL_DESC_MAX if RT["device"] == "gpu" else CPU_TOOL_DESC_MAX,
        "drop_tools": DROP_TOOLS, "keep_full": KEEP_FULL, "system_hint": SYSTEM_HINT, "os_hints": OS_HINTS,
        "client_env": client_env_extra(),
    }
    with open("/tmp/gateway_config.json", "w") as f:
        json.dump(cfg, f)
    with open("/tmp/gateway.py", "w") as f:
        f.write(GATEWAY_SRC)


def start_proxy():
    sh('pkill -f "uvicorn gateway:app"')
    time.sleep(1)
    with open(UVICORN_LOG, "a") as f:
        subprocess.Popen([sys.executable, "-m", "uvicorn", "gateway:app", "--app-dir", "/tmp", "--host", "0.0.0.0",
                          "--port", str(PROXY_PORT), "--log-level", "warning"], stdout=f, stderr=f)
    for _ in range(25):
        try:
            if requests.get(f"http://127.0.0.1:{PROXY_PORT}/health", timeout=2).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


def start_tunnel():
    sh('pkill -f "cloudflared tunnel"')
    time.sleep(1)
    open(TUNNEL_LOG, "w").close()
    if RT["named"]:
        args = ["/usr/local/bin/cloudflared", "tunnel", "--no-autoupdate", "run", "--token", RT["cf_token"]]
    else:
        args = ["/usr/local/bin/cloudflared", "tunnel", "--no-autoupdate", "--url", f"http://localhost:{PROXY_PORT}"]
    with open(TUNNEL_LOG, "a") as f:
        subprocess.Popen(args, stdout=f, stderr=f)
    for _ in range(60):
        text = open(TUNNEL_LOG, errors="replace").read()
        if RT["named"] and "Registered tunnel connection" in text:
            RT["url"] = "https://" + RT["hostname"]
            return RT["url"]
        m = None if RT["named"] else re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", text)
        if m:
            RT["url"] = m.group(0)
            return RT["url"]
        time.sleep(1)
    raise SetupError("The Cloudflare tunnel did not start", log_tail(TUNNEL_LOG, 20))


def public_ready(url, wait=45):
    for _ in range(wait // 3):
        try:
            if requests.get(f"{url}/health", timeout=5).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(3)
    return False


# ============================== BANNER ====================================
def show_banner():
    url, key = RT["url"], RT["key"]
    env = client_env(url)
    url_note = "fixed URL" if RT["named"] else "new URL on every run"
    key_note = "saved in Drive, stays the same" if RT["drive"] else "new key every run (Drive off)"
    speed = f" · {RT['tps']:.1f} tok/s" if RT["tps"] else ""
    if RT["device"] == "cpu":
        placement = "CPU + RAM (no GPU)"
    else:
        placement = "100% GPU" if RT["fits"] else "partly on CPU"
    rows = [("Endpoint", f"{url}   ({url_note})"),
            ("API key", f"{key}   ({key_note})"),
            ("Model", f"{MODEL_NAME} · context {RT['ctx']:,} · {placement}{speed}"),
            ("Device", device_summary())]
    quick = [
        ("macOS / Linux (bash, zsh)", f"eval \"$(curl -fsSL '{url}/connect/sh?key={key}')\" && claude"),
        ("Windows PowerShell", f"irm '{url}/connect/ps1?key={key}' | iex; claude"),
        ("Windows CMD", f'curl -fsSL "{url}/connect/cmd?key={key}" -o "%TEMP%\\localmind.cmd" '
                        f'&& call "%TEMP%\\localmind.cmd" && claude'),
    ]
    manual = [
        ("macOS / Linux", "\n".join(f"export {k}='{v}'" for k, v in env.items()) + "\nclaude"),
        ("Windows PowerShell", "\n".join(f'$env:{k} = "{v}"' for k, v in env.items()) + "\nclaude"),
        ("Windows CMD", "\n".join(f'set "{k}={v}"' for k, v in env.items()) + "\nclaude"),
    ]
    persist = json.dumps({"env": env}, indent=2)
    helpers = "status()   logs()   restart_tunnel()   backup_now()   show_banner()"
    credit = "LocalMind by Jahidul Islam Zim - github.com/jahidulislamzim/LocalMind"

    if not _RICH:
        print("\n" + "=" * 72 + "\nREADY\n" + "=" * 72)
        for k, v in rows:
            print(f"{k:<10}{v}")
        for title, cmd in quick:
            print(f"\n# {title}\n{cmd}")
        print(f"\n# Claude Desktop: base URL + API key above, auth scheme x-api-key\n# Helpers: {helpers}\n# {credit}")
        return

    def code(text):
        return (f'<pre style="{_MONO};white-space:pre-wrap;word-break:break-all;background:rgba(127,127,127,.12);'
                f'border-radius:6px;padding:8px 10px;margin:4px 0 10px">{_esc(text)}</pre>')

    def label(text):
        return f'<div style="font-weight:700;margin-top:6px">{_esc(text)}</div>'

    table = "".join(f'<tr><td style="color:{C_DIM};padding:1px 16px 1px 0">{_esc(k)}</td>'
                    f'<td style="padding:1px 0">{_esc(v)}</td></tr>' for k, v in rows)
    parts = [
        f'<div style="font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:13px;'
        f'border:1px solid rgba(127,127,127,.35);border-left:4px solid {C_OK};border-radius:8px;'
        f'padding:12px 16px;margin:12px 0">',
        f'<div style="font-size:15px;font-weight:700;color:{C_OK};margin-bottom:6px">✔ Ready</div>',
        f'<table style="border-collapse:collapse;margin-bottom:10px;font-size:13px">{table}</table>',
        *([f'<div style="color:{C_WARN};margin-bottom:8px">CPU mode: the first Claude Code request can take '
           f'several minutes while the long prompt is processed. Later requests reuse the cache and are '
           f'faster. For normal speed use a GPU runtime.</div>'] if RT["device"] == "cpu" else []),
        f'<div style="color:{C_DIM}">Connect Claude Code - run ONE line in your terminal:</div>',
    ]
    for title, cmd in quick:
        parts += [label(title), code(cmd)]
    parts += [
        '<details><summary style="cursor:pointer;font-weight:700">Manual setup (environment variables)</summary>',
        *[label(t) + code(c) for t, c in manual],
        '</details>',
        '<details><summary style="cursor:pointer;font-weight:700">Permanent setup (~/.claude/settings.json)'
        '</summary>',
        f'<div style="color:{C_DIM};margin-top:6px">Best with a fixed URL (CF_TUNNEL_TOKEN + PUBLIC_HOSTNAME). '
        f'Merge this into ~/.claude/settings.json (Windows: %USERPROFILE%\\.claude\\settings.json), '
        f'then just run claude.</div>',
        code(persist),
        '</details>',
        f'<div style="margin-top:8px">{_esc("Claude Desktop: use the base URL and API key above, auth scheme x-api-key.")}</div>',
        f'<div style="color:{C_DIM}">Helpers in a new cell: {_esc(helpers)}</div>',
        f'<div style="color:{C_DIM};margin-top:10px;padding-top:8px;border-top:1px solid rgba(127,127,127,.25)">'
        f'LocalMind by <a href="https://github.com/jahidulislamzim" target="_blank">Jahidul Islam Zim</a> · '
        f'<a href="https://jahidulislamzim.github.io/LocalMind/" target="_blank">Setup guide</a> · '
        f'<a href="https://github.com/jahidulislamzim/LocalMind" target="_blank">GitHub</a></div>',
        '</div>',
    ]
    display(HTML("".join(parts)))


# ============================== HELPERS (for later cells) =================
def status():
    """Gateway counters, loaded model and GPU memory."""
    try:
        s = requests.get(f"http://127.0.0.1:{PROXY_PORT}/status", headers={"x-api-key": RT["key"]}, timeout=5).json()
        print(json.dumps(s, indent=2))
    except Exception as e:
        print(f"Gateway not reachable: {e}")
    print(sh("/usr/local/bin/ollama ps").stdout)
    print(device_summary())


def logs(n=30):
    """Last lines of the gateway log."""
    print(log_tail(GATEWAY_LOG, n))


def restart_tunnel():
    start_tunnel()
    public_ready(RT["url"])
    show_banner()


def backup_now():
    """Save the model and Ollama runtime to Drive now (normally done automatically)."""
    RT["backup_model"] = RT["backup_runtime"] = RT["drive"]
    if not RT["drive"]:
        print("Drive is not mounted.")
        return
    _backup(CON.step("Drive backup", tag="[+]"))


def _backup(step):
    try:
        if RT["backup_model"]:
            rels = model_files(LOCAL_MODELS_DIR, MODEL_NAME)
            if rels:
                copy_files(LOCAL_MODELS_DIR, DRIVE_MODELS_DIR, rels, step, "model →")
        if RT["backup_runtime"]:
            step.update("Ollama runtime → Drive")
            run_logged(f"tar -cf '{RUNTIME_TAR}.part' -C /usr/local bin/ollama lib/ollama "
                       f"&& mv -f '{RUNTIME_TAR}.part' '{RUNTIME_TAR}'", step, "Ollama runtime → Drive")
        RT["backup_model"] = RT["backup_runtime"] = False
        step.ok("saved to Drive - the next start skips these downloads")
    except Exception as e:
        step.fail(f"backup failed: {e}")


# ============================== WATCHDOG ==================================
def watchdog():
    while True:
        time.sleep(30)
        try:
            try:
                requests.get(OLLAMA, timeout=5)
            except Exception:
                CON.event("Ollama stopped - restarting and reloading the model", "warn")
                start_ollama()
                warm()
            try:
                requests.get(f"http://127.0.0.1:{PROXY_PORT}/health", timeout=5)
            except Exception:
                CON.event("Gateway stopped - restarting", "warn")
                start_proxy()
            if sh('pgrep -f "cloudflared tunnel"').returncode != 0:
                CON.event("Tunnel stopped - restarting", "warn")
                start_tunnel()
                if not RT["named"]:
                    CON.event(f"New public URL: {RT['url']} - run the connect command again", "warn")
                    show_banner()
        except Exception as e:
            CON.event(f"Watchdog error: {e}", "err")


# ============================== SETUP =====================================
def main():
    global MODEL_NAME
    t_start = time.time()

    # Choose the device before anything else: GPU when present, otherwise CPU + system RAM.
    RT["gpu"] = gpu_info()
    if RT["gpu"]:
        RT.update(device="gpu", kv=KV_CACHE_TYPE, batch=NUM_BATCH)
    else:
        RT.update(device="cpu", kv=CPU_KV_CACHE_TYPE, batch=CPU_NUM_BATCH)
        if CPU_PROFILE:
            MODEL_NAME = PROFILES[CPU_PROFILE]
    CON.header("LocalMind",
               f"{MODEL_NAME} · {RT['device'].upper()} mode · KV {RT['kv']} · batch {RT['batch']}")

    # 1. Device
    with CON.step("Device") as s:
        if RT["device"] == "gpu":
            s.ok(f"{RT['gpu'][0]} · {RT['gpu'][1] / 1024:.1f} GB VRAM")
        else:
            total, avail = ram_info()
            usable = avail / 1024 - RAM_RESERVE_GB
            if usable < 4:
                raise SetupError(f"Only {avail / 1024:.1f} GB RAM is free.",
                                 "CPU mode needs about 5 GB free RAM. Restart the runtime or use a GPU runtime.")
            s.warn(f"no GPU found · CPU mode · {RT['threads']} threads · "
                   f"{avail / 1024:.1f} of {total / 1024:.1f} GB RAM free")

    # 2. Storage, saved state and access key
    with CON.step("Storage") as s:
        RT["drive"] = USE_DRIVE and mount_drive()
        if RT["drive"]:
            for d in (DRIVE_DIR, DRIVE_MODELS_DIR, DRIVE_BIN_DIR):
                os.makedirs(d, exist_ok=True)
        os.makedirs(LOCAL_MODELS_DIR, exist_ok=True)
        RT["state"] = load_state()
        RT["key"] = (API_KEY or colab_secret("GATEWAY_API_KEY") or RT["state"].get("api_key")
                     or "sk-local-" + secrets.token_urlsafe(24))
        RT["state"]["api_key"] = RT["key"]
        save_state()
        RT["cf_token"] = CF_TUNNEL_TOKEN or colab_secret("CF_TUNNEL_TOKEN")
        RT["hostname"] = (PUBLIC_HOSTNAME or colab_secret("PUBLIC_HOSTNAME")).replace("https://", "").strip("/")
        RT["named"] = bool(RT["cf_token"])
        if RT["named"] and not RT["hostname"]:
            raise SetupError("CF_TUNNEL_TOKEN is set but PUBLIC_HOSTNAME is empty.",
                             "Set PUBLIC_HOSTNAME to the hostname your Cloudflare tunnel routes to "
                             "http://localhost:8000.")
        if USE_DRIVE and not RT["drive"]:
            s.warn("Drive not mounted - using session storage (nothing is kept)")
        else:
            s.ok(f"Drive cache: {DRIVE_DIR}" if RT["drive"] else "Drive cache off - session storage")

    # 3. Python packages and cloudflared
    with CON.step("Packages") as s:
        missing = [m for m in ("fastapi", "uvicorn", "httpx") if importlib.util.find_spec(m) is None]
        if missing:
            run_logged(f"{sys.executable} -m pip install -q " + " ".join(missing), s, "installing " + ", ".join(missing))
        cf_cached = f"{DRIVE_BIN_DIR}/cloudflared"
        if not os.path.exists("/usr/local/bin/cloudflared"):
            if RT["drive"] and os.path.exists(cf_cached):
                shutil.copy(cf_cached, "/usr/local/bin/cloudflared")
            else:
                run_logged(f"wget -q -O /usr/local/bin/cloudflared {CLOUDFLARED_URL}", s, "downloading cloudflared")
                if RT["drive"]:
                    shutil.copy("/usr/local/bin/cloudflared", cf_cached)
            os.chmod("/usr/local/bin/cloudflared", 0o755)
        s.ok("fastapi · uvicorn · httpx · cloudflared")

    # 4. Ollama runtime: this VM, then Drive, then a fresh install
    with CON.step("Ollama runtime") as s:
        if os.path.exists("/usr/local/bin/ollama") and not UPDATE_RUNTIME:
            s.ok("already installed on this machine")
        elif RT["drive"] and os.path.exists(RUNTIME_TAR) and not UPDATE_RUNTIME:
            size = os.path.getsize(RUNTIME_TAR)
            run_logged(f"tar -xf '{RUNTIME_TAR}' -C /usr/local", s,
                       probe=lambda: f"restoring from Drive "
                                     f"{min(100, 100 * dir_size('/usr/local/lib/ollama') // max(size, 1)):3d}%  "
                                     f"of {fmt_bytes(size)}")
            s.ok(f"restored from Drive ({fmt_bytes(size)})")
        else:
            run_logged("apt-get -qq update && apt-get -qq install -y zstd", s, "installing zstd")
            run_logged("curl -fsSL https://ollama.com/install.sh | sh", s, "downloading Ollama")
            RT["backup_runtime"] = RT["drive"]
            s.ok("installed latest release" + (" · Drive copy scheduled" if RT["drive"] else ""))

    # 5. Ollama server
    with CON.step("Ollama server") as s:
        if not start_ollama():
            raise SetupError("Ollama did not start", log_tail(OLLAMA_LOG, 30))
        ver = requests.get(f"{OLLAMA}/api/version", timeout=10).json().get("version", "?")
        if version_tuple(ver) < (0, 14, 0):
            s.warn(f"v{ver} - 0.14+ is needed for the Anthropic API; set UPDATE_RUNTIME = True")
        else:
            s.ok(f"v{ver} · flash attention on · KV cache {RT['kv']}")

    # 6. Model: this VM, then Drive, then the Ollama registry
    with CON.step("Model") as s:
        source = "already on this machine"
        if not have_model(MODEL_NAME) and RT["drive"]:
            rels = model_files(DRIVE_MODELS_DIR, MODEL_NAME)
            if rels:
                copy_files(DRIVE_MODELS_DIR, LOCAL_MODELS_DIR, rels, s, "Drive →")
                source = "restored from Drive"
        if UPDATE_MODEL or not have_model(MODEL_NAME):
            changed = pull_model(MODEL_NAME, s)
            source = "downloaded from Ollama" if changed else "up to date"
            RT["backup_model"] = RT["drive"] and changed
        if RT["drive"] and not model_files(DRIVE_MODELS_DIR, MODEL_NAME):
            RT["backup_model"] = True
        if not have_model(MODEL_NAME):
            raise SetupError(f"{MODEL_NAME} is not available after download", log_tail(OLLAMA_LOG, 20))
        s.ok(f"{MODEL_NAME} · {source}")

    # 7. Load into GPU (or RAM) with the largest context that fits
    with CON.step("Load model") as s:
        RT["ctx"], RT["fits"] = fit_context(s)
        cap = MAX_OUT_TOKENS if RT["device"] == "gpu" else CPU_MAX_OUT_TOKENS
        RT["max_out"] = min(cap, RT["ctx"] // 4)
        s.update(f"context {RT['ctx']:,} loaded · measuring speed")
        RT["tps"] = benchmark()
        if RT["device"] == "gpu":
            g = gpu_info()
            mem = f"{g[2] / 1024:.1f}/{g[1] / 1024:.1f} GB VRAM"
        else:
            total, avail = ram_info()
            mem = f"{(total - avail) / 1024:.1f}/{total / 1024:.1f} GB RAM"
        detail = f"context {RT['ctx']:,} · {mem}" + (f" · {RT['tps']:.1f} tok/s" if RT["tps"] else "")
        if RT["device"] == "gpu" and not RT["fits"]:
            s.warn(detail + " · partly on CPU (try PROFILE='fast' or KV 'q8_0')")
        elif RT["device"] == "cpu" and not RT["fits"]:
            s.warn(detail + " · RAM is tight")
        else:
            s.ok(detail)

    # 8. Gateway
    with CON.step("Gateway") as s:
        write_gateway()
        if not start_proxy():
            raise SetupError("The gateway did not start", log_tail(UVICORN_LOG, 30))
        s.update("self-test")
        try:
            t = requests.post(f"http://127.0.0.1:{PROXY_PORT}/v1/messages",
                              headers={"x-api-key": RT["key"], "anthropic-version": "2023-06-01"},
                              json={"model": FAKE_IDS[0], "max_tokens": 32,
                                    "messages": [{"role": "user", "content": "Say OK"}]},
                              timeout=180 if RT["device"] == "gpu" else 900)
            if t.status_code == 200:
                s.ok(f"Anthropic Messages API on port {PROXY_PORT} · self-test passed")
            else:
                s.warn(f"self-test HTTP {t.status_code}: {t.text[:80]}")
        except Exception as e:
            s.warn(f"self-test error: {e}")

    # 9. Public URL
    with CON.step("Public URL") as s:
        s.update("starting Cloudflare " + ("named tunnel" if RT["named"] else "quick tunnel"))
        url = start_tunnel()
        s.update(f"waiting for {url}")
        if public_ready(url):
            s.ok(url)
        else:
            s.warn(f"{url} (not reachable yet - give it a few seconds)")

    # Background: save new downloads to Drive while you already work.
    if RT["drive"] and (RT["backup_model"] or RT["backup_runtime"]):
        bstep = CON.step("Drive backup", tag="[+]")
        bstep.update("running in the background - you can connect now")
        threading.Thread(target=_backup, args=(bstep,), daemon=True).start()

    if WATCHDOG:
        threading.Thread(target=watchdog, daemon=True).start()

    CON.event(f"Setup finished in {int(time.time() - t_start)}s", "ok")
    show_banner()


try:
    main()
except SetupError as e:
    CON.panel("Setup stopped", e.message, e.details)
except KeyboardInterrupt:
    CON.panel("Setup cancelled", "Run the cell again to continue. Cached files are kept.", color=C_WARN)
except Exception as e:
    CON.panel("Unexpected error", f"{type(e).__name__}: {e}", "".join(traceback.format_exc().splitlines(True)[-12:]))
