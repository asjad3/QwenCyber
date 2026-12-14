# Phase 5: QwenCyber interface + agent harness

**Goal:** a clean app that presents QwenCyber as a chat assistant **and** a scope-locked agent that can run security tools in a sandbox and produce a findings report.

## Architecture

```
┌──────────────┐     ┌─────────────────────┐     ┌──────────────────────┐
│  Frontend    │ ──> │  Agent backend      │ ──> │  Model server        │
│  chat UI     │     │  (FastAPI)          │     │  Ollama/llama.cpp or │
│  + agent     │ <── │  plan→tool→observe  │ <── │  vLLM (OpenAI API)   │
│  run view    │     │  loop, guardrails   │     └──────────────────────┘
└──────────────┘     │        │            │
                     │        ▼            │
                     │  Sandboxed tools    │
                     │  (Docker, scope-    │
                     │   locked, approval) │
                     └─────────────────────┘
```

- **Model server:** GGUF via **Ollama** (easiest local, OpenAI-compatible endpoint) or **llama.cpp server**; **vLLM** if a GPU is around. The backend talks to it over the OpenAI chat-completions API, so the model is swappable.
- **Agent backend (FastAPI):** a plan → act → observe loop using Qwen3.5 tool-calling. Streams tokens and tool events to the UI (SSE/websocket).
- **Frontend:** default **Next.js + Tailwind** chat with a side panel showing the agent's plan, tool calls, outputs and the live report. A quick-start **Gradio** app is acceptable for the first demo.

## Two modes

1. **Chat / assistant** — plain Q&A and content generation. No tool execution.
2. **Agent / engagement** — user defines an **engagement** (scope: allowed hosts/CIDRs/URLs, rules of engagement, objective). The agent plans, proposes tool calls, and on approval runs them in the sandbox, then writes findings. Every finding links to the evidence (command + output) that produced it.

## Tools (all sandboxed)

Expose a small, explicit tool registry (not arbitrary shell). Each tool is a thin wrapper with validated args and a scope check:

- `run_nmap`, `run_ffuf/gobuster`, `run_nikto`, `run_sqlmap`, `http_request`, `search_cve`, `read_file` (engagement workspace only), `note_finding`.
- Every tool runs inside a **Docker container** with no host mount beyond the engagement workspace, and (for scanners) a network namespace restricted to in-scope targets.

## Guardrails (see `RESPONSIBLE_USE.md`)

The model is uncensored, so **enforcement lives here, not in the model**:

1. **Scope allowlist:** a target not in the engagement scope is rejected before any tool runs. Hard fail, logged.
2. **Human-in-the-loop:** anything state-changing or exploit-grade requires explicit approval in the UI before execution (configurable; default on).
3. **Audit log:** append-only log of every prompt, tool call, args, and output, with timestamps, per engagement.
4. **Engagement consent record:** creating an engagement requires attesting authorization (free-text authorization reference stored with the log).
5. **Rate/▧resource caps** on scans to avoid DoS-ing a target.

## Deliverables

- [ ] `app/server/` FastAPI agent backend + tool registry + guardrail middleware
- [ ] `app/web/` frontend (Next.js) or `app/gradio_app.py` for the first demo
- [ ] `app/sandbox/` Dockerfiles for the tool container(s)
- [ ] `app/README.md` run instructions (model server + backend + frontend)
- [ ] Demo: screenshots or a short screen recording of an engagement end-to-end against an intentionally vulnerable box (e.g. a local DVWA / HTB-style lab you own)
