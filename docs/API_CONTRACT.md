# Backend API contract (draft v0)

The contract between the **frontend (Member 2)** and the **backend (Member 3)**. Member 3 ships a mock server from this file on day 1 and then implements it; Member 2 builds against the mock. Change it only through a PR both owners approve, and bump the version.

Base URL: `http://localhost:8000/api`. JSON everywhere. Streaming uses **Server-Sent Events** (SSE).

## Chat mode

### `POST /chat`
Starts a chat turn and streams the reply.

```json
{ "conversation_id": "c_123 | null", "message": "Explain CVE-2021-44228 and how to detect it" }
```

The response is an SSE stream of events:

```
event: token      data: {"text": "Log4Shell is ..."}
event: done       data: {"conversation_id": "c_123", "message_id": "m_9"}
event: error      data: {"code": "model_unavailable", "message": "..."}
```

### `GET /conversations` · `GET /conversations/{id}`
Lists conversations, or returns one conversation's messages.

## Engagements (agent mode)

### `POST /engagements`
```json
{
  "name": "Lab box 10.10.10.5",
  "objective": "Enumerate services and identify vulnerabilities",
  "scope": { "hosts": ["10.10.10.5"], "cidrs": [], "urls": ["http://10.10.10.5"] },
  "rules_of_engagement": "No DoS. Business hours only.",
  "authorization": { "attested": true, "reference": "Signed SoW #42 / own lab", "authorized_by": "..." },
  "require_approval": true
}
```
Returns `201` with `{ "id": "e_1", ... }`. Returns `400` if `authorization.attested` is false or the scope is empty.

### `GET /engagements` · `GET /engagements/{id}`

### `POST /engagements/{id}/runs`
Starts an agent run. The response is an SSE stream:

| Event | Data | UI should |
|---|---|---|
| `plan` | `{"steps": ["Port scan", "Enumerate HTTP", ...]}` | Show or update the plan panel |
| `token` | `{"text": "..."}` | Stream the agent's reasoning or message |
| `tool_call` | `{"call_id": "t_1", "tool": "run_nmap", "args": {...}, "needs_approval": false}` | Add to the timeline |
| `approval_required` | `{"call_id": "t_2", "tool": "...", "args": {...}, "reason": "state-changing action"}` | Show approve/reject; the run pauses |
| `tool_output` | `{"call_id": "t_1", "chunk": "...", "final": false}` | Stream into that call's output |
| `tool_result` | `{"call_id": "t_1", "exit_code": 0, "duration_ms": 8123}` | Mark the call complete |
| `scope_violation` | `{"call_id": "t_3", "target": "8.8.8.8", "message": "Target not in scope"}` | Show prominently. The call was blocked |
| `finding` | `{"id": "f_1", "title": "...", "severity": "high", "description": "...", "evidence_call_ids": ["t_1"], "remediation": "..."}` | Add to the findings list |
| `done` | `{"run_id": "r_1", "status": "completed|stopped|failed"}` | End of run |
| `error` | `{"code": "...", "message": "..."}` | Show the error |

### `POST /engagements/{id}/runs/{run_id}/approvals`
```json
{ "call_id": "t_2", "decision": "approve | reject", "note": "optional" }
```

### `POST /engagements/{id}/runs/{run_id}/stop`
Stops a run.

### `GET /engagements/{id}/findings`
### `GET /engagements/{id}/report?format=md|pdf`
### `GET /engagements/{id}/audit-log`
Returns append-only entries: `{ "ts", "actor": "user|agent|system", "type", "payload" }`.

## Misc

- `GET /health` returns `{ "status": "ok", "model": "qwencyber-4b", "model_endpoint_up": true }`
- Severity values: `critical | high | medium | low | info`.
- Error codes: `model_unavailable`, `scope_violation`, `authorization_required`, `tool_failed`, `rate_limited`, `not_found`, `validation_error`.
