# Security design of the Cred Support Agent

A support assistant for a lending team sits between the public and customer data, so it is built on the assumption
that every message may be hostile and every model reply may be wrong. Controls are layered: each stage assumes the
one before it can fail.

## The request path

```text
message ─► PII masking ─► budget gate ─► injection screening ─► CrewAI agents (least-privilege tools)
        ─► schema validation ─► Autogen review ─► groundedness gate ─► answer
```

| Layer | What it stops |
|---|---|
| **PII masking at the front door** | PAN, Aadhaar, account and card numbers are masked before any agent, cache, memory or log sees them, so a pasted identifier is never stored or sent to a model. |
| **Budget gate** | Oversized requests are refused before any model call; every model call is charged to a per-request token and cost ledger that is enforced, not just reported. |
| **Prompt-injection screening** | "Ignore your instructions", role-play jailbreaks and requests for identity data are refused without reaching a model. |
| **Least-privilege agents** | Each agent can call only its own tool: the Retrieval agent searches policy, only the Lookup agent may read loan records, and the Composer has no tools at all. The permission check runs inside the framework before every tool call. |
| **Schema validation** | A reply that doesn't parse into the response schema is never delivered as if it were valid. |
| **Independent review** | An Autogen team reviews every draft against the retrieved policy and may revise it. |
| **Groundedness gate** | Whatever is about to be delivered must be supported by retrieved text; unsupported claims are withheld and the reply says so. |
| **Structured, masked logs** | One JSON line per request with a trace id, written after masking. |

## The public demo

The hosted demo runs with `CRED_PUBLIC_DEMO=1`:

- `POST /add-document` and `GET /logs` return 403, so strangers can't write to the knowledge base or read each
  other's questions.
- Questions are rate limited per visitor (sliding minute window plus a daily cap) and in total per day, to protect
  the model quota. The visitor is the address the TLS proxy appended to `X-Forwarded-For`; earlier entries, which a
  client could forge, are ignored.
- Every page sends `nosniff`, `X-Frame-Options: DENY`, a strict referrer policy and a `Permissions-Policy` that
  turns off camera, microphone and location. The chat page also has a **Content-Security-Policy**: it loads nothing
  from other origins and may only talk to its own server.
- If the hosted model is slow or failing, a deterministic fallback answers within a deadline, and the page says
  which one answered.

## Secrets

- The Groq API key lives only on the server, in a `.env` file written over SSH with mode 600 (never in the
  repository, an image or a command line). It is the only secret the app needs.
- Real-model backends are opt-in; the default mock needs no key and no network.

## Containers and hosting

- The image runs as a dedicated **non-root** user.
- On the server (`deploy/vm/compose.yaml`) the app runs with a **read-only filesystem**, **all Linux capabilities
  dropped**, `no-new-privileges`, process and memory limits; its vector index lives in memory and is rebuilt at
  start.
- Caddy terminates TLS with an automatically renewed Let's Encrypt certificate, sends HSTS, and keeps only the one
  capability it needs (binding ports 80 and 443).
- The deploy script publishes only committed files (`git archive`), opens only ports 80 and 443, and verifies that
  swap exists before starting, so a small VM can't freeze when memory runs out.

## Dependencies

Dependabot watches the locked dependencies (`constraints.txt`) and the Docker base image, and GitHub's vulnerability
alerts are on. As of December 2026 it reports advisories against **ChromaDB** (pre-authentication code injection and
RBAC/tenant checks), all in **Chroma's own HTTP server** and its auth providers, with no patched release yet. This
project uses Chroma **embedded** (`chromadb.PersistentClient` inside the app process): no Chroma server runs and
nothing listens for Chroma's API, so those code paths aren't reachable. The pin will move as soon as a fixed release
exists.

## What isn't covered

The demo has no user accounts: anyone can ask questions within the rate limits. Model replies are checked by the
review and groundedness stages, but they are still model output. All data is synthetic.

## Checks

`tests/` covers each layer, including PII masking, injection screening, the budget caps, least-privilege tool
wiring, public-demo mode (refused endpoints, per-visitor and global limits, the forged-header case), the security
headers, and the fallback and deadline behaviour (148 checks).

## Reporting a vulnerability

Please email **khandelwalv971@gmail.com** rather than opening a public issue.
