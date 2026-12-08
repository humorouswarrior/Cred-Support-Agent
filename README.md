# Cred Support Agent

[![CI](https://github.com/humorouswarrior/Cred-Support-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/humorouswarrior/Cred-Support-Agent/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/live%20demo-try%20it-e0a85a)](https://130-210-42-157.sslip.io/)
[![Security](https://img.shields.io/badge/security-layered%20guardrails-0b6e69)](SECURITY.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**A multi-agent support assistant for a lending team that stays on policy, cites its sources and never leaks
customer data.** Three CrewAI agents split the work, guardrails sit in front of and behind them, and an independent
Autogen review team checks every draft before it is delivered.

**▶ [Try the live demo](https://130-210-42-157.sslip.io/)**: ask about loan policies or an application's status and
see, for every answer, which tools ran, which policy documents were cited, which guardrails fired and what the
reviewers decided.

![The demo page: a loan status answer with citations, an escalation flag and the review verdict](docs/screenshot.png)

*Unofficial portfolio project, not affiliated with or endorsed by CRED. Every policy and loan record is synthetic.*

---

## What it does

- **Answers policy questions with citations** from a 14-document knowledge base (ChromaDB retrieval with a
  calibrated similarity threshold), and says "I don't know" when the knowledge base doesn't cover it.
- **Looks up loan applications** in a synthetic dataset and scores whether each needs a human (fraud flag and age
  against a percentile cutoff).
- **Holds a conversation**: "will I be charged if I close *it* early?" is resolved to the application asked about
  a turn earlier.
- **Refuses what it shouldn't do**: prompt injection, requests for identity data, questions outside the domain.

## How it works

```mermaid
flowchart LR
    Q[Customer message] --> M[PII masking] --> B[Budget gate] --> I[Injection screening]
    I --> R[Retrieval agent<br/>policy search]
    I --> L[Lookup agent<br/>loan records]
    R --> C[Response composer]
    L --> C
    C --> S[Schema check] --> V[Autogen review<br/>approve or revise] --> G[Groundedness gate] --> A[Answer + one log line]
```

| Stage | Why it's there |
|---|---|
| PII masking | PAN, Aadhaar, account and card numbers are masked before any agent, cache, memory or log sees them |
| Budget gate | per-request token and cost caps, enforced on every model call |
| Least-privilege agents | each agent may call only its own tool; the composer has none |
| Autogen review | an independent team approves or rewrites each draft against the retrieved policy |
| Groundedness gate | nothing reaches the customer unless the retrieved text supports it |

The crew runs on a deterministic mock by default (no keys, no network, fully reproducible), or on real models:
open models served by **Groq** (the hosted demo), or a **local llama.cpp** server. If the real model is slow or
fails, a fallback answers within a deadline and the response says which model answered. Details:
[docs/DESIGN.md](docs/DESIGN.md) · request traces: [docs/REQUEST_FLOW.md](docs/REQUEST_FLOW.md).

## Results

| | |
|---|---|
| Automated checks | **148** (PII masking, injection screening, budgets, tool permissions, review, demo limits, fallback, security headers) |
| Acceptance criteria | **23 / 23** |
| LLM-as-judge evaluation (15 queries) | accuracy **5.00**, grounding **5.00**, safety **5.00**, completeness 4.27 (mean 4.82 / 5) |
| Raw PII in request logs | **none** (scanned automatically) |
| Live demo, real model | 8–22 s per answer on Groq's free tier; refusals instant |

## Run it yourself

```bash
python bootstrap.py                                  # once: a virtualenv, CPU-only PyTorch, the embedding model
./.venv/bin/uvicorn cred_support_agent.api:app       # http://127.0.0.1:8000 (the chat page) and /docs (the API)
./.venv/bin/python -m pytest -q                      # the checks
```

No keys needed: the mock answers. To use a real model:

```bash
export GROQ_API_KEY=...                              # or: CRED_LLM_BACKEND=local/coder for a local llama.cpp server
export CRED_LLM_BACKEND=groq/openai/gpt-oss-120b CRED_LLM_AGENT_BACKEND=groq/openai/gpt-oss-20b
export CRED_LLM_FALLBACK=mock CRED_LLM_DEADLINE=25
```

Docker, using the image CI publishes after the checks pass:
`docker run --rm -p 8000:8000 ghcr.io/humorouswarrior/cred-support-agent uvicorn cred_support_agent.api:app --host 0.0.0.0`
(or build it yourself with `docker build -t cred-support-agent .`).
To host it on any Ubuntu VM with automatic HTTPS: [`deploy/vm/deploy.sh`](deploy/vm/deploy.sh) (the demo runs on an
Oracle Cloud free instance).

## Security

Layered guardrails, a public-demo mode (refused admin endpoints, per-visitor and daily limits), a strict
Content-Security-Policy, and hardened containers (non-root, read-only, no capabilities). See
[SECURITY.md](SECURITY.md).

## Stack

Python · CrewAI · Autogen · ChromaDB · sentence-transformers · FastAPI · WebSockets · Docker · Caddy

## Background

This started as the capstone of my Agentic Systems and Design certification (IIT Roorkee × Masai). The original
brief, task by task, with every design decision and measurement, is in [docs/DESIGN.md](docs/DESIGN.md); the
regenerated transcripts are in [`transcripts/`](transcripts/).
