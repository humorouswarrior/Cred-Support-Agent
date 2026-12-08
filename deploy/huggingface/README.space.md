---
title: Cred Support Agent
emoji: 🏦
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Multi-agent loan-support assistant (CrewAI, Autogen, RAG)
---

# Cred Support Agent: live demo

A multi-agent support assistant for loan operations. Three CrewAI agents answer from a policy
knowledge base (ChromaDB retrieval with citations) and a synthetic loan-application dataset.
Guardrails mask PII and screen prompt injection, an Autogen review team checks every draft, and
a governance layer enforces per-request token and cost budgets. The backend is FastAPI.

The crew runs on open models served by Groq. If Groq is busy or slow, the deterministic
built-in pipeline answers instead, and the page says so.

**Source, tests and documentation:** https://github.com/humorouswarrior/Cred-Support-Agent

This Space runs in public-demo mode: adding documents and reading logs are turned off, and
questions are rate limited. A free Space sleeps when idle, so the first question can take about
30 seconds while it wakes up.

*Unofficial portfolio project, not affiliated with or endorsed by CRED. All policies and loan
records are synthetic.*
