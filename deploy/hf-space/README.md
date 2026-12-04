---
title: GHS SDS Agent
emoji: 🧪
colorFrom: gray
colorTo: red
sdk: docker
app_port: 7860
pinned: false
short_description: Multi-agent GHS Safety Data Sheet generator with a deterministic rule engine
---

# GHS Safety Data Sheet agent — live demo

> **The live deployment is on Render, not a Hugging Face Space:**
> <https://ghs-sds-agent-us.onrender.com/>, built from `Dockerfile.local` in this directory.
> HF Spaces was not used because Docker Spaces need a paid plan for this account. The Space
> front matter and `Dockerfile` below are kept for that route should it ever be taken.

Give it a mixture of IUPAC names and concentrations and it returns a GHS-compliant Safety
Data Sheet, all sixteen sections, as JSON and as Markdown. **The classification, the H-codes,
the signal word and every margin come from a deterministic rule engine, never from the
model**; the LLM writes the prose and every claim is verified in five layers.

This Space runs the real agents on a free tier, without the Purple Book retrieval index, so
the prose here is not grounded in the Purple Book as it is locally. If every LLM key is
exhausted, the run still completes with templated prose and the page says so.

Source, architecture note and the full system: <https://github.com/anilgehlotn/ghs-sds-agent>
