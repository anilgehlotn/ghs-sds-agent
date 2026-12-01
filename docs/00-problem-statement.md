# Problem statement

> **Source of truth. Do not edit; record interpretations in ARCHITECTURE.md decisions.**

## Assignment

Wissen Technologies GenAI R2.

Build a multi-agent system that generates a GHS-compliant Safety Data Sheet (16 sections)
for a chemical mixture from full IUPAC names plus optional concentrations.

**Deadline:** 4 Dec 2026, 4:00 PM IST. Target submission: 3:00 PM.

## Required

- Supervisor agent plus 3–4 specialist agents, with clear hand-off, verification and assembly.
- RAG over the UN GHS Purple Book.
- JSON and Markdown output carrying the GHS classification, H statements and P statements.
- A supervisor final compliance and consistency check.
- Self-correction loops.
- Pydantic structured outputs.
- Streaming of agent progress.
- Evaluation of classification accuracy and section completeness on 5–8 mixtures.
- Tests.
- README.
- Demo video.
- Architecture note.
