# Architecture

> Draft. Finalized in #20.

## Overview

The system takes mixture components as full IUPAC names with optional concentrations, resolves
each to substance data, classifies the mixture with a deterministic rule engine, and then has
four specialist agents write the 16 SDS sections around that fixed classification. Layered
verification and an independent auditor run before a supervisor signs off the document, which is
emitted as JSON and Markdown.

**Thesis:** agents use deterministic tools for anything legally precise; the LLM handles
reasoning and language. Every claim is cited and verified.

## Flow

```
IUPAC names + concentrations
            |
            v
   resolve substances            OPSIN / PubChem + curated data file
            |                    missing values -> DataGap
            v
   rule engine: classify         hazard classes, categories, H-codes,
            |                    label elements, Derivation per hazard
            v
   Identification & Hazards agent (Sections 1-3)
            |
            +-----------------+-----------------+
            v                 v                 v
      Emergency          Handling &       Tox / Eco / Reg
      Response            Exposure          (11-16)
       (4-6)               (7-10)
            +-----------------+-----------------+
            |
            v
   verification L0 schema -> L1 rule consistency -> L2 cross-section -> L3 citations
            |                        |
            |                        +--> targeted retry feedback to the owning agent
            |                             (max 2 retries, then needs_review)
            v
   Auditor (L4)                  reviews the full draft, reports only
            |
            v
   Supervisor final compliance (L5)
            |
            v
   assemble -> SDS JSON + Markdown

   SSE events stream agent progress throughout.
```

## Components

| Component | Responsibility | Uses LLM? | Module path |
| --- | --- | --- | --- |
| Shared models | Pydantic contracts between every layer | no | `src/sds_agent/models/` |
| Rule engine | Assigns hazard classes, categories, H-codes; builds derivations | no | `src/sds_agent/rule_engine/` |
| Label builder | H → P → pictogram → signal word lookup, precedence rules | no | `src/sds_agent/rule_engine/` |
| Substance data layer | OPSIN/PubChem resolution, curated SCL/M-factor/ATE data, caching | no | `src/sds_agent/data/` |
| Purple Book RAG | Chunk by section number, retrieve section IDs for citations | no (embeddings only) | `src/sds_agent/rag/` |
| Section agents | Write Sections 1–16 around the fixed classification | yes | `src/sds_agent/agents/` |
| Auditor | Independent review of the full draft; reports, never edits | yes | `src/sds_agent/agents/` |
| Supervisor | Accept/retry judgement, retry feedback, final compliance review | yes | `src/sds_agent/agents/` |
| Graph | Fixed LangGraph wiring, state, retry routing | no | `src/sds_agent/graph/` |
| Verification | L0–L4 checks and structured feedback | no (L4 is LLM) | `src/sds_agent/verification/` |
| Render | SDS JSON and Markdown assembly | no | `src/sds_agent/render/` |
| API | FastAPI endpoints, SSE progress stream | no | `src/sds_agent/api/` |

## Agents

| Agent | Owns sections | Inputs | Tools | Must NOT |
| --- | --- | --- | --- | --- |
| Identification & Hazards | 1–3 | Mixture input, substance records, classification | Purple Book retrieval, label lookup | Assign or alter any hazard, H-code, pictogram or signal word |
| Emergency Response | 4–6 | Classification, hazards, physical properties | Purple Book retrieval | Invent numeric limits or test data |
| Handling & Exposure | 7–10 | Classification, physical properties, exposure limits | Exposure limit lookup, Purple Book retrieval | Produce a numeric value not returned by a tool (Sections 8 and 9) |
| Tox / Eco / Reg | 11–16 | Substance records, ATEs, M-factors, transport data | Rule engine results, Purple Book retrieval | Produce transport classification (Section 14) itself |
| Auditor | none | The full assembled draft | Rule engine results, citation index | Edit any section; it reports findings only |
| Supervisor | none | Section drafts, verification reports, audit findings | Verification results | Rewrite section content itself |

## Verification strategy

| Layer | Check | Mechanism | On failure |
| --- | --- | --- | --- |
| L0 | Schema | Pydantic validation of every agent output | Retry the owning agent |
| L1 | Rule consistency | H/P/pictogram/signal-word agreement, precedence rules | Retry with the rule engine's expected values |
| L2 | Cross-section consistency | Values repeated across sections must match | Retry the owning agent |
| L3 | Citation grounding | Every cited section ID exists and supports the claim | Retry with the retrieved text |
| L4 | Auditor | LLM review of the full draft | Findings go to the supervisor |
| L5 | Final compliance | Supervisor compliance and consistency review | Flag `needs_review` |

Failed checks send structured feedback to the responsible agent only — never the whole graph.
Maximum two retries per section; after that the section is flagged `needs_review` and the reason
is kept in the output.

## Data and provenance

- **`SourceRef`** records where every value came from: `pubchem`, `clp_annex_vi`, `curated`,
  `rule_engine`, `estimate`, `llm`, `user`.
- **`DataGap`** records what is missing, which component it concerns, the impact on the
  classification and the recommended way to close it. Missing data is never guessed.
- **`Derivation`** accompanies every mixture hazard: `rule_id`, the component inputs, the
  human-readable computation, a Purple Book citation and the margin to the threshold that decided
  the result.
- Numeric SDS fields — Section 8 exposure limits, Section 9 mixture physical properties, Section 14
  transport — are rule-based or rendered as "Not determined — data/test required".

## Assumptions

Choices the data forced, each one visible in the output it affects. A reviewer should check
these before trusting a classification.

- **Hydrochloric acid uses the aqueous Annex VI entry** (index 017-002-01-X,
  `hydrochloric acid ... %`), not the gas entry (017-002-00-2). Every evaluation mixture is an
  aqueous solution and supplier SDSs for hydrochloric acid classify against this entry. The two
  entries differ in kind, not only in limits: the aqueous entry is STOT SE 3 + Skin Corr. 1B with
  specific concentration limits, while the gas entry is Press. Gas + Acute Tox. 3 + Skin Corr. 1A
  with none. **This choice is not valid for hydrogen chloride gas** — a mixture containing the gas
  would lose its acute inhalation toxicity. The choice and its reason are recorded in
  `data/curated/annex_vi_selection.yaml`. The aqueous entry carries no CAS of its own, so it is
  matched by EC number (231-595-7).
- **Annex VI data comes from ECHA's unofficial Excel table**, ATP 23 (Commission Delegated
  Regulation (EU) 2025/1222 of 20 June 2025). ECHA labels the spreadsheet unofficial and
  disclaims responsibility for it; **the regulation text is authoritative** and wins over the
  spreadsheet wherever they differ.
- **Annex VI "*" entries are minimum classifications.** The classification is kept as stated and a
  data gap is recorded against it, because a supplier may classify the substance more severely.
  Only a single asterisk means this; `**` and `****` are ordinary footnote references.
- **The Cat 1 skin additivity sum divides each ingredient by the band matching its own
  entry's category.** Checked against the Purple Book and found undecidable there, so it stays
  an assumption. UN GHS Table 3.2.3 states the Cat 1 criterion as a plain sum of
  concentrations against one generic limit — "Skin Category 1 ≥ 5 %" — and its NOTE resolves
  sub-categories by cumulative sums (1A, then 1A+1B, then 1A+1B+1C), not by giving each
  ingredient its own divisor. §3.2.3.3.2 says only that each ingredient contributes "in
  proportion to its potency and concentration", and §1.3.3.2.2 permits a classifier to use a
  limit below the generic one where it knows the hazard appears there, without saying which
  limit. **Nothing in the Purple Book defines what a multi-band CLP Annex VI entry divides by**,
  and the CLP Annex I text is not in this repository — only the Annex VI Table 3 data.

  The engine divides an ingredient's concentration by the SCL band whose category matches the
  substance entry's own classification, falling back to the generic 5 %. The alternative is the
  lowest concentration at which the ingredient is still Cat 1. In m4, sodium hydroxide is a 1A
  entry with bands 1A ≥ 5 %, 1B 2-5 %: the engine's method gives
  `sum(10%/5% + 1.5%/5%) = 2.300`, a margin of +130 % of threshold, while the alternative
  divides the 1.5 % by 2 % and gives 2.750 and +175. **The classification is the same either
  way** — sodium hypochlorite alone reaches 10/5 = 2.000 ≥ 1 — so only the reported margin
  moves, and no H-code on any evaluation mixture depends on the choice. To be checked against
  CLP Annex I 3.2.3.3, which is outside this repository; tracked in #41.

- **EUH statements are out of scope.** Supplemental EU hazard statements such as EUH031 are parsed,
  reported as not applicable, and never classified. They would have to be added to the label by
  hand.

## Key decisions

- The LLM never assigns classification elements; the rule engine does, exposed to agents as a tool
  — classification is legally precise and must be reproducible and auditable.
- Every mixture hazard carries a derivation with a threshold margin — a reviewer can check the
  result without rerunning the system.
- Substance data comes from OPSIN/PubChem resolution plus a curated file of specific concentration
  limits, M-factors and ATEs, each with a source — public sources alone do not cover the values the
  mixture rules need.
- Missing data becomes a `DataGap` — a wrong number in an SDS is worse than an acknowledged gap.
- Purple Book chunks are keyed by section number so retrieval returns citable section IDs — a
  citation must point at a specific provision.
- H → P → pictogram mapping is a lookup table, not vector search — it is a fixed finite mapping, so
  retrieval would only add error.
- Orchestration is a fixed LangGraph graph in code; the LLM supervisor is used only for judgement
  (accept/retry, retry feedback, final review) — control flow stays inspectable.
- Four section agents plus an independent auditor that reports and never edits — review is
  worthless if the reviewer can quietly rewrite the work.
- Two retries per section, then `needs_review` — bounded loops keep runs finite and honest.
- FastAPI with SSE, Streamlit UI, local storage, no auth — minimal setup for a demo deliverable.

## Signature features

1. **"Why?" for every hazard** — the derivation, inputs, computation, citation and margin, shown
   per hazard.
2. **Concentration what-if** — a slider over component concentrations that shows which
   classifications change and how close each is to its threshold.
3. **Measured verifier** — 20–30 injected faults, reporting how many the verification layers catch.

## Evaluation

Six mixtures. Ground truth comes from real supplier SDSs, frozen before the rule engine is built.
Per-mixture counts are reported, with a fair baseline — an LLM-only run given the same substance
data and the same model — against the full system. Mismatches are categorized as engine error,
data gap, method difference or jurisdiction difference. Section completeness is scored separately
from classification accuracy.

## Out of scope

- **Reformulation advisor** — suggesting safer formulations needs toxicological judgement the
  system cannot ground.
- **Read-across** — inferring a substance's hazards from analogues is expert judgement, not a rule.
- **Mixture flash point calculation** — not reliably predictable from component data; reported as
  requiring a test.
- **Supplier SDS audit** — grading existing SDSs is a different product from generating one.
- **Multi-jurisdiction rule packs** — UN GHS only; an EU CLP difference view is optional if time
  allows.
