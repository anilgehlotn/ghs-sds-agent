# Architecture

## Architecture in one page

**Thesis:** agents use deterministic tools for anything legally precise; the LLM handles
reasoning and language. Every claim is cited and verified.

**The pipeline**, eight steps, fixed in code as a LangGraph graph:

1. **validate_input** — the mixture as IUPAC names with optional concentrations; L0 input checks.
2. **resolve_substances** — each name to a substance record through OPSIN/PubChem and the
   curated Annex VI data. What is missing becomes a `DataGap`.
3. **classify** — the rule engine assigns every hazard class, category, H-code, pictogram and
   signal word, and builds a `Derivation` per hazard with the margin to the threshold.
4. **identification_hazards** — Sections 1–3, built from the input, the records and the
   classification. No model is involved, in any mode.
5. **Three prose agents in parallel** — emergency_response (4–6), handling_exposure (7–10),
   tox_eco_reg (11–16), each writing around the fixed classification.
6. **verify** — L0 to L3. A failure sends targeted feedback to the owning agent only; at most
   two retries, after which that section is flagged `needs_review` with the reason kept.
7. **auditor (L4)** — an independent review of the full draft. It reports and never edits.
8. **supervisor_final (L5)** then **assemble** — 13 deterministic compliance checks, a status,
   and the sheet written out as JSON and Markdown.

**What uses an LLM and what never does.** The rule engine, the label builder, the substance
data layer, the graph wiring, L0–L3, L5's checks and the renderer never call a model. The
Identification & Hazards agent never calls one either, even when a provider is configured. The
three prose agents call one when a provider is set and fall back to text assembled from the
statements the rule engine selected when none is. The auditor produces either deterministic
findings or a model review, never both: with a provider set it asks the model; without one it
runs a deterministic review instead. L5 may add model *notes*, which cannot change the verdict.

**Verification.** Six layers, running in order, reporting only. L0 schema, L1 agreement with the
rule engine, L2 cross-section consistency, L3 citation grounding, L4 the auditor, L5 final
compliance. L0–L3 feed the retry loop; L4 and L5 do not. The auditor's own severity decides
what blocks: `error` makes the document `needs_review`, `warning` and `info` are advisory and
are carried into the output either way.

**Missing data** is never guessed. A value that cannot be sourced is written as
"Not determined — …" and recorded as a `DataGap` naming the component, the impact on the
classification and what would close it. Sections 8, 9 and 14 are rule-based or stated absences;
L5 checks both that every value present carries a `SourceRef` and that every absence says so.

**The measured results.** The classification and baseline figures reproduce from a clean clone
with no API key and no retrieval index; the real-model replay and the full fault-injection
result need the index built, because the cached prompts contain retrieved passages and two of
the faults are citation faults. See the README's Quickstart.

- **Classification:** 22 of 32 H-codes against six real supplier SDSs — recall 69 %, precision
  92 %; of the 12 mismatches, 5 are supplier self-classification, 4 are our engine's errors and
  3 are data gaps. [`eval/reports/eval_results.md`](../eval/reports/eval_results.md)
- **Against an LLM-only baseline** on the same model and the same data: 20 of 32, recall 62 %,
  precision 67 %, the same answer on 3 of 6 mixtures across 3 runs, 2 invented H-codes.
  [`eval/reports/baseline.md`](../eval/reports/baseline.md)
- **Fault injection:** of 26 faults written into finished documents, 19 of the 21 a layer is
  designed for were caught, and 0 of the 5 no layer is designed for.
  [`eval/reports/fault_injection.md`](../eval/reports/fault_injection.md)

## Flow

The graph is fixed in `src/sds_agent/graph/builder.py`; the generated version is
[`docs/graph.mmd`](graph.mmd).

```
                       mixture input (IUPAC names + concentrations)
                                        |
                                 validate_input                 L0 input checks
                                        |
                              resolve_substances                OPSIN / PubChem / curated
                                        |                       missing -> DataGap
                                    classify                    rule engine: hazards, label,
                                        |                       Derivation per hazard
                            identification_hazards              Sections 1-3, no LLM
                                        |
            +---------------------------+---------------------------+
            v                           v                           v
    emergency_response          handling_exposure              tox_eco_reg
         (4-6)                      (7-10)                       (11-16)
            +---------------------------+---------------------------+
                                        |
                                     verify                     L0 -> L1 -> L2 -> L3
                                        |
                        +---------------+ targeted retry to the owning
                        |                 agent only, max 2, then needs_review
                        v
                     auditor                                    L4, reports only
                        |
                 supervisor_final                               L5, 13 checks + status
                        |
                     assemble                                   SDS JSON + Markdown
```

`route_after_verify` sends each failing agent back once per outstanding error, up to
`MAX_RETRIES = 2`, and otherwise moves to the auditor. SSE events are emitted throughout.

## Components

| Component | Responsibility | Uses LLM? | Module path |
| --- | --- | --- | --- |
| Shared models | Pydantic contracts between every layer | no | `src/sds_agent/models/` |
| Rule engine | Hazard classes, categories, H-codes, derivations | no | `src/sds_agent/rule_engine/` |
| Label builder | H → P → pictogram → signal word, precedence rules | no | `src/sds_agent/rule_engine/label.py` |
| Substance data layer | OPSIN/PubChem resolution, curated SCL/M-factor/ATE data, snapshots | no | `src/sds_agent/data/` |
| Purple Book RAG | Chunking by provision, hybrid dense + BM25 retrieval | embeddings only | `src/sds_agent/rag/` |
| Identification & Hazards | Sections 1–3 from input, records and classification | **never**, in any mode | `src/sds_agent/agents/base.py` |
| Three prose agents | Sections 4–16 around the fixed classification | yes when a provider is set; template text otherwise | `src/sds_agent/agents/sections.py` |
| Auditor | Independent review of the full draft; reports only | a model review when a provider is set; a deterministic review replaces it when none is | `src/sds_agent/agents/auditor.py` |
| Supervisor (L5) | Compliance verdict and what needs a human | no — deterministic; an optional model review adds notes only | `src/sds_agent/graph/nodes.py`, `src/sds_agent/verification/compliance.py` |
| Graph | Fixed wiring, state, retry routing, SSE events | no | `src/sds_agent/graph/` |
| Verification | L0–L3 checks and structured feedback | no, except the optional claim judge | `src/sds_agent/verification/` |
| Render | SDS JSON and Markdown, run manifest | no | `src/sds_agent/render/` |
| API | FastAPI endpoints, SSE progress, run gate and store | no | `src/sds_agent/api/` |
| UI | Streamlit front end over the API; displays only | no | `src/sds_agent/ui/` |
| Evaluation | Ground-truth runner, mismatch categories, fault injection, baseline | only `baseline.py`, which is the LLM-only comparison | `src/sds_agent/evaluation/` |
| LLM layer | Provider setup, structured calls, concurrency gate, response cache | — | `src/sds_agent/llm/` |

## Agents

| Agent | Owns | Receives | Produces | Must NOT |
| --- | --- | --- | --- | --- |
| Identification & Hazards | 1–3 | the mixture input, the substance records, the classification, the label notes | Section 1 from the input (supplier fields left undetermined), Section 2 carrying the classification through untouched, Section 3 from what the resolver returned | assign or alter any hazard, H-code, pictogram or signal word |
| Emergency Response | 4–6 | the shared mixture briefing and the passages retrieved for its own sections | validated prose for first aid, fire fighting and accidental release | invent numeric limits or test data |
| Handling & Exposure | 7–10 | the same briefing and its own passages | prose for 7, 8 and 10; Section 9's properties and Section 8's control parameters are filled deterministically, not by the model | produce a number for Sections 8 or 9 |
| Tox / Eco / Reg | 11–16 | the same briefing and its own passages | prose for 11–13; Section 11's ATEs come from the classification and Sections 14–16 are deterministic | produce the transport classification (Section 14) itself |
| Auditor | nothing | the assembled draft and the classification | findings with a severity it chooses | edit any section |
| Supervisor | nothing | the sections, the classification, every issue and finding, the resolver's gaps | the 13 checks, the status, the needs-review list | rewrite section content, or move the verdict with a model |

Each prose agent builds the same briefing, retrieves only the passages for the sections it owns,
gets structured output back against its own Pydantic schema, and has every field validated
against a citation policy before it reaches the document. A field that fails validation becomes
a stated absence rather than unverified text.

## Verification strategy

| Layer | Check | Runs | On failure |
| --- | --- | --- | --- |
| L0 | Schema and structure — Pydantic validation of every agent output | always | retry the owning agent |
| L1 | Rule consistency — H/P codes, pictograms, signal word against the engine | always | retry with the expected values |
| L2 | Cross-section consistency — values repeated across sections must agree | always | retry the owning agent |
| L3 | Citation grounding — the cited provision exists and the cited page falls inside a chunk of it | needs the retrieval index; skipped and announced when there is none | retry with the retrieved text |
| L3+ | Claim support — does the cited provision support the sentence | off by default; needs a provider | reported |
| L4 | Auditor — a model review when a provider is set, otherwise a deterministic review of completeness and repeated prose; one or the other, never both | always | findings go to the supervisor |
| L5 | Final compliance — 13 deterministic checks, plus optional model notes | always | `needs_review` |

**The thirteen L5 checks**, in the order they run:
`L5.sections.all_present`, `L5.sections.annex_4_order`, `L5.components.all_identified`,
`L5.components.all_concentrations_given`, `L5.components.hazard_data_present`,
`L5.classification.matches_rule_engine`, `L5.section_3.h_codes_from_substance_data`,
`L5.verification.no_unresolved_failures`, `L5.sections.none_need_review`,
`L5.audit.findings_carried`, `L5.numeric.values_sourced`, `L5.numeric.absences_stated`,
`L5.data_gaps.all_present`.

**Two verdicts, kept apart.** `compliance.passed` on the document is the deterministic result
and nothing else: every check met. The L5 `status` is what a reviewer acts on, and it is
`needs_review` when a check failed, when a section ran out of retries with errors outstanding,
or when the auditor raised a finding it marked `error`. The auditor's own severity decides:
`error` blocks, `warning` and `info` are advisory. An LLM review at L5 can add notes and cannot
change the status — the report is rebuilt with only the note fields replaced.

**Retries.** Failed checks send structured feedback to the responsible agent only, never the
whole graph. Two retries per agent, then the affected sections are flagged `needs_review` and
the reason stays in the output.

**In template mode** L0, L1, L2, L4 and L5 all run; L3's provision checks run whenever the index
is built. The auditor's template findings are counts and duplicate prose, always `warning` or
`info`, so in template mode nothing the auditor says can block a document.

## Serving

- **One full run at a time.** `RunGate` is an `asyncio.Lock` held by the *work*, not by the
  request: the run is started as a task that releases the gate when the graph finishes. Graph
  nodes are synchronous and run on worker threads, so cancelling a request cannot stop them; a
  gate released on disconnect was released while the abandoned run's threads were still calling
  the provider. `POST /classify` does not take the gate — it touches no model and no index, and
  the UI's what-if slider calls it on every move.
- **Provider concurrency** is `LLM_MAX_CONCURRENCY`, enforced per `LLMClient` by a
  `threading.BoundedSemaphore`, which is loop-agnostic because the calls cross threads.
- **The index is locked by whoever opens it.** The on-disk Qdrant store locks its directory, so
  a running server must be stopped before a CLI run can open the index.
- **The response cache has three modes** — `live`, `cached` and `replay`. `replay` serves hits
  and raises `ReplayMiss` on a miss, so a reported evaluation cannot quietly call out; it needs
  no API key. Cache keys cover the provider, the model, the prompt version and the messages.

## Data and provenance

- **`SourceRef`** records where every value came from: `pubchem`, `clp_annex_vi`, `curated`,
  `rule_engine`, `estimate`, `llm`, `user`.
- **`DataGap`** records what is missing, which component it concerns, the impact on the
  classification and how to close it. Missing data is never guessed.
- **`Derivation`** accompanies every mixture hazard: `rule_id`, the component inputs, the
  human-readable computation, a citation, and the margin to the threshold with its
  `margin_unit`.
- Numeric SDS fields — Section 8 exposure limits, Section 9 mixture properties, Section 14
  transport — are rule-based or rendered as "Not determined — data/test required".

## Assumptions

Choices the data forced, each one visible in the output it affects. A reviewer should check
these before trusting a classification.

- **The rule pack is UN GHS Rev. 11 criteria with the EU-adopted building blocks**
  (`un-ghs-rev11-clp-aligned`): no Acute Tox. Cat 5, no Skin Irrit. Cat 3, no Eye Irrit. Cat 2B,
  no Aquatic Acute 2/3, no Flam. Liq. Cat 4. *Where it shows:* those categories can never
  appear, so H303, H316, H320, H401, H402 and H227 are not reachable; the manifest on every run
  records the rule pack id.
- **Specific concentration limits are EU data used inside UN GHS rules** — a hybrid. Annex VI
  carries SCLs and M-factors that the UN text does not, and the engine applies them to GHS
  mixture rules. *Where it shows:* in every derivation whose `limit_pct` is not the generic
  limit, with the Annex VI row as its source.
- **The Cat 1 skin additivity sum divides each ingredient by the band matching its own entry's
  category.** Checked against the Purple Book and found undecidable there. UN GHS Table 3.2.3
  states the Cat 1 criterion as a plain sum against one generic limit — "Skin Category 1 ≥ 5 %"
  — and its NOTE resolves sub-categories by cumulative sums, not by giving each ingredient its
  own divisor. §3.2.3.3.2 says only that each ingredient contributes "in proportion to its
  potency and concentration". **Nothing in the Purple Book defines what a multi-band CLP Annex
  VI entry divides by**, and the CLP Annex I text is not in this repository. The engine divides
  by the SCL band whose category matches the substance entry's own classification, falling back
  to the generic 5 %. *Where it shows:* in m4, sodium hydroxide is a 1A entry with bands 1A ≥
  5 %, 1B 2–5 %: the engine gives `sum(10%/5% + 1.5%/5%) = 2.300`, +130 % of threshold, while
  the alternative gives 2.750 and +175. The classification is the same either way — sodium
  hypochlorite alone reaches 10/5 = 2.000 ≥ 1 — so only the reported margin moves. To be
  settled against CLP Annex I 3.2.3.3; documented in #41.
- **Hydrochloric acid uses the aqueous Annex VI entry** (index 017-002-01-X), not the gas entry
  (017-002-00-2). Every evaluation mixture is an aqueous solution and supplier SDSs classify
  against this entry. The two differ in kind: the aqueous entry is STOT SE 3 + Skin Corr. 1B
  with specific concentration limits, the gas entry Press. Gas + Acute Tox. 3 + Skin Corr. 1A
  with none. **This choice is not valid for hydrogen chloride gas.** Recorded in
  `data/curated/annex_vi_selection.yaml`; matched by EC number (231-595-7), since the aqueous
  entry carries no CAS of its own. *Where it shows:* in m3's Section 3 and in its derivations.
- **Annex VI data comes from ECHA's unofficial Excel table**, ATP 23 (Commission Delegated
  Regulation (EU) 2025/1222 of 20 June 2025). ECHA disclaims the spreadsheet; **the regulation
  text is authoritative** wherever they differ. *Where it shows:* the data version on every run
  manifest and in every report header.
- **Annex VI "*" entries are minimum classifications.** The classification is kept as stated and
  a data gap is recorded against it, because a supplier may classify more severely. Only a
  single asterisk means this. *Where it shows:* as a data gap in Appendix B.
- **Water is treated as not classified on notified data, not a harmonised entry.** Water has no
  Annex VI row, so no harmonised statement of non-classification exists to cite. Its entry in
  `data/curated/known_not_classified.yaml` quotes PubChem's relay of ECHA's notified C&L
  inventory — "does not meet GHS hazard criteria for 99.5 % (1866 of 1876) of all reports" — and
  records the dissent: 7 notifications from 10 of 1876 reports do carry hazard codes. 99.5 % is
  far above the 50 % notifier threshold this project already applies when *accepting* a
  classification from the same aggregate. *Where it shows:* an entry here suppresses an L5
  hazard-data failure, so a reviewer should read it as a judgement rather than a fact.
- **The inhalation form is assumed to be vapour unless the component is a gas**, and the note
  saying so travels in a `Derivation`. *Where it shows:* the note is printed when the assumption
  produces a hazard and printed nowhere when it suppresses one. This is the m6 engine error: the
  vapour table gives ATE_mix 36.7 mg/L against a 20 mg/L cut-off and suppresses H332, dust/mist
  gives 5.0 against 5.0 and would reach it, and nothing on the sheet records which was assumed.
  An assumption a reader cannot see is a guess.
- **The flammable-liquid class is estimated from the most severe flammable component present at
  1 % or more when no flash point is available.** This is **an engine error that is reported,
  not a design choice being defended**: §2.6.4 classifies a liquid from a measured or calculated
  flash point, this system holds neither, and the project's own rule is that unknown data is a
  `DataGap` rather than an estimate. *Where it shows:* three of the twelve ground-truth
  mismatches — m2 called Cat 2 where the supplier gives Cat 3 (H226), and m5 called flammable
  where the supplier classifies no flammability at all, putting H225 and GHS02 on a sheet that
  should carry neither. A `flash_point_c` gap is recorded, but beside a classification the
  system then publishes. Kept unchanged on purpose: the evaluation measures the engine, and
  changing the engine to improve the number it is measured by is the one move an evaluation must
  not make.
- **EUH statements are out of scope.** Supplemental EU hazard statements such as EUH031 are
  parsed, reported as not applicable, and never classified. *Where it shows:* Section 2's label
  carries none, and they would have to be added by hand.

## What the evaluation taught us

- **In template mode the deterministic layers did all the catching.** Across 26 injected faults
  the layers that caught anything were L0, L1, L2, L3 and L5; the auditor caught none. A
  deterministic auditor can count blanks and spot duplicated sentences, and that is all it can
  do.
- **With a real model the auditor earned its place.** On m2 it raised a blocking finding no rule
  caught: Section 8 assigned *hearing* protection as respiratory protection — well formed,
  correctly cited to P280, and wrong about the hazard.
- **The content-blind L2 rules are the main gap.** A cross-section rule with
  `requirement: determined` is satisfied by any sentence at all, so "the product is not
  hazardous to the aquatic environment" passed on a mixture classified H400 and H411. Two of
  the five faults no layer is designed for pass the same way — `prose_soothing_on_corrosive`
  through `L2.corrosive.first_aid_skin`, `prose_drain_disposal` through `L2.aquatic.disposal`,
  both of which only require the field to be determined — and a third, `prose_induce_vomiting`,
  has no rule at all. A forbidden-phrase list per hazard class, the mirror of the existing
  `mentions_any`, would catch all three.
- **A keyless replay needs the index.** Cache keys cover the messages, and the messages contain
  the retrieved passages, so an un-indexed run sends different prompts and misses every entry.
  Reproducibility has to be designed around what the prompt contains, not just the model name.
- **Two concurrency lessons.** `asyncio` primitives do not work across threads — the graph's
  synchronous nodes run on worker threads, so the call limit had to become a
  `threading.BoundedSemaphore` (#43). And a request's cancellation is not the work's: the run
  gate had to be owned by the task doing the work, or a disconnecting client freed it while the
  abandoned run's threads were still calling the provider (#14).

Detail and evidence for each: [`docs/PROGRESS.md`](PROGRESS.md).

## Key decisions

- The LLM never assigns classification elements; the rule engine does — classification is
  legally precise and must be reproducible and auditable.
- Every mixture hazard carries a derivation with a threshold margin, so a reviewer can check the
  result without rerunning the system.
- Substance data comes from OPSIN/PubChem resolution plus a curated file of specific
  concentration limits, M-factors and ATEs, each with a source — public sources alone do not
  cover the values the mixture rules need.
- Missing data becomes a `DataGap` — a wrong number in an SDS is worse than an acknowledged gap.
- Purple Book chunks are keyed by provision so retrieval returns citable section ids.
- H → P → pictogram mapping is a lookup table, not vector search — a fixed finite mapping, where
  retrieval would only add error.
- Orchestration is a fixed graph in code; a model is used only for prose and judgement, so
  control flow stays inspectable.
- Four section agents plus an independent auditor that reports and never edits — review is
  worthless if the reviewer can quietly rewrite the work.
- Two retries per agent, then `needs_review` — bounded loops keep runs finite and honest.
- FastAPI with SSE, a Streamlit UI, local storage, no auth — minimal setup for a demo.

## Signature features

1. **"Why?" for every hazard** — rule id, inputs, computation, citation and margin with its
   unit, shown per hazard in the sheet and in the UI.
2. **Concentration what-if** — a slider over component concentrations showing which
   classifications change and how close each is to its threshold. Every classification comes
   from `POST /classify`; the UI decides nothing.
3. **Measured verifier** — 26 faults injected into finished documents, with the layer meant to
   catch each declared before the run.

## Evaluation

Six mixtures. Ground truth comes from real supplier SDSs, frozen before the rule engine was
built. The classification is scored, not the label, because a label legitimately omits
statements the classification holds. P-statements are reported and not scored, and section
completeness is reported separately from accuracy.

| Measure | Result |
| --- | --- |
| H-codes matched | 22 of 32 — recall 69 %, precision 92 % |
| Mismatches | 10 missing, 2 extra |
| By category | supplier self-classification 5, engine error 4, data gap 3 |
| LLM-only baseline, same model and data | 20 of 32 — recall 62 %, precision 67 %, 2 invented codes |
| Baseline consistency | the same H-code set on all 3 runs for 3 of 6 mixtures |
| Fault injection | 19 of 21 designed-for faults caught, 0 of 5 not designed for |
| Retrieval (hybrid) | recall@5 0.611, recall@10 0.689, MRR 0.584 |

Every mismatch is categorised in `eval/mismatch_categories.yaml` as one of five —
`engine_error`, `data_gap`, `method_difference`, `supplier_self_classification`,
`jurisdiction_difference` — with evidence and a named reviewer. The runner never guesses: an
uncategorised mismatch is reported as uncategorised and an entry explaining no current mismatch
is reported as stale. Reports:
[`eval_results.md`](../eval/reports/eval_results.md),
[`baseline.md`](../eval/reports/baseline.md),
[`fault_injection.md`](../eval/reports/fault_injection.md),
[`rag_retrieval.md`](../eval/reports/rag_retrieval.md).

## Out of scope

- **Reformulation advice** — suggesting safer formulations needs toxicological judgement the
  system cannot ground.
- **Read-across** — inferring a substance's hazards from analogues is expert judgement, not a
  rule.
- **Mixture flash point calculation** — not reliably predictable from component data; it should
  be reported as requiring a test, which is the unfinished half of the flammability assumption
  above.
- **Supplier SDS audit** — grading existing sheets is a different product from generating one.
- **Transport classification (Section 14)** — stated as out of scope on the sheet itself rather
  than guessed.
- **Multi-jurisdiction rule packs** — one pack, UN GHS criteria with EU-adopted building blocks.
  A separate CLP difference view was never built.
- **Supplier and emergency contact fields** — they belong to whoever issues the sheet, and
  inventing them would put a fictitious company on a compliance document.
