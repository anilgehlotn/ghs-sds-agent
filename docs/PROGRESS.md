# Progress

**Last updated:** 2026-12-02

## Issues

| Milestone | Issue | Title | Status |
| --- | --- | --- | --- |
| M0 | #1 | Project skeleton | done |
| M0 | #2 | CI | done |
| M0 | #3 | Planning docs | done |
| M0 | #4 | Shared Pydantic models | done |
| M0 | #5 | Ground truth for 6 mixtures | done |
| M1 | #6 | Rule engine + derivation | done |
| M1 | #7 | Label builder + H/P dataset | done |
| M1 | #8 | Substance data resolver + curated data | done |
| M1 | #9 | Purple Book RAG | done |
| M2 | #10 | SDS section models + graph skeleton | done |
| M2 | #11 | Four section agents | done |
| M2 | #12 | Verification + retry loop + auditor | done |
| M2 | #13 | Supervisor final check + assembly | done |
| M3 | #14 | FastAPI + SSE streaming | todo |
| M3 | #15 | Streamlit UI | todo |
| M4 | #16 | Eval runner | todo |
| M4 | #17 | Baseline comparison | todo |
| M4 | #18 | Verifier fault injection | todo |
| M5 | #19 | Final README | todo |
| M5 | #20 | Architecture note | todo |
| M5 | #21 | Demo video | todo |
| M5 | #22 | Final check + submission | todo |

### What each finished issue actually delivered

- **#5** — six ground-truth records, each read from a real supplier SDS (Carl Roth ×5,
  Merck ×1) and frozen. Concentrations in `eval/mixtures/` follow one documented policy:
  midpoint of each SDS range, the main component taking the remainder so the total is 100 %
  w/w, water added where the SDS omits it.
- **#6** — the deterministic rule engine, plus two fixes found afterwards: Annex VI SCL bands
  are treated as classifications for classes absent from the substance entry, and Skin Corr.
  Cat 1 now implies Eye Dam. Cat 1 in the classification (the label still omits H318 beside
  H314).
- **#7** — the label builder over a generated GHS Rev. 11 H/P statement dataset, with
  pictogram precedence and statement redundancy, and a note for every element it drops.
- **#8** — substance data from EU CLP Annex VI ATP 23 plus PubChem, a resolver with four
  identification paths (CAS input, compound name, OPSIN, substance namespace) and a committed
  offline snapshot.
- **#9** — Purple Book hybrid retrieval (dense + BM25 with RRF), an ablation recorded in
  `eval/reports/rag_retrieval.md`, and chapter scoping by hazard class.
- **#10** — the 16 SDS section models and the fixed LangGraph graph, with parallel fan-out,
  targeted retries and a streamed event contract.
- **#11** — four section agents over a provider-agnostic LLM layer (Gemini, Groq, Anthropic,
  OpenAI), plus a template mode that needs no key at all.
- **#12** — verification layers L0 to L3 as a standalone `verify_sds`, and the independent
  auditor at L4.
- **#13** — L5, ten deterministic compliance checks over the finished document, and the two
  outputs. The checks compare Section 2 against the rule engine element for element, Section
  3's component H-codes against the records the data layer resolved, and every value in
  Sections 8, 9 and 14 against its source; they prove that no auditor finding and no data gap
  was dropped on the way to the output, and they list every section still needing review with
  the reason. An optional model review runs only when a provider key is configured and can add
  notes and nothing else — the report is built before it is consulted, so there is no code path
  from a model to a verdict. The outputs are a JSON document with a run manifest (run id, mode,
  Annex VI ATP 23, GHS Rev. 11, the commit and whether the tree was dirty, the input digest)
  and a pandoc-ready Markdown sheet
  whose appendices carry the working: A the hazard derivations, B the data gaps, C the L0-L5
  report. `python -m sds_agent generate <mixture.yaml> --out <dir>` writes both.

## Current focus

#14 — FastAPI and SSE streaming. The event contract L5 emits on is already the one #14 will
expose; `run_finished` now carries the L5 `status` beside `passed`.

## Next up

#14 and #15 put the system behind an API and a UI; #16 to #18 measure it. #18 depends on
`verify_sds` being callable on a finished document, which #12 built for exactly that reason.

## Preview accuracy (template mode, before #16)

Classification against the six frozen ground truths, with nothing tuned to match. This is a
preview, not the evaluation: #16 owns the real measurement.

| mixture | expected (ground truth) | ours | missing | extra |
| --- | --- | --- | --- | --- |
| m1_ethanol_70 | H225 H319 | H225 | H319 | — |
| m2_xylenes | H226 H304 H312 H315 H319 H332 H335 H336 H412 | H225 H312 H315 H332 | H226 H304 H319 H335 H336 H412 | H225 |
| m3_hydrochloric_acid_10 | H290 H315 H319 H335 | H315 H319 H335 | H290 | — |
| m4_sodium_hypochlorite_5 | H290 H314 H318 H400 H411 | H314 H318 H400 H411 | H290 | — |
| m5_formalin_37 | H302 H314 H317 H318 H330 H335 H341 H350 H370 | H225 H302 H314 H317 H318 H330 H335 H341 H350 H370 | — | H225 |
| m6_hydrogen_peroxide_30 | H302 H318 H332 | H302 H318 | H332 | — |

**32 expected H-codes, 22 matched, 10 missing, 2 extra — recall 69 %.**

Known causes of the mismatches, none of them yet diagnosed as an engine error:

- **H290, corrosive to metals** (m3, m4) — classification requires a corrosion test on metal
  surfaces. There is no rule the engine could apply instead.
- **H225 against H226** (m2, m5) — the engine estimates flammability from the components'
  classifications, because a mixture's flash point has to be measured. In m2 minor Flam. Liq. 2
  components override 93.79 % xylene's Flam. Liq. 3; in m5 methanol makes the mixture flammable
  where the supplier classifies it as not flammable.
- **m6 H332** — depends on whether the exposure is treated as a mist or a vapour, which decides
  which ATE applies.
- **m1 H319 and most of m2's missing codes** — supplier self-classifications that go beyond the
  harmonised Annex VI entries, so no Annex VI data could produce them.

## What `approved` and `needs_review` mean

L5 reports two things and keeps them apart.

- **`compliance.passed` on the document** is the deterministic verdict and nothing else: all
  ten checks met. It is not moved by anything an LLM said.
- **The L5 `status`** is the verdict a reviewer acts on. It is `needs_review` when a
  deterministic check failed, when a section still needs a human after its retries, or when
  the auditor raised a finding it marked `error`.

The auditor's own severity decides which of its findings block. `AuditFinding.severity` is
`error | warning | info` and `as_issue` carries it onto the L4 issue, so L5 reads the
auditor's judgement rather than inventing a weighting. In template mode every finding is a
warning or a note — completeness counts and prose repeated across fields — so all six
mixtures come back `approved` with their findings listed in Appendix C. A sheet only stops
being approved when something provable is wrong with it, or when the auditor says a reader
could be misled.

## Notes for #16

- **Compare on the classification, not the label.** The label legitimately omits statements the
  classification holds — H318 beside H314 under the redundancy rule — so a label comparison
  would score a correct result as a miss.
- **Report P-statements separately** from the classification comparison. Several suppliers use
  older P-codes than the Rev. 11 dataset, so disagreement there is mostly edition drift rather
  than a selection error.
- **Categorise every mismatch** as one of: engine error, data gap, method difference, or
  supplier self-classification. The counts per category are the result; a single recall number
  is not.

## Environment notes

- **No paid LLM key is configured, so the system runs in template mode.** Prose comes from the
  precautionary and hazard statements the rule engine selected, cited to Annex 3, and the run
  manifest records `template` rather than a model name. Everything downstream works without a
  key; #17's baseline comparison is the first thing that will need one.
- **`data/cache/` holds the two large sources** — the Annex VI Table 3 spreadsheet
  (`annex_vi_table3.xlsx`) and the Purple Book PDF (`ghs_rev11_en.pdf`). Both are git-ignored,
  and both had to be fetched by hand: ECHA and UNECE refuse automated clients.
- **The retrieval index is git-ignored too.** Rebuild it with
  `uv run python scripts/build_rag_index.py`. Code that needs it degrades rather than fails:
  grounding returns no passages and L3 reports that citations could not be verified.
- Rebuild the derived data with `scripts/build_curated_substances.py` (pass
  `--version "ATP 23 (Commission Delegated Regulation (EU) 2025/1222 of 20 June 2025)"`) and
  then `scripts/build_substance_snapshot.py`.

## Open questions

- Which model to use once a key exists. #17's baseline has to run on the same model as the full
  system, so this is settled before #17 rather than before #11 as originally planned — template
  mode removed the dependency.
- Whether to report an EU CLP difference view alongside UN GHS. Optional, and only if M5 leaves
  room.

## Known issues

- If `import sds_agent` fails after a dependency change, the editable install is stale:
  `uv sync --reinstall-package sds-agent`.
- The resolver cannot return CAS 1330-20-7 from the name `dimethylbenzene`. PubChem has no
  compound record for a mixture of isomers and standardises the substance to one constituent,
  so m2's xylene resolves to CAS 108-38-3. The Annex VI row (601-022-00-9) covers both CAS
  numbers with identical classification, so the result is unaffected; only the recorded CAS
  differs from the Merck SDS. Passing the CAS instead of the name resolves it exactly.
- **Skin Corr. Cat 1 additivity: the divisor for ingredients with SCLs is unverified.**
  Additivity correctly includes an ingredient that sits below its own limit — in m4, sodium
  hydroxide at 1.5 % w/w contributes to the Cat 1 sum. The open question is what it is divided
  by. The engine uses the limit of the band matching the substance entry's category (NaOH is
  1A, so 5 %), giving `sum(10%/5% + 1.5%/5%) = 2.300` and a margin of +130; the lowest Cat 1
  limit (NaOH 1B, 2 %) would give 2.750 and a margin of +175. The classification is unchanged
  either way — sodium hypochlorite alone gives 10/5 = 2.000 ≥ 1 — so only the margin moves.
  To be checked against CLP Annex I 3.2.3.3, tracked in #41, before #15.
- **`Derivation.margin_pct` carries two units under one name.** A summation rule stores
  `(sum/threshold − 1) × 100`, a percentage of the threshold; a single-component rule stores
  `concentration − limit`, in percentage points. Appendix A therefore prints the number
  unlabelled and explains both readings in its preamble. Tracked in #41; fix before
  #15, which cannot put a mixed-unit number on a slider.
- **`run_finished` does not carry the L5 status.** Its payload is `passed` (the deterministic
  verdict) and `sections`. A stream consumer cannot currently tell `approved` from
  `needs_review` without the finished document, so #14 must add the status to that event when
  it exposes the stream over SSE.

## Schedule

| When | Plan |
| --- | --- |
| Tue night | M0 — done |
| Wed | M1 — rule engine ‖ data + RAG — done |
| Wed evening – Thu noon | M2 — #10 to #13 done |
| Thu | #14 to #18 — API, UI, evaluation |
| Fri until 3:00 PM | #19 to #22 — README, architecture note, demo video, submission |
