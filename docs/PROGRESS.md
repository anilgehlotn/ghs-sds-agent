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
| M2 | #43 | Startup crash from the example .env; shared-semaphore hang | done |
| M2 | #44 | An unrecognised component passes L5 with no hazards | done |
| M2 | #45 | Purple Book grounding not connected in a default run | todo |
| M2 | #41 | Margin units and the additivity divisor | todo |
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
- **#44** — an eleventh L5 check, `L5.components.all_identified`. A component the resolver
  does not know contributes nothing to any rule, so `hydrogen chloride` (the name on the
  supplier SDS; the resolver knows the systematic `chlorane`) at 11.5 % in water produced a
  document with no hazards, no signal word and no pictogram — and L5 approved it. The rule
  engine had always recorded a `substance_record` data gap; nothing read it. The check now
  fails, the status is `needs_review`, and the component is named in the Markdown banner
  above the hazard table, on the CLI line as `unidentified: <names>`, and in the JSON as a
  top-level `unidentified_components`. Two more routes to the same failure were then fixed in
  the same issue, taking L5 to thirteen checks: `L5.components.all_concentrations_given`, for
  a component supplied with no concentration — every mixture rule works on concentrations, so
  it is excluded from all of them, and `L0.input.no_concentrations` only blocks when *nothing*
  has one — and `L5.components.hazard_data_present`, for a component that resolves but carries
  no classification from any source. The last one needed an exception table, because water is
  in that state legitimately: `data/curated/known_not_classified.yaml` holds one entry per
  substance a source *states* does not meet GHS hazard criteria, each quoting that source
  verbatim, and the loader rejects an entry with no statement or no source reference. Water's
  entry cites PubChem's relay of ECHA's C&L inventory for CID 962, whose retrieved copy is
  committed at `tests/fixtures/pugview_ghs_962.json`. The other four data-gap kinds the six
  mixtures produce stay advisory, because each one qualifies a hazard that is already stated
  rather than hiding one.
- **#43** — two bugs a code review of `main` found. `cp .env.example .env`, which the README
  tells a reader to run, made `Settings` unconstructable: a dotenv file cannot say "absent"
  except by leaving a value blank, and `LLM_FALLBACK_PROVIDER=` was read as `""`. Blank now
  means unset for the fallback provider and for all four API keys, so an empty key is no key
  rather than an empty credential. Second, the client's concurrency limit was an
  `asyncio.Semaphore` shared by three agents that LangGraph runs on three threads with three
  event loops; an asyncio primitive cannot be awaited from more than one loop, so a real-LLM
  run with `LLM_MAX_CONCURRENCY=2` hung forever. It is now a `CallGate` over a
  `threading.BoundedSemaphore`, acquired off-loop only when contended, so the limit is global
  across threads and loops instead of per loop.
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

A code review of main after #13 found four real problems, now tracked as issues: #43 (startup
crash from the README .env, and real-LLM runs hanging on a shared semaphore), #45 (Purple Book
grounding never connected to the agents in a default run) and #44 (an unrecognised component
gives "no hazards" and still passes L5). These come before #14. #41 (margin units, additivity
divisor) comes before #15. #17 needs a free Gemini or Groq key and #43 and #45 finished;
otherwise it is documented as pending.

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
- **The known-not-classified list rests on notified data, not a harmonised entry.** Water has
  no Annex VI row, so no harmonised statement of non-classification exists to cite. Its entry
  in `data/curated/known_not_classified.yaml` quotes PubChem's relay of ECHA's notified C&L
  inventory — "This chemical does not meet GHS hazard criteria for 99.5% (1866 of 1876) of all
  reports" — and the same aggregate records 7 notifications from 10 of 1876 reports that do
  carry hazard codes. The entry states that dissent. 99.5% is far above the 50% notifier
  threshold this project already applies when *accepting* a classification from the same
  aggregate, so the two policies agree, but an entry in this file suppresses a compliance
  failure and a reviewer should read it as a judgement rather than a fact.
- **The concurrency limit is per `LLMClient`, not per process.** `LLM_MAX_CONCURRENCY` caps
  the calls in flight through one client's `CallGate`, and the agents, the auditor, the claim
  judge and the compliance reviewer each hold their own client. In the fixed graph they never
  overlap — the auditor and L5 run strictly after `verify` — so one run never exceeds the
  limit. A provider's rate limit is per key, though, so #14 must serve one mixture at a time,
  or move to a single process-wide gate keyed by provider before it serves runs concurrently.
- **`run_finished` does not carry the L5 status.** Its payload is `passed` (the deterministic
  verdict) and `sections`. A stream consumer cannot currently tell `approved` from
  `needs_review` without the finished document, so #14 must add the status to that event when
  it exposes the stream over SSE.

## Schedule

| When | Plan |
| --- | --- |
| Tue night | M0 — done |
| Wed | M1 — done |
| Wed evening – night | M2 — #10 to #13 done; #43, #44 |
| Thu morning | #45 grounding, #41 margin units, #14 API + SSE |
| Thu afternoon | #16 eval runner (six mixtures + one unrecognised name), #18 fault injection |
| Thu evening | #15 UI, time-limited to 3 h; #17 baseline if a key is set, else documented as pending |
| Fri until 1:00 PM | #19 README, #20 architecture note, #21 demo video |
| Fri 1:00 – 3:00 PM | #22 final check, regenerate examples on a clean commit, reply-all submission |
