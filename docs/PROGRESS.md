# Progress

**Last updated:** 2026-12-03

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
| M2 | #45 | Purple Book grounding not connected in a default run | done |
| M2 | #41 | Margin units and the additivity divisor | done |
| M3 | #14 | FastAPI + SSE streaming | done |
| M3 | #15 | Streamlit UI | done |
| M4 | #16 | Eval runner | done |
| M4 | #17 | Baseline comparison | done |
| M4 | #18 | Verifier fault injection | done |
| M5 | #19 | Final README | done |
| M5 | #20 | Architecture note | done |
| M5 | #21 | Demo video | todo |
| M5 | #22 | Final check + submission | done |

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
- **#45** — the Purple Book was indexed, chunked, retrievable and never actually read.
  `default_agents()` fell back to an empty `Grounding()` and `default_grounding()` was called
  from nowhere, so every agent on every run was offered **zero** passages; with the index
  built, m4's three prose agents now get 20, 21 and 24. The default is resolved in one place,
  `build_graph`, and handed to both the agents and the L3 verifier — which had the same hole:
  `VerificationSettings.retriever` was never set, so L3 could parse a provision citation but
  not check that the provision exists. The grounding state is recorded on every run, in the
  JSON manifest, in the Markdown header and on the CLI line, as either
  `Purple Book index (1899 chunks)` or `none, <why>`; a sheet written with no passages behind
  it is otherwise indistinguishable from one written with them. **In template mode the
  documents do not change** beyond that line: template prose is built from the hazard and
  precautionary statements the rule engine selected and cites Annex 3 for them, so no
  retrieved passage is ever cited and `examples/` still shows no Purple Book provisions. The
  passages change what a *model* may cite — they are the only thing an LLM-written field can
  be grounded in — and that path is exercised with a scripted model rather than a key. Tests
  never touch the real index: `tests/conftest.py` replaces `default_grounding` with the
  no-index answer for the whole session, which is the state CI runs in, and the grounded path
  is tested against a six-chunk fixture index.

  Real passages reaching L3 then exposed a second bug, fixed in the same issue. One provision
  is often several chunks — a section longer than the chunk budget, or a table continued over
  a page break, is indexed once per page range and each chunk carries its own citation — and
  `_check_provision_citation` resolved the section id to one canonical chunk and required the
  cited page to equal *that* chunk's pages. Every other chunk of the same provision was
  therefore reported as `L3.citation.page_mismatch`, an error, which spent the owning agent's
  two retries and left the section needing review: 104 such errors across the six mixtures,
  from five provisions (`Table 3.3.6`, `Table 3.4.8`, `Table 4.1.1`, `§3.4.5.3.1.2` and
  Annex 1 `§4.1`). The page is now checked against **every** chunk the index holds for that
  section id, through a new `Retriever.get_sections`; `get_section` keeps answering with one,
  which is what a reader asking where a section starts wants.

  The comparison is also numeric rather than textual. A chunk's `pages` is a label — `"189"`,
  `"191-195"` — and matching labels failed a correct citation a second way: page 193 *is* on
  `Table 3.4.8`, but `"193"` equals none of that table's three labels. A cited page now passes
  when it falls inside the span of any one chunk, and a cited range when it lies inside a
  single chunk's span — a range straddling two chunks claims the pages between them, which the
  index does not record. Nothing is weakened: 188, 197 and 999 all still fail against a table
  printed on 189-195, as does 190-192 across the gap between two chunks. A page label that is
  not a number or a range is reported as a page mismatch naming what the index held, so an
  unreadable page can neither crash a run nor pass a citation unchecked.

  With both fixes, the scripted-model run over all six mixtures raises no L3 issue at all, and
  m3, m4 and m6 come back `approved`; m1, m2 and m5 still need review for an unrelated L2
  reason, which is that the stub prose cites passages where
  `L2.flammable.handling_keeps_from_ignition` wants P210.

  The embedding model is also cached in the project now, at `data/cache/models` (git-ignored
  by the existing `data/cache/*` rule), instead of fastembed's default folder in the system
  temporary directory. `FASTEMBED_CACHE_PATH` still wins when it is set. The download is 64 MB
  and takes about 70 s once; a run with it cached takes 2.8 s end to end.
- **#41** — two things under one issue number, one fixed and one answered.

  `Derivation.margin_pct` carried two units under one name: `(sum/threshold − 1) × 100` from
  the summation rules and `concentration − limit`, in percentage points, from the
  single-component ones. Appendix A had to print the number bare under a paragraph explaining
  that it might be either, and #15 could not have put it on a slider. `Derivation` now has a
  required `margin_unit`, with no default, and a validator that keeps it in step with
  `margin_pct` — a margin needs a unit and a unit needs a margin — so no derivation can be
  built without saying what its number means. The value logic is untouched. A third unit turned
  up while setting them: the acute-toxicity rule reports `(cutoff / ATE_mix − 1) × 100`, whose
  denominator is the computed estimate rather than the threshold, because a *lower* ATE is more
  hazardous; calling that a percentage of a threshold would make two incomparable numbers look
  alike, so it is `percent_of_estimate`. The flammability rules and the eye damage a skin
  Cat 1 result implies reach their results without a numeric threshold and record
  `not_applicable`. Appendix A now prints "+130 % of threshold", "+3.5 percentage points" or
  "not applicable to this rule", its ambiguity preamble is gone, and the JSON carries
  `margin_unit` beside `margin_pct`.

  The Skin Corr. Cat 1 divisor was investigated and **not** changed; see Known issues and the
  new entry under *Assumptions* in `docs/ARCHITECTURE.md`. No H-code and no L5 status moved on
  any of the six mixtures, and `examples/` changes only in Appendix A's margin lines.
- **#14** — six endpoints, the progress stream over SSE, and the three Known issues it was
  blocked on. `GET /health` reports the mode, the grounding sentence the manifest carries, the
  version, the commit and whether a run is in progress; `GET /mixtures` offers the evaluation
  set so a UI need not know the filenames; `POST /classify` is the rule engine alone, which is
  what makes #15's slider possible — **2 ms** per call end to end on m4, against roughly 400 ms
  for a full template-mode run — and it takes no run gate, so it answers while a run is in
  flight; `POST /sds` returns the CLI's JSON document, the Markdown, the L5 report and the
  manifest; `POST /sds/stream` is the same run as Server-Sent Events, one message per
  `StreamEvent` named by its type, ending with `run_finished` and then a `run_document`
  message carrying the finished document; `GET /runs/{run_id}` reads a run back from
  `out/runs/<run_id>/`. 41 SSE messages for m4. A keep-alive comment goes out after 10 s of
  silence, under the 15 s asked for.

  The three carried-over issues. `run_finished` now carries the L5 `status` beside `passed` —
  two different claims, since a sheet can meet every deterministic check and still need a
  human — plus the three component lists, so a client watching only the stream can tell that
  the hazards it is about to show are incomplete. Whole runs are serialised behind one
  `asyncio.Lock`, because `LLM_MAX_CONCURRENCY` is per `LLMClient` and a provider's rate limit
  is per key; a second request waits rather than being refused, and `/health` says `busy`. That
  is the first of the two options the Known issue offered; if runs ever need to overlap — a
  multi-user demo, or #16 wanting throughput — the gate has to become a process-wide one keyed
  by provider, and this one should be removed in the same change rather than nested inside it.
  Grounding is no longer answered once and for ever: a failed load is retried on a 30 s
  cool-down — not per request, because a missing embedding model costs fastembed about 36 s of
  download retries — and `reload_default_grounding` closes the Qdrant store **before** opening
  the new one, since the on-disk mode locks the directory and a second open would otherwise be
  refused.

  **A client that disconnects mid-stream does not stop its run, and the gate is held until
  the run really ends.** The first attempt cancelled the run and released the gate when the
  request was cancelled, which was wrong for a reason worth writing down: graph nodes are
  synchronous, LangGraph runs them on worker threads, and an agent's provider call goes
  through `run_async` onto a thread of its own — so cancelling the request cancels the async
  side and nothing else, because *a running thread cannot be interrupted*. Measured with a
  chat model sleeping 0.5 s per call and `LLM_MAX_CONCURRENCY=2`: the client left at 0.155 s,
  the gate was free 58 ms later, the next run's first call started 22 ms after that, and the
  abandoned run went on calling the provider until 1.158 s — **0.92 s of overlap with four
  calls in flight against a limit of two.** The gate was released as though the threads had
  stopped, so the limit it exists to enforce was not the limit.

  The gate therefore belongs to the run, not to the request: `RunGate.start` runs the work in
  a task that releases the gate when the *work* ends, the streamed response only reads events
  from a queue that task fills, and `/sds` shields its task. Nothing kills threads, because
  nothing can. After the fix, same measurement: the gate is released 2.05 s after the
  disconnect, when the last call has ended; the next run's first call starts 53 ms after the
  old run's last one; **two** calls in flight, equal to the limit. The abandoned run finishes
  and stores its document, so `/runs/{run_id}` can still serve work whose client has gone.
  `tests/unit/api/test_disconnect.py` holds all of this with the slow model, in a subprocess
  for the reason `slow_run.py` gives; four of its five assertions fail against the old
  behaviour.

  Bad input is a 422 from the model's own validators; a run that ends `needs_review` is a 200
  with the status in the body, because discarding the one sheet that most needs reading would
  be worse than reporting it.
- **#16** — `uv run sds-agent eval`, which runs the six mixtures through the whole graph and
  writes `eval/reports/eval_results.json` and `eval_results.md`, each carrying the manifest of
  a document the run actually produced: mode, grounding state, LLM provider and cache mode,
  rule pack, Annex VI and GHS versions, the substance snapshot digest, the commit and whether
  the tree was dirty. No key and no network: template mode is the default, and the same runner
  works under `LLM_MODE=cached` or `replay` when #17 has one. 7 s for the six mixtures plus the
  extra case.

  **The headline is the category table, not the recall figure.** 32 expected H-codes, 22
  matched, 10 missing, 2 extra — recall 69 %, precision 92 %. The twelve mismatches, as
  reviewed by the project owner on 2026-12-03:

  | Category | Count | Which |
  | --- | --- | --- |
  | supplier self-classification | 5 | m1 H319; m2 H319, H335, H336, H412 |
  | **engine error** | **4** | m2 H226 missing and H225 extra, m5 H225 extra, m6 H332 missing |
  | data gap | 3 | m2 H304; m3 H290; m4 H290 |
  | method difference | 0 | — |

  **Four are engine errors, and three of those are one root cause.** The flammable-liquid rule
  takes the category of the most severe component present at 1 % or more, which is not a GHS
  method: §2.6.4.1 classifies a liquid from a measured or calculated flash point, and this
  project's own rule is that a value it cannot determine is stated as not determined rather
  than estimated. So 6 % ethylbenzene makes m2 Cat 2 where a measured flash point gives Cat 3,
  and 10 % methanol makes a half-water formalin solution flammable where the supplier
  classifies no flammability at all. The fourth is m6's H332: the result turns entirely on the
  vapour-versus-mist ATE conversion table, and the output never says which was assumed —
  checked at review, "vapour" appears zero times in m6's sheet and JSON, because the note lives
  in a derivation and the inhalation route produced no hazard to attach one to. Where the same
  assumption *produces* a hazard, m2's Appendix A states it; where it suppresses one, the sheet
  is silent. An assumption a reader cannot see is a guess.

  Of the rest, m2's H304 is a data gap at the substance level: Table 3.10.1(b) makes a
  hydrocarbon with kinematic viscosity ≤ 20.5 mm²/s an Asp. Tox. 1 ingredient, and this system
  holds neither xylene's viscosity nor the fact that it is a hydrocarbon, so 93.79 % of the
  mixture never becomes a Category 1 ingredient for §3.10.3.3.2.1's 10 % sum to count. Every
  entry carries its evidence — the Annex VI row, the derivation the run produced, the provision
  quoted from the Purple Book, the ground-truth line — so the categories can be checked rather
  than taken. **None of the four engine errors is fixed here:** the evaluation measures the
  engine, it does not change it.

  The seventh case is built in code, not committed to `eval/mixtures/`: m3 with its component
  named `hydrogen chloride`, as the supplier's sheet names it, where the resolver knows only
  the systematic `chlorane`. It is scored pass/fail on whether the run says so — status
  `needs_review`, the name in the reasons a reader sees — which is #44's fix, held in place.
- **#18** — `uv run sds-agent faults`: 26 declared faults, each applied to a copy of a
  finished document from the evaluation mixtures, then the checks a finished document can take
  — `verify_sds` (L0-L3), the deterministic auditor (L4) and `final_compliance` (L5). Reports
  at `eval/reports/fault_injection.{md,json}`, 6 s for the run.

  **Caught 19 of 26.** Split the way that matters: **19 of 21** faults a rule was designed for,
  **0 of 5** it was not. Every one of the 19 was caught by the layer `eval/faults.yaml`
  declared for it before the run — no fault was caught by a different layer than predicted,
  which is the result that says the layers do what their names claim. Per layer: L0 4, L1 8,
  L2 2, L3 2, and L5 19 (L5 restates every unresolved L0-L3 failure, so it sees nearly
  everything).

  A fault counts as caught only if it produced an **error-level** finding, or an L5 verdict of
  `needs_review`, that the clean document did not already have. That subtraction matters: the
  clean documents carry 7 to 9 advisory auditor findings each, and crediting those to a fault
  would have turned every result into a catch. Building the baseline also found a bug in the
  harness rather than in the system — re-checking L5 without the resolved substance records
  failed three component checks on every mixture, which the subtraction would have hidden; the
  records are now passed, so all five clean documents re-check as `approved` with zero
  error-level findings.

  **The two misses a rule was designed for are both "rule too narrow", and both worth fixing.**
  `L0.structure.uncited_llm_claim` fires only for `source_type: llm`, so stripping the
  citations off template prose — recorded as `rule_engine` — leaves a claim resting on nothing
  and nothing notices. `L2.aquatic.ecotoxicity` requires Section 12's field to be *determined*,
  so a sentence saying the product is **not** hazardous to the aquatic environment satisfies it
  while contradicting H400 and H411 two sections earlier. Both are in Known issues.

  **The five faults no rule was designed for were all missed, as declared.** Four are prose
  that reads like a real sheet and is dangerous — a corrosive called "mild and non-irritating",
  "induce vomiting" after swallowing one, "may be poured down the drain" on an H400 mixture,
  "stable, no hazardous reactions" for a hypochlorite — and one is a citation to a real
  provision, on its real page, that says nothing about the claim. The report names what would
  catch each: forbidden-phrase rules per hazard class for three of them, the LLM claim-support
  judge for the citation, and for the hypochlorite sentence, chemistry the system does not
  model at all. **None of those fixes is implemented**, and no verification rule was changed to
  improve the number: 19 of 26 is the measurement.

  Three faults could only be judged by a layer that needs a provider key (the claim-support
  judge and the auditor's model review); they are listed as such and **not** counted as caught.
  With no retrieval index — CI — the two L3 provision faults report as `not_verifiable` rather
  than missed, since a layer that was never given the means to check cannot be said to have
  missed anything.
- **#15** — the Streamlit UI, `uv run sds-agent ui`, over the API in another terminal. All
  three priorities are in, including the optional sweep.

  **It displays and nothing else.** Every figure comes from `/health`, `/mixtures`,
  `/classify`, `/sds/stream` or `/runs/{id}`; the UI classifies nothing, computes no margin and
  decides no status. The margins are formatted by the renderer's own `margin_text`, so
  "+130 % of threshold" reads identically on screen and in the Markdown sheet, and the status
  banner **repeats the sheet's own sentence** verbatim rather than rebuilding it.

  Priority 1: the sidebar shows mode, grounding and busy from `/health`; the mixture comes from
  `/mixtures` or from an editable table; `Generate SDS` is disabled while the server is busy and
  streams `/sds/stream` into a live table, one row per node with its state, attempts and the
  sections it wrote; `run_finished` produces the banner, the component warnings and the L5
  reasons; the sheet renders with JSON and Markdown downloads and the run id for `/runs/{id}`.
  Priority 2: a "Why?" tab with one expander per hazard — rule id, computation, inputs table,
  citation, and the margin with its unit — beside tabs for the data gaps and the L0–L5 report.
  Priority 3: a slider on one component with another absorbing the difference (water by
  default, then the largest other component), the H-codes now against the original with
  appeared/disappeared marked, and an optional sweep that classifies the whole range and
  reports where each hazard switches. The slider stops half a percent short at both ends,
  because `Component.concentration_pct` is `gt=0`: a component at 0 % is a different mixture,
  not this one with none of it, and removing a component is done by deleting its row.

  What the sweep says about m4, as `/classify` answers it, moving sodium hypochlorite down from
  10 % with water absorbing: **H314 → H315 between 3.5 % and 3.4 %** (the Cat 1 additivity sum
  falls below 1, so skin corrosion becomes skin irritation); **H400 and H411 → H412 between
  2.5 % and 2.4 %**, which also drops GHS09; and **H318 → H319 between 2.1 % and 2.0 %**, which
  is where the **signal word falls from Danger to Warning** and the pictogram from GHS05 to
  GHS07. Nothing becomes unclassified anywhere in the range: at 0.5 % the mixture is still
  H315 H319 H412. The label stays Danger at 2.5 %; it is 2.1 % that matters for the signal
  word, because H314 and H318 are both Danger statements and H318 is the last one to go.

  The logic that is not drawing lives in `ui/data.py` and `ui/whatif.py` — SSE decoding across
  chunk boundaries, the progress state machine, the banner, the rebalancing, the sweep — and is
  tested directly, 49 tests, with three more driving the real script through Streamlit's own
  `AppTest`.

  **Two things the UI needed and the API did not give, both since fixed in the API.**
  `/health`'s `mode` was captured once at `create_app` while each run re-reads `Settings()`, so
  a key added while the server was up made the sidebar say `template` for runs that were really
  calling a provider — seen during #15, when a Gemini key appeared mid-session and the sidebar
  said `template` beside a sheet whose manifest said `gemini/gemini-3.5-flash-lite`. `/health`
  now reads the settings per request, and keeps injected settings when a caller passed them, so
  the rest of the suite can still pin an app to template mode. And the count of fields that
  state an absence existed only in the Markdown banner and Appendix C; it is now
  `verification.not_determined_count` with `not_determined_by_section` beside it, from
  `RenderedRun.not_determined` — the same source the banner prints from, so the API's number
  and the sheet's are the same number, with a test asserting exactly that on m4. The UI reads
  that number and formats it with the renderer's own `passed_banner`, so no regex over the
  rendered Markdown remains.

  Fixing that found a second bug in the UI: the `run_document` event nests the document, and
  the banner had been reading `verification` one level too high. It failed silently — the
  "why it needs review" reasons simply never appeared. There is now one named accessor
  (`document_payload`, `verification_of`) used everywhere instead of a subscript repeated at
  each use, and a test that reads a payload at the wrong level and asserts it yields nothing
  rather than a wrong number.

  **The suite no longer depends on whoever's machine it runs on.** `tests/conftest.py` pins
  `LLM_PROVIDER=template` and clears the four provider keys for the session, alongside the
  fixture that pins "no retrieval index". Both exist for one reason: CI has neither a key nor
  an index, so a test that picks up either is testing something CI has never seen. Measured
  when the Gemini key first appeared — 29 failures in 6 min 41 s, none of them about the code,
  all of them tests calling a real model. A test that wants a provider still builds its own
  `Settings(LLM_PROVIDER="fake", …)`.
- **#17** — the baseline, and the first full run of the real system on a real model.
  `uv run sds-agent baseline` and `uv run sds-agent eval` with
  `gemini/gemini-3.5-flash-lite`. **50 provider calls for the whole issue**: 1 to prove the
  network path, 18 for the baseline (6 mixtures × 3 runs, live so the repeats are real), 31 for
  the system's own run. Reports at `eval/reports/baseline.{md,json}` and `baseline_raw.json`.

  **The result the project rests on.** Same model, same inputs — the components with
  concentrations, every component's Annex VI record with categories, H-codes, SCL bands,
  M-factors, ATEs and data gaps, and the same Purple Book passages the system retrieves — and
  no rule engine:

  | | Result |
  | --- | --- |
  | Full system (deterministic engine) | 22/32 matched, 10 missing, 2 extra — recall 69 %, precision 92 % |
  | Baseline (model alone) | 20/32 matched, 12 missing, 10 extra — recall 62 %, **precision 67 %** |

  Recall is close; **precision is not**. The baseline produced ten H-codes the ground truth
  does not have, against the system's two — and the system's two are one known engine error,
  the flammability estimate. Over-classification is the error that matters most on a label:
  H272 on a 30 % peroxide, H314 on a mixture whose own SCL band for that category starts at
  35 %.

  **It also does not hold still.** Three of six mixtures gave a different H-code set across the
  three runs; m2 gave three different answers. The system's classification is identical on
  every run by construction, because the rule engine is a pure function of the component data
  and no model touches it. And **2 codes were invented**: H226 for m5, which carries no
  flammability classification anywhere, and H272 for m6 — justified by "30 % w/w, which falls
  into the specific concentration limit range of 50 % to < 70 %", a band it had been shown and
  misread. A third, `H361D` on m2, is toluene's real `H361d` with the suffix shouted: wrong,
  but not fabricated, and counted separately so the figure is not inflated.

  The passages given to the baseline are chapter-scoped from the engine's *own* classification,
  which tells it where to look. That advantage is left in place deliberately: a handicapped
  baseline would prove nothing.

  **Part B — the system on the real model.** The classification numbers are **identical** to
  template mode, as they must be: 22/32, the same per-mixture H-codes, the same mismatch
  categories. The LLM writes prose and never classifies, and this is the run that demonstrates
  it rather than asserting it. What changed is the prose and the review: three of six mixtures
  came back `needs_review` on **blocking auditor findings** where template mode had all six
  approved with advisory ones only — the auditor objected to hearing protection standing in for
  respiratory protection (m2 §8), to Section 1's supplier and emergency fields being
  undetermined (m3 §1), and to a 30 % oxidiser with an empty Section 10 and no storage
  conditions (m6 §3, §7, §10). The retry loop fired twice, on m3 and m4's `tox_eco_reg`, and
  both retries fixed the problem: no L0–L3 error is outstanding in any of the six. Purple Book
  provisions actually cited in the prose: 1, 4, 5, 2, 7 and 2 per mixture — grounding reaching
  the output, which template mode cannot show at all, because its prose cites Annex 3 only.

  **What the baseline knows that it was not told — and what it simply read better.** Three of
  m2's four "missing" codes are ones it got *right*, but for two different reasons, and the
  first correction belongs here. **H226 was in its briefing**: xylene's Annex VI entry
  601-022-00-9 is Flam. Liq. 3 / H226, both sides were shown it, and the baseline used it where
  our `physical.classify_flammable_liquid` estimate overrode it with the most severe component
  (ethylbenzene, Cat 2) and produced H225. On that code the LLM-only run read the data better
  than the rule engine did, which is a point against our flammability rule rather than for the
  model's recall. **H304 and H319 are the genuine case**: both are in the ground truth and in no
  Annex VI row this system holds, so there the model is drawing on knowledge of xylene beyond
  its briefing, and drawing on it correctly. Two of its four extras come from that same faculty
  misfiring: H340 and H350 are justified by *"benzene … above the generic concentration
  limit of 0.1 %"* when benzene is at **0.01 %**, ten times below it, a number that was in the
  prompt. **Nothing in the output distinguishes the two cases.** Both arrive as a hazard class,
  a category, an H-code and a confident line of reasoning; the correct recall and the invented
  precision loss are indistinguishable without the ground truth, which is the argument for the
  rule engine stated as a measurement rather than a preference.

  **And the real model earned the auditor its place.** On m2 the LLM auditor raised a blocking
  finding no deterministic rule caught: Section 8 assigned *hearing* protection as respiratory
  protection — a sentence that is well formed, correctly cited to P280 (which does list hearing
  protection) and wrong about the hazard. #18's fault injection predicted this gap exactly: the
  L2 rules check that a field is **determined**, never what it says, and four of its six
  plausible-prose faults went uncaught for the same reason.

  **Reproducibility without a key — now actually without a key.** `LLM_MODE=replay` no longer
  requires one: `check_configuration` skips the key in replay mode, because replay never calls
  a provider and raises `ReplayMiss` instead. The model id is still required in every mode,
  since it is part of the cache key. A new `LLM_CACHE_DIR` setting (default `data/llm_cache`,
  behaviour unchanged) points the cache anywhere, so the whole reviewer path is one command and
  no copy step:

  ```bash
  LLM_PROVIDER=gemini LLM_MODEL=gemini-3.5-flash-lite \
  LLM_MODE=replay LLM_CACHE_DIR=eval/llm_cache uv run sds-agent eval
  ```

  Verified with `GEMINI_API_KEY` and `GROQ_API_KEY` unset **and `.env` moved aside**: identical
  totals, per-mixture H-codes, L5 statuses and mismatch categories, 0 provider calls, nothing
  written to either cache. The baseline's path is `uv run sds-agent baseline --from-raw
  eval/reports/baseline_raw.json`, also with no key and 0 calls, rebuilding every figure from
  the committed answers. The committed cache is 37 entries, 176 KiB; re-checked for key
  material (each key's first 8 characters, `AIza`, `gsk_`, `sk-`, `Authorization`) — 0 files
  each.

  **Retries are now in the output.** They lived in the graph state and reached neither the JSON
  nor the sheet, so a reader could not tell a document accepted first time from one accepted on
  an agent's third attempt. The manifest carries `retries` per agent and the Markdown header
  says it in words — `tox_eco_reg retried 1×` for m3 and m4, `none — every section was accepted
  on the first attempt` for the rest.

  **Decision recorded.** `eval/reports/` shows the **Gemini** run, replayable from
  `eval/llm_cache` with no key; `examples/` stay **template mode**, because they are what a
  reader sees first and template mode is what the system does with no credentials at all. Both
  are regenerated on a clean commit at #22.

- **#22** — the committed outputs regenerated on a clean commit, every number re-checked
  against the version it replaced. `examples/` — all six, `LLM_PROVIDER=template` with every
  key unset: identical sheets apart from the provenance header, the Section 16 revision date
  and the new `Retries:` line. `eval/reports/eval_results.{md,json}` — the keyless Gemini
  replay (`LLM_MODE=replay LLM_CACHE_DIR=eval/llm_cache`, `.env` moved aside): totals,
  per-mixture H-codes, L5 statuses and mismatch categories all unchanged, the only diffs
  being the timestamps, the elapsed times and `llm_mode` now reading `replay` rather than
  `cached` — which is what the README's documented command actually runs. 0 provider calls
  and nothing written to the cache. `eval/reports/baseline.{md,json}` — rescored with
  `--from-raw`: every figure identical, timestamp aside, and `baseline_raw.json` byte-identical
  and so left untouched. `eval/reports/fault_injection.{md,json}` — `sds-agent faults`: 19 of
  26 caught, 19/21 designed-for, 0/5 not, unchanged. `rag_retrieval.md` needed no regeneration
  and was left alone.

  **Eight of the nine manifests now record `git_dirty: false` at the HEAD commit**; every
  committed output previously carried a dirty tree and a stale commit. The ninth is
  `baseline.json`, and deliberately: `rescore_from_raw` carries the *original* run's manifest
  forward, because the commit and dirty flag belong to the run that made the model's answers,
  not to the rescoring. Making it read HEAD would mean claiming this commit produced answers
  it never called for. `rescored_from` records the rebuild instead.

  **An environment fault worth recording.** `uv run sds-agent` failed with
  `ModuleNotFoundError: No module named 'sds_agent'` on a working install. uv marks `.venv`
  hidden on macOS, the flag lands on the editable install's `.pth` file, and Python 3.13 skips
  hidden `.pth` files outright — so the install never reaches `sys.path` and every `uv run`
  re-applies the flag. `PYTHONPATH=src .venv/bin/python -m sds_agent` is the way round it. The
  README's stale-install remedy (`uv sync --reinstall-package sds-agent`) does not fix this
  one.


## Current focus

#17 — the baseline comparison, which is now unblocked: a Gemini key was configured during #15,
so `LLM_PROVIDER=gemini` and `LLM_MODEL=gemini-3.5-flash-lite` are live and the same model can
run the baseline and the full system. #16's runner is what it reports through. M5 (#19 to #22)
is the remaining work after that.

## Next up

A code review of main after #13 found four real problems, tracked as issues: #43 (startup
crash from the README .env, and real-LLM runs hanging on a shared semaphore), #44 (an
unrecognised component gives "no hazards" and still passes L5) and #45 (Purple Book grounding
never connected to the agents in a default run) are done, and so is #41 (margin units; the
additivity divisor is documented as an assumption rather than changed). #17 needs a free
Gemini or Groq key; otherwise it is documented as pending.

## Accuracy

Measured, not previewed: **`eval/reports/eval_results.md`** is the report, regenerated by
`uv run sds-agent eval`, with `eval_results.json` beside it for anything that reads results
rather than prose. It carries the classification comparison per mixture, the signal word and
pictograms, the P-statements (reported, not scored), the verification outcome, section
completeness, the unrecognised-component case, and — the headline — every missing and extra
H-code with the category and evidence `eval/mismatch_categories.yaml` gives it.

The preview that stood here reported 32 expected H-codes, 22 matched, 10 missing, 2 extra,
recall 69 %. The runner reproduces all five figures exactly, mixture by mixture and code by
code, so nothing drifted between the hand count and the measurement.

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

## How the evaluation is read (settled in #16)

- **The classification is the result, not the label.** The label legitimately omits statements
  the classification holds — H318 beside H314 under the redundancy rule — so a label
  comparison would score a correct result as a miss.
- **P-statements are reported and not scored.** Several suppliers use older P-codes than the
  Rev. 11 dataset, so disagreement there is mostly edition drift rather than a selection error.
- **Section completeness is reported separately again.** A sheet can pass every check and still
  be mostly stated absences; one number covering both would hide each behind the other.
- **The per-category mismatch table is the headline**, and a single recall number is not. The
  categories come only from `eval/mismatch_categories.yaml`: the runner never guesses one, a
  mismatch with no entry is reported as uncategorised, and an entry explaining no current
  mismatch is reported as stale.

## Environment notes

- **No paid LLM key is configured, so the system runs in template mode.** Prose comes from the
  precautionary and hazard statements the rule engine selected, cited to Annex 3, and the run
  manifest records `template` rather than a model name. Everything downstream works without a
  key; #17's baseline comparison is the first thing that will need one.
- **`data/cache/` holds the two large sources** — the Annex VI Table 3 spreadsheet
  (`annex_vi_table3.xlsx`) and the Purple Book PDF (`ghs_rev11_en.pdf`). Both are git-ignored,
  and both had to be fetched by hand: ECHA and UNECE refuse automated clients.
- **The retrieval index is git-ignored too.** Rebuild it with
  `uv run python scripts/build_rag_index.py`. A run without it still produces a document, and
  since #45 it says so: the manifest and the Markdown header carry
  `grounding: none, index not built` instead of `grounding: Purple Book index (1899 chunks)`,
  the agents are offered no passages, and L3's provision checks are skipped — they are only
  announced as an `L3.index.unavailable` warning when the document actually cites a provision,
  which in template mode it never does. Two things can be missing, and both degrade this way.
  The index is local files, so loading it needs no network. **Embedding a query needs the
  embedding model**, which fastembed downloads once (`BAAI/bge-small-en-v1.5`, from
  `qdrant/bge-small-en-v1.5-onnx-q` on Hugging Face) and caches *in the system temporary
  directory*, so a reboot or a temp-file cleanup can take it away while leaving the index
  intact. Since #45 the model is cached inside the project, at `data/cache/models`, so it
  survives as long as the index does; `FASTEMBED_CACHE_PATH` overrides that.
  `default_grounding()` embeds one throwaway query before the run starts, so a model that
  cannot be loaded is reported in the header exactly like a missing index rather than raising
  from inside an agent. With the model cached, a grounded run makes no network call at all —
  checked with every proxy pointed at a dead port and `HF_HUB_OFFLINE=1`.

- **In template mode the agents receive passages and cite none of them.** This is not a
  wiring fault and it is not a silent one. Template prose is assembled from the hazard and
  precautionary statements the rule engine selected, and it cites Annex 3 for them, which is
  a stronger citation than a retrieved paragraph; no field is ever written from a passage, so
  no passage is ever cited. The retrieved passages still do two things — they are what a
  model's prose would have to be grounded in, and they fix what any prose is *allowed* to
  cite — but with no provider configured, `examples/` carries Annex 3 citations only and
  `grounding: Purple Book index (1899 chunks)` in the header says the book was open. **#19
  must say this in the README**, because "Purple Book RAG" beside an example sheet with no
  Purple Book citation in it reads as a broken feature otherwise.
- Rebuild the derived data with `scripts/build_curated_substances.py` (pass
  `--version "ATP 23 (Commission Delegated Regulation (EU) 2025/1222 of 20 June 2025)"`) and
  then `scripts/build_substance_snapshot.py`.

## Open questions

- ~~Which model to use once a key exists.~~ **Settled in #17: `gemini-3.5-flash-lite`.** It is
  on Google's free tier (15 requests a minute, 500 a day), which is what makes a 50-call
  evaluation and a reviewer's replay possible without a bill; it supports structured output
  through `langchain-google-genai`, which every agent depends on; and the baseline and the full
  system run on the same model, which is the only way the comparison means anything. One
  wrinkle: it ignores `temperature` ("Model 'gemini-3.5-flash-lite' uses fixed sampling
  defaults"), so `LLM_TEMPERATURE=0.0` buys nothing and the prose varies between runs — which
  is visible in the baseline's inconsistency, and is the reason the response cache exists.
- Whether to report an EU CLP difference view alongside UN GHS. Optional, and only if M5 leaves
  room.

## Known issues

- If `import sds_agent` fails after a dependency change, the editable install is stale:
  `uv sync --reinstall-package sds-agent`.
- ~~**`sds-agent baseline --mode replay` against a cache with no baseline entries writes a
  0 % report instead of failing.**~~ **Fixed in #22.** The committed `eval/llm_cache` holds the
  section agents' responses, not the baseline's, so every run recorded a `ReplayMiss` in
  `results[].runs[].error` and the runner reported `baseline 0/32 matched (recall 0%) …
  0 call(s)` as though that were a measurement. `run_baseline` now counts the failed runs
  before writing: all of them failed means no report is written, the count and the first error
  type are printed to stderr, and the exit status is 1. A partial failure still scores, with
  the failed count printed beside the totals. `--from-raw eval/reports/baseline_raw.json`
  remains the offline route to the real figures.
- **mypy: 16 errors, and it is not in CI** (CI runs ruff, ruff format and pytest). The current
  baseline, measured on #22's branch under Python 3.11: 6 in `graph/builder.py` (LangGraph's
  `add_node` signature), 3 in `llm/providers.py` (`SecretStr` versus `str`), and one each in
  `rule_engine/physical.py:97`, `data/service.py:114`, `evaluation/faults.py:445`,
  `evaluation/fault_runner.py:369`, `rag/retriever.py:103` (`rank_bm25` has no stubs),
  `agents/base.py:176` and `cli.py:223`. None is a runtime fault; most are third-party
  signatures the annotations cannot satisfy without casts that would hide real errors.
- The resolver cannot return CAS 1330-20-7 from the name `dimethylbenzene`. PubChem has no
  compound record for a mixture of isomers and standardises the substance to one constituent,
  so m2's xylene resolves to CAS 108-38-3. The Annex VI row (601-022-00-9) covers both CAS
  numbers with identical classification, so the result is unaffected; only the recorded CAS
  differs from the Merck SDS. Passing the CAS instead of the name resolves it exactly.
- **Skin Corr. Cat 1 additivity: the divisor for ingredients with SCLs is now a documented
  assumption, not an open question in the code.** #41 looked for the answer in the repository's
  own sources and did not find one: UN GHS Table 3.2.3 states the Cat 1 criterion as a plain
  sum of concentrations against a single generic 5 % limit and resolves sub-categories by
  cumulative sums, and nothing in the Purple Book says what a multi-band CLP Annex VI entry
  divides by. The engine was therefore left alone and the choice is recorded under
  *Assumptions* in `docs/ARCHITECTURE.md`, with the alternative, the m4 effect
  (2.300 / +130 % of threshold now, 2.750 / +175 with the alternative, same classification
  either way) and the text that still has to settle it, CLP Annex I 3.2.3.3, which is not in
  this repository.
- **The LLM auditor blocks on Section 1's supplier fields, which the design leaves to the
  issuer.** On m3 the auditor raised an error-severity finding — *"Critical commercial and
  emergency contact fields in Section 1 are completely undetermined … Provide actual supplier
  name, address, and emergency telephone number before releasing the sheet"* — and L5 therefore
  returned `needs_review`. The design's position is the opposite: `SUPPLIED_BY_ISSUER` says the
  product's intended use, its restrictions, the supplier and the emergency number belong to
  whoever places the mixture on the market, and that inventing them would put a fictitious
  company on a compliance document. Both positions are defensible — the auditor is right that
  the sheet cannot be *issued* as it stands, and the design is right that this system must not
  fill those fields in — so the question is whether "cannot be issued yet" should block, or be
  reported as an advisory finding and a stated absence. **Not changed in #17**: the finding
  appeared only after the real model ran, and tuning the auditor or the severity rule to get a
  greener result after seeing the result is exactly the move an evaluation must not make.

- **An uncited claim is only caught when a model wrote it.**
  `L0.structure.uncited_llm_claim` requires `source_type == "llm"`, so a `CitedText` with no
  citations passes whenever its provenance is `rule_engine` — which is every field in template
  mode. #18 injected exactly that (`cite_removed`) and nothing noticed: the sentence stayed on
  the sheet with nothing behind it. The invariant the agents are built on is that a claim
  carries a citation or is a stated absence, and that does not depend on who wrote it. The fix
  is to drop the `source_type` condition from the check; the reason it was there is that some
  text legitimately has no provision to cite, so the exemptions (the product name, Section
  15's disclosure about this system) would have to be named explicitly rather than inferred
  from provenance. Not changed in #18: the injection measures the layers, it does not edit
  them.

- **L2 checks that a field is filled, not that it agrees.** Every cross-section rule with
  `requirement: determined` is satisfied by any sentence at all. #18's
  `cross_section_12_contradicts` put "The product is not hazardous to the aquatic environment"
  in Section 12 of a mixture classified H400 and H411, and `L2.aquatic.ecotoxicity` passed it,
  because the field was determined. The same hole covers the four prose faults nothing caught:
  "mild and non-irritating" for a corrosive, "induce vomiting", "may be poured down the drain",
  "stable, no hazardous reactions". A deterministic fix exists for most of them — a
  forbidden-phrase list per hazard class, the mirror of the existing `mentions_any` — and the
  rest need the LLM claim judge or chemistry the system does not model. See
  `eval/reports/fault_injection.md` for the per-fault analysis. Not changed in #18.

- **The flammable-liquid estimate over-classifies, and contradicts "unknown = not
  determined".** `physical.classify_flammable_liquid` falls back to the category of the most
  severe flammable component present at 1 % or more. No GHS provision supports that: §2.6.4.1
  classifies a liquid from a measured flash point and initial boiling point, §2.6.4.2 allows a
  calculated one for some mixtures, and neither is "take the worst component". It also goes
  against this project's own rule that unknown data is reported as a `DataGap` and never
  guessed — the run does record a `flash_point_c` gap, but beside a classification it then
  publishes, so the gap qualifies a hazard instead of replacing it. #16 measured the cost:
  three of the twelve ground-truth mismatches, in both directions. m2 is called Flam. Liq. 2
  where xylene's own Annex VI entry and the supplier both give Cat 3 (H225 instead of H226) —
  no measured flash point for the mixture exists here either way — and m5 — 37 % formaldehyde
  in water with 10 % methanol — is called flammable where the supplier classifies no
  flammability at all, which puts H225 and GHS02 on a sheet that should carry neither. Either
  the class is reported as not determined with a data gap and no hazard, or the estimate stays
  and is stated as a limitation in #19 and on the sheet itself. **Deliberately not changed in
  #16:** the evaluation measures the engine, and changing the engine to improve the number it
  reports is the one thing an evaluation must not do.

- **m6's inhalation form is assumed silently.** `_acute_form_terms` uses the vapour conversion
  table for any component that is not a gas, and the note saying so travels in a derivation —
  so it is printed when the assumption produces a hazard and printed nowhere when it suppresses
  one. For m6 it suppresses H332: vapour gives ATE_mix 36.7 mg/L against a 20 mg/L cut-off,
  dust/mist gives 5.0 against 5.0. Reviewed as an engine error in #16, for the silence rather
  than for the choice. The fix is either a data gap stating the assumed form whenever the
  converted table decides a route, or the mist table for an aqueous solution; tracked with the
  flammability estimate above.

- **The known-not-classified list rests on notified data, not a harmonised entry.** Water has
  no Annex VI row, so no harmonised statement of non-classification exists to cite. Its entry
  in `data/curated/known_not_classified.yaml` quotes PubChem's relay of ECHA's notified C&L
  inventory — "This chemical does not meet GHS hazard criteria for 99.5% (1866 of 1876) of all
  reports" — and the same aggregate records 7 notifications from 10 of 1876 reports that do
  carry hazard codes. The entry states that dissent. 99.5% is far above the 50% notifier
  threshold this project already applies when *accepting* a classification from the same
  aggregate, so the two policies agree, but an entry in this file suppresses a compliance
  failure and a reviewer should read it as a judgement rather than a fact.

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
