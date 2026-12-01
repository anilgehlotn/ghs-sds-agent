# Purple Book retrieval evaluation

**Date:** 2026-12-02
**Questions:** 15
**Note:** expected sections proposed from the parsed document and reviewed by a human

## Current configuration

| retriever | recall@5 | recall@10 | MRR |
| --- | --- | --- | --- |
| dense | 0.456 | 0.622 | 0.498 |
| bm25 | 0.444 | 0.617 | 0.447 |
| hybrid | 0.611 | 0.689 | 0.584 |

Recall is averaged per question over its expected sections. MRR uses the first
expected section returned. Hybrid fuses dense and BM25 with reciprocal rank fusion.

## Ablation

Hybrid retrieval only. Each variant was tried on its own against the baseline and
kept only where it improved recall@5 or MRR.

Rows (a), (b) and (d) were each measured against the baseline alone. (c) was kept, so
it is the default, and (e) is measured on top of it — (e) is scoping, not a ranking
change, and the two are independent. (e) is not a default to keep or drop: the
retriever stays unscoped, and an agent passes the chapter it already knows.

| variant | recall@5 | recall@10 | MRR | kept |
| --- | --- | --- | --- | --- |
| baseline (RRF over dense + BM25) | 0.567 | 0.689 | 0.577 | reference |
| + (a) contextual chunk headers | 0.511 | 0.594 | 0.569 | no |
| + (b) exclude heading-only chunks | 0.456 | 0.556 | 0.519 | no |
| + (c) decision-logic discount 0.75 | 0.611 | 0.689 | 0.584 | yes |
| + (d) cross-encoder rerank, top 20 | 0.489 | 0.622 | 0.497 | no |
| + (e) scoped (agent usage) | 0.578 | 0.772 | 0.607 | n/a — how agents call it |

Rows (a) and (b) are recorded, not recomputed: both lost and their code was removed,
so this script can no longer produce them. They were measured on the same index and
question set as the rows around them.

## First correct hit per question (hybrid, current configuration)

`scoped` is the same query with the chapter filter set from the question's
`chapter_hint`, which is how an agent will call the retriever.

| question | unscoped | scoped (agent usage) | expected |
| --- | --- | --- | --- |
| q01 | 7 | 6 | 3 |
| q02 | 1 | 1 | 2 |
| q03 | 5 | 6 | 1 |
| q04 | 1 | 1 | 2 |
| q05 | 3 | 2 | 2 |
| q06 | 1 | 1 | 2 |
| q07 | miss | 10 | 4 |
| q08 | 1 | 1 | 2 |
| q09 | 4 | 3 | 3 |
| q10 | 2 | 1 | 2 |
| q11 | 1 | 1 | 2 |
| q12 | miss | miss | 2 |
| q13 | 3 | 2 | 2 |
| q14 | 1 | 1 | 2 |
| q15 | 1 | 3 | 1 |

## Findings

**What helped.** Only one of the four changes earned its place: discounting decision-logic
flowcharts. Each chapter ends in a flowchart that restates the chapter's whole vocabulary --
"Decision logic 3.2.2 for skin corrosion/irritation ... additivity ... bridging principles" --
so it matches almost any question about that chapter while stating none of its rules. It
crowded out the provisions beneath it. A 0.75 discount lifts recall@5 from 0.567 to 0.611 and
MRR from 0.577 to 0.584; q01 and q09 both improve, nothing regresses. A 0.5 discount scores
identically, so the lighter one is kept -- the flowcharts are still worth returning, just not
ahead of the rule they point at.

**What did not.** Contextual chunk headers (a) lost on every metric (recall@5 0.511, MRR
0.569). Prefixing the section's own heading and its parent's into the embedded text helped the
two questions it was aimed at -- q01 went from rank 8 to 2, q09 from 6 to 4 -- but cost more
elsewhere, notably q13 (2 to 7): a 384-dimension vector over a short paragraph is dominated by
whatever is prepended, so every chunk in a chapter drifted toward its chapter's heading and the
chunks stopped being distinguishable from one another. Excluding heading-only chunks (b) was
the worst change (recall@5 0.456): those headings are the titled parents of untitled
paragraphs, so they are often the most on-topic text in a section, and three questions expect
one directly. Cross-encoder reranking (d) was the most interesting failure -- it fixed q01
(8 to 2), q09 (6 to 1) and q10 (2 to 1), but lost q03, q15 and q02 outright, for recall@5 0.489
and MRR 0.497. ms-marco-MiniLM is trained on web search queries, and it reads a table of
numeric cut-off values or a precautionary-statement matrix as a poor answer to a
natural-language question even when it is exactly the provision asked for. It is kept behind
`rerank=True` because it clearly helps prose questions; it is off by default because this
document is largely tables.

**Remaining misses.** Two questions return nothing correct in the top 10, both for the same
reason: the question's wording matches the hazard class's *name*, which the criteria themselves
never use.

* **q12** (STOT single exposure, Category 3) expects 3.8.2.2.1 and 3.8.2.2.2. Those paragraphs
  are titled "Criteria for respiratory tract irritation" and "Criteria for narcotic effects"
  and say "as Category 3" -- they never write "specific target organ toxicity". That phrase
  appears in Annex 1 and Annex 8 headings and in Figure 3.8.1, which is what comes back.
* **q07** (summation method and M-factors) expects tables 4.1.3 to 4.1.5, which do contain
  "summation" and "M factor". They lose to Annex 9's aquatic guidance, including
  A9.7.5.5 "Setting M factors for metals and inorganic metal compounds". Annex 9 is 286 chunks
  of aquatic-hazard prose against four body provisions, so it wins on volume.

**Scoped retrieval is how agents will use this.** An agent writing an SDS section knows the
hazard class, so it knows the chapter: `chapter_for_hazard_class` in `sds_agent.rag.chapters`
maps one to the other, built from the chapter numbers Annex 3's precautionary matrix prints
beside each hazard class. Row (e) measures exactly that call. It is the best configuration
measured on two of three metrics -- recall@10 0.772 against 0.689, MRR 0.607 against 0.584 --
and recall@5 of 0.578, just under unscoped (c)'s 0.611. It helps where the competition was
coming from another part of the book (q05, q09, q10, q13 each improve) and costs a little
where the whole chapter is already crowded (q03 5 to 6, q15 1 to 3, both still found). The
default retriever stays unscoped, because scoping is the caller's decision and a question
whose answer sits outside the expected chapter would otherwise be unanswerable.

**Scoping fixes one of the two misses, and not the other.** q07 goes from a miss to rank 10:
Table 4.1.3 finally appears once Annex 9's aquatic guidance is out of the way, though it still
sits behind nine prose passages from chapter 4.1. q12 is unchanged -- still a miss, with all
ten hits inside chapter 3.8. Its competition was never the annexes: Figure 3.8.1, 3.8.1.1 and
Table 3.8.3 all name "specific target organ toxicity" while the criteria paragraphs do not.
Scoping cannot fix a mismatch that lives inside the chapter.

Both misses are the failure (a) was meant to fix, and (a) is the wrong instrument: the fix is
to give a chunk its parent's heading as *metadata to filter and boost on*, not as text to
embed. That, and a query expansion from hazard-class name to the effects the criteria
are written in terms of, are the next things to try.

