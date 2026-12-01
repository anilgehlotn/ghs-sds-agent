#!/usr/bin/env python3
"""Score retrieval over the Purple Book index: recall@5, recall@10 and MRR.

Compares dense-only, BM25-only and hybrid RRF on the questions in
``eval/rag/questions.yaml`` and writes ``eval/reports/rag_retrieval.md``.

The questions ship with empty ``expected_section_ids`` on purpose: they must come from the
parsed document rather than from memory. Run ``--propose`` first to print what the index
actually returns for each question, confirm the right sections by reading them, fill them in,
and set ``expected_filled: true``.

Usage::

    uv run python scripts/eval_rag.py --propose   # suggest expected sections for review
    uv run python scripts/eval_rag.py             # score, once the expectations are filled
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sds_agent.rag.index import RagIndexError, load_index  # noqa: E402
from sds_agent.rag.retriever import Retriever  # noqa: E402

QUESTIONS_PATH = Path("eval/rag/questions.yaml")
REPORT_PATH = Path("eval/reports/rag_retrieval.md")
MODES = ("dense", "bm25", "hybrid")
RECALL_AT = (5, 10)

LIVE_VARIANTS: tuple[tuple[str, dict[str, Any], dict[str, Any], bool], ...] = (
    ("baseline (RRF over dense + BM25)", {"decision_logic_penalty": 1.0}, {}, False),
    ("+ (c) decision-logic discount 0.75", {}, {}, True),
    ("+ (d) cross-encoder rerank, top 20", {"rerank": True}, {}, False),
    ("+ (e) scoped (agent usage)", {}, {"scoped": True}, False),
)
"""Variants this script can still measure, because they are configuration.

Each is a label, the retriever's settings, the scoring settings, and whether it was kept as
the default. (e) is not a default to keep or drop: it is how an agent will call the retriever,
measured alongside the rest for comparison.
"""

RECORDED_VARIANTS: tuple[tuple[str, dict[str, float], bool], ...] = (
    (
        "+ (a) contextual chunk headers",
        {"recall@5": 0.511, "recall@10": 0.594, "mrr": 0.569},
        False,
    ),
    (
        "+ (b) exclude heading-only chunks",
        {"recall@5": 0.456, "recall@10": 0.556, "mrr": 0.519},
        False,
    ),
)
"""Variants that were measured, lost, and removed from the code.

Their numbers are recorded rather than recomputed: the code that produced them is gone, so
re-running this script cannot reproduce these two rows. Both were measured against the same
index and the same questions as the live rows above.
"""


FINDINGS = """## Findings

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
"""


def load_questions(path: Path) -> dict[str, Any]:
    """Load the question set."""
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def expected_of(question: dict[str, Any]) -> set[str]:
    """Every identifier that counts as a correct hit for one question.

    A question normally names section ids. It may instead — or as well — name chunk ids,
    because Annex 3's precautionary matrix gives all forty-one of its hazard-class blocks the
    same section number, so no section id can say which block the question wants.
    """
    sections = {str(s) for s in question.get("expected_section_ids") or []}
    chunks = {str(c) for c in question.get("expected_chunk_ids") or []}
    return sections | chunks


def identifies_by_chunk(question: dict[str, Any]) -> bool:
    """True when this question's expectations are chunk ids rather than section ids."""
    return bool(question.get("expected_chunk_ids"))


def recall_at(expected: set[str], returned: list[str], k: int) -> float:
    """Share of expected identifiers appearing in the first k results."""
    if not expected:
        return 0.0
    hits = {identifier for identifier in returned[:k] if identifier in expected}
    return len(hits) / len(expected)


def reciprocal_rank(expected: set[str], returned: list[str]) -> float:
    """1/rank of the first expected identifier, or 0 when none is returned."""
    for rank, identifier in enumerate(returned, start=1):
        if identifier in expected:
            return 1.0 / rank
    return 0.0


def first_hit_rank(expected: set[str], returned: list[str]) -> int | None:
    """The rank of the first correct hit, or None when there is none."""
    for rank, identifier in enumerate(returned, start=1):
        if identifier in expected:
            return rank
    return None


def scope_of(question: dict[str, Any], *, scoped: bool) -> dict[str, Any]:
    """The chapter filter an agent would pass for this question, if any.

    An agent retrieving for a hazard class knows the chapter that class is classified under —
    see ``sds_agent.rag.chapters`` — so it can scope the search. A question with no hint is
    searched unscoped, as an agent with no class in hand would.
    """
    hint = question.get("chapter_hint")
    return {"chapter": str(hint)} if scoped and hint else {}


def returned_ids(
    retriever: Retriever,
    question: dict[str, Any],
    mode: str,
    *,
    scoped: bool = False,
    **kwargs: Any,
) -> list[str]:
    """The identifiers one query returns, best first, one per distinct result.

    Results are reduced to chunk ids for a question that expects chunk ids and to section ids
    otherwise, so a section that contributed several chunks occupies one rank, not several.
    """
    results = retriever.search(
        question["question"],
        k=max(RECALL_AT),
        mode=mode,  # type: ignore[arg-type]
        **scope_of(question, scoped=scoped),
        **kwargs,
    )
    by_chunk = identifies_by_chunk(question)
    seen: list[str] = []
    for result in results:
        identifier = result.chunk.chunk_id if by_chunk else result.chunk.section_id
        if identifier not in seen:
            seen.append(identifier)
    return seen


def propose(retriever: Retriever, questions: list[dict[str, Any]]) -> None:
    """Print what the index returns for each question, for human review."""
    print("Proposed expected sections, for review. Read each section before accepting it.\n")
    for question in questions:
        print(f"{question['id']}: {question['question']}")
        hint = question.get("chapter_hint")
        results = retriever.search(question["question"], k=5, mode="hybrid")
        for result in results:
            chunk = result.chunk
            marker = "*" if hint and chunk.chapter == hint else " "
            text = " ".join(chunk.text.split())
            print(
                f"  {marker} {chunk.section_id:14} (ch {chunk.chapter:5} p.{chunk.pages:>8}) "
                f"{text[:90]}"
            )
        print()
    print("* marks a hit in the question's chapter_hint.")


def score(
    retriever: Retriever, questions: list[dict[str, Any]], **kwargs: Any
) -> dict[str, dict[str, float]]:
    """Score every mode over the question set."""
    totals: dict[str, dict[str, float]] = {
        mode: {f"recall@{k}": 0.0 for k in RECALL_AT} | {"mrr": 0.0} for mode in MODES
    }
    for question in questions:
        expected = expected_of(question)
        for mode in MODES:
            returned = returned_ids(retriever, question, mode, **kwargs)
            for k in RECALL_AT:
                totals[mode][f"recall@{k}"] += recall_at(expected, returned, k)
            totals[mode]["mrr"] += reciprocal_rank(expected, returned)
    count = len(questions)
    return {
        mode: {metric: value / count for metric, value in metrics.items()}
        for mode, metrics in totals.items()
    }


def per_question(
    retriever: Retriever, questions: list[dict[str, Any]], mode: str = "hybrid", **kwargs: Any
) -> list[tuple[str, int | None, int | None, int]]:
    """Per question: the rank of the first correct hit unscoped, then scoped by its chapter
    hint, and how many identifiers were expected."""
    rows: list[tuple[str, int | None, int | None, int]] = []
    for question in questions:
        expected = expected_of(question)
        unscoped = returned_ids(retriever, question, mode, **kwargs)
        scoped = returned_ids(retriever, question, mode, scoped=True, **kwargs)
        rows.append(
            (
                question["id"],
                first_hit_rank(expected, unscoped),
                first_hit_rank(expected, scoped),
                len(expected),
            )
        )
    return rows


def ablation(
    retriever_for: Any, questions: list[dict[str, Any]]
) -> list[tuple[str, dict[str, float], bool]]:
    """Score each live variant, newest configuration last."""
    rows: list[tuple[str, dict[str, float], bool]] = []
    for label, kwargs, scoring, kept in LIVE_VARIANTS:
        print(f"  scoring {label} ...", flush=True)
        rows.append((label, score(retriever_for(**kwargs), questions, **scoring)["hybrid"], kept))
    return rows


def write_report(
    results: dict[str, dict[str, float]],
    questions: list[dict[str, Any]],
    note: str,
    rows: list[tuple[str, dict[str, float], bool]],
    ranks: list[tuple[str, int | None, int | None, int]],
) -> Path:
    """Write the markdown report: current configuration, ablation and findings."""
    lines = [
        "# Purple Book retrieval evaluation",
        "",
        f"**Date:** {dt.date.today().isoformat()}",
        f"**Questions:** {len(questions)}",
        f"**Note:** {note}",
        "",
        "## Current configuration",
        "",
        "| retriever | recall@5 | recall@10 | MRR |",
        "| --- | --- | --- | --- |",
    ]
    for mode in MODES:
        metrics = results[mode]
        lines.append(
            f"| {mode} | {metrics['recall@5']:.3f} | {metrics['recall@10']:.3f} | "
            f"{metrics['mrr']:.3f} |"
        )
    lines += [
        "",
        "Recall is averaged per question over its expected sections. MRR uses the first",
        "expected section returned. Hybrid fuses dense and BM25 with reciprocal rank fusion.",
        "",
        "## Ablation",
        "",
        "Hybrid retrieval only. Each variant was tried on its own against the baseline and",
        "kept only where it improved recall@5 or MRR.",
        "",
        "Rows (a), (b) and (d) were each measured against the baseline alone. (c) was kept, so",
        "it is the default, and (e) is measured on top of it — (e) is scoping, not a ranking",
        "change, and the two are independent. (e) is not a default to keep or drop: the",
        "retriever stays unscoped, and an agent passes the chapter it already knows.",
        "",
        "| variant | recall@5 | recall@10 | MRR | kept |",
        "| --- | --- | --- | --- | --- |",
    ]
    ordered = [rows[0], *RECORDED_VARIANTS, *rows[1:]]
    for label, metrics, kept in ordered:
        if label.startswith("baseline"):
            mark = "reference"
        elif "(e)" in label:
            mark = "n/a — how agents call it"
        else:
            mark = "yes" if kept else "no"
        lines.append(
            f"| {label} | {metrics['recall@5']:.3f} | {metrics['recall@10']:.3f} | "
            f"{metrics['mrr']:.3f} | {mark} |"
        )
    lines += [
        "",
        "Rows (a) and (b) are recorded, not recomputed: both lost and their code was removed,",
        "so this script can no longer produce them. They were measured on the same index and",
        "question set as the rows around them.",
        "",
        "## First correct hit per question (hybrid, current configuration)",
        "",
        "`scoped` is the same query with the chapter filter set from the question's",
        "`chapter_hint`, which is how an agent will call the retriever.",
        "",
        "| question | unscoped | scoped (agent usage) | expected |",
        "| --- | --- | --- | --- |",
    ]
    for question_id, rank, scoped_rank, expected_count in ranks:
        lines.append(
            f"| {question_id} | {rank if rank is not None else 'miss'} | "
            f"{scoped_rank if scoped_rank is not None else 'miss'} | {expected_count} |"
        )
    lines += ["", FINDINGS, ""]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    return REPORT_PATH


def main(argv: list[str] | None = None) -> int:
    """Propose or score."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument(
        "--propose", action="store_true", help="print candidate sections for review"
    )
    parser.add_argument(
        "--no-ablation",
        action="store_true",
        help="skip re-scoring the variants, which needs the cross-encoder model",
    )
    args = parser.parse_args(argv)

    data = load_questions(args.questions)
    questions = data.get("questions") or []
    if not questions:
        print(f"ERROR: no questions in {args.questions}", file=sys.stderr)
        return 1

    try:
        index = load_index()
    except RagIndexError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    retriever = Retriever(index=index)

    if args.propose:
        propose(retriever, questions)
        return 0

    unfilled = [q["id"] for q in questions if not expected_of(q)]
    if unfilled:
        print(
            f"STOPPED: {len(unfilled)} of {len(questions)} questions have no expected "
            f"sections yet ({', '.join(unfilled[:5])}...).\n"
            "Run with --propose, confirm the sections by reading them, fill them into "
            f"{args.questions} and set expected_filled: true.\n"
            "No report was written: scoring against empty expectations would be meaningless.",
            file=sys.stderr,
        )
        return 3

    results = score(retriever, questions)
    print("| retriever | recall@5 | recall@10 | MRR |")
    print("| --- | --- | --- | --- |")
    for mode in MODES:
        metrics = results[mode]
        print(
            f"| {mode} | {metrics['recall@5']:.3f} | {metrics['recall@10']:.3f} | "
            f"{metrics['mrr']:.3f} |"
        )
    ranks = per_question(retriever, questions)
    print("\nhybrid: rank of the first correct hit per question")
    print("| question | unscoped | scoped (agent usage) | expected |")
    print("| --- | --- | --- | --- |")
    for question_id, rank, scoped_rank, expected_count in ranks:
        print(
            f"| {question_id} | {rank if rank is not None else 'miss'} | "
            f"{scoped_rank if scoped_rank is not None else 'miss'} | {expected_count} |"
        )

    rows: list[tuple[str, dict[str, float], bool]] = []
    if not args.no_ablation:
        print("\nablation:")
        rows = ablation(lambda **kwargs: Retriever(index=index, **kwargs), questions)
    if not rows:
        rows = [("current configuration", results["hybrid"], True)]

    path = write_report(
        results, questions, str(data.get("metadata", {}).get("note", "")), rows, ranks
    )
    print(f"\nwritten: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
