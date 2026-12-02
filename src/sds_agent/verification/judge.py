"""The optional claim-support check: does the cited passage actually say this?

L3's deterministic half proves a citation *resolves* — that the provision exists, on the page
given. It cannot prove the provision *supports* the sentence in front of it. That needs
reading, so it needs a model, which makes it the one check that costs money and can be wrong.
It is therefore off by default behind ``VERIFY_CLAIM_SUPPORT``, and it runs only over fields a
model wrote: template prose is assembled verbatim from statements the rule engine selected, so
there is no gap between claim and source to judge.

A judgement of "unsupported" is reported as a warning, not an error. The judge is itself an
LLM and can be wrong, and sending an agent back to fight a disagreement it cannot resolve
would be worse than showing a reviewer both and letting them look.
"""

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from sds_agent.models import SafetyDataSheet, VerificationIssue
from sds_agent.verification.checks import issue
from sds_agent.verification.fields import iter_cited_texts

JUDGE_PROMPT_VERSION = "v1"

JUDGE_SYSTEM = """You check whether a cited passage supports a claim.

You are given one sentence from a safety data sheet and the passage it cites. Decide only
whether the passage supports the sentence. Do not judge whether the sentence is good advice,
whether it is well written, or whether you would have written it differently.

Answer `supported: true` when the passage states, requires or clearly implies the sentence.
Answer `supported: false` when the passage is about something else, or says less than the
sentence claims. When in doubt, answer true: a reviewer's attention is scarce, and a false
alarm costs more than a missed one here, because the deterministic checks already cover
whether the citation resolves at all.
"""


class SupportVerdict(BaseModel):
    """Whether one cited passage supports one claim."""

    model_config = ConfigDict(extra="forbid")

    supported: bool = Field(description="True when the passage supports the claim.")
    reason: str = Field(default="", description="One sentence, only when unsupported.")


@dataclass
class ClaimJudge:
    """Asks an LLM whether each cited passage supports the claim that cites it."""

    client: Any
    retriever: Any = None
    prompt_version: str = JUDGE_PROMPT_VERSION

    def check(self, sds: SafetyDataSheet) -> list[VerificationIssue]:
        """Judge every model-written claim in the sheet."""
        from sds_agent.agents.sections import run_async

        issues: list[VerificationIssue] = []
        for number, name, cited in iter_cited_texts(sds):
            if cited.source_type != "llm":
                continue
            for citation in cited.citations:
                passage = self._passage_for(citation)
                if passage is None:
                    continue
                verdict = run_async(self._ask(cited.text, citation, passage))
                if not verdict.supported:
                    issues.append(
                        issue(
                            "L3",
                            "L3.claim.unsupported_by_citation",
                            f"the cited passage does not appear to support this claim: "
                            f"{verdict.reason or 'no reason given'} "
                            f"(claim: {cited.text[:70]!r}, citation: {citation})",
                            section=number,
                            field=name,
                            severity="warning",
                        )
                    )
        return issues

    async def _ask(self, claim: str, citation: str, passage: str) -> SupportVerdict:
        """One judgement."""
        return await self.client.structured(
            [
                {"role": "system", "content": JUDGE_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"CLAIM\n{claim}\n\nCITED PASSAGE ({citation})\n{passage}\n\n"
                        "Does the passage support the claim?"
                    ),
                },
            ],
            SupportVerdict,
            prompt_version=self.prompt_version,
        )

    def _passage_for(self, citation: str) -> str | None:
        """The text behind one citation, when it can be fetched.

        Annex 3 statement citations are their own text and need no judging, and a provision
        can only be fetched where the index is built.
        """
        if self.retriever is None:
            return None
        from sds_agent.verification.checks import PURPLE_BOOK_CITATION_RE

        match = PURPLE_BOOK_CITATION_RE.match(citation)
        if match is None:
            return None
        section_id = (match.group("section") or match.group("table") or "").strip()
        annex = match.group("annex")
        chunk = self.retriever.get_section(section_id, annex=int(annex) if annex else None)
        return chunk.text if chunk is not None else None
