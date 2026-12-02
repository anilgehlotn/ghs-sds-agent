"""Reading a safety data sheet generically: which agent owns a section, and what a field holds.

The verifier walks sections it was not written against — #18 will hand it sheets with faults
injected into arbitrary fields — so it inspects them through the models rather than by naming
every field. That way a field added to a section is checked without the verifier changing.
"""

from collections.abc import Iterator
from typing import Any

from pydantic import BaseModel

from sds_agent.models import CitedText, NotDetermined, PropertyValue, SafetyDataSheet

SECTION_OWNERS: dict[int, str] = {
    1: "identification_hazards",
    2: "identification_hazards",
    3: "identification_hazards",
    4: "emergency_response",
    5: "emergency_response",
    6: "emergency_response",
    7: "handling_exposure",
    8: "handling_exposure",
    9: "handling_exposure",
    10: "handling_exposure",
    11: "tox_eco_reg",
    12: "tox_eco_reg",
    13: "tox_eco_reg",
    14: "tox_eco_reg",
    15: "tox_eco_reg",
    16: "tox_eco_reg",
}
"""Which agent writes each section, so the graph can route an error to the one that can fix it.

This mirrors the agents' ``owned_sections``; a test holds the two in agreement, because a
disagreement would send feedback to an agent with no power to act on it.
"""


def owner_of(section: int) -> str | None:
    """The agent that owns one section, or None for a number that is not a section."""
    return SECTION_OWNERS.get(section)


def section_fields(section: BaseModel) -> dict[str, Any]:
    """One section's fields, by name."""
    return {name: getattr(section, name) for name in type(section).model_fields}


def iter_sections(sds: SafetyDataSheet) -> Iterator[tuple[int, BaseModel]]:
    """Every section with its number, in order."""
    for number in range(1, 17):
        yield number, sds.section(number)


def iter_cited_texts(sds: SafetyDataSheet) -> Iterator[tuple[int, str, CitedText]]:
    """Every CitedText in the document, with the section and field it sits in.

    A list field yields one entry per item, with an indexed field name, so an issue points at
    the specific entry rather than the whole list.
    """
    for number, section in iter_sections(sds):
        for name, value in section_fields(section).items():
            if isinstance(value, CitedText):
                yield number, name, value
            elif isinstance(value, list):
                for index, item in enumerate(value):
                    if isinstance(item, CitedText):
                        yield number, f"{name}[{index}]", item


def iter_prose(sds: SafetyDataSheet) -> Iterator[tuple[int, str, str]]:
    """Every piece of narrative text, for checks that read what the sheet says.

    Includes the reasons given for undetermined values: a reason is text a reader sees, so an
    H-code smuggled into one would be just as wrong as in a claim.
    """
    for number, section in iter_sections(sds):
        for name, value in section_fields(section).items():
            yield from _texts_in(number, name, value)


def _texts_in(number: int, name: str, value: Any) -> Iterator[tuple[int, str, str]]:
    """The text inside one field, however it is shaped."""
    if isinstance(value, CitedText):
        yield number, name, value.text
    elif isinstance(value, NotDetermined):
        yield number, name, value.reason
    elif isinstance(value, PropertyValue):
        for text in (value.text, value.not_determined_reason):
            if text:
                yield number, name, text
    elif isinstance(value, str):
        if value:
            yield number, name, value
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _texts_in(number, f"{name}[{index}]", item)


def is_determined(value: Any) -> bool:
    """True when a field actually says something.

    A ``NotDetermined`` is not determined whatever its reason; an empty list says nothing
    either. Prose made only of whitespace counts as absent, because it reads as absent.
    """
    if isinstance(value, NotDetermined) or value is None:
        return False
    if isinstance(value, CitedText):
        return bool(value.text.strip())
    if isinstance(value, list | tuple):
        return bool(value)
    if isinstance(value, str):
        return bool(value.strip())
    return True


def field_value(sds: SafetyDataSheet, section: int, field: str) -> Any:
    """One field of one section, or None when the section has no such field."""
    try:
        return getattr(sds.section(section), field)
    except (KeyError, AttributeError):
        return None


def field_text(value: Any) -> str:
    """Whatever text a field carries, flattened for a substring check."""
    if isinstance(value, CitedText):
        return value.text
    if isinstance(value, NotDetermined):
        return value.reason
    if isinstance(value, list):
        return " ".join(field_text(item) for item in value)
    return str(value) if value is not None else ""


def field_citations(value: Any) -> list[str]:
    """Every citation a field carries."""
    if isinstance(value, CitedText):
        return list(value.citations)
    if isinstance(value, list):
        return [citation for item in value for citation in field_citations(item)]
    return []
