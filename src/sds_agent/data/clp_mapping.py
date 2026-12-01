"""Mapping between external notation and this project's hazard classes.

This module holds notation only — no hazard values. It translates:

* EU CLP Annex VI abbreviations such as ``Skin Corr. 1B`` or ``STOT SE 3``,
* the hazard class names used by ``rule_engine/data/ghs_codes.json``,
* and the Annex VI "Specific Conc. Limits, M-factors and ATE" column,

into :class:`~sds_agent.models.HazardClass` values, categories and numbers. An abbreviation
this table does not know raises :class:`UnknownNotationError` so a build fails loudly rather
than dropping a classification.
"""

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

from sds_agent.models import HazardClass

GHS_CODES_PACKAGE = "sds_agent.rule_engine.data"
GHS_CODES_FILENAME = "ghs_codes.json"


class UnknownNotationError(ValueError):
    """An abbreviation, class name or limit expression this module cannot map."""


# --------------------------------------------------------------------------------------
# Annex VI hazard class abbreviations
# --------------------------------------------------------------------------------------

ANNEX_VI_ABBREVIATIONS: dict[str, HazardClass] = {
    "Flam. Liq.": HazardClass.FLAMMABLE_LIQUID,
    "Ox. Liq.": HazardClass.OXIDISING_LIQUID,
    "Met. Corr.": HazardClass.CORROSIVE_TO_METALS,
    "Skin Corr.": HazardClass.SKIN_CORROSION_IRRITATION,
    "Skin Irrit.": HazardClass.SKIN_CORROSION_IRRITATION,
    "Eye Dam.": HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION,
    "Eye Irrit.": HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION,
    "Resp. Sens.": HazardClass.RESPIRATORY_SENSITISATION,
    "Skin Sens.": HazardClass.SKIN_SENSITISATION,
    "Muta.": HazardClass.GERM_CELL_MUTAGENICITY,
    "Carc.": HazardClass.CARCINOGENICITY,
    "Repr.": HazardClass.REPRODUCTIVE_TOXICITY,
    "STOT SE": HazardClass.STOT_SINGLE_EXPOSURE,
    "STOT RE": HazardClass.STOT_REPEATED_EXPOSURE,
    "Asp. Tox.": HazardClass.ASPIRATION_HAZARD,
    "Aquatic Acute": HazardClass.AQUATIC_ACUTE,
    "Aquatic Chronic": HazardClass.AQUATIC_CHRONIC,
}
"""Annex VI abbreviations this project classifies. ``Acute Tox.`` needs the H-code too."""

ACUTE_TOXICITY_BY_H_CODE: dict[str, HazardClass] = {
    "H300": HazardClass.ACUTE_TOXICITY_ORAL,
    "H301": HazardClass.ACUTE_TOXICITY_ORAL,
    "H302": HazardClass.ACUTE_TOXICITY_ORAL,
    "H310": HazardClass.ACUTE_TOXICITY_DERMAL,
    "H311": HazardClass.ACUTE_TOXICITY_DERMAL,
    "H312": HazardClass.ACUTE_TOXICITY_DERMAL,
    "H330": HazardClass.ACUTE_TOXICITY_INHALATION,
    "H331": HazardClass.ACUTE_TOXICITY_INHALATION,
    "H332": HazardClass.ACUTE_TOXICITY_INHALATION,
}
"""``Acute Tox. 3`` alone does not say which route; the H-code does."""

UNSUPPORTED_ABBREVIATIONS: dict[str, str] = {
    "Lact.": "effects on or via lactation (H362) are not evaluated by the rule engine",
    "Repr. Lact.": "effects on or via lactation (H362) are not evaluated by the rule engine",
    "Press. Gas": "gases under pressure are not a class this engine classifies",
    "Flam. Gas": "flammable gases are not a class this engine classifies",
    "Flam. Sol.": "flammable solids are not a class this engine classifies",
    "Ox. Sol.": "oxidising solids are not a class this engine classifies",
    "Self-heat.": "self-heating substances are not a class this engine classifies",
    "Self-react.": "self-reactive substances are not a class this engine classifies",
    "Water-react.": "water-reactive substances are not a class this engine classifies",
    "Pyr. Liq.": "pyrophoric liquids are not a class this engine classifies",
    "Pyr. Sol.": "pyrophoric solids are not a class this engine classifies",
    "Org. Perox.": "organic peroxides are not a class this engine classifies",
    "Expl.": "explosives are not a class this engine classifies",
    "Ozone": "hazardous to the ozone layer is not a class this engine classifies",
    "Aerosol": "aerosols are not a class this engine classifies",
}
"""Known Annex VI abbreviations that are deliberately out of scope, with the reason."""

ABBREVIATION_RE = re.compile(
    r"^(?P<abbreviation>[A-Za-z][A-Za-z.\s/-]*?)\s*(?P<category>\d[A-Za-z]*)?$"
)

# --------------------------------------------------------------------------------------
# ghs_codes.json hazard class names
# --------------------------------------------------------------------------------------

GHS_DATASET_CLASS_NAMES: dict[str, HazardClass] = {
    "Acute toxicity, oral": HazardClass.ACUTE_TOXICITY_ORAL,
    "Acute toxicity, dermal": HazardClass.ACUTE_TOXICITY_DERMAL,
    "Acute toxicity, inhalation": HazardClass.ACUTE_TOXICITY_INHALATION,
    "Skin corrosion/irritation": HazardClass.SKIN_CORROSION_IRRITATION,
    "Serious eye damage/eye irritation": HazardClass.SERIOUS_EYE_DAMAGE_IRRITATION,
    "Sensitization, respiratory": HazardClass.RESPIRATORY_SENSITISATION,
    "Sensitization, Skin": HazardClass.SKIN_SENSITISATION,
    "Germ cell mutagenicity": HazardClass.GERM_CELL_MUTAGENICITY,
    "Carcinogenicity": HazardClass.CARCINOGENICITY,
    "Reproductive toxicity": HazardClass.REPRODUCTIVE_TOXICITY,
    "Specific target organ toxicity, single exposure": HazardClass.STOT_SINGLE_EXPOSURE,
    "Specific target organ toxicity, single exposure; Respiratory tract irritation": (
        HazardClass.STOT_SINGLE_EXPOSURE
    ),
    "Specific target organ toxicity, single exposure; Narcotic effects": (
        HazardClass.STOT_SINGLE_EXPOSURE
    ),
    "Specific target organ toxicity, repeated exposure": HazardClass.STOT_REPEATED_EXPOSURE,
    "Aspiration hazard": HazardClass.ASPIRATION_HAZARD,
    "Hazardous to the aquatic environment, acute hazard": HazardClass.AQUATIC_ACUTE,
    "Hazardous to the aquatic environment, long-term hazard": HazardClass.AQUATIC_CHRONIC,
    "Flammable liquids": HazardClass.FLAMMABLE_LIQUID,
    "Oxidizing liquids; Oxidizing solids": HazardClass.OXIDISING_LIQUID,
    "Corrosive to Metals": HazardClass.CORROSIVE_TO_METALS,
}
"""Dataset class names this project classifies. Anything else is out of scope, not an error."""

MULTI_CATEGORY_NOTE = (
    "the H-code covers several categories ({categories}); recorded as Cat {chosen} because the "
    "source does not say which"
)


@dataclass(frozen=True)
class MappedClassification:
    """One classification resolved to this project's notation."""

    hazard_class: HazardClass
    category: str
    h_code: str
    note: str | None = None


@lru_cache(maxsize=1)
def _ghs_codes() -> dict[str, dict]:
    """The generated GHS dataset's hazard statements."""
    source = resources.files(GHS_CODES_PACKAGE).joinpath(GHS_CODES_FILENAME)
    with source.open(encoding="utf-8") as handle:
        return json.load(handle)["hazard_statements"]


def normalise_category(raw: str) -> tuple[str, list[str]]:
    """Turn a dataset category string into one category label.

    ``"Category 2A"`` gives ``("2A", ["2A"])``; ``"Category 1, 1A, 1B, 1C"`` gives
    ``("1", [...])`` because the source does not say which sub-category applies.
    """
    text = raw.replace("Category", "").replace("Cat.", "").strip()
    parts = [part.strip().upper() for part in text.split(",") if part.strip()]
    if not parts:
        raise UnknownNotationError(f"cannot read a category from {raw!r}")
    if len(parts) == 1:
        return parts[0], parts
    digits = {"".join(ch for ch in part if ch.isdigit()) for part in parts}
    if len(digits) == 1:
        return digits.pop(), parts
    return parts[0], parts


def map_h_code(h_code: str) -> MappedClassification | None:
    """Map an H-code to a hazard class and category using the GHS dataset.

    Returns None for a code whose class this project does not classify. Raises when the code
    is not in the dataset at all, since that means the dataset and the source disagree.
    """
    code = h_code.strip()
    statements = _ghs_codes()
    entry = statements.get(code)
    if entry is None:
        base = re.sub(r"[A-Za-z]+$", "", code)
        entry = statements.get(base)
        if entry is None:
            raise UnknownNotationError(f"{code} is not in {GHS_CODES_FILENAME}")

    for class_entry in entry["classes"]:
        hazard_class = GHS_DATASET_CLASS_NAMES.get(class_entry["hazard_class"])
        if hazard_class is None:
            continue
        category, alternatives = normalise_category(class_entry["category"])
        note = (
            MULTI_CATEGORY_NOTE.format(categories=", ".join(alternatives), chosen=category)
            if len(alternatives) > 1
            else None
        )
        return MappedClassification(
            hazard_class=hazard_class, category=category, h_code=code, note=note
        )
    return None


def map_annex_vi_code(code: str, h_code: str | None = None) -> MappedClassification | None:
    """Map an Annex VI classification code such as ``Skin Corr. 1B`` or ``Acute Tox. 3``.

    Returns None when the class is deliberately out of scope. Raises
    :class:`UnknownNotationError` for notation this table does not recognise.
    """
    text = " ".join(code.split())
    match = ABBREVIATION_RE.match(text)
    if match is None:
        raise UnknownNotationError(f"cannot read an Annex VI code from {code!r}")
    abbreviation = match.group("abbreviation").strip()
    category = (match.group("category") or "").strip().upper()

    if abbreviation in UNSUPPORTED_ABBREVIATIONS:
        return None

    hazard_class = ANNEX_VI_ABBREVIATIONS.get(abbreviation)
    if hazard_class is None and abbreviation == "Acute Tox.":
        if h_code is None:
            raise UnknownNotationError(
                f"{code!r} needs its H-code to tell the exposure route apart"
            )
        hazard_class = ACUTE_TOXICITY_BY_H_CODE.get(h_code.strip())
        if hazard_class is None:
            raise UnknownNotationError(
                f"{code!r} with {h_code!r}: no acute toxicity route for that H-code"
            )
    if hazard_class is None:
        raise UnknownNotationError(
            f"unknown Annex VI abbreviation {abbreviation!r} (from {code!r}). "
            "Add it to ANNEX_VI_ABBREVIATIONS or UNSUPPORTED_ABBREVIATIONS."
        )
    if not category:
        raise UnknownNotationError(f"{code!r} has no category")
    return MappedClassification(
        hazard_class=hazard_class, category=category, h_code=(h_code or "").strip()
    )


# --------------------------------------------------------------------------------------
# Annex VI "Specific Conc. Limits, M-factors and ATE" column
# --------------------------------------------------------------------------------------

NUMBER = r"\d+(?:[.,]\d+)?"
SCL_BAND_RE = re.compile(
    rf"(?P<lower>{NUMBER})\s*%\s*(?:<=|≤|<)\s*C\s*(?:<=|≤|<)\s*(?P<upper>{NUMBER})\s*%"
)
SCL_LOWER_RE = re.compile(rf"C\s*(?:>=|≥|>)\s*(?P<lower>{NUMBER})\s*%")
SCL_UPPER_ONLY_RE = re.compile(rf"C\s*(?:<=|≤|<)\s*(?P<upper>{NUMBER})\s*%")
M_FACTOR_RE = re.compile(r"M\s*=\s*(?P<value>\d+)")
ATE_PAREN_RE = re.compile(
    rf"ATE\s*\((?P<route>[^)]*)\)\s*[=:]\s*(?P<value>{NUMBER})\s*(?P<unit>[^\s;,]+)",
    re.IGNORECASE,
)
ATE_PREFIX_RE = re.compile(
    rf"(?P<route>oral|dermal|inhalation[^:]*?)\s*:\s*ATE\s*[=:]\s*"
    rf"(?P<value>{NUMBER})\s*(?P<unit>[^\s;,]+)(?P<trailing>[^;\n]*)",
    re.IGNORECASE,
)
"""Annex VI uses both ``ATE (oral) = ...`` and ``oral: ATE = ... mg/kg bw`` wordings."""

ATE_ROUTE_NAMES: dict[str, str] = {
    "oral": "oral",
    "dermal": "dermal",
    "inhalation": "inhalation_vapour",
    "inhalation gases": "inhalation_gas",
    "inhalation vapours": "inhalation_vapour",
    "inhalation dusts/mists": "inhalation_dust_mist",
    "inhalation: gas": "inhalation_gas",
    "inhalation: gases": "inhalation_gas",
    "inhalation: vapour": "inhalation_vapour",
    "inhalation: vapours": "inhalation_vapour",
    "inhalation: dust/mist": "inhalation_dust_mist",
    "inhalation: dusts/mists": "inhalation_dust_mist",
    "inhalation: dust/mist/fume": "inhalation_dust_mist",
}
"""Annex VI route wording to the project's exposure routes."""


def to_number(raw: str) -> float:
    """Read a number that may use a comma as its decimal separator."""
    return float(raw.replace(",", "."))


@dataclass(frozen=True)
class ParsedLimit:
    """One concentration band read from the Annex VI limits column."""

    lower_pct: float | None
    upper_pct: float | None
    raw_text: str


def parse_concentration_band(text: str) -> ParsedLimit | None:
    """Read a band such as ``C >= 25 %`` or ``10 % <= C < 25 %``.

    Returns None when the text holds no band at all.
    """
    band = SCL_BAND_RE.search(text)
    if band is not None:
        return ParsedLimit(
            lower_pct=to_number(band.group("lower")),
            upper_pct=to_number(band.group("upper")),
            raw_text=text.strip(),
        )
    lower = SCL_LOWER_RE.search(text)
    if lower is not None:
        return ParsedLimit(
            lower_pct=to_number(lower.group("lower")), upper_pct=None, raw_text=text.strip()
        )
    upper = SCL_UPPER_ONLY_RE.search(text)
    if upper is not None:
        return ParsedLimit(
            lower_pct=None, upper_pct=to_number(upper.group("upper")), raw_text=text.strip()
        )
    return None


def parse_m_factors(text: str) -> dict[str, int]:
    """Read the M-factors from the limits column, keyed ``acute`` and ``chronic``."""
    factors: dict[str, int] = {}
    for chunk in re.split(r"[;\n]", text):
        match = M_FACTOR_RE.search(chunk)
        if match is None:
            continue
        lowered = chunk.lower()
        if "chronic" in lowered:
            factors["chronic"] = int(match.group("value"))
        elif "acute" in lowered:
            factors["acute"] = int(match.group("value"))
        else:
            factors.setdefault("acute", int(match.group("value")))
            factors.setdefault("chronic", int(match.group("value")))
    return factors


def _resolve_ate_route(raw_route: str, trailing: str, text: str) -> str:
    """Map an Annex VI route phrase, using any trailing words such as ``gases``."""
    route = " ".join(f"{raw_route} {trailing}".split()).strip().lower()
    route = route.replace("bw", "").strip()
    for candidate in (route, raw_route.strip().lower()):
        if candidate in ATE_ROUTE_NAMES:
            return ATE_ROUTE_NAMES[candidate]
    raise UnknownNotationError(
        f"unknown ATE route {route!r} in {text!r}. Add it to ATE_ROUTE_NAMES."
    )


def parse_ates(text: str) -> list[dict[str, object]]:
    """Read the ATE entries from the limits column, in either Annex VI wording."""
    found: list[dict[str, object]] = []
    seen: set[tuple[str, float]] = set()
    for pattern in (ATE_PREFIX_RE, ATE_PAREN_RE):
        for match in pattern.finditer(text):
            groups = match.groupdict()
            route = _resolve_ate_route(
                groups.get("route") or "oral", groups.get("trailing") or "", text
            )
            value = to_number(match.group("value"))
            if (route, value) in seen:
                continue
            seen.add((route, value))
            found.append(
                {
                    "route": route,
                    "value": value,
                    "unit": match.group("unit").strip(),
                    "raw_text": match.group(0).strip(),
                }
            )
    return found


# --------------------------------------------------------------------------------------
# Annex VI footnote markers and class families
# --------------------------------------------------------------------------------------

FOOTNOTE_RE = re.compile(r"\s*\*+\s*$")
PARENTHETICAL_RE = re.compile(r"\s*\([^)]*\)\s*$")
MINIMUM_CLASSIFICATION_MARKER = "*"


def strip_footnotes(code: str) -> tuple[str, bool]:
    """Remove Annex VI footnote marks from a code.

    ``"Acute Tox. 4 *"`` becomes ``("Acute Tox. 4", True)`` — the ``*`` marks a minimum
    classification. ``"H373 (hearing organs)"`` becomes ``("H373", False)``.
    """
    text = " ".join(code.split())
    marker = FOOTNOTE_RE.search(text)
    # Only a single trailing asterisk means "minimum classification". A double or quadruple
    # asterisk is an ordinary Annex VI footnote reference and says nothing about severity.
    minimum = marker is not None and marker.group(0).strip() == MINIMUM_CLASSIFICATION_MARKER
    text = PARENTHETICAL_RE.sub("", text)
    text = FOOTNOTE_RE.sub("", text)
    return text.strip(), minimum


ACUTE_TOXICITY_FAMILY = "acute_toxicity"
"""Marker for ``Acute Tox.``, whose route only the H-code reveals."""


def annex_vi_class_family(code: str) -> HazardClass | str | None:
    """The hazard class an Annex VI code belongs to, without needing its H-code.

    Returns :data:`ACUTE_TOXICITY_FAMILY` for ``Acute Tox.``, None for an out-of-scope class,
    and raises for notation this module does not know.
    """
    text, _ = strip_footnotes(code)
    match = ABBREVIATION_RE.match(text)
    if match is None:
        raise UnknownNotationError(f"cannot read an Annex VI code from {code!r}")
    abbreviation = match.group("abbreviation").strip()
    if abbreviation == "Acute Tox.":
        return ACUTE_TOXICITY_FAMILY
    if abbreviation in UNSUPPORTED_ABBREVIATIONS:
        return None
    hazard_class = ANNEX_VI_ABBREVIATIONS.get(abbreviation)
    if hazard_class is None:
        raise UnknownNotationError(
            f"unknown Annex VI abbreviation {abbreviation!r} (from {code!r}). "
            "Add it to ANNEX_VI_ABBREVIATIONS or UNSUPPORTED_ABBREVIATIONS."
        )
    return hazard_class


ACUTE_TOXICITY_CLASSES = frozenset(
    {
        HazardClass.ACUTE_TOXICITY_ORAL,
        HazardClass.ACUTE_TOXICITY_DERMAL,
        HazardClass.ACUTE_TOXICITY_INHALATION,
    }
)


def pair_class_codes_with_h_codes(
    class_codes: list[str], h_codes: list[str]
) -> list[tuple[str, str | None, bool]]:
    """Pair Annex VI classification codes with their hazard statement codes.

    Annex VI lists the two columns in matching order, but a class that carries no hazard
    statement (``Press. Gas``) has no entry in the H-code column, so the lists can differ in
    length. Each class is therefore paired with the first unused H-code that maps to the same
    hazard class, which is verifiable rather than positional guesswork.

    Returns ``(class_code, h_code or None, is_minimum_classification)`` per class, and raises
    when a class in scope cannot be paired.
    """
    remaining = list(h_codes)
    paired: list[tuple[str, str | None, bool]] = []

    for raw_class in class_codes:
        class_code, minimum = strip_footnotes(raw_class)
        family = annex_vi_class_family(class_code)
        if family is None:
            paired.append((class_code, None, minimum))
            continue

        chosen: str | None = None
        for candidate in remaining:
            h_code, _ = strip_footnotes(candidate)
            try:
                mapped = map_h_code(h_code)
            except UnknownNotationError:
                continue
            if mapped is None:
                continue
            if family is ACUTE_TOXICITY_FAMILY:
                if mapped.hazard_class in ACUTE_TOXICITY_CLASSES:
                    chosen = candidate
                    break
            elif mapped.hazard_class is family:
                chosen = candidate
                break
        if chosen is None:
            raise UnknownNotationError(
                f"{class_code!r} has no matching hazard statement code among {h_codes!r}"
            )
        remaining.remove(chosen)
        paired.append((class_code, strip_footnotes(chosen)[0], minimum))

    return paired


def pair_m_factors_with_classes(
    limits_text: str, class_codes: list[str]
) -> tuple[dict[str, int], list[str]]:
    """Pair bare ``M = n`` entries with the aquatic classes they belong to.

    Annex VI often writes the M-factors as bare lines (``M = 10`` then ``M = 1``) in the same
    order as the aquatic classes in the classification column. They are paired positionally
    with those classes, and the pairing is reported so a reviewer can check it.
    """
    labelled = {
        kind: value
        for chunk in re.split(r"[;\n]", limits_text)
        if (match := M_FACTOR_RE.search(chunk)) is not None
        for kind in (
            ["chronic"]
            if "chronic" in chunk.lower()
            else ["acute"]
            if "acute" in chunk.lower()
            else []
        )
        for value in [int(match.group("value"))]
    }
    bare = [
        int(match.group("value"))
        for chunk in re.split(r"[;\n]", limits_text)
        if (match := M_FACTOR_RE.search(chunk)) is not None
        and "acute" not in chunk.lower()
        and "chronic" not in chunk.lower()
    ]
    notes: list[str] = []
    if not bare:
        return labelled, notes

    aquatic_order: list[str] = []
    for raw_class in class_codes:
        class_code, _ = strip_footnotes(raw_class)
        if class_code.startswith("Aquatic Acute"):
            aquatic_order.append("acute")
        elif class_code.startswith("Aquatic Chronic"):
            aquatic_order.append("chronic")

    paired: dict[str, int] = {}
    for kind, value in zip(aquatic_order, bare, strict=False):
        paired[kind] = value
        notes.append(f"M = {value} paired with Aquatic {kind.title()} by position")
    if len(bare) > len(aquatic_order):
        raise UnknownNotationError(
            f"{len(bare)} bare M-factors but only {len(aquatic_order)} aquatic classes in "
            f"{class_codes!r}; refusing to guess which is which"
        )
    paired.update(labelled)
    return paired, notes
