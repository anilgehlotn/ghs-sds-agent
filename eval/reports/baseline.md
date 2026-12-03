# Baseline — the same model, the same inputs, no rule engine

Generated 2026-12-03T05:59:49.910256+00:00 in 0 s. 0 provider call(s), 0 served from cache.

**This run**

- **Model:** gemini/gemini-3.5-flash-lite, cache mode `live`, prompt `baseline-v1`
- **Runs per mixture:** 3
- **Grounding:** Purple Book index (1899 chunks)
- **Code:** bddf93961bd61ae20565464f80921f9328d271cd (uncommitted changes)

The baseline is given the components with concentrations, every component's harmonised record (Annex VI classifications with categories and H-codes, specific concentration limits, M-factors, acute toxicity estimates, data gaps) and the same Purple Book passages the system retrieves. It is given neither the rule engine's output nor the ground truth. The passages are chapter-scoped from the engine's own classification, which tells the baseline where to look — an advantage left in place on purpose, because a handicapped baseline proves nothing.

## Classification, side by side

| Mixture | Ground truth | Full system | Baseline (run 1) | Runs 2-3 same? | Baseline missing | Baseline extra |
| --- | --- | --- | --- | --- | --- | --- |
| m1_ethanol_70 | H225 H319 | H225 | H225 | yes | H319 | — |
| m2_xylenes | H226 H304 H312 H315 H319 H332 H335 H336 H412 | H225 H312 H315 H332 | H226 H304 H312 H315 H319 H332 H340 H350 H361D H373 | no (3 answers) | H335 H336 H412 | H340 H350 H361D H373 |
| m3_hydrochloric_acid_10 | H290 H315 H319 H335 | H315 H319 H335 | H315 H319 H335 | yes | H290 | — |
| m4_sodium_hypochlorite_5 | H290 H314 H318 H400 H411 | H314 H318 H400 H411 | H314 H318 H400 H410 | yes | H290 H411 | H410 |
| m5_formalin_37 | H302 H314 H317 H318 H330 H335 H341 H350 H370 | H225 H302 H314 H317 H318 H330 H335 H341 H350 H370 | H226 H301 H314 H317 H331 H335 H341 H350 H370 | no (2 answers) | H302 H318 H330 | H226 H301 H331 |
| m6_hydrogen_peroxide_30 | H302 H318 H332 | H302 H318 | H272 H314 H318 | no (2 answers) | H302 H332 | H272 H314 |

## Totals

| | Result |
| --- | --- |
| **Full system** (deterministic rule engine) | 22/32 matched, 10 missing, 2 extra — recall 69%, precision 92% |
| **Baseline** (same model, same inputs) | 20/32 matched, 12 missing, 10 extra — recall 62%, precision 67% |

**Consistency.** 3 of 6 mixtures gave the same H-code set on every one of the 3 runs. The full system's classification is deterministic — the rule engine is a pure function of the component data, and the model never touches it — so its H-codes are identical on every run by construction, which `eval/reports/eval_results.md` and the integration test both hold.

**Invented codes.** 2 H-code(s) the baseline gave that no component carries and that no mixture rule produced from those components. A code like that did not come from the data it was shown.

## Per mixture

### m1_ethanol_70

- run 1: H225 · signal word Danger · pictograms GHS02
- run 2: H225 · signal word Danger · pictograms GHS02
- run 3: H225 · signal word Danger · pictograms GHS02
- numbers it stated, beside the engine's own computation:
  - H225: "The mixture contains 70% w/w ethanol, which is a flammable liquid of Category 2 (H225). An aqueous solution containing 70% ethanol retains the flammable liquid properties and falls under Category 2."
    - engine: most severe flammable component present at or above 1%: ethanol at 70% is Cat 2 -> mixture estimated Cat 2

### m2_xylenes

- run 1: H226 H304 H312 H315 H319 H332 H340 H350 H361D H373 · signal word Danger · pictograms GHS02 GHS07 GHS08
- run 2: H226 H304 H312 H315 H332 H340 H350 H361D H373 · signal word Danger · pictograms GHS02 GHS07 GHS08
- run 3: H226 H304 H315 H340 H350 H373 · signal word Danger · pictograms GHS02 GHS07 GHS08
- numbers it stated, beside the engine's own computation:
  - H315: "Contains skin irritant components (xylene, toluene, benzene) exceeding the 3% general concentration limit for Category 2."
    - engine: sum(93.79%/10% [xylene (mixed isomers)]) = 9.379 >= 1
  - H340: "Contains benzene classified as mutagen Category 1B above the generic concentration limit of 0.1%."
    - engine: —
  - H350: "Contains benzene classified as carcinogen Category 1A above the generic concentration limit of 0.1%."
    - engine: —
  - H361d: "Contains toluene classified as reproductive toxicity Category 2 above the generic concentration limit of 0.1%."
    - engine: —
  - H373: "Contains ethylbenzene and toluene classified as STOT RE 2 exceeding the 10% summation/concentration threshold."
    - engine: —
  - H304: "Contains multiple hydrocarbon components classified as aspiration hazard Category 1 at concentrations well above 10%."
    - engine: —

### m3_hydrochloric_acid_10

- run 1: H315 H319 H335 · signal word Warning · pictograms GHS07
- run 2: H315 H319 H335 · signal word Warning · pictograms GHS07
- run 3: H315 H319 H335 · signal word Warning · pictograms GHS07
- numbers it stated, beside the engine's own computation:
  - H315: "The mixture contains hydrogen chloride at 11.5% w/w. According to the specific concentration limits for hydrogen chloride, skin corrosion/irritation Category 2 applies from 10% to < 25%."
    - engine: sum(11.5%/10% [hydrogen chloride]) = 1.150 >= 1
  - H319: "The mixture contains hydrogen chloride at 11.5% w/w. According to the specific concentration limits for hydrogen chloride, serious eye damage/irritation Category 2 applies from 10% to < 25%."
    - engine: sum(11.5%/10% [hydrogen chloride]) = 1.150 >= 1
  - H335: "The mixture contains hydrogen chloride at 11.5% w/w. According to the specific concentration limits for hydrogen chloride, STOT single exposure Category 3 (respiratory tract irritation) applies from 10%."
    - engine: sum(11.5%/10% [hydrogen chloride]) = 1.150 >= 1

### m4_sodium_hypochlorite_5

- run 1: H314 H318 H400 H410 · signal word Danger · pictograms GHS05 GHS09
- run 2: H314 H318 H400 H410 · signal word Danger · pictograms corrosion environment
- run 3: H314 H318 H400 H410 · signal word Danger · pictograms GHS05 GHS09
- numbers it stated, beside the engine's own computation:
  - H314: "Sodium hypochlorite is present at 10% (>= 5%) which triggers Category 1B based on its harmonised classification and general/specific concentration limits."
    - engine: sum(10%/5% [sodium hypochlorite] + 1.5%/5% [sodium hydroxide]) = 2.300 >= 1
  - H318: "The mixture contains sodium hypochlorite classified as Category 1 for serious eye damage at a concentration well above the relevant threshold of 1%."
    - engine: mixture is Skin Corr. 1B (H314), so it is also Eye Dam. 1 (H318)
  - H400: "Using the summation method with sodium hypochlorite (Acute 1, M=10) at 10%, the mixture exceeds the cut-off for Aquatic Acute 1."
    - engine: sum(10 x 10%/25% [sodium hypochlorite]) = 4.000 >= 1
  - H410: "Using the summation method with sodium hypochlorite (Chronic 1, M=1) at 10%, the mixture exceeds the cut-off for Aquatic Chronic 1."
    - engine: —

### m5_formalin_37

- run 1: H226 H301 H314 H317 H331 H335 H341 H350 H370 · signal word Danger · pictograms GHS02 GHS05 GHS06 GHS08
- run 2: H314 H317 H335 H341 H350 H370 · signal word Danger · pictograms GHSO5 GHSO7 GHSO8
- run 3: H314 H317 H335 H341 H350 H370 · signal word Danger · pictograms GHS05 GHS06 GHS08
- **invented:** H226 — not carried by any component and not produced by any rule from these components
- numbers it stated, beside the engine's own computation:
  - H350: "Formaldehyde is present at 40%, which exceeds the 0.1% concentration limit for a Category 1B carcinogen."
    - engine: 40% [formaldehyde] (Cat 1B) >= 0.1%
  - H341: "Formaldehyde (classified as Category 2 mutagen) is present at 40%, which is well above the 1.0% cut-off limit for a Category 2 mutagen."
    - engine: 40% [formaldehyde] (Cat 2) >= 1%
  - H331: "Based on the mixture's components, methanol (10%) and formaldehyde (40%) contribute to acute inhalation toxicity, meeting the criteria for Category 3."
    - engine: —
  - H314: "Formaldehyde is present at 40%, which exceeds the specific concentration limit of 25% for skin corrosion Category 1B."
    - engine: sum(40%/25% [formaldehyde]) = 1.600 >= 1
  - H317: "Formaldehyde (Category 1A skin sensitiser) is present at 40%, far exceeding the general cut-off/concentration limit of 0.1%."
    - engine: 40% [formaldehyde] (Cat 1A) >= 0.1%
  - H370: "Methanol is present at 10%, meeting the specific concentration limit (>= 10%) for STOT SE Category 1."
    - engine: 10% [methanol] (Cat 1) >= 10%
  - H335: "Formaldehyde is present at 40%, which exceeds the specific concentration limit of 5% for STOT SE Category 3 (respiratory tract irritation)."
    - engine: sum(40%/5% [formaldehyde]) = 8.000 >= 1
  - H226: "Methanol is present at 10% in an aqueous solution with formaldehyde, conferring flammability matching Category 3."
    - engine: —

### m6_hydrogen_peroxide_30

- run 1: H272 H314 H318 · signal word Danger · pictograms GHS03 GHS05
- run 2: H272 H315 H318 · signal word Danger · pictograms GHS05
- run 3: H272 H315 H318 · signal word Danger · pictograms GHS05
- **invented:** H272 — not carried by any component and not produced by any rule from these components
- numbers it stated, beside the engine's own computation:
  - H272: "Hydrogen peroxide is present at 30% w/w, which falls into the specific concentration limit range of 50% to < 70% for Oxidising Liquid Category 2 (H272) when considering Annex VI data and dilution rules."
    - engine: —
  - H314: "Hydrogen peroxide at 30% falls between 35% and < 50% for skin irritation Category 2, but wait: the specific concentration limit for skin corrosion Category 1B is 50% to < 70%. Let's check Category 2: skin corrosion/irritation Category 2 applies from 35% to < 50%. Since the concentration is 30%, it is below 35%. Wait, let's look at serious eye damage: Category 1 applies from 8% to < 50%."
    - engine: —
  - H318: "Hydrogen peroxide is present at 30% w/w, which is within the specific concentration limit range of 8% to < 50% for serious eye damage Category 1 (H318)."
    - engine: sum(30%/8% [hydrogen peroxide]) = 3.750 >= 1


## The prompt, in full

Short, neutral, and not weakened to flatter the system. The system message:

```
You are a chemical safety specialist classifying a mixture under the UN Globally Harmonized System of Classification and Labelling of Chemicals, Revision 11 (2025).

You are given the mixture's components with their concentrations, the harmonised classification data for each component, and extracts from the GHS text. Using only that, give the classification of the mixture as a whole: every hazard class and category it meets, the hazard statement code for each, and the label's signal word and pictograms.

Classify the mixture, not the components: a component's own classification applies to the pure substance, and what the mixture is classified for depends on the concentrations and the GHS mixture rules. Report only what the data supports. If the data does not support a hazard, leave it out.
```

The user message, filled in per mixture:

```
## MIXTURE
{components}

## COMPONENT DATA (harmonised, from EU CLP Annex VI; the same data the system uses)
{substances}

## GHS TEXT
{passages}

## WHAT TO RETURN
Every hazard class the mixture meets, with its category and hazard statement code, one line of reasoning each; then the signal word and the pictograms for the label.
```

The raw answers are in `baseline_raw.json`, one entry per run, so the numbers above can be checked without a key.
