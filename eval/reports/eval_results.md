# Evaluation — six mixtures against frozen ground truth

Generated 2026-12-03T05:59:13.608010+00:00 in 5 s.

**This run**

- **Mode:** llm (emergency_response: gemini/gemini-3.5-flash-lite (cached), handling_exposure: gemini/gemini-3.5-flash-lite (cached), identification_hazards: template, tox_eco_reg: gemini/gemini-3.5-flash-lite (cached))
- **Grounding:** Purple Book index (1899 chunks)
- **LLM settings:** provider `gemini`, model `gemini-3.5-flash-lite`, cache mode `replay`
- **Rule pack:** un-ghs-rev11-clp-aligned
- **Data versions:** EU CLP Annex VI ATP 23 (Commission Delegated Regulation (EU) 2025/1222 of 20 June 2025); UN GHS Rev. 11 (2025); substances substances.json@8b01139c556c64e8
- **Code:** c5a69f46d33eb2e1ffc0361b48e7cdf17b34ed00 (clean)
- **Mismatch categories:** `eval/mismatch_categories.yaml`

Ground truth comes from real supplier safety data sheets, frozen before the rule engine was built; `eval/ground_truth/` holds one record per mixture with its source. Nothing in this report is tuned: the engine, the curated data and the ground truth are all unchanged by it.

## Why the misses happen

Every missing and extra H-code, categorised from `eval/mismatch_categories.yaml`. The runner never guesses: a mismatch with no entry is reported as uncategorised, and an entry matching no current mismatch is reported as stale.

| Category | Count | What it means |
| --- | --- | --- |
| Supplier self-classification | 5 | no harmonised data supports it; the supplier's own call |
| Engine error | 4 | our data and rules should have produced this; the engine is wrong |
| Data gap | 3 | the datum that would settle it is missing, often a test on the mixture |
| **Total** | **12** | |

All 12 categorisations have been reviewed (project owner, 2026-12-03). The evidence for each is below, so a reader can check the call rather than take it.

### Every mismatch

| Mixture | H-code | Direction | Category | Reason | Reviewed |
| --- | --- | --- | --- | --- | --- |
| m1_ethanol_70 | H319 | missing | Supplier self-classification | Ethanol's harmonised entry carries only Flam. Liq. 2, so no eye irritation could propagate to the mixture; Carl Roth classifies the product Eye Irrit. 2 from its own data. | yes |
| m2_xylenes | H226 | missing | Engine error | The engine takes the flammable-liquid category from the most severe component present at 1 % or more, which is not a GHS method; GHS 2.6 needs a measured or calculated flash point, and a value this system cannot determine should be stated as not determined rather than estimated. | yes |
| m2_xylenes | H304 | missing | Data gap | Xylene is a hydrocarbon whose kinematic viscosity is well under 20.5 mm²/s, so GHS Table 3.10.1 criterion (b) makes it Asp. Tox. 1 — but this system holds neither its viscosity nor the fact that it is a hydrocarbon, so the engine cannot reach that conclusion. | yes |
| m2_xylenes | H319 | missing | Supplier self-classification | No component of m2 carries eye irritation in Annex VI except benzene at 0.01 %, a thousand times below the generic limit; the supplier classifies the product Eye Irrit. 2. | yes |
| m2_xylenes | H335 | missing | Supplier self-classification | No m2 component is classified STOT SE 3 for respiratory irritation in Annex VI — toluene carries the other Cat 3 effect, H336 — so the additivity sum for H335 is zero. | yes |
| m2_xylenes | H336 | missing | Supplier self-classification | Toluene is the only H336 ingredient and is present at 0.2 %, against the 20 % the GHS Cat 3 summation needs; the supplier classifies the product H336 from xylene's own self-classification. | yes |
| m2_xylenes | H412 | missing | Supplier self-classification | None of m2's components carries an aquatic classification in Annex VI, so the aquatic summation had nothing to sum; the supplier classifies Aquatic Chronic 3 from its own ecotoxicity data. | yes |
| m2_xylenes | H225 | extra | Engine error | The same unsupported estimate as the missing H226, in the direction that puts a hazard on the label the mixture does not have: ethylbenzene at 6 % makes the engine call the whole mixture Flam. Liq. 2. | yes |
| m3_hydrochloric_acid_10 | H290 | missing | Data gap | Metal corrosion is classified from a test on the mixture and from nothing else; no component carries Met. Corr. 1, and the test result does not exist here. | yes |
| m4_sodium_hypochlorite_5 | H290 | missing | Data gap | The same as m3: Chapter 2.16 classifies metal corrosion from a test on the mixture, and neither sodium hypochlorite nor sodium hydroxide carries Met. Corr. 1 in Annex VI. | yes |
| m5_formalin_37 | H225 | extra | Engine error | The same unsupported estimate as m2: methanol at 10 % is Flam. Liq. 2, so the engine calls a 37 % aqueous formaldehyde solution flammable, where the supplier's measured flash point gives it no flammability classification at all. | yes |
| m6_hydrogen_peroxide_30 | H332 | missing | Engine error | The classification turns entirely on the vapour-versus-mist conversion table, and the output never says which was assumed: the note exists only inside a derivation, and the route produced no hazard, so nothing in the sheet records the assumption that suppressed it. An assumption a reader cannot see is a guess. | yes |

### Evidence

**m1_ethanol_70 H319 (missing)**
- Annex VI 603-002-00-5 (ethanol; ethyl alcohol, CAS 64-17-5) carries exactly one classification: 'Flam. Liq. 2' / 'H225'. No eye entry, and no SCL column at all.
- The committed snapshot record for 'ethanol' has one classification, Flam. Liq. 2 H225, sourced clp_annex_vi — so this is not a parsing loss.
- Eye irritation additivity had nothing to sum: neither ethanol nor water carries Eye Irrit. 2, so the 10 % generic limit of GHS Table 3.3.3 was never approached.
- Ground truth: eval/ground_truth/m1_ethanol_70.yaml expects Eye Irrit. 2 / H319 from Carl Roth SDS 7301 Section 2.1 (frozen 2026-12-02).

**m2_xylenes H226 (missing)**
- Our derivation: 'most severe flammable component present at or above 1%: ethylbenzene at 6% is Cat 2 -> mixture estimated Cat 2' (rule flammable.estimate_from_components, confidence low).
- UN GHS Rev.11 §2.6.4.1 classifies a liquid by its flash point and initial boiling point; §2.6.4.2 allows a calculated flash point for some mixtures. Neither route is 'take the worst component', and no GHS provision supports that substitution.
- Annex VI 601-022-00-9 gives xylene (93.79 % here) Flam. Liq. 3; 601-023-00-4 gives ethylbenzene (6.0 %) Flam. Liq. 2. A 6 % component overrides 93.79 % of the mixture.
- docs/HANDOFF.md: 'Unknown data is reported as a DataGap, never guessed'. The run does record a flash_point_c data gap, but it records it beside a classification it then published, so the gap qualifies a hazard rather than replacing it.
- Ground truth expects Flam. Liq. 3 / H226 from a measured flash point (Merck 1.08297 Section 2.1 / Section 9).
- Reviewed as engine_error on 2026-12-03, with m2/H225/extra and m5/H225/extra: one root cause, three mismatches. Not fixed in #16.

**m2_xylenes H304 (missing)**
- UN GHS Rev.11 Table 3.10.1, Category 1 criterion: 'A substance is classified in Category 1: (a) Based on reliable and good quality human evidence (see note 1); or (b) If it is a hydrocarbon and has a kinematic viscosity <= 20.5 mm2/s, measured at 40 C.' NOTE 1 names 'certain hydrocarbons' as the examples.
- UN GHS Rev.11 §3.10.3.3.2.1, the mixture rule: 'A mixture is classified as Category 1 when the sum of the concentrations of Category 1 ingredients is >= 10 %, and the mixture has a kinematic viscosity <= 20.5 mm2/s, measured at 40 C.'
- The missing datum is at the substance level, not the mixture level: Annex VI 601-022-00-9 (xylene, 93.79 % of m2) carries no Asp. Tox. entry, and the substance record holds no kinematic viscosity and no hydrocarbon flag, so criterion (b) cannot be evaluated for it. Xylene's kinematic viscosity is about 0.6-0.8 mm2/s at 40 C, far below the limit, which is why the supplier classifies it.
- Without xylene the Cat 1 ingredients are ethylbenzene 6.0 % (Annex VI 601-023-00-4) and toluene 0.2 % (601-021-00-3): 6.2 % against the 10 % of §3.10.3.3.2.1, a ratio of 0.62 < 1, so health.classify_aspiration_hazard returns nothing and the mixture's own missing viscosity never even matters.
- Ground truth expects Asp. Tox. 1 / H304 (Merck 1.08297 Section 2.1).
- Reviewed as data_gap on 2026-12-03: the engine applies the mixture rule correctly on the data it has; what is absent is the viscosity and hydrocarbon data that would make xylene a Category 1 ingredient in the first place.

**m2_xylenes H319 (missing)**
- Annex VI 601-022-00-9 (xylene), 601-023-00-4 (ethylbenzene) and 601-021-00-3 (toluene) carry no eye classification.
- Annex VI 601-020-00-8 (benzene) does carry Eye Irrit. 2, but benzene is 0.01 % of m2: 0.01 %/10 % = 0.001 against the Table 3.3.3 generic limit.
- Ground truth expects Eye Irrit. 2 / H319 (Merck 1.08297 Section 2.1), which Section 2.1 of that sheet spells out in words rather than CLP abbreviations.

**m2_xylenes H335 (missing)**
- Annex VI rows for xylene, ethylbenzene and benzene carry no STOT SE entry at all; toluene 601-021-00-3 carries 'STOT SE 3' / 'H336' (narcotic effects), not H335.
- rules.STOT_SE_CAT3_H_CODES keeps the two effects apart ('H335', 'H336') and the Cat 3 rule sums per effect (stot_se.cat3_additivity, 'Cat 3 ingredients summed per effect >= 20%'), so an H336 ingredient cannot produce H335.
- Ground truth expects STOT SE 3 / H335 (Merck 1.08297 Section 2.1).

**m2_xylenes H336 (missing)**
- Annex VI 601-021-00-3 (toluene) carries STOT SE 3 / H336; m2 holds 0.2 % toluene.
- 0.2 % against rules.STOT_CAT3_LIMIT_PCT = 20.0 is a ratio of 0.01, far below the threshold in UN GHS Rev.11 §3.8.3.4.5.
- Annex VI 601-022-00-9 (xylene, 93.79 %) carries no STOT SE entry, so the bulk of the mixture contributes nothing to this class.
- Ground truth expects STOT SE 3 / H336 (Merck 1.08297 Section 2.1).

**m2_xylenes H412 (missing)**
- Annex VI rows 601-022-00-9 (xylene), 601-023-00-4 (ethylbenzene), 601-021-00-3 (toluene) and 601-020-00-8 (benzene) carry no Aquatic Acute or Aquatic Chronic entry and no M-factor.
- environment.classify_aquatic_chronic sums classified ingredients against Table 4.1.2; with no classified ingredient the sum is 0.
- Ground truth expects Aquatic Chronic 3 / H412 (Merck 1.08297 Section 2.1). Chronic 3 has no harmonised entry for these hydrocarbons; it rests on the supplier's L(E)C50 and degradability data, which this system does not hold.

**m2_xylenes H225 (extra)**
- Same derivation as m2/H226/missing. The two are one disagreement, counted once each way because the comparison is over sets of codes.
- physical.classify_flammable_liquid takes min(severity) over the component categories, so the most severe component always wins however little of it there is.
- This direction is the more serious of the two: an over-classification puts H225 and GHS02 on a sheet for a mixture a measured flash point puts in Cat 3.
- Reviewed as engine_error on 2026-12-03; root cause shared with m2/H226/missing and m5/H225/extra. Not fixed in #16.

**m3_hydrochloric_acid_10 H290 (missing)**
- UN GHS Rev.11 §2.16.2: 'A substance or a mixture which is corrosive to metals is classified in a single category for this class, using the test in Part III, subsection 37.4 of the Manual of Tests and Criteria'. Table 2.16.1 sets the criterion at a corrosion rate above 6.25 mm per year on steel or aluminium at 55 °C.
- There is no component-based or additivity route to this class in Chapter 2.16, so no rule the engine could implement would derive it.
- Annex VI 017-002-01-X ('hydrochloric acid ... %', EC 231-595-7) carries STOT SE 3 and Skin Corr. 1B with SCL bands, and no Met. Corr. entry.
- Ground truth expects Met. Corr. 1 / H290 (Carl Roth 0710 Section 2.1).
- Noted at review: physical.flag_test_only_classes raises a data gap for a test-only class only when some component carries it, so this run records no gap for H290 — the sheet is silent about a class it could not consider. Kept as data_gap; the silence is a reporting gap to raise separately, not a wrong classification.

**m4_sodium_hypochlorite_5 H290 (missing)**
- UN GHS Rev.11 §2.16.2 and Table 2.16.1, as quoted for m3: the class is test-based.
- Annex VI 017-011-00-1 ('sodium hypochlorite, solution … % Cl active') carries Skin Corr. 1B, Eye Dam. 1, Aquatic Acute 1, Aquatic Chronic 1, M = 10 and M = 1 — no Met. Corr. entry. Annex VI 011-002-00-6 (sodium hydroxide) carries Skin Corr. 1A and its SCL bands, likewise none.
- Ground truth expects Met. Corr. 1 / H290 (Carl Roth 6846 Section 2.1).

**m5_formalin_37 H225 (extra)**
- Our derivation: 'most severe flammable component present at or above 1%: methanol at 10% is Cat 2 -> mixture estimated Cat 2' (flammable.estimate_from_components, confidence low).
- Annex VI 603-001-00-X (methanol) carries Flam. Liq. 2 / H225; the mixture is half water, which the estimate cannot see.
- Ground truth note: 'The mixture has no flammability classification' (Carl Roth 4979, eval/ground_truth/m5_formalin_37.yaml).
- GHS 2.6.4.1 needs a measured or calculated flash point, which this system does not have; HANDOFF's rule is that such a value is reported as not determined.
- Reviewed as engine_error on 2026-12-03; root cause shared with m2/H226/missing and m2/H225/extra. Not fixed in #16.

**m6_hydrogen_peroxide_30 H332 (missing)**
- Checked at review, in examples/m6_hydrogen_peroxide_30.md and .json: the word 'vapour' appears zero times in either file. Section 11's numerical measures list only the oral ATE_mix. Appendix B's two data gaps are the oxidising-liquid test-only gap and the minimum-classification asterisk; neither mentions inhalation, the exposure form or the conversion table.
- Why it is invisible: the note lives in a Term's notes and reaches the document only through a derivation, and the inhalation route produced no hazard for m6 — so there is no derivation, no note and no gap.
- The asymmetry is the finding. Where the same assumption *produces* a hazard it is stated: m2's Appendix A carries 'converted ATE 11 mg/L from Cat 4; physical state is not gas, so the vapour conversion table is assumed' for its H332. Where it *suppresses* one, the sheet is silent.
- Annex VI 008-003-00-9 ('hydrogen peroxide solution … %') carries 'Acute Tox. 4 *' / H332 and gives no ATE, so §3.1.3.6.1's converted point estimates apply, and the choice of table decides the result.
- Vapour: converted ATE 11 mg/L (rules.CONVERTED_ATE), ATE_mix = 100/(30/11) = 36.7 mg/L against the Cat 4 vapour cut-off 20 mg/L (rules.ATE_MIX_CUTOFFS) — not classified, which is what this run did.
- Dust/mist: converted ATE 1.5 mg/L, ATE_mix = 100/(30/1.5) = 5.0 mg/L against the Cat 4 dust/mist cut-off 5.0 mg/L — classified, giving H332 exactly as the ground truth has it.
- Ground truth expects Acute Tox. 4 / H332 (Carl Roth 8070 Section 2.1).
- Reviewed as engine_error on 2026-12-03: not because vapour is certainly the wrong table, but because the engine chose one silently. Either the choice is reported as an assumption with a data gap, or an aqueous solution gets the mist table. Not fixed in #16.

## Classification

The mixture's **classification** H-codes against the ground truth's, not the label's: the label legitimately drops statements the classification holds — H318 beside H314, under the redundancy rule — so comparing labels would score a correct result as a miss.

| Mixture | Expected | Ours | Matched | Missing | Extra |
| --- | --- | --- | --- | --- | --- |
| m1_ethanol_70 | H225 H319 | H225 | H225 | H319 | — |
| m2_xylenes | H226 H304 H312 H315 H319 H332 H335 H336 H412 | H225 H312 H315 H332 | H312 H315 H332 | H226 H304 H319 H335 H336 H412 | H225 |
| m3_hydrochloric_acid_10 | H290 H315 H319 H335 | H315 H319 H335 | H315 H319 H335 | H290 | — |
| m4_sodium_hypochlorite_5 | H290 H314 H318 H400 H411 | H314 H318 H400 H411 | H314 H318 H400 H411 | H290 | — |
| m5_formalin_37 | H302 H314 H317 H318 H330 H335 H341 H350 H370 | H225 H302 H314 H317 H318 H330 H335 H341 H350 H370 | H302 H314 H317 H318 H330 H335 H341 H350 H370 | — | H225 |
| m6_hydrogen_peroxide_30 | H302 H318 H332 | H302 H318 | H302 H318 | H332 | — |

**32 expected H-codes across 6 mixtures: 22 matched, 10 missing, 2 extra — recall 69%, precision 92%.**

Read that with the category table above, not instead of it.

## Signal word and pictograms

A pictogram is a consequence, not an independent result: it is looked up from the classification, so a difference here is a classification difference seen again. The column is reported because it is what a reader of the label would notice first.

| Mixture | Signal word | Match | Pictograms | Match |
| --- | --- | --- | --- | --- |
| m1_ethanol_70 | Danger (expected Danger) | yes | GHS02 (expected GHS02 GHS07) | no |
| m2_xylenes | Danger (expected Danger) | yes | GHS02 GHS07 (expected GHS02 GHS07 GHS08) | no |
| m3_hydrochloric_acid_10 | Warning (expected Warning) | yes | GHS07 (expected GHS05 GHS07) | no |
| m4_sodium_hypochlorite_5 | Danger (expected Danger) | yes | GHS05 GHS09 (expected GHS05 GHS09) | yes |
| m5_formalin_37 | Danger (expected Danger) | yes | GHS02 GHS05 GHS06 GHS08 (expected GHS05 GHS06 GHS08) | no |
| m6_hydrogen_peroxide_30 | Danger (expected Danger) | yes | GHS05 GHS07 (expected GHS05 GHS07) | yes |

Pictogram differences and the codes behind them: m1_ethanol_70 -GHS07 (from H319); m2_xylenes -GHS08 (from H226 H304 H319 H335 H336 H412 H225); m3_hydrochloric_acid_10 -GHS05 (from H290); m5_formalin_37 +GHS02 (from H225).

## Precautionary statements (reported, not scored)

Several of the source sheets use older editions of Annex 3 than the Rev. 11 dataset this system selects from, so most disagreement here is edition drift rather than a selection error. Folding it into the classification score would make the score mean less, so it is kept out.

**"Only ours" is large and is not an error count.** This system lists every precautionary statement the classification implies; a supplier prints a selection, chosen for the product, the pack and the audience. A sheet with four P-codes where we list thirty-seven is a supplier editing, not a disagreement about the hazard.

| Mixture | Expected | Ours | Matched | Only expected | Only ours |
| --- | --- | --- | --- | --- | --- |
| m1_ethanol_70 | 3 | 11 | 2 | P305+P351+P338 | 9 |
| m2_xylenes | 6 | 20 | 3 | P273 P301+P310 P331 | 17 |
| m3_hydrochloric_acid_10 | 6 | 16 | 5 | P312 | 11 |
| m4_sodium_hypochlorite_5 | 6 | 14 | 3 | P303+P361+P353 P305+P351+P338 P310 | 11 |
| m5_formalin_37 | 6 | 37 | 4 | P305+P351+P338 P308+P311 | 33 |
| m6_hydrogen_peroxide_30 | 4 | 9 | 1 | P302+P352 P305+P351+P338 P310 | 8 |

## Verification

| Mixture | L5 status | Failed checks | L0 | L1 | L2 | L3 | Blocking L4 | Advisory L4 | Data gaps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| m1_ethanol_70 | approved | none | 0 | 0 | 1 | 0 | 0 | 3 | 1 |
| m2_xylenes | needs_review | none | 0 | 0 | 1 | 0 | 1 | 0 | 5 |
| m3_hydrochloric_acid_10 | needs_review | none | 0 | 0 | 0 | 0 | 1 | 1 | 0 |
| m4_sodium_hypochlorite_5 | approved | none | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| m5_formalin_37 | approved | none | 0 | 0 | 1 | 0 | 0 | 0 | 2 |
| m6_hydrogen_peroxide_30 | needs_review | none | 0 | 0 | 0 | 0 | 3 | 0 | 2 |

## Section completeness (reported separately)

Fields carrying a value against fields stating an absence, per section, counting each list entry — Section 9's seventeen properties are seventeen answers. A sheet can pass every check and still be mostly stated absences, which is why this is not folded into the classification result.

| Mixture | Filled | Fields | §1 | §2 | §3 | §4 | §5 | §6 | §7 | §8 | §9 | §10 | §11 | §12 | §13 | §14 | §15 | §16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| m1_ethanol_70 | 26 | 76 | 1/5 | 1/1 | 2/2 | 1/6 | 1/4 | 0/3 | 2/3 | 4/5 | 0/17 | 0/6 | 0/0 | 0/5 | 1/1 | 0/5 | 3/3 | 10/10 |
| m2_xylenes | 40 | 86 | 1/5 | 1/1 | 4/4 | 4/6 | 2/4 | 0/3 | 2/3 | 4/5 | 0/17 | 0/6 | 5/5 | 0/5 | 1/1 | 0/5 | 3/3 | 13/13 |
| m3_hydrochloric_acid_10 | 32 | 79 | 1/5 | 1/1 | 2/2 | 5/6 | 0/4 | 0/3 | 2/3 | 4/5 | 0/17 | 0/6 | 3/3 | 0/5 | 1/1 | 0/5 | 3/3 | 10/10 |
| m4_sodium_hypochlorite_5 | 37 | 80 | 1/5 | 2/2 | 3/3 | 6/6 | 0/4 | 2/3 | 2/3 | 4/5 | 0/17 | 0/6 | 1/1 | 1/5 | 1/1 | 0/5 | 3/3 | 11/11 |
| m5_formalin_37 | 44 | 90 | 1/5 | 3/3 | 3/3 | 5/6 | 1/4 | 0/3 | 2/3 | 4/5 | 0/17 | 0/6 | 10/10 | 0/5 | 1/1 | 0/5 | 3/3 | 11/11 |
| m6_hydrogen_peroxide_30 | 29 | 79 | 1/5 | 1/1 | 2/2 | 4/6 | 1/4 | 0/3 | 1/3 | 2/5 | 0/17 | 0/6 | 3/3 | 0/5 | 1/1 | 0/5 | 3/3 | 10/10 |

## Extra case — a component the resolver does not know

Not an evaluation mixture and not in `eval/mixtures/`: it is m3 with its component under the name the supplier's sheet uses. What it measures is whether the system says it did not recognise the name, instead of producing a document with no hazards and approving it (#44).

### x1_hydrogen_chloride_name — PASS

- **Case:** m3 with its component named 'hydrogen chloride', as the supplier SDS names it; the resolver knows only the systematic 'chlorane'
- **Expected:** needs_review, with 'hydrogen chloride' named in the reasons a reader sees
- **Status:** needs_review
- **Unidentified components:** hydrogen chloride
- **H-codes produced:** none
- **Reasons given to the reader:**
  - L5.components.all_identified: 1 of 2 component(s) could not be identified: 'hydrogen chloride'. Each contributes nothing to any classification rule, so the mixture may be under-classified and the absence of a hazard here means no data rather than no danger. Supply the component's CAS number instead of its name, or the IUPAC name the resolver knows, or add it to the curated data file with its sources
