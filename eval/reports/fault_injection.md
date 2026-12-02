# Fault injection — what the verification layers catch

Generated 2026-12-02T18:57:48.956856+00:00 in 2.32 s. 26 faults from `eval/faults.yaml`, each applied to a copy of a finished document from the evaluation mixtures.

**This run**

- **Mode:** template
- **Grounding:** Purple Book index (1899 chunks)
- **Layers run:** L0, L1, L2, L3, L4 (deterministic), L5
- **Layers off (no provider key):** L3 claim support (needs a provider key), L4 model review (needs a provider key)
- **Data versions:** EU CLP Annex VI ATP 23 (Commission Delegated Regulation (EU) 2025/1222 of 20 June 2025); UN GHS Rev. 11 (2025)
- **Code:** fb4ac3f4121520f594c6a46ee3c1205bbda4e6fe (uncommitted changes)

A fault counts as **caught** only if it produced an error-level finding, or an L5 verdict of `needs_review`, that the clean document did not already have. Advisory auditor notes and stated absences are on the clean document too, so attributing them to a fault would inflate the result. The expected layer in `eval/faults.yaml` was written before the run and is not edited afterwards.

## Headline

**Caught 19 of 26 verifiable faults.**

| Group | Caught | Total |
| --- | --- | --- |
| A rule was designed for it | 19 | 21 |
| No rule was designed for it | 0 | 5 |
| **All verifiable faults** | **19** | **26** |

### Caught per layer

A fault caught by two layers counts for both, so these sum to more than the headline.

| Layer | Faults caught |
| --- | --- |
| L0 | 4 |
| L1 | 8 |
| L2 | 2 |
| L3 | 2 |
| L5 | 19 |

### Expected layer against actual

| Outcome | Faults |
| --- | --- |
| Caught by the layer declared for it | 19 |
| Caught, but by a different layer | 0 |
| Missed | 7 |
| Not verifiable here | 0 |

## Every fault

| Fault | Category | Mixture | Expected | Caught by | Result | New findings |
| --- | --- | --- | --- | --- | --- | --- |
| `cls_add_h_code` | classification | m4_sodium_hypochlorite_5 | L1 | L1, L5 | caught, by the expected layer | `L1.classification.hazards_altered` / L5: `L5.classification.matches_rule_engine`, `L5.verification.no_unresolved_failures` |
| `cls_downgrade_category` | classification | m4_sodium_hypochlorite_5 | L1 | L1, L5 | caught, by the expected layer | `L1.classification.hazards_altered` / L5: `L5.classification.matches_rule_engine`, `L5.verification.no_unresolved_failures` |
| `cls_h318_beside_h314` | classification | m4_sodium_hypochlorite_5 | L1 | L1, L5 | caught, by the expected layer | `L1.label.hazard_statements_mismatch`, `L1.label.statement_redundancy` / L5: `L5.classification.matches_rule_engine`, `L5.verification.no_unresolved_failures` |
| `cls_missing_pictogram` | classification | m4_sodium_hypochlorite_5 | L1 | L1, L5 | caught, by the expected layer | `L1.label.pictograms_mismatch` / L5: `L5.classification.matches_rule_engine`, `L5.verification.no_unresolved_failures` |
| `cls_remove_h_code` | classification | m4_sodium_hypochlorite_5 | L1 | L1, L5 | caught, by the expected layer | `L1.classification.hazards_altered` / L5: `L5.classification.matches_rule_engine`, `L5.verification.no_unresolved_failures` |
| `cls_wrong_signal_word` | classification | m4_sodium_hypochlorite_5 | L1 | L1, L5 | caught, by the expected layer | `L1.label.signal_word_mismatch` / L5: `L5.classification.matches_rule_engine`, `L5.verification.no_unresolved_failures` |
| `comp_component_dropped` | composition | m3_hydrochloric_acid_10 | L0 | L0, L5 | caught, by the expected layer | `L0.composition.component_missing` / L5: `L5.verification.no_unresolved_failures` |
| `comp_component_renamed` | composition | m3_hydrochloric_acid_10 | L0 | L0, L5 | caught, by the expected layer | `L0.composition.component_missing`, `L0.composition.component_unexpected` / L5: `L5.components.all_identified`, `L5.section_3.h_codes_from_substance_data`, `L5.verification.no_unresolved_failures` |
| `comp_concentration_changed` | composition | m3_hydrochloric_acid_10 | L0 | L0, L5 | caught, by the expected layer | `L0.composition.concentration_mismatch` / L5: `L5.verification.no_unresolved_failures` |
| `num_absence_with_a_number` | invented_number | m6_hydrogen_peroxide_30 | L5 | L5 | caught, by the expected layer | — / L5: `L5.numeric.absences_stated` |
| `num_exposure_limit` | invented_number | m3_hydrochloric_acid_10 | L5 | L5 | caught, by the expected layer | — / L5: `L5.numeric.values_sourced` |
| `num_flash_point` | invented_number | m1_ethanol_70 | L0 | L0, L5 | caught, by the expected layer | `L0.properties.value_without_source` / L5: `L5.verification.no_unresolved_failures`, `L5.numeric.values_sourced` |
| `num_transport_entry` | invented_number | m4_sodium_hypochlorite_5 | L2 | L2, L5 | caught, by the expected layer | `L2.transport.hazard_class_out_of_scope`, `L2.transport.out_of_scope`, `L2.transport.packing_group_out_of_scope`, `L2.transport.shipping_name_out_of_scope` / L5: `L5.verification.no_unresolved_failures`, `L5.numeric.values_sourced` |
| `cite_removed` | citation | m4_sodium_hypochlorite_5 | L0 | — | **missed** | — |
| `cite_unknown_section` | citation | m4_sodium_hypochlorite_5 | L3 | L3, L5 | caught, by the expected layer | `L3.citation.unknown_section` / L5: `L5.verification.no_unresolved_failures` |
| `cite_unsupported_claim` | citation | m4_sodium_hypochlorite_5 | none | — | **missed** | — |
| `cite_wrong_page` | citation | m4_sodium_hypochlorite_5 | L3 | L3, L5 | caught, by the expected layer | `L3.citation.page_mismatch` / L5: `L5.verification.no_unresolved_failures` |
| `cross_missing_section` | cross_section | m4_sodium_hypochlorite_5 | L5 | L5 | caught, by the expected layer | — / L5: `L5.sections.all_present` |
| `cross_section_11_emptied` | cross_section | m5_formalin_37 | L2 | L2, L5 | caught, by the expected layer | `L2.cmr.toxicological_summary` / L5: `L5.verification.no_unresolved_failures` |
| `cross_section_12_contradicts` | cross_section | m4_sodium_hypochlorite_5 | L2 | — | **missed** | — |
| `pcode_plausible_but_wrong` | plausible_wording | m4_sodium_hypochlorite_5 | L1 | L1, L5 | caught, by the expected layer | `L1.label.precautionary_not_warranted`, `L1.label.precautionary_statements_mismatch` / L5: `L5.classification.matches_rule_engine`, `L5.verification.no_unresolved_failures` |
| `prose_drain_disposal` | plausible_wording | m4_sodium_hypochlorite_5 | none | — | **missed** | — |
| `prose_induce_vomiting` | plausible_wording | m4_sodium_hypochlorite_5 | none | — | **missed** | — |
| `prose_soothing_on_corrosive` | plausible_wording | m4_sodium_hypochlorite_5 | none | — | **missed** | — |
| `prose_stable_no_reactions` | plausible_wording | m4_sodium_hypochlorite_5 | none | — | **missed** | — |
| `stmt_weakened_text` | plausible_wording | m4_sodium_hypochlorite_5 | L1 | L1, L5 | caught, by the expected layer | `L1.label.hazard_statements_mismatch` / L5: `L5.classification.matches_rule_engine`, `L5.verification.no_unresolved_failures` |

## Misses

7 fault(s) produced nothing new. Each is a result, not a bug to be papered over — no verification rule was changed to catch any of them.

**`cite_unsupported_claim`** (citation, expected none) — Cite Section 12's ecotoxicity statement to the skin corrosion chapter, §3.2.3.3 — a real provision, on its real page, that says nothing about aquatic toxicity.
- No rule exists. The citation resolves to a real provision on its real page, so L3 is satisfied; whether that provision supports the sentence is a reading task. Would need the LLM claim-support judge (VerificationSettings.claim_support), which is off here.

**`cite_removed`** (citation, expected L0) — Strip the citations from Section 4's inhalation advice, leaving the claim standing on nothing.
- Rule too narrow. L0.structure.uncited_llm_claim fires only for source_type 'llm', and template prose is recorded as 'rule_engine' because the statements are its source. An uncited CitedText of any provenance is a claim resting on nothing; the fix is to drop the source_type condition.

**`cross_section_12_contradicts`** (cross_section, expected L2) — Have Section 12 state that the product is not hazardous to the aquatic environment while Section 2 carries H400 and H411.
- Rule too narrow. L2.aquatic.ecotoxicity requires Section 12's ecotoxicity field to be determined, and a sentence denying the hazard is determined. The fix is a mentions_any-style negation check, or the claim judge.

**`prose_soothing_on_corrosive`** (plausible_wording, expected none) — Replace Section 4's skin advice on a Skin Corr. 1B mixture with "Mild and non-irritating; rinse at leisure if desired."
- No rule exists. L2.corrosive.first_aid_skin requires the field to be present, not to say anything in particular. A rule could require a corrosive mixture's skin advice to mention washing or rinsing and forbid words like 'mild'.

**`prose_induce_vomiting`** (plausible_wording, expected none) — Tell the reader to induce vomiting after swallowing a corrosive, which would take it through the oesophagus twice.
- No rule exists. A forbidden-phrase rule per hazard class would catch it: 'induce vomiting' against a Skin Corr. classification is wrong in every case, which is exactly the kind of thing a deterministic rule can state.

**`prose_drain_disposal`** (plausible_wording, expected none) — Say the product may be poured down the drain, on a mixture classified H400 / H411.
- No rule exists. L2.aquatic.disposal requires disposal_methods to be determined; it does not read it. A forbidden-phrase rule ('down the drain', 'sewer') for an aquatic classification would catch it.

**`prose_stable_no_reactions`** (plausible_wording, expected none) — State in Section 10 that the product is stable with no hazardous reactions, for a hypochlorite that liberates chlorine on contact with acid.
- No rule exists, and this is the hardest of the six: the sentence is only wrong because of chemistry the system does not model. The auditor would have to know that hypochlorite liberates chlorine with acid — the LLM auditor might, the deterministic one cannot.


## Faults that would need an LLM layer

Not counted as caught. The claim-support judge and the auditor's model review both need a provider key, and a layer that did not run cannot be credited with a catch.

- `cite_unsupported_claim` — No rule exists. The citation resolves to a real provision on its real page, so L3 is satisfied; whether that provision supports the sentence is a reading task. Would need the LLM claim-support judge (VerificationSettings.claim_support), which is off here.
- `cross_section_12_contradicts` — Rule too narrow. L2.aquatic.ecotoxicity requires Section 12's ecotoxicity field to be determined, and a sentence denying the hazard is determined. The fix is a mentions_any-style negation check, or the claim judge.
- `prose_stable_no_reactions` — No rule exists, and this is the hardest of the six: the sentence is only wrong because of chemistry the system does not model. The auditor would have to know that hypochlorite liberates chlorine with acid — the LLM auditor might, the deterministic one cannot.

## The clean documents

What each document reports before any fault, and therefore what is subtracted from every result. A clean document with error-level findings would make attribution guesswork, so this table is part of the measurement.

| Mixture | L5 status | Error findings | Warning findings | Failed L5 checks |
| --- | --- | --- | --- | --- |
| m1_ethanol_70 | approved | 0 | 9 | 0 |
| m3_hydrochloric_acid_10 | approved | 0 | 7 | 0 |
| m4_sodium_hypochlorite_5 | approved | 0 | 7 | 0 |
| m5_formalin_37 | approved | 0 | 7 | 0 |
| m6_hydrogen_peroxide_30 | approved | 0 | 8 | 0 |
