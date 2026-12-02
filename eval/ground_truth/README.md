# Ground truth

One file per evaluation mixture, holding the classification a real supplier SDS states.
These files are the reference the system is measured against, so they are filled **before** the
rule engine is built and frozen once filled.

## Process

1. **Download the SDS.** Prefer EU CLP SDSs from Carl Roth, Merck/Sigma-Aldrich or Fisher.
   Save the PDF in `eval/ground_truth/sds/` (not committed).
2. **Read three places in it:**
   - Section 2.1 — classification: hazard classes and categories with their H-codes.
   - Section 2.2 — label: pictograms, signal word, H and P statements.
   - Section 3 — composition: components, CAS numbers, concentrations or ranges.
3. **Fill the YAML.** Record each SDS under `sources` with its supplier, product number, revision
   date, jurisdiction and URL. Copy Section 3 into `composition_from_sds`, and Sections 2.1 and 2.2
   into `expected`. Use the mapping table below for the hazard class abbreviations.
4. **Update the mixture file.** Change the concentrations in `eval/mixtures/<id>.yaml` to match
   SDS Section 3, and delete that file's `note` once they agree.
5. **Freeze it.** Set `frozen: true` and `frozen_at` to the current timestamp.
6. **After freezing, never edit an expected value to match the system's output.** If the system
   disagrees, that is a result — record it as an engine error, data gap, method difference or
   jurisdiction difference in the evaluation, and fix the engine or accept the difference.

If two sources disagree, keep the one whose jurisdiction you are evaluating against and write the
disagreement in `source_disagreements`.

## Concentration policy

A supplier SDS gives Section 3 concentrations as ranges, and usually omits water. The
evaluation mixtures need single numbers that add to 100 %, so one policy is applied to every
mixture and recorded in each mixture file's `note`:

> **midpoint of each SDS concentration range; the main component takes the remainder so the
> total is 100 % w/w; water added where the SDS omits it**

Worked example — m2 (Merck 1.08297): the SDS gives xylene `>= 90 - <= 100`, ethylbenzene
`>= 2,5 - < 10`, toluene `>= 0,1 - < 0,25`, benzene `>= 0,0025 - < 0,025`. The midpoints of
the three minor components are 6.0, 0.2 and 0.01, and xylene takes the remaining 93.79 rather
than its own midpoint of 95, so the total is exactly 100.

This is a choice, not a fact, and it affects the result: a mixture rule compares a sum of
concentrations against a threshold, so a component sitting near a cut-off can classify
differently at the bottom of its range than at the top. Where that matters for a comparison,
record it as a **method difference** rather than an engine error.

## SDS abbreviation to HazardClass

| SDS abbreviation | HazardClass value |
| --- | --- |
| Flam. Liq. | `flammable_liquid` |
| Acute Tox. (oral) | `acute_toxicity_oral` |
| Acute Tox. (dermal) | `acute_toxicity_dermal` |
| Acute Tox. (inhalation) | `acute_toxicity_inhalation` |
| Skin Corr. / Skin Irrit. | `skin_corrosion_irritation` |
| Eye Dam. / Eye Irrit. | `serious_eye_damage_irritation` |
| Resp. Sens. | `respiratory_sensitisation` |
| Skin Sens. | `skin_sensitisation` |
| Muta. | `germ_cell_mutagenicity` |
| Carc. | `carcinogenicity` |
| Repr. | `reproductive_toxicity` |
| STOT SE | `stot_single_exposure` |
| STOT RE | `stot_repeated_exposure` |
| Asp. Tox. | `aspiration_hazard` |
| Aquatic Acute | `aquatic_acute` |
| Aquatic Chronic | `aquatic_chronic` |
| Ox. Liq. | `oxidising_liquid` |
| Met. Corr. | `corrosive_to_metals` |

The category goes in `category` exactly as the SDS writes it — `"1"`, `"1A"`, `"1B"`, `"2"`,
`"3"`, `"2A"`. Keep the H-code as printed, including suffixed codes such as `H360FD` and EU codes
such as `EUH071`.

## SDS files are not committed

`eval/ground_truth/sds/` is git-ignored. Supplier SDS PDFs are redistributed under their own terms,
and they are large. Record the `url` and `sds_revision_date` in the YAML instead, so the source can
be retrieved again.
