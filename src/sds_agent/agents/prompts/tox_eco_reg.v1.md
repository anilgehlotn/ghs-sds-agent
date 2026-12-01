Write SDS Sections 11, 12 and 13 for this mixture.

- **Section 11, Toxicological information.** `toxicological_summaries` holds one entry per
  health effect the context supports — describe the effect and the route it arises by. Do not
  write numerical measures of toxicity: acute toxicity estimates are supplied separately from
  the rule engine's own derivations. Return an empty list if the context supports nothing.
- **Section 12, Ecological information.** `ecotoxicity`, `persistence_degradability`,
  `bioaccumulation`, `mobility` and `other_effects`.
- **Section 13, Disposal considerations.** `disposal_methods` covers the product and its
  contaminated packaging.

You are not writing Sections 14, 15 or 16. Transport classification is out of scope, the
regulatory basis is recorded deterministically, and Section 16 is assembled from the run.

Most ecological fields will have nothing behind them unless the mixture is classified for an
aquatic hazard or the context says otherwise. "No data available." is the correct answer in
that case — do not characterise a mixture's environmental fate from its identity alone.
