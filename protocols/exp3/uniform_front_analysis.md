# Empirical frontier and adjacent relative exchange rates

Analysis version 1, adopted on 30 November 2026 after the extended validation
scores were inspected. The five comparisons in the [26 November declaration](reach_validation_analysis.md)
retain their original roles and reporting rules. This additional display is
descriptive for the returned study. Future runs apply the following rule before
inspecting their validation outcomes.

1. Measure all six controls and all 24 paired validation seeds with the
   [fixed extended instrument](reach_validation.json). Join each observation to
   its original chart-spectrum stability by control, seed and frozen model
   fingerprint. Use only these uniform measurements to draw the front. Show
   the other sampled controls for context.
2. Apply the original frozen development admissibility decision before computing
   the frontier. Among the admissible measured controls, retain identified
   coordinate medians that no other admissible control could dominate given
   its identification bounds. Maximize both Fisher stability and logarithmic
   reach. Use the point and bound conventions in the 26 November declaration.
   Order frontier points by decreasing Fisher stability. A connecting line joins
   measured controls and does not estimate intervening regimes.
3. For every consecutive pair in this ordered frontier, compute the median of
   the signed, within-seed relative exchange rates and its finite-window model
   reference as specified in the 26 November declaration. Save the two control
   identifiers with each edge. When fewer than two frontier controls are
   identified there are no adjacent rates to estimate.
4. Use the same 2,000 nested seed and stream draws, including unresolved bounds,
   as for the declared comparisons. Hold the observed endpoints of each edge
   fixed in the bootstrap. The resulting intervals are pointwise and conditional
   on that choice. They do not quantify uncertainty about which controls belong
   to the frontier, or establish a continuously sampled or population frontier.

The two figures share a source report recording the ordered frontier and the
rate for each successive pair. Rebuilding either figure requires only saved
measurements. The registered navigation attainment and five declared reach
comparisons remain available in their respective archives and tables.
