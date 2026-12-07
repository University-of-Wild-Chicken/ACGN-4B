# Three fresh paired search seeds

The primary comparison uses seeds 7494, 7495 and 7496. Each seed compares the frozen escape-trained and all-verified RLOO checkpoints with all-sampled blocking, the same 406 CPU-residual inputs and 5,192 neural probes per arm. The training checkpoints are fixed. The 7493 result was available when this question was posed and is reported separately.

## Outcomes

For each arm and seed, count distinct pairs of an original input and a normalized nonteacher rewrite outside CanDis. A pair must pass the scope-3/4/5 checks. If any credited spelling among the six fresh arms gives a concrete counterexample on the registered larger-scope battery, remove that pair in all six arms. Report the number affected by inconclusive tests. Separately identify surviving pairs with a counterexample already recorded on seed 7493, and show the effect of also removing those keys. Preserve the historical published 7493 result.

The second primary outcome counts the 216 human Alloy4Fun inputs that have at least one surviving pair. A human input contributes at most one hit per arm per seed. For both outcomes, calculate escape minus all-verified RLOO separately on each seed. Report the three differences, their arithmetic mean, their minimum and maximum, and wins, ties and losses. Counts measure yield in one complete search run. Each seed has equal weight. Secondary descriptions include per-seed human inputs gained, lost and shared; each human input's number of runs reached in each arm; and first-discovery attribution to a neural draw or a subsequent mutation.

## Cohort uncertainty

Construct the artifact's parent clusters on the full held-out roster. For rewrite counts, retain their members among the 406 residual inputs. For human coverage, retain only their eligible human members. Drop empty clusters independently for each outcome. For each parent, average its paired count difference across the three fresh seeds. Draw the original number of parent clusters with replacement 10,000 times using bootstrap seed 7493. A resampled parent carries all its eligible inputs, both arms and all three search runs together. Report empirical 95% percentile bounds, using the existing artifact's zero-based ordered positions 249 and 9749. This describes sensitivity to the sampled parents conditional on these checkpoints and three search seeds.

## Search-seed variation

The three paired differences, their range and their sign agreement describe search-seed variation on this cohort. As a scale for interpreting apparent agreement, report the exact two-sided sign probability under an equal-probability, independent, exchangeable seed-sign null, omitting ties. Even three nonzero differences with the same sign give 0.25. The predetermined seeds provide limited evidence about future seed variation. Model training was performed once per checkpoint, so no estimate of training-run uncertainty is available.
