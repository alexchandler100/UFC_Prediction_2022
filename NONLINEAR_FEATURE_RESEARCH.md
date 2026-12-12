# Nonlinear winner-feature experiment

## Expanded search started December 12, 2026

Completed: the historical selection procedure scored 0.634962 log loss
against 0.635221 for the baseline across 2,549 fights on 210 cards. The
candidate-minus-baseline difference was -0.000260, with a whole-card 95%
interval of -0.001083 to +0.000523. This is not a convincing improvement.
Brier improved slightly (0.222478 to 0.222375), while winner accuracy and
ten-bin calibration error were slightly worse.

The fixed-family comparisons below are exploratory, not independent final
tests. Lower scores are better:

| Family | 2022–26 log loss | Brier |
| --- | ---: | ---: |
| Baseline | 0.635221 | 0.222478 |
| Age and accumulated exposure | 0.634511 | 0.222190 |
| Age and experience | 0.634784 | 0.222305 |
| Experience saturation | 0.635237 | 0.222484 |
| Striking versus vulnerability | 0.635319 | 0.222434 |
| Recent form and experience | 0.635501 | 0.222614 |
| Age and weight class | 0.635537 | 0.222642 |
| Wrestling versus vulnerability | 0.635576 | 0.222623 |
| Reach and matchup style | 0.635745 | 0.222700 |

The earlier-years selection rule chose reach/style for 2022, baseline for
2023, striking/vulnerability for 2024, and age/experience for 2025 and 2026.
Using 2025–26 results through the fixed cutoff, its next frozen choice is
age/exposure. That makes it a candidate for a genuinely later evaluation,
not an approved production model. The simple reach/style and age/weight
formulas tested here did not improve overall probability accuracy; that
does not rule out every possible representation of those ideas.

`src/evaluate_expanded_nonlinear.py` compares eight fixed families, including
the earlier age/experience candidate. The other seven are:

| Family | Question |
| --- | --- |
| Age and weight class | Does the age curve differ with the division's weight limit? |
| Age and accumulated exposure | Does age matter differently after more recorded cage minutes or absorbed strikes? |
| Experience saturation | Do early UFC appearances contribute differently from later appearances? |
| Recent form and experience | Are recent-versus-career striking and wrestling changes more informative for established fighters? |
| Reach and matchup style | Does reach advantage matter differently when the two fighters tend toward distance striking or takedowns? |
| Striking versus vulnerability | Do striking pace, accuracy, and knockdown strengths exploit the opponent's corresponding weaknesses? |
| Wrestling versus vulnerability | Do takedown pace, accuracy, and control strengths exploit the opponent's corresponding weaknesses? |

The existing 30-feature style experiment already found a small, uncertain
improvement (log-loss change -0.00042, interval -0.00336 to +0.00247 over
1,857 fights). The two vulnerability groups therefore test smaller portions
of existing research rather than claiming a newly discovered idea.

This expanded experiment fixes its data cutoff at November 21, 2026. Each
candidate generates predictions for 2020–26 with training and model settings
based only on earlier fights. For each evaluated year from 2022 onward, the
selection rule examines only the preceding two years: a family must improve
both probability-error scores in each year. It chooses the qualifying family
with the lowest combined log loss, or keeps the baseline if none qualifies.
This evaluates the historical *selection procedure*, rather than selecting
the best full-period result and presenting that as an unbiased test.

These years have still informed previous project research, so this remains
exploratory. Newly collected outcomes after November 21 are excluded. The
next choice is saved without enabling it in live betting. Source hashes,
per-fight predictions, and the protocol are stored under
`artifacts/expanded_nonlinear/<source hash>/`; the compact report is
`src/content/data/model_research/expanded_nonlinear_comparison.json`.

Run with the same single-thread environment settings below, using
`.venv/Scripts/python.exe src/evaluate_expanded_nonlinear.py`. Tests:
`.venv/Scripts/python.exe -m unittest discover -s tests -p test_expanded_nonlinear.py`.

## Initial experiment

The live winner model already uses 82 pre-fight differences, including age,
age squared, reach, logged fight counts, logged time since the last fight,
ratings, and career/recent striking and wrestling rates. This experiment asks
whether a few combinations of those inputs improve probability estimates.
It does not change the live model, betting recommendations, or simulator.

## November 21, 2026 results

Age with experience was the only family that improved both probability-error
scores in each selection year. Its improvement continued in both later years,
but the size of the gain was small and its uncertainty includes no improvement.
Keep the production model unchanged.

Selection results on 1,017 fights in 2023–24:

| Family | Log loss (lower is better) | Brier (lower is better) | AUC (higher is better) |
| --- | ---: | ---: | ---: |
| Baseline | 0.636969 | 0.223482 | 0.685557 |
| Age curve | 0.636458 | 0.223261 | 0.686351 |
| Age and experience | **0.636130** | **0.223094** | **0.687319** |
| Reach and activity | 0.637033 | 0.223507 | 0.685297 |
| Age and absorption | 0.636591 | 0.223294 | 0.686529 |

Age curve and age/absorption improved the combined score but worsened log
loss in 2024, so they did not qualify. AUC measures how well predictions rank
winners above losers; it does not measure probability calibration.

Final comparison on 1,014 fights across 82 cards, January 11, 2025 through
November 14, 2026:

| Measure | Baseline | Age and experience |
| --- | ---: | ---: |
| Log loss | 0.629742 | 0.629206 |
| Brier | 0.219569 | 0.219371 |
| AUC | 0.702370 | 0.703188 |
| Winner accuracy | 64.60% | 64.50% |
| Calibration slope (ideal 1) | 0.9717 | 0.9751 |
| Calibration intercept (ideal 0) | -0.0818 | -0.0830 |
| Ten-bin calibration error (lower is better) | 0.02054 | 0.02593 |

The candidate-minus-baseline log-loss difference is -0.000535, with a
95% whole-card resampling interval of -0.001557 to +0.000461. This interval
includes a small worsening. Calibration results are mixed, so this is not
evidence that the new model is uniformly better calibrated. Predictions move
by about 0.60 percentage points on average; the median change is 0.45 points.

The 1,003 discovery fights from 2021–22 showed noisy, non-monotonic error
patterns rather than a clear missing age or reach curve. The largest
relative-layoff bin overpredicted wins by about ten percentage points across
125 fights, but this is descriptive and earlier recovery-feature research
already found no convincing improvement. It should not trigger another
unrestricted search of layoff thresholds. Some threshold bins contained just
one or ten fights; the plots omit bins below 30 and display the remaining
fight counts to avoid treating those isolated outcomes as a pattern.

The most defensible follow-up is to keep this one-term age/experience
candidate frozen for future evaluation. More polynomial terms are not
justified by these results. Any later betting use still needs evidence
against contemporaneous market prices, not just against our baseline.

## What is tested

Four fixed families compete separately against the unchanged baseline:

| Family | Additional inputs per fighter |
| --- | --- |
| Age curve | Years above age 30 and above age 35 |
| Age and experience | Centered age multiplied by logged prior UFC fight count |
| Reach and activity | Centered reach multiplied by recent striking rate; centered reach multiplied by recent takedown rate |
| Age and absorption | Centered age multiplied by career strike absorption rate; centered age multiplied by career knockdown absorption rate |

Each expression is calculated for both fighters before taking the difference.
For example, `(age_A - 29) * experience_A - (age_B - 29) * experience_B`
reverses sign when fighters swap. Multiplying age difference by experience
difference would not reverse sign, and would violate the model's requirement
that the two fighters' win probabilities sum to one.

Unknown age or reach contributes zero to the relevant new terms. These are
UFC-record experience and activity measures, not complete career histories.
Absorption rates do not measure medical damage. The reach experiment is a
simple activity interaction, not a complete representation of opponent style.

## Evaluation protocol

1. Replay features before each fight and verify that all original features
   match the saved baseline. Count each fight once.
2. Use baseline predictions on 2021–22 fights to display descriptive error
   patterns. These plots do not establish statistical significance.
3. Compare four prespecified families on 2023–24. A family qualifies only if
   both log loss and Brier score improve in each year. Both scores measure
   probability error; lower is better. Among qualifying families choose the
   lowest combined log loss, preferring fewer terms for near ties.
4. Save that choice before evaluating 2025–26. Do not try the rejected
   families on these test years. If none qualifies, retain the baseline.
5. Report probability error, ranking accuracy, calibration, yearly results,
   and uncertainty from resampling entire UFC cards rather than pretending
   every fight on a card is independent.

For each evaluated year, training uses only the preceding ten years. The
existing model's chronological internal comparisons select regularization
and calibration using earlier fights. Imputation and scaling are fitted on
training data. The test-year outcomes never select that year's settings.
The 2026 evaluation is a rolling update and can train on completed 2025
fights; the feature-family choice stays fixed.

The later years are reserved within this experiment, but earlier project
experiments have already examined them. Current corrected source data and
profiles are also not exact archived snapshots of what was known then.
Consequently, this is historical research, not proof of future betting profit.
The next step after a convincing improvement would be prospective recording
and comparison against available market prices before changing live bets.

## Reproduction

In PowerShell at the repository root:

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
.venv/Scripts/python.exe src/evaluate_nonlinear_features.py
.venv/Scripts/python.exe -m unittest discover -s tests -p test_nonlinear_research.py
```

The compact report is saved as
`src/content/data/model_research/nonlinear_feature_comparison.json`.
Full prediction CSVs, source hashes, the frozen decision, residual bins,
and plots are saved under `artifacts/nonlinear_research/<source hash>/`.
Every cached CSV is digest-checked. Changing source data or experiment code
creates a new run directory. `residuals.png` displays errors in 2021–22;
`comparison.png` displays selection scores and final-test calibration.
