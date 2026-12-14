# Winner forecasts and sportsbook margins, December 14, 2026

Missing profiles were driving extreme winner predictions. Remove the three
indicators of whether age, height and reach were recorded. Keep measurements,
fallback values and archived forecasts. The correction also applies to the
Bayesian uncertainty calculation for new fits.

## Winner forecast error

Lower is better. Log loss penalizes confident mistakes especially heavily.
The Brier score is the average squared error in the predicted probability.

| Fights | Original log loss | Retrained | Market | Original Brier | Retrained | Market |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 123 settled, August–November 2026 | .86252 | .69110 | .63907 | .27397 | .24592 | .22271 |
| 22 missing at least one profile | 1.59323 | .63582 | .54043 | .38011 | .22317 | .18340 |
| 101 with both profiles present | .70336 | .70314 | .66056 | .25085 | .25087 | .23127 |
| 2,069 historical, 2023–2026 | .63447 | .63446 | — | .22187 | .22198 | — |

The refit improved log loss on 7 of 11 recent cards. Removing any one card
still improved the pooled score by .101 to .199. Each refit used that
forecast's archived training data and profiles. We reconstructed the other
pre-fight inputs from the later historical table and verified the old
probability within .000002 on every fight. The larger check trained on
earlier years only, using the December snapshot's profile data. It overlaps
the recent sample and cannot reproduce profiles missing on prediction day.

## Sensitivity to the sportsbook margin

For each book, proportional divides the two implied probabilities by their
sum. Additive subtracts half of the excess over 100% from each side. Power
raises both probabilities to the same exponent until they sum to 100%.
We averaged the resulting probabilities, excluding the reference quote
on recent fights. The older backfill uses all books in its stored consensus.

| Calculation | 503 older fights, log loss | 123 recent, log loss | Mean estimated return on the same 15 picks | Recent fights clearing 5% on either side |
| --- | ---: | ---: | ---: | ---: |
| Proportional (current) | .60152 | .63907 | +7.97% | 15 |
| Additive | .60046 | .64253 | −2.94% | 0 |
| Power | .60000 | .64584 | −9.92% | 0 |

For underdogs priced at 25% or lower by the current calculation, 12 of 95
won in the older sample against 18.0 expected. Recently 7 of 33 won against
6.4 expected. Changing how we remove the margin reversed every apparent
edge, but the better method changed between periods. These estimates are
distinct from realized profit. All 123 decisions used zero model weight,
so fixing the model alone would leave those picks unchanged.

Keep the current paper rule and stake settings. Compare all three estimates
on future cards at the identical offered price before considering a switch.
These retrospective checks reuse the fights that revealed the problem.

Run `python src/evaluate_profile_and_margin.py` from a full checkout with
the project dependencies. The replay pins Git snapshot `f1f4e0ab`.
