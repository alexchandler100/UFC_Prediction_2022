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

## Prospective comparison

Beginning December 15, 2026 at 00:00 UTC, the regular collector and data
refresh write `margin_tracking` in `src/content/data/market/research_monitor.json`.
This is an offline paper experiment. It changes no website picks or stakes.
Use `python src/update_research_monitor.py --validate-only` to verify the report.

* Each locked moneyline decision, including a pass, supplies one sportsbook
  offer about 24 hours before the card. All three calculations share the
  original offer and the same group of at least three other books. An offer
  chosen by the original rule can favor that rule. This comparison isolates
  the margin calculation at that price. It does not search for another book.
* The first pre-card recording fixes the entry. Decisions first encountered
  after the start are listed separately in `missed_before_start`.
* `original_picks` tests each estimate on the same original selections.
  `method_picks` lets each method independently select a side or pass at
  the 5% threshold. Profit uses one unit per settled pick, excluding voids.
  All-fight probability error includes scored passes.
* A better price means the original payout exceeded the last observed payout
  at that book 15–90 minutes before the recorded card start. This is a
  substitute for the exact closing line of each fight. The comparison also
  counts cards where average movement in break-even probability was positive.
  Missing quotes remain separate from unchanged prices. A final estimate of
  fair return requires three simultaneous other books, with all final quotes
  updated in the previous 30 minutes. It uses the **original** payout.

An offline rehearsal on the 125 prior decisions reproduced 123 scored fights
and 15 picks. Of the eight picks with a comparable price across six cards,
seven beat the late price and one tied. Seven picks had no comparison.
Using those eight late markets, estimated returns at entry averaged +5.44%
under proportional, −5.91% under additive and −13.25% under power. These
historical observations are excluded from the prospective totals.
