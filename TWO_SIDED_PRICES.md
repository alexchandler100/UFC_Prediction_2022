# Testing UFC favorites against longshots

December 14, 2026

The historical results justify tracking favorites against opponents priced
above 15% through 25%. They do not establish a profit. The 15–25% group
was identified in the [previous study](MARKET_MARGIN_STUDY.md) using many
of these same fights. Its historical performance is exploratory, even where
the probability adjustment was fitted on earlier years.

## One unit at the best listed price

| Favorite selection | Wins / fights | Favorite return | At median price | Opposite side at best price |
| --- | ---: | ---: | ---: | ---: |
| Every favorite | 885 / 1,323 | −1.44% | −2.97% | −6.91% |
| Opponent at most 25% | 217 / 253 | +2.85% | +1.78% | −23.85% |
| Opponent above 15% through 25% | 187 / 219 | +3.77% | +2.69% | −29.16% |
| Opponent at most 15% | 30 / 34 | −3.03% | −4.06% | +10.29% |

The 13,092 offers cover both fighters at each eligible book across 1,324
fights. One market was tied. Each column is a separate hypothetical strategy.
The highest payout can be difficult to obtain because the historical quotes
were observed at different times. The median is a price sensitivity check.

For the 219 favorites, the return was +8.25 units. Resampling whole cards
4,000 times gave a middle 95% range of −2.25% to +9.09% return. Five of six
years were positive. The results varied across samples.

| Opponent above 15% through 25% | Wins / fights | Return |
| --- | ---: | ---: |
| 2025–26 historical | 92 / 104 | +7.44% |
| Same period excluding any fight in the live replay | 80 / 92 | +5.73% |
| Earlier historical cutoff, all years | 148 / 172 | +4.41% |
| Actual simultaneous pre-card captures | 21 / 26 | −2.43% |
| Pre-2021 data without verifiable collection times | 596 / 707 | +3.40% |

These samples overlap. The live replay used 2,520 offers in 123 fights,
73 of which also had historical coverage. Its 26 qualifying favorites
spanned only 11 cards. Its resampled return range was −27.8% to +16.1%.
The older single-price records provide a separate descriptive comparison
only. They cannot establish what price was available before a fight.

## Opposing the existing picks

Reversing the actual 15 locked paper picks won 11 times but lost 2.07 units
at the original books (−13.81%) or 1.74 at the best books (−11.60%).
A high win rate alone does not pay for expensive favorites.

## Independently searching each side and book

For each offered price we remove that book, estimate each side from the
remaining three or more books, and calculate expected return. Each rule
can independently search both sides, favorites alone, underdogs alone, or
favorites against opponents at 25% or below. The highest qualifying offer
wins once per fight. We used proportional, additive and power margin
removal, a fitted overall adjustment to market odds, and a fitted adjustment
within probability ranges. Fits use one observation per fight in earlier
years with at least 500 prior fights. Band adjustments shrink toward zero
by adding the equivalent of 50 fights matching market expectations.

Across 563 later historical fights, none of the five calculations found a
favorite against a 25%-or-lower opponent clearing 5% estimated return at
the primary cutoff. The same was true in the 123 live captures. Testing a
break-even cutoff instead produced this sensitivity check.

| Calculation | 2025–26 bets / return | Live bets / return |
| --- | ---: | ---: |
| Proportional | 0 | 0 |
| Additive | 4 / +18.00% | 1 / +28.57% |
| Power | 29 / +14.80% | 4 / +19.32% |
| Overall fitted adjustment | 54 / +14.68% | 13 / −6.82% |
| Fitted adjustment by range | 67 / +8.93% | 26 / −2.44% |

These comparisons explore several rules on limited samples. Positive
historical results alone do not warrant reducing the live threshold.
No website selection or staking rules changed.

## Prospective comparison starting December 15, 2026 UTC

The capture and data refresh workflows maintain three separate paper records
in `margin_tracking.strategy_comparison` in `research_monitor.json`.
Each rule risks one unit on a settled pick. A void has zero risk. The same
fight can appear under multiple rules, sometimes on opposite sides. Never
add these results together.

| Rule | Pre-fight selection |
| --- | --- |
| Market | Preserve the original locked moneyline pick or pass and its sportsbook. |
| Favorite 15–25 | Take the best listed favorite payout when the underdog's market probability is above 15% and at most 25%. |
| Calibrated favorite | Across all favorites, choose the book with the highest strictly positive estimated return. Pass if none qualifies. |

Both new rules require four distinct books with fresh prices at the same
locked capture about 24 hours before the card. Average the proportional
probabilities across those books to identify the favorite. Exclude the
offering book when evaluating its price. For the calibrated rule, raise
the other books' consensus win odds (probability divided by its complement)
to the power 1.0972146488150378 and convert back to a probability. This
coefficient is frozen from the primary 1,324 fights through December 12,
2026 using the overall adjustment in `evaluate_two_sided_prices.adjusted`.
The subsequent backfill does not refit it. The separate `against_longshots`
breakdown restricts both favorite rules to opponents at 25% or below.

Each row's `entry.comparison` fixes the quote IDs, prices and selections
before the card. Later results and same-book comparisons are stored in
`strategy_results`. The final-price retry considers every selected book,
including on market passes. Replays of historical data are excluded.
Run `python src/update_research_monitor.py --validate-only` to check the
monitor against the odds, decisions and settlements.

## Data and reproduction

Run `python src/evaluate_two_sided_prices.py` in the project environment.
[Aggregate results](src/content/data/model_research/two_sided_prices.json)
include source fingerprints, individual years, sportsbook comparisons and
the full selection results. The offer ledger stays in `artifacts/two_sided`.
The inputs and timing limitations follow the [margin study](MARKET_MARGIN_STUDY.md).
The 24- and 72-hour cutoffs are relative to calendar dates. The matched
timing comparison uses the earlier favorite, restricted to fights with four
or more books available at both cutoffs. The live comparison requires a
source update within the preceding 30 minutes. Raw archives remain local.

The incremental collector uses the existing free public BestFightOdds
source, in books mode, with inclusive source date bounds. The batch on
December 14 added 1,140 price observations to the extension. Four more
fights survived the coverage and overlap checks. The scheduled backfill
targets August 23 through December 13, 2026. Each batch resumes from the
local database under `~/.ufc-data-lab/historical-odds/margin-extension`.
The original historical database stays unchanged.
