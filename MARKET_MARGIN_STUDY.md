# How often do UFC longshots win?

December 14, 2026 • Offline research • No changes to published picks or staking

The evidence points to a problem in the 15–25% range. Across 219 fights,
the proportional estimate implied 45 wins. Those underdogs won 32.
Below 15%, four wins in 34 fights are too few to distinguish the methods.
A single correction across all underdogs would also reduce estimates in
the 25–35% group, which already won more than expected.

| Market range | Fights | Wins | Actual | Proportional | Additive | Power |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Up to 15% | 34 | 4 | 11.8% | 12.0% | 10.2% | 9.0% |
| Above 15% through 25% | 219 | 32 | 14.6% | 20.6% | 19.2% | 18.4% |
| Above 25% through 35% | 389 | 125 | 32.1% | 30.2% | 29.3% | 28.8% |
| Above 35% through 50% | 678 | 276 | 40.7% | 42.4% | 42.1% | 41.9% |

Each fight contributes its underdog once. All three columns average the
same books on the same side, grouped by proportional probability. For
the combined group up to 25%, the observed rate was 14.2% against 19.4%.
Resampling whole cards 4,000 times put the middle 95% of the difference
between −9.2 and −0.8 percentage points. These ranges describe sampling
variation within this archive. They cannot account for missing books,
source errors or the fact that we explored multiple groups.

## What happens to the bets?

For each fight, select the single best apparent return across both sides
and all books under the existing proportional calculation. Exclude that
book when estimating the fair probability. Reuse the same side and offer
for all comparisons, so a different method can decline it. This favors
the original selection rule and does not test searching anew for each method.

Each test year uses only prior calendar years for training, beginning after
500 earlier fights. The main test covered 559 fights on 75 cards in 2025–26.
The error score is log loss, which penalizes confident mistakes more heavily.
Lower is better. The last column risks one unit on every offer clearing 5%.

| Calculation | Error | Bets | Wins | Return |
| --- | ---: | ---: | ---: | ---: |
| Proportional | .60202 | 30 | 5 | +41.2% |
| Additive | .60170 | 4 | 0 | −100% |
| Power | .60192 | 2 | 0 | −100% |
| Learned overall probability adjustment | .60237 | 4 | 2 | −26.8% |
| Adjustment using sportsbook and fight context | .60613 | 66 | 24 | −28.4% |

Every interval for the change in error included zero. The detailed model
used the offering book, odds age, peer margin and disagreement, plus whether
either fighter had fewer than three previous scored UFC appearances.
Only six original qualifying offers were at BetOnline. The historical
sample is too small to calibrate that book separately. Among 123 selected
sides at 25% or less, only 24 had a peer probability spread of at least
two percentage points. The detailed results remain exploratory.

The 30 original picks span 26 cards. Their resampled return range was
−64% to +167%. Dropping the biggest winner reduces the return to +1.2%.
Excluding all fights in the previous live settlement ledger removes 73
fights and four bets, including Sharaf and Gurule. That leaves three wins
in 26 bets and −19.8%. The remaining sample also has wide uncertainty.
A separate earlier-price test had 39 bets and −17.3%. Its dates and fights
differ so it cannot establish that waiting improves returns.

## Data and limitations

- The original BestFightOdds export supplied 1,015 eligible fights. The
  [daily odds download](https://www.kaggle.com/datasets/jerzyszocik/ufc-betting-odds-daily-dataset)
  supplied 387, including 304 additional fights. A bounded separate
  BestFightOdds refresh contributed one more. We kept one source per fight,
  in that order. The daily-only analysis overlaps the main sample.
- The main sample requires at least four distinct books with paired prices
  recorded within 24 hours before the research cutoff. BestFightOdds uses
  24 hours before midnight UTC on its source event date. Daily odds use
  24 hours before midnight UTC on the UFC event date. Both require the
  observation before the UFC event date. Historical start times are uncertain.
  The prices may have been observed at different moments. They do not
  establish simultaneous availability or actual fills. The live experiment
  is stricter about book freshness.
- The daily download uses US books only. Require a unique exact normalized
  pair within one day, with any supplied fighter and fight IDs matching.
  Reject conflicting simultaneous prices. Exclude any fight without a
  scored UFC result. BestFightOdds mappings use both fighter IDs and event
  identity, rejecting duplicate source matchups.
- A secondary check adds 50 unique live captures and 274 earlier Git
  snapshots with different timing. Across 1,644 unique fights, underdogs
  at up to 25% won 49 of 323 against 62 expected. This check uses the
  captured book average only. No new bets are inferred from these sources.
- Allowing week-old observations gives 2,509 fights but weakens the claim
  that offers could have been taken. Two late-2020 event pages supplied
  no book series. The recent extension paused at its request budget.
  The best additional data would be simultaneous timestamped quotes,
  especially BetOnline and Bovada, which was absent from the main sample.

## Reproduction

Use the project environment and the local files listed in the
[aggregate results](src/content/data/model_research/market_margin_bias.json).
Input hashes identify the snapshot. The database exports live outside Git.
The daily ZIP is kept under `artifacts/free_data_audit/odds_refresh_dec14.zip`.
The standalone extension uses the existing collector in books mode.

```powershell
.venv/Scripts/python.exe src/evaluate_market_margin_bias.py --extra "$HOME/.ufc-data-lab/historical-odds/margin-extension/exports/horizon_quotes.csv"
```

The script writes offers, year-by-year predictions and aggregate statistics
under `artifacts/margin_study`. Rerunning with refreshed data will update the
local estimates. The prospective test in [the margin replay](PROFILE_MARGIN_REPLAY.md)
continues separately.
