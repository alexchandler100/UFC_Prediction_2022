import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate_market_margin_bias import choose, clean, daily, history, offers, market_bands, forward


class MarginBiasTest(unittest.TestCase):
    def setUp(self):
        self.fights = pd.DataFrame([dict(fight_id="f", date="2026-03-22", fighter="José A",
            opponent="Ben B", fighter_id="a", opponent_id="b", target=0, event_id="e")])
        self.raw = pd.DataFrame([dict(fight_url=None, fighter_1_url=None, fighter_2_url=None,
            fighter_1="Ben B", fighter_2="Jose A", event_date="2026-03-23", source=s, region="us",
            odds_1=6.0 if s=="D" else 4.0, odds_2=1.25, adding_date="2026-03-20T16:00:00Z")
            for s in "ABCD"])

    def test_orientation_reference_exclusion_and_outcome(self):
        q = clean(daily(self.raw, self.fights, 24), self.fights, 24)
        pick = choose(q)
        self.assertEqual(pick["book"], "D")
        self.assertEqual(pick["side"], 1)
        self.assertAlmostEqual(pick["proportional"], .25/1.05)
        result = offers(q, self.fights)
        self.assertEqual(result.won.iloc[0], 1)
        self.assertEqual(market_bands(result)["0-0.25"]["wins"], 1)

    def test_bad_identifiers_late_stale_and_conflicting_prices(self):
        for column, value in [("fighter_2_url", "/b"), ("fight_url", "/other"),
                              ("event_date", "2026-03-24"), ("adding_date", "2026-03-21T00:01:00Z"),
                              ("adding_date", "2026-03-19T23:59:00Z")]:
            raw = self.raw.copy()
            raw.loc[0, column] = value
            self.assertTrue(clean(daily(raw, self.fights, 24), self.fights, 24).empty)
        raw = pd.concat([self.raw, self.raw.iloc[[0]].assign(odds_1=7)])
        self.assertTrue(clean(daily(raw, self.fights, 24), self.fights, 24).empty)
        self.assertTrue(daily(self.raw, pd.concat([self.fights]*2), 24).empty)

    def test_experience_uses_only_prior_days(self):
        frame = pd.concat([self.fights]*3, ignore_index=True)
        frame.loc[0, "date"] = "2026-04-01"
        self.assertEqual(history(frame).tolist(), [2, 0, 0])

    def test_current_year_results_do_not_change_predictions(self):
        sample = pd.DataFrame([dict(date="2024-01-01" if i < 500 else "2025-02-01",
                                    proportional=.3, spread=.02, margin=.04, experience=5,
                                    age=1, book="B", won=int(i % 3 == 0)) for i in range(502)])
        expected = forward(sample)
        sample.loc[500:, "won"] = 1 - sample.loc[500:, "won"]
        actual = forward(sample)
        self.assertEqual(len(actual), 2)
        for key in ["slope", "context"]:
            self.assertEqual(expected[key].tolist(), actual[key].tolist())
