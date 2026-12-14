from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate_two_sided_prices import adjusted, fixed, pick, two_sides, opposite


class TwoSidedTests(unittest.TestCase):
    def setUp(self):
        self.fights = pd.DataFrame([dict(fight_id="f", date="2025-03-01", event_id="e",
                                         fighter_id="a", opponent_id="b", target=1)])
        self.q = pd.DataFrame(dict(fight_id="f", book=list("ABCD"),
                                   first=[1.5, 1.2, 1.2, 1.2], second=[3, 5, 5, 5]))
        self.rows = two_sides(self.q, self.fights)

    def test_both_sides_and_book_exclusion(self):
        self.assertEqual(len(self.rows), 8)
        for method in ("proportional", "additive", "power"):
            np.testing.assert_allclose(self.rows.groupby("book")[method].sum(), 1)
        offers = self.rows[self.rows.book == "A"]
        self.assertAlmostEqual(offers.iloc[0].proportional, (1/1.2)/(1/1.2 + 1/5))
        self.assertEqual(pick(self.rows, "proportional").side.tolist(), [0])
        self.assertEqual(pick(self.rows[self.rows.side == 1], "proportional").side.tolist(), [1])
        self.assertEqual(fixed(self.rows)["all"]["favorite"]["profit"], .5)
        with self.assertRaises(ValueError):
            two_sides(self.q.iloc[:3], self.fights)

    def test_reverse_actual_selection_by_identity(self):
        quote = self.q.iloc[[2]].assign(reference=True, paper_action="fighter",
                                         fighter_id_book="b", opponent_id_book="a")
        output = opposite(self.rows, quote)
        self.assertEqual(output["original"]["wins"], 0)
        self.assertAlmostEqual(output["reverse_same_book"]["roi"], .2)
        self.assertAlmostEqual(output["reverse_best_book"]["roi"], .5)

    def test_each_training_fight_counts_once_and_no_current_year_outcomes(self):
        frame = pd.concat([self.rows]*501, ignore_index=True)
        frame["fight_id"] = np.arange(len(frame)) // 8
        frame.loc[frame.fight_id < 500, "date"] = "2024-01-01"
        test, fits = adjusted(frame)
        self.assertEqual(fits["2025"]["training_fights"], 500)
        frame.loc[frame.fight_id == 500, "won"] = 0
        changed, _ = adjusted(frame)
        for name in ["band", "slope"]:
            np.testing.assert_allclose(test[name], changed[name])
            np.testing.assert_allclose(test.groupby("book")[name].sum(), 1)
