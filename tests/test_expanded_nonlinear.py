import copy
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate_expanded_nonlinear import choose_family
from fight_predictor.expanded_nonlinear_research import GROUPS, ExpandedNonlinearBuilder, division_weight
from fight_predictor.point_in_time import PointInTimeDatasetBuilder
from test_style_matchup import make_profiles, make_fight


class ExpandedNonlinearTests(unittest.TestCase):
    def test_history_baseline_and_swap_contracts(self):
        rows = make_fight("one", "e1", "2020-01-01", "a", "b") + make_fight("two", "e2", "2020-04-01", "a", "b")
        profiles = make_profiles("a", "b")
        profiles.loc[0, "dob"] = "Jan 01, 1982"
        profiles.loc[0, "reach"] = '76"'
        base = PointInTimeDatasetBuilder(pd.DataFrame(rows), profiles)
        bp = base.build()
        builder = ExpandedNonlinearBuilder(pd.DataFrame(rows), profiles)
        points = builder.build()
        np.testing.assert_allclose(points[list(base.feature_columns)], bp[list(base.feature_columns)])
        for columns in GROUPS.values():
            self.assertTrue(np.isfinite(points[list(columns)].to_numpy()).all())
        future = ExpandedNonlinearBuilder(pd.DataFrame(rows + make_fight("future", "e3", "2021-01-01", "a", "b")), profiles).build()
        np.testing.assert_allclose(points[list(builder.feature_columns)], future.iloc[:2][list(builder.feature_columns)])
        a = builder.matchup_features("a", "b", "2020-06-01", "Lightweight")
        b = builder.matchup_features("b", "a", "2020-06-01", "Lightweight")
        np.testing.assert_allclose(a.to_numpy(), -b.to_numpy())
        self.assertGreater(abs(a.reach_distance_matchup.iloc[0]), 0)
        self.assertEqual(points.age_minutes_diff.iloc[0], 0)

    def test_weight_mapping_does_not_confuse_light_heavyweight(self):
        self.assertEqual(division_weight("Light Heavyweight"), 205)
        self.assertEqual(division_weight("Women's Flyweight"), 125)
        self.assertIsNone(division_weight("Catch Weight"))

    def test_selection_cannot_use_current_or_future_outcomes(self):
        scores = {name: {y: {"log_loss": .63, "brier": .22, "fights": 500}
                         for y in range(2020, 2027)} for name in ["baseline", *GROUPS]}
        for y in (2021, 2022):
            scores["age_experience"][y].update(log_loss=.62, brier=.21)
        self.assertEqual(choose_family(scores, 2023), "age_experience")
        changed = copy.deepcopy(scores)
        for name in changed:
            for y in range(2023, 2027):
                changed[name][y].update(log_loss=10 if name == "age_experience" else 0, brier=1)
        self.assertEqual(choose_family(changed, 2023), "age_experience")
        scores["age_experience"][2022]["brier"] = .23
        self.assertEqual(choose_family(scores, 2023), "baseline")


if __name__ == "__main__":
    unittest.main()
