"""Eight frozen, small feature families. Research only; no production imports."""
import math
import pandas as pd

from .point_in_time import FighterState
from .style_matchup import StyleMatchupDatasetBuilder

GROUPS = {
    "age_experience": ("age_experience_diff",),
    "age_weight": ("age_weight_diff", "age_squared_weight_diff"),
    "age_exposure": ("age_minutes_diff", "age_absorbed_total_diff"),
    "experience_curve": ("experience_first_five_diff", "experience_first_fifteen_diff"),
    "form_experience": ("striking_form_reliable_diff", "wrestling_form_reliable_diff"),
    "reach_style": ("reach_distance_matchup", "reach_wrestling_matchup"),
    "striking_vulnerability": tuple("career_" + key + "_matchup" for key in (
        "sig_pace_vs_absorption", "sig_accuracy_vs_defence", "power_vs_knockdown_absorption")),
    "wrestling_vulnerability": tuple("career_" + key + "_matchup" for key in (
        "td_pace_vs_absorption", "td_accuracy_vs_defence", "control_vs_control_absorption")),
}
WEIGHTS = {"strawweight": 115, "flyweight": 125, "bantamweight": 135,
           "featherweight": 145, "lightweight": 155, "welterweight": 170,
           "middleweight": 185, "light heavyweight": 205, "heavyweight": 265}


def division_weight(division):
    name = str(division).strip().casefold().replace("women's ", "")
    return WEIGHTS.get(name)


class ExpandedNonlinearBuilder(StyleMatchupDatasetBuilder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.feature_columns = (*self.feature_columns, *GROUPS["reach_style"])

    def _side_features(self, fighter_id, fight_date, division):
        v = super()._side_features(fighter_id, fight_date, division)
        records = [r for r in self.states.get(fighter_id, FighterState()).records if r.date <= fight_date]
        age = (v["age"] - 29) * v["age_known"]
        weight = division_weight(division)
        weight_centered = (weight - 170) / 50 if weight is not None else 0
        minutes = sum(r.seconds / 60 for r in records if math.isfinite(r.seconds))
        absorbed = sum(r.opponent_stats["sig_strikes_landed"] for r in records
                       if math.isfinite(r.opponent_stats["sig_strikes_landed"]))
        n = len(records)
        reliability = n / (n + 5)
        v.update({
            "age_experience": age * v["career_fights_log"],
            "age_weight": age * weight_centered,
            "age_squared_weight": age ** 2 * weight_centered,
            "age_minutes": age * math.log1p(minutes),
            "age_absorbed_total": age * math.log1p(absorbed),
            "experience_first_five": 1 - math.exp(-n / 5),
            "experience_first_fifteen": 1 - math.exp(-n / 15),
            "striking_form_reliable": reliability * (v["recent_3y_sig_landed_per15"] - v["career_sig_landed_per15"]),
            "wrestling_form_reliable": reliability * (v["recent_3y_td_landed_per15"] - v["career_td_landed_per15"]),
        })
        return v

    def _matchup_features_from_current_state(self, fighter_id, opponent_id, timestamp, division):
        result = super()._matchup_features_from_current_state(fighter_id, opponent_id, timestamp, division)
        a = self._side_features(fighter_id, timestamp, division)
        b = self._side_features(opponent_id, timestamp, division)
        reach_gap = (a["reach"] - b["reach"]) * a["reach_known"] * b["reach_known"]
        # An odd reach difference times a symmetric style measure reverses
        # sign on fighter swap. A product of TWO differences would not.
        result["reach_distance_matchup"] = reach_gap * (a["career_distance_attempt_share"] + b["career_distance_attempt_share"]) / 2
        result["reach_wrestling_matchup"] = reach_gap * (a["career_td_landed_per15"] + b["career_td_landed_per15"]) / 2
        return result
