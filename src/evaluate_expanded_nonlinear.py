"""Expanded retrospective feature search with selection on earlier years only.

Never reads outcomes after November 21, 2026. Results remain research-only.
"""
import copy
import json
from hashlib import sha256
from pathlib import Path

import pandas as pd

from evaluate_nonlinear_features import metrics, write_json
from evaluate_style_matchup_challenger import _align_predictions, _validate_candidate_baseline_features, event_block_difference_interval
from fight_predictor.expanded_nonlinear_research import GROUPS, ExpandedNonlinearBuilder
from fight_predictor.point_in_time import PointInTimeDatasetBuilder, TemporalFightPredictor
from market_tracker._storage import atomic_write_text

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src/content/data"
CUTOFF = "2026-11-21"
YEARS = tuple(range(2020, 2027))


def choose_family(scores, year):
    """Only the two preceding years can affect the feature-family choice."""
    prior = (year - 2, year - 1)
    eligible = [name for name in GROUPS if all(
        scores[name][y][metric] < scores["baseline"][y][metric]
        for y in prior for metric in ("log_loss", "brier"))]
    if not eligible:
        return "baseline"
    def score(name):
        return sum(scores[name][y]["log_loss"] * scores[name][y]["fights"] for y in prior) / sum(scores[name][y]["fights"] for y in prior)
    best = min(map(score, eligible))
    return min((n for n in eligible if score(n) <= best + 1e-6), key=lambda n: (len(GROUPS[n]), n))


def evaluate():
    paths = [DATA / "processed" / n for n in (
        "ufc_fights_reported_doubled.csv", "fighter_stats.csv", "ufc_fights_point_in_time.csv")]
    paths += [Path(__file__), ROOT / "src/fight_predictor/expanded_nonlinear_research.py",
              ROOT / "src/fight_predictor/style_matchup.py", ROOT / "src/fight_predictor/point_in_time.py",
              ROOT / "src/evaluate_nonlinear_features.py", ROOT / "src/evaluate_style_matchup_challenger.py"]
    hashes = {str(p.relative_to(ROOT)): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}
    key = sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    out = ROOT / "artifacts/expanded_nonlinear" / key
    out.mkdir(parents=True, exist_ok=True)
    protocol = {"version": 1, "production_enabled": False, "source_sha256": hashes,
                "cutoff": CUTOFF, "groups": GROUPS, "prediction_years": YEARS,
                "selection_rule": "Before each evaluation year, require improvement in log loss and Brier in each of the preceding two years; select lowest combined log loss, ties within 1e-6 favor fewer terms. Otherwise baseline.",
                "limitations": ["All historical comparisons are exploratory: the feature ideas were developed after other project research examined these years.",
                                "Current corrected source data and profiles are not archived as-of snapshots.",
                                "Eight candidate comparisons are not eight independent significance tests. Only the earlier-years selection policy is the primary comparison; no production promotion is automatic.",
                                "Career exposure is recorded UFC exposure, not full career or medical damage. Missing strike counts are omitted from cumulative exposure.",
                                "No post-November-21 outcomes are used. The following year's feature choice is frozen for future evaluation, not enabled for betting."]}
    write_json(out / "protocol.json", protocol)

    def cached(name, produce):
        path = out / (name + ".csv")
        digest = path.with_suffix(".sha256")
        if path.exists() and digest.exists() and sha256(path.read_bytes()).hexdigest() == digest.read_text():
            return pd.read_csv(path, low_memory=False)
        frame = produce()
        atomic_write_text(path, frame.to_csv(index=False, float_format="%.17g"))
        atomic_write_text(digest, sha256(path.read_bytes()).hexdigest())
        return frame

    raw, profiles, saved = [pd.read_csv(p, low_memory=False) for p in paths[:3]]
    raw = raw[pd.to_datetime(raw.date) <= pd.Timestamp(CUTOFF)].copy()
    saved = saved[pd.to_datetime(saved.date) <= pd.Timestamp(CUTOFF)].copy()
    base = PointInTimeDatasetBuilder(raw, profiles)
    expanded = ExpandedNonlinearBuilder(raw, profiles)
    print("Replaying expanded pre-fight features through", CUTOFF, flush=True)
    points = cached("features", expanded.build)
    _validate_candidate_baseline_features(saved, points, base.feature_columns)
    if points.fight_id.duplicated().any():
        raise ValueError("Duplicate fights in evaluation")
    predictions, scores = {}, {}
    for name in ["baseline", *GROUPS]:
        builder = copy.copy(base)
        builder.feature_columns = (*base.feature_columns, *GROUPS.get(name, ()))
        predictions[name], scores[name] = {}, {}
        for year in YEARS:
            print(f"Evaluating {name}: {year}", flush=True)
            f = cached(f"{name}_{year}", lambda: TemporalFightPredictor(points, builder).walk_forward_predictions((year,)))
            if not (pd.to_datetime(f.training_through) < pd.to_datetime(f.date)).all():
                raise ValueError("Training dates overlap evaluation dates")
            predictions[name][year] = f
            scores[name][year] = metrics(f)
    policy_parts, choices = [], {}
    for year in YEARS[2:]:
        chosen = choose_family(scores, year)
        choices[str(year)] = chosen
        paired = _align_predictions(predictions["baseline"][year], predictions[chosen][year], probability_name="candidate_probability")
        paired["selected_family"] = chosen
        policy_parts.append(paired)
    paired = pd.concat(policy_parts, ignore_index=True)
    atomic_write_text(out / "selected_policy_predictions.csv", paired.to_csv(index=False, float_format="%.17g"))
    next_choice = choose_family(scores, 2027)
    write_json(out / "frozen_next_choice.json", {"choice": next_choice, "selected_using": [2025, 2026], "outcomes_through": CUTOFF})
    report = {**protocol, "artifact_directory": str(out.relative_to(ROOT)),
              "per_year": scores, "selected_by_year": choices, "frozen_next_choice": next_choice,
              "primary_comparison": {"fights": len(paired), "events": int(paired.event_id.nunique()),
                                     "baseline": metrics(paired), "selected_policy": metrics(paired, "candidate_probability"),
                                     "paired_log_loss": event_block_difference_interval(paired, "candidate_probability", "model_probability", seed=48, replicates=4000)},
              "all_candidates_exploratory": {name: metrics(pd.concat([predictions[name][y] for y in YEARS[2:]], ignore_index=True)) for name in predictions},
              "decision": "Keep production unchanged. Historical search is development evidence, not an established betting edge."}
    write_json(out / "report.json", report)
    write_json(DATA / "model_research/expanded_nonlinear_comparison.json", report)
    print(json.dumps({"selected_by_year": choices, "frozen_next_choice": next_choice,
                      "primary_comparison": report["primary_comparison"], "output": str(out)}, indent=2), flush=True)
    return report


if __name__ == "__main__":
    evaluate()
