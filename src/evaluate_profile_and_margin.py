"""Replay frozen moneylines and profile-neutral fits. Requires full Git history."""
import io
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from fight_predictor.point_in_time import PointInTimeDatasetBuilder, TemporalFightPredictor

SNAPSHOT = "f1f4e0ab"
PIT = "processed/ufc_fights_point_in_time.csv"
MODEL = "external/winner_model.json"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=Path(__file__).resolve().parents[1])


def data(name, sha=SNAPSHOT):
    return git("show", f"{sha}:src/content/data/{name}")


def table(name, sha=SNAPSHOT):
    return pd.read_csv(io.BytesIO(data(name, sha)), low_memory=False)


def ledger(name):
    return pd.DataFrame(json.loads(line) for line in data(f"market/{name}.jsonl").splitlines())


class OriginalFit(TemporalFightPredictor):
    @staticmethod
    def _fit_pipeline(X, y, c_value):
        return TemporalFightPredictor._fit_pipeline(X, y, c_value, legacy_flags=True)


def replay(fights, decisions):
    # Reconstruct each fight's pre-bout state, reverting profile fields to
    # the vintage available when the forecast was made. Require a close
    # reproduction of the original probability before scoring the refit.
    commits = git("log", "--format=%H", "--since=2026-08-01", SNAPSHOT, "--",
                  "src/content/data/" + MODEL).decode().splitlines()
    models = {}
    for sha in commits:
        m = json.loads(data(MODEL, sha))
        models.setdefault(m["model_id"], (sha, m))
    fights = fights.set_index("fight_id", verify_integrity=True)
    rows = []
    for key, group in decisions.groupby("model_id"):
        sha, m = models[key]
        train = table(PIT, sha)
        assert train.date.max() <= m["data_through"] < group.event_date.min()
        ids = set(group.fighter_id) | set(group.opponent_id)
        stats = table("processed/fighter_stats.csv", sha)
        builder = PointInTimeDatasetBuilder(pd.DataFrame(), stats[stats.url.str.split("/").str[-1].isin(ids)])
        builder._replayed_through = pd.Timestamp(m["data_through"])
        assert list(builder.feature_columns) == m["feature_columns"]
        fit = TemporalFightPredictor(train, builder)
        fit.train()
        for d in group.itertuples():
            fight = fights.loc[d.fight_id]
            assert {fight.fighter_id, fight.opponent_id} == {d.fighter_id, d.opponent_id}
            sign = 1 if fight.fighter_id == d.fighter_id else -1
            assert d.target == (fight.target if sign == 1 else 1 - fight.target)
            x = fight[m["feature_columns"]].astype(float) * sign
            profile = builder._matchup_features_from_current_state(
                d.fighter_id, d.opponent_id, pd.Timestamp(d.event_date), fight.division
            ).iloc[0]
            x.loc["age_diff":"reach_known_diff"] = profile.loc["age_diff":"reach_known_diff"]
            p = expit((x.values / m["scaler_scale"]) @ m["coefficients"] * m["calibration_slope"])
            if abs(p - d.model_probability) > 2e-6:
                print("excluded", d.fight_id, p, d.model_probability)
                continue
            rows.append(dict(event_id=d.event_id, target=d.target, original=d.model_probability,
                             refit=fit.probability(x.to_frame().T), market=d.market_probability,
                             missing=any(i not in builder._profiles for i in (d.fighter_id, d.opponent_id))))
    return pd.DataFrame(rows)


def fair_prices(frame, quotes):
    keys = ["matchup_id", "capture_id"]
    q = frame.merge(quotes, on=keys, suffixes=("", "_book"), validate="one_to_many")
    if "reference_quote_id" in q:
        q = q[q.quote_id != q.reference_quote_id].copy()
    same = q.fighter_id == q.fighter_id_book
    assert (same | (q.fighter_id == q.opponent_id_book)).all()
    a, b = q.fighter_implied_probability, q.opponent_implied_probability
    a, b = np.where(same, a, b), np.where(same, b, a)
    low, high = 0., 64.
    for _ in range(55):
        mid = (low + high) / 2
        above = a**mid + b**mid > 1
        low, high = np.where(above, mid, low), np.where(above, high, mid)
    names = ["proportional", "additive", "power"]
    q["proportional"], q["additive"], q["power"] = a/(a+b), (1+a-b)/2, a**mid
    result = frame.join(q.groupby(keys)[names].mean(), on=keys)
    np.testing.assert_allclose(result.proportional, result.market_probability, atol=1e-8)
    return result


def scores(frame, names):
    print("fights", len(frame), "events", frame.event_id.nunique())
    losses = {}
    for name in names:
        p = frame[name].clip(1e-15, 1-1e-15)
        loss = -np.log(np.where(frame.target == 1, p, 1-p))
        losses[name] = loss
        print(name, round(loss.mean(), 5), round(((frame.target-p)**2).mean(), 5))
    for name in names[1:]:
        diff = pd.Series(losses[name] - losses[names[0]], index=frame.index)
        cards = diff.groupby(frame.event_id).agg(["sum", "count"])
        omitted = (diff.sum() - cards["sum"]) / (len(diff) - cards["count"])
        print(name, "better cards", int((cards["sum"] < 0).sum()),
              "omit one card range", round(omitted.min(), 5), round(omitted.max(), 5))


def margins(frame):
    names = ["proportional", "additive", "power"]
    scores(frame, names)
    dogs = frame[(frame.proportional <= .25) | (frame.proportional >= .75)]
    print("longshots", len(dogs), "wins", np.where(dogs.proportional < .5, dogs.target, 1-dogs.target).sum(),
          "expected", [round(float(np.minimum(dogs[n], 1-dogs[n]).sum()), 2) for n in names])
    if "paper_action" in frame:
        picks = frame[frame.paper_action != "pass"]
        for n in names:
            p = np.where(picks.paper_action == "fighter", picks[n], 1-picks[n])
            price = picks.action_reference_moneyline
            ev = p * (1 + np.where(price > 0, price/100, -100/price)) - 1
            clears = ((frame[n] / frame.fighter_break_even_probability >= 1.05)
                      | ((1-frame[n]) / frame.opponent_break_even_probability >= 1.05))
            print(n, len(ev), round(ev.mean(), 5), sum(ev >= .05), "all qualifying", clears.sum())


def main():
    decisions = ledger("paper_decisions").drop(columns="fight_id").merge(
        ledger("paper_settlements")[["decision_id", "fight_id", "target"]],
        on="decision_id", validate="one_to_one")
    decisions = decisions[decisions.target.isin([0, 1])]
    assert decisions.fight_id.is_unique and (decisions.selected_gamma == 0).all()
    margins(fair_prices(decisions, ledger("quote_snapshots")))
    historic = "market_history_backfill/"
    margins(fair_prices(table(historic + "current_model_market_replay.csv"),
                        table(historic + "market_quotes.csv")))
    fights = table(PIT)
    m = json.loads(data(MODEL))
    builder = SimpleNamespace(feature_columns=m["feature_columns"], _replayed_through=pd.Timestamp(m["data_through"]))
    yearly = fights[["fight_id", "target", "event_id"]]
    for name, cls in [("original", OriginalFit), ("refit", TemporalFightPredictor)]:
        pred = cls(fights, builder).walk_forward_predictions()
        yearly = yearly.merge(pred[["fight_id", "model_probability"]].rename(columns={"model_probability": name}),
                              on="fight_id", validate="one_to_one")
    scores(yearly, ["original", "refit"])
    recent = replay(fights, decisions)
    assert len(recent) == len(decisions)
    for group in (recent, recent[recent.missing], recent[~recent.missing]):
        scores(group, ["original", "refit", "market"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
