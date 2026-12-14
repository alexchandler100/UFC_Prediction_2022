"""Offline two-sided UFC price replay. No changes to live selections."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize_scalar

from evaluate_market_margin_bias import (
    BFO, DAILY, DATA, ROOT, METHODS, archived, clean, daily, interval, probabilities,
)

EXTRA = BFO.parents[2] / "margin-extension/exports/horizon_quotes.csv"
BANDS = np.array([.15, .25, .35])
MODELS = METHODS + ["slope", "band"]


def live_quotes(decisions, settlements, quotes, metadata, fights):
    """Use every eligible paired price in each locked capture, including passes."""
    ds = decisions.drop(columns="fight_id").merge(
        settlements[["decision_id", "fight_id", "target"]], on="decision_id", validate="one_to_one")
    ds = ds[ds.target.isin([0, 1])]
    q = quotes.drop(columns="fight_id").merge(
        ds[["capture_id", "matchup_id", "event_id", "fight_id", "decision_issued_at_utc",
            "reference_quote_id", "paper_action"]],
        on=["capture_id", "matchup_id", "event_id"], validate="many_to_one")
    keys = ["quote_id", "capture_id", "matchup_id", "event_id", "book", "observed_at_utc", "source"]
    q = q.merge(metadata[keys + ["source_quote_age_seconds", "source_commence_time_utc"]],
                on=keys, validate="one_to_one")
    q = q[(q.observed_at_utc == q.decision_issued_at_utc)
          & q.source_quote_age_seconds.between(0, 1800)
          & (q.observed_at_utc < q.event_start_utc)
          & (q.observed_at_utc < q.source_commence_time_utc)]
    q = q.merge(fights, on=["event_id", "fight_id"], suffixes=("_book", ""), validate="many_to_one")
    direct = (q.fighter_id_book == q.fighter_id) & (q.opponent_id_book == q.opponent_id)
    reverse = (q.opponent_id_book == q.fighter_id) & (q.fighter_id_book == q.opponent_id)
    q["first"] = 1 / np.where(direct, q.fighter_implied_probability, q.opponent_implied_probability)
    q["second"] = 1 / np.where(direct, q.opponent_implied_probability, q.fighter_implied_probability)
    q = q[direct | reverse]
    q["reference"] = q.quote_id == q.reference_quote_id
    return q[q.groupby("fight_id").book.transform("nunique") >= 4]


def two_sides(q, fights):
    """Represent both offers at every book. Never use the target book as a peer."""
    q = q[["fight_id", "book", "first", "second"]].sort_values(["fight_id", "book"]).reset_index(drop=True)
    if q.duplicated(["fight_id", "book"]).any() or (q.groupby("fight_id").size() < 4).any():
        raise ValueError("Require four distinct books and one pair per book")
    fair = pd.DataFrame([probabilities(1/a, 1/b) for a, b in zip(q["first"], q.second)])
    groups = fair.groupby(q.fight_id)
    peer = (groups.transform("sum") - fair) / (groups.transform("size") - 1).to_numpy()[:, None]
    market = groups.proportional.transform("mean")
    rows = []
    for side, col in enumerate(["first", "second"]):
        x = q[["fight_id", "book"]].copy()
        x["side"] = side
        x["payout"] = q[col]
        x["market"] = 1-market if side else market
        x[METHODS] = 1-peer if side else peer
        rows.append(x)
    result = pd.concat(rows, ignore_index=True).merge(fights, on="fight_id", validate="many_to_one")
    result["won"] = (result.target != result.side).astype(int)
    result["profit"] = result.won * result.payout - 1
    return result


def adjusted(rows, test_rows=None):
    """Fit each year once. Use one observation per earlier bout, not per offer."""
    history = rows.drop_duplicates("fight_id")
    test_rows = rows if test_rows is None else test_rows
    output, fits = [], {}
    for year, test in test_rows.groupby(test_rows.date.str[:4]):
        train = history[history.date.str[:4] < year]
        if len(train) < 500:
            continue
        z = logit(train.market.to_numpy())
        y = train.won.to_numpy()
        def loss(scale):
            return (np.logaddexp(0, scale*z) - y*scale*z).sum() + 25*(scale-1)**2
        slope = minimize_scalar(loss, bounds=(.25, 3), method="bounded").x
        dog = np.minimum(train.market, 1-train.market)
        won = np.where(train.market < .5, train.won, 1-train.won)
        band = np.searchsorted(BANDS, dog)
        # Shrink each observed-minus-expected difference toward zero
        # with the equivalent of 50 fights paying exactly market expectations.
        shifts = np.bincount(band, weights=won-dog, minlength=4) / (
            50 + np.bincount(band, minlength=4))
        test = test.copy()
        p = test.proportional.to_numpy()
        test["slope"] = expit(slope*logit(p))
        gap = shifts[np.searchsorted(BANDS, np.minimum(p, 1-p))]
        test["band"] = np.clip(p + np.sign(.5-p)*gap, .001, .999)
        fits[year] = dict(training_fights=len(train), through=train.date.max(),
                          slope=slope, dog_adjustments=shifts.tolist())
        output.append(test)
    return pd.concat(output, ignore_index=True), fits


def pick(rows, method=None, threshold=.05):
    """At most one side at one sportsbook per fight, chosen without outcomes."""
    if method:
        rows = rows.assign(value=rows[method]*rows.payout-1)
        rows = rows[rows.value >= threshold]
    else:
        rows = rows.assign(value=rows.payout)
    return rows.sort_values(["value", "book", "side"], ascending=[False, True, True]).drop_duplicates("fight_id")


def stats(picks):
    if picks.empty:
        return {"bets": 0}
    if not picks.fight_id.is_unique:
        raise ValueError("Duplicate exposure in strategy")
    return dict(bets=len(picks), cards=picks.event_id.nunique(), wins=int(picks.won.sum()),
                expected_wins=picks.market.sum(), profit=picks.profit.sum(), roi=picks.profit.mean(),
                interval=interval(picks, picks.profit),
                roi_without_best_card=(picks.profit.sum()-picks.groupby("event_id").profit.sum().max())
                / (len(picks)-picks.event_id.value_counts()[picks.groupby("event_id").profit.sum().idxmax()])
                if picks.event_id.nunique() > 1 else None)


def fixed(rows):
    """Market-defined groups are shared by both sides for direct comparison."""
    dog = np.minimum(rows.market, 1-rows.market)
    groups = {"all": rows, "up_to_25": rows[dog <= .25],
              "15_to_25": rows[(dog > .15) & (dog <= .25)], "up_to_15": rows[dog <= .15]}
    reports = {}
    for name, frame in groups.items():
        favorite = frame[frame.market > .5]
        best = pick(favorite)
        median = favorite.groupby("fight_id").payout.median()
        typical = best.assign(profit=best.won*best.fight_id.map(median)-1)
        reports[name] = dict(favorite=stats(best), favorite_median=stats(typical),
                             underdog=stats(pick(frame[frame.market < .5])),
                             by_year={year: stats(g) for year, g in best.groupby(best.date.str[:4])})
    return reports


def strategies(rows, threshold=.05):
    result = {}
    for method in MODELS:
        chosen = pick(rows, method, threshold)
        fav = rows[rows.market > .5]
        result[method] = dict(both=stats(chosen), favorite_only=stats(pick(fav, method, threshold)),
                              underdog_only=stats(pick(rows[rows.market < .5], method, threshold)),
                              favorite_against_longshot=stats(pick(fav[fav.market >= .75], method, threshold)))
    return result


def opposite(rows, live):
    """Reverse only the actual locked picks, comparing the original book with shopping."""
    ref = live[live.reference & (live.paper_action != "pass")].copy()
    ref["chosen"] = np.where(ref.paper_action == "fighter", ref.fighter_id_book, ref.opponent_id_book)
    pairs = rows.merge(ref[["fight_id", "book", "chosen"]], on="fight_id",
                       suffixes=("", "_entry"), validate="many_to_one")
    same = pairs.book == pairs.book_entry
    selected = np.where(pairs.side == 0, pairs.fighter_id, pairs.opponent_id) == pairs.chosen
    return dict(original=stats(pairs[same & selected]), reverse_same_book=stats(pairs[same & ~selected]),
                reverse_best_book=stats(pick(pairs[~selected])))

def retrospective(raw, fights):
    """Quarantine undated legacy prices. Never use for training or primary returns."""
    q = raw[raw.source == "zewnetrzne"].copy()
    q["fight_id"] = q.fight_url.str.rstrip("/").str.split("/").str[-1]
    q = q.drop_duplicates("fight_id", keep=False).merge(fights, on="fight_id", validate="one_to_one")
    q = q[(q.date < "2021") & (q.event_date == q.date) & (q.odds_1 > 1) & (q.odds_2 > 1)]
    a, b = [q[k].str.rstrip("/").str.split("/").str[-1] for k in ("fighter_1_url", "fighter_2_url")]
    direct = (a == q.fighter_id) & (b == q.opponent_id)
    reverse = (b == q.fighter_id) & (a == q.opponent_id)
    q = q[direct | reverse].copy()
    q["market"] = q.odds_2 / (q.odds_1 + q.odds_2)
    q["won"] = (q.target == direct.loc[q.index].astype(int)).astype(int)
    q["book"] = "unknown"
    original = q.assign(payout=q.odds_1, side=0)
    other = q.assign(payout=q.odds_2, side=1, market=1-q.market, won=1-q.won)
    both = pd.concat([original, other], ignore_index=True)
    return fixed(both.assign(profit=both.payout*both.won-1))


def study(rows):
    test, fits = adjusted(rows)
    return dict(fights=rows.fight_id.nunique(), offers=len(rows), fits=fits,
                all_dates=fixed(rows), later=fixed(test), methods=strategies(test),
                break_even=strategies(test, 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=BFO)
    parser.add_argument("--extra", type=Path, default=EXTRA)
    parser.add_argument("--daily", type=Path, default=DAILY)
    parser.add_argument("--out", type=Path, default=ROOT/"artifacts/two_sided")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = DATA/"processed/ufc_fights_point_in_time.csv"
    fights = pd.read_csv(path, usecols=["fight_id","date","event_id","target","fighter_id","opponent_id",
                                         "fighter","opponent"])
    if not fights.fight_id.is_unique:
        raise ValueError("Duplicate results")
    old, extra, public = [pd.read_csv(file, low_memory=False) for file in
                           [args.archive, args.extra, args.daily]]
    ledgers = [DATA/"market"/(name+".jsonl") for name in
               ["paper_decisions","paper_settlements","quote_snapshots","quote_source_metadata"]]
    live = live_quotes(*(pd.read_json(file, lines=True, convert_dates=False) for file in ledgers), fights)
    files = [path, args.archive, args.extra, args.daily, *ledgers]
    report = {"inputs": {"/".join(p.parts[-3:]): sha256(p.read_bytes()).hexdigest() for p in files}}
    for hours in (24, 72):
        original = clean(archived(old, fights, f"safe_t{hours}"), fights, 24)
        refreshed = clean(daily(public, fights, hours), fights, 24)
        supplemental = clean(archived(extra, fights, f"safe_t{hours}"), fights, 24)
        unique = refreshed[~refreshed.fight_id.isin(original.fight_id)]
        new = supplemental[~supplemental.fight_id.isin(set(original.fight_id) | set(unique.fight_id))]
        combined = pd.concat([original, unique, new], ignore_index=True)
        rows = two_sides(combined, fights)
        section = study(rows)
        section["supplemental"] = new.fight_id.nunique()
        report[f"hours_{hours}"] = section
        if hours == 24:
            earlier = rows
            trained, _ = adjusted(rows)
            trained.to_csv(args.out/"test_offers.csv", index=False)
            section["without_live_overlap"] = fixed(trained[~trained.fight_id.isin(live.fight_id)])
            section["per_book"] = {book: stats(g) for book, g in
                                   trained[trained.market >= .75].groupby("book")}
            actual, _ = adjusted(rows, two_sides(live, fights))
            report["live"] = dict(fights=actual.fight_id.nunique(), offers=len(actual),
                                  overlap=actual[actual.fight_id.isin(rows.fight_id)].fight_id.nunique(),
                                  fixed=fixed(actual), methods=strategies(actual),
                                  break_even=strategies(actual, 0), opposite=opposite(actual, live))
        else:
            # Same fights, favorite and books at both cutoffs.
            keys = ["fight_id", "book", "side"]
            matched = earlier.merge(rows[keys+["payout","market"]], on=keys, suffixes=("", "_72"),
                                    validate="one_to_one")
            matched = matched[matched.groupby("fight_id").book.transform("nunique") >= 4]
            target = matched[matched.market_72 >= .75]
            late = pick(target)
            early = pick(target.assign(payout=target.payout_72, profit=target.payout_72*target.won-1))
            report["same_books_and_fights"] = dict(early=stats(early), late=stats(late))
    report["undated_pre_2021_only"] = retrospective(public, fights)
    (args.out/"results.json").write_text(json.dumps(report, indent=2, allow_nan=False,
        default=lambda v: v.item())+"\n", encoding="utf-8")
    print("Compared", report["hours_24"]["offers"], "offers for", report["hours_24"]["fights"], "fights.")


if __name__ == "__main__":
    main()
