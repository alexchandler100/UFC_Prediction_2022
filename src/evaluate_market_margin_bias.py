"""Research only. Compare sportsbook margins on matched, pre-fight, two-sided offers."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from market_tracker.margin_tracking import probabilities

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src/content/data"
BFO = Path.home() / ".ufc-data-lab/historical-odds/bestfightodds/exports/horizon_quotes.csv"
DAILY = ROOT / "artifacts/free_data_audit/odds_refresh_dec14.zip"
METHODS = ["proportional", "additive", "power"]
KEYS = ["fight_id", "book", "first", "second", "observed", "cutoff"]


def normalize(name):
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return re.sub("[^a-z]", "", text.lower())


def history(frame):
    # Count earlier scored UFC appearances only, excluding the entire current day.
    sides = pd.concat([frame[["date", s]].rename(columns={s: "id"})
                       for s in ["fighter_id", "opponent_id"]])
    counts = sides.groupby(["id", "date"]).size()
    previous = counts.groupby(level=0).cumsum() - counts
    return np.minimum(*[previous.reindex(pd.MultiIndex.from_arrays([frame[s], frame.date])).values
                        for s in ["fighter_id", "opponent_id"]])


def archived(q, fights, horizon):
    q = q[(q.book_kind == "book") & (q.horizon == horizon)].copy()
    q = q[q.groupby("ufc_fight_id").source_matchup_id.transform("nunique") == 1]
    q = q.merge(fights, left_on="ufc_fight_id", right_on="fight_id", validate="many_to_one")
    direct = (q.ufc_fighter_1_id == q.fighter_id) & (q.ufc_fighter_2_id == q.opponent_id)
    reverse = (q.ufc_fighter_2_id == q.fighter_id) & (q.ufc_fighter_1_id == q.opponent_id)
    q["first"] = np.where(direct, q.fighter_1_decimal_odds, q.fighter_2_decimal_odds)
    q["second"] = np.where(direct, q.fighter_2_decimal_odds, q.fighter_1_decimal_odds)
    q = q[(direct | reverse) & (q.ufc_event_id == q.event_id)]
    return q.rename(columns={"book_name": "book", "observed_at_utc": "observed",
                             "cutoff_utc": "cutoff"})[KEYS]


def daily(raw, fights, hours):
    # Many rows have no IDs. Accept only unique exact normalized pairs within
    # one calendar day and reject any supplied IDs contradicting the match.
    names = defaultdict(list)
    for f in fights.itertuples():
        a, b = normalize(f.fighter), normalize(f.opponent)
        if not a or not b or a == b:
            continue
        for offset in (-1, 0, 1):
            day = (pd.Timestamp(f.date) + pd.Timedelta(days=offset)).date().isoformat()
            names[day, a, b].append((f, False))
            names[day, b, a].append((f, True))
    rows = []
    for r in raw[raw.region == "us"].itertuples():
        match = names.get((r.event_date, normalize(r.fighter_1), normalize(r.fighter_2)), [])
        if len(match) != 1:
            continue
        f, rev = match[0]
        ids = (f.fighter_id, f.opponent_id)[::(-1 if rev else 1)]
        if any(pd.notna(url) and str(url).rstrip("/").split("/")[-1] != expected
               for url, expected in zip((r.fight_url, r.fighter_1_url, r.fighter_2_url),
                                        (f.fight_id, *ids))):
            continue
        first, second = (r.odds_2, r.odds_1) if rev else (r.odds_1, r.odds_2)
        rows.append((f.fight_id, r.source, first, second, r.adding_date, f.date))
    q = pd.DataFrame(rows, columns=KEYS)
    q["cutoff"] = pd.to_datetime(q.cutoff, utc=True) - pd.Timedelta(hours=hours)
    return q


def clean(q, fights, max_age):
    q = q.copy()
    for field in ("observed", "cutoff"):
        q[field] = pd.to_datetime(q[field], utc=True, format="mixed")
    start = pd.to_datetime(q.fight_id.map(fights.set_index("fight_id").date), utc=True)
    age = (q.cutoff - q.observed).dt.total_seconds() / 3600
    q = q[age.between(0, max_age) & (q.observed < start) & (q.cutoff <= start)
          & q["first"].between(1.001, 101) & q.second.between(1.001, 101)].copy()
    q["age"] = age.loc[q.index]
    pair = ["fight_id", "book"]
    q = q[q.observed == q.groupby(pair)["observed"].transform("max")].drop_duplicates()
    q = q[~q.duplicated(pair, keep=False)]
    return q[q.groupby("fight_id").book.transform("size") >= 4]


def choose(group):
    # Exactly one offer per fight. The reference book never prices itself.
    group = group.sort_values("book")
    lines = group[["first", "second"]].to_numpy(float)
    prices = np.array([list(probabilities(1/a, 1/b).values()) for a, b in lines])
    peers = (prices.sum(axis=0) - prices) / (len(prices) - 1)
    ev = np.column_stack((peers[:, 0], 1-peers[:, 0])) * lines - 1
    i, side = np.unravel_index(ev.argmax(), ev.shape)
    selected = 1-peers[i] if side else peers[i]
    other = np.delete(prices[:, 0], i)
    return dict(fight_id=group.fight_id.iloc[0], book=group.book.iloc[i], side=int(side),
                market_first=prices[:, 0].mean(), market_additive=prices[:, 1].mean(),
                market_power=prices[:, 2].mean(),
                payout=lines[i, side], spread=np.ptp(other), age=group.age.iloc[i],
                margin=np.delete((1/lines).sum(axis=1)-1, i).mean(),
                **dict(zip(METHODS, selected)))


def offers(q, fights):
    frame = pd.DataFrame([choose(group) for _, group in q.groupby("fight_id")])
    frame = frame.merge(fights, on="fight_id", validate="one_to_one")
    frame["won"] = (frame.target != frame.side).astype(int)
    return frame.sort_values(["date", "fight_id"]).reset_index(drop=True)

def fit(train, test, context):
    # Offset logistic regression. Zero coefficients reproduce proportional pricing.
    # Penalties are fixed in advance. Each feature is scaled to a typical range.
    def design(frame):
        z = logit(frame.proportional.to_numpy())
        cols = [z]
        if context:
            cols += [np.ones(len(frame)), z*(frame.margin-.05)/.05,
                     frame.spread/.05, (frame.experience < 3), frame.age/24]
            cols += [(frame.book == book) for book in sorted(train.book.unique())]
        return np.column_stack(cols)
    x = design(train)
    y = train.won.to_numpy()
    def objective(beta):
        z = x[:, 0] + x @ beta
        return (np.logaddexp(0, z).sum() - y @ z + 25 * (beta @ beta),
                x.T @ (expit(z) - y) + 50 * beta)
    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(result.message)
    features = design(test)
    return expit(features[:, 0] + features @ result.x)


def forward(frame):
    parts = []
    years = frame.date.str[:4].astype(int)
    for year in sorted(years.unique()):
        train, test = frame[years < year], frame[years == year].copy()
        if len(train) < 500:
            continue
        for name in ("slope", "context"):
            test[name] = fit(train, test, name == "context")
        parts.append(test)
    return pd.concat(parts, ignore_index=True)


def interval(frame, values):
    # Resample whole cards to keep correlated observations together.
    if frame.event_id.nunique() < 2 or np.ptp(values) == 0:
        return None
    groups = frame.assign(value=np.asarray(values)).groupby("event_id").value.agg(["sum", "size"])
    ids = np.random.default_rng(20261214).integers(len(groups), size=(4000, len(groups)))
    avg = groups["sum"].values[ids].sum(1) / groups["size"].values[ids].sum(1)
    return np.quantile(avg, [.025, .975]).round(6).tolist()


def loss(frame, method):
    p = frame[method]
    return -np.log(np.where(frame.won, p, 1-p))


def group_stats(frame):
    if frame.empty:
        return {"fights": 0}
    return dict(fights=len(frame), cards=frame.event_id.nunique(), wins=int(frame.won.sum()),
                observed=frame.won.mean(), win_rate_interval=interval(frame, frame.won),
                predicted={n: frame[n].mean() for n in METHODS + ["slope", "context"] if n in frame},
                gap_interval=interval(frame, frame.won-frame.proportional))


def compare(frame):
    result = {}
    base = loss(frame, "proportional")
    for n in METHODS + ["slope", "context"]:
        if n not in frame:
            continue
        ll = loss(frame, n)
        bets = frame[frame[n]*frame.payout >= 1.05]
        profit = bets.payout*bets.won - 1
        result[n] = dict(log_loss=ll.mean(), difference_interval=interval(frame, ll-base),
                         brier=((frame[n]-frame.won)**2).mean(),
                         bets=len(bets), wins=int(bets.won.sum()), cards=bets.event_id.nunique(),
                         roi=profit.mean() if len(bets) else None, roi_interval=interval(bets, profit),
                         roi_without_largest_payout=(profit.sum()-profit.max())/(len(bets)-1)
                         if len(bets)>1 and profit.max()>0 else None)
    return result


def breakdown(frame):
    return {str(k): group_stats(g) for k, g in frame.groupby("book")}


def market_bands(frame):
    # Count each underdog once, regardless of which side had the best offer.
    dog = np.minimum(frame.market_first, 1-frame.market_first)
    wins = np.where(frame.market_first < .5, frame.target, 1-frame.target)
    result = {}
    for lo, hi in [(0,.15), (.15,.25), (.25,.35), (.35,.5), (0,.25)]:
        subset = frame.assign(dog=dog, win=wins)[(dog > lo) & (dog <= hi)]
        if not subset.empty:
            result[f"{lo}-{hi}"] = dict(fights=len(subset), wins=int(subset.win.sum()),
                market=subset.dog.mean(), observed=subset.win.mean(),
                gap_interval=interval(subset, subset.win-subset.dog))
            if "market_additive" in subset and subset.market_additive.notna().all():
                for name in ["additive", "power"]:
                    p = subset["market_"+name]
                    result[f"{lo}-{hi}"][name] = np.where(subset.market_first < .5, p, 1-p).mean()
    return result


def secondary_markets(legacy, settlements, decisions, quotes, fights, primary):
    """Earlier Git snapshots and actual live decision captures have different clocks.

    Use them only for a separate probability check, never for fitting or bet returns.
    """
    live = decisions.drop(columns="fight_id").merge(
        settlements[["decision_id", "fight_id", "target"]], validate="one_to_one",
        on="decision_id")
    live = live[live.target.isin([0, 1])]
    snapshot = quotes.merge(live[["capture_id", "matchup_id", "decision_issued_at_utc"]],
                            on=["capture_id", "matchup_id"], validate="many_to_one")
    snapshot = snapshot[snapshot.observed_at_utc == snapshot.decision_issued_at_utc]
    prices = snapshot.groupby(["capture_id", "matchup_id", "fighter_id"], as_index=False).agg(
        market_probability=("no_vig_fighter_probability", "mean"), books=("book", "nunique"))
    live = live.merge(prices[prices.books >= 4], on=["capture_id", "matchup_id", "fighter_id"],
                      suffixes=("_excluded_book", ""), validate="one_to_one")
    historical = legacy[(legacy.market_book_count >= 4) &
                        (legacy.market_as_of_utc.str[:10] < legacy.event_date)]
    seen = set(primary.fight_id)
    frames = [primary]
    result = {}
    for label, rows in [("live", live), ("legacy", historical)]:
        joined = rows[["fight_id", "fighter_id", "opponent_id", "market_probability"]].merge(
            fights, on="fight_id", suffixes=("_source", ""), validate="one_to_one")
        direct = (joined.fighter_id == joined.fighter_id_source) & (joined.opponent_id == joined.opponent_id_source)
        reverse = (joined.opponent_id == joined.fighter_id_source) & (joined.fighter_id == joined.opponent_id_source)
        joined["market_first"] = np.where(direct, joined.market_probability, 1-joined.market_probability)
        new = joined[(direct | reverse) & ~joined.fight_id.isin(seen)]
        seen.update(new.fight_id)
        frames.append(new)
        result[label] = dict(additional=len(new), bands=market_bands(new))
    result.update(unique=len(seen), bands=market_bands(pd.concat(frames, ignore_index=True)))
    return result


def report(frame):
    # A band describes the selected side, not a guaranteed bet.
    bands = pd.cut(frame.proportional, [0,.1,.15,.2,.25,.35,.5,1], include_lowest=True)
    dogs = frame[frame.proportional <= .25]
    bets = frame[frame.proportional*frame.payout >= 1.05]
    return dict(fights=len(frame), cards=frame.event_id.nunique(),
                dates=[frame.date.min(), frame.date.max()], methods=compare(frame),
                probability_bands={str(k): group_stats(g) for k, g in frame.groupby(bands, observed=True)},
                longshots=group_stats(dogs), by_longshot_book=breakdown(dogs),
                longshot_subgroups={k: group_stats(g) for k, g in {
                    "low_experience": dogs[dogs.experience < 3],
                    "experienced": dogs[dogs.experience >= 3],
                    "spread_below_2pp": dogs[dogs.spread < .02],
                    "spread_at_least_2pp": dogs[dogs.spread >= .02]}.items()},
                original_selections=group_stats(bets), by_selected_book=breakdown(bets),
                years={year: dict(fights=len(g), longshots=group_stats(g[g.proportional <= .25]),
                                  methods=compare(g)) for year, g in frame.groupby(frame.date.str[:4])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=BFO)
    parser.add_argument("--daily", type=Path, default=DAILY)
    parser.add_argument("--extra", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT/"artifacts/margin_study")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = DATA/"processed/ufc_fights_point_in_time.csv"
    fights = pd.read_csv(path, usecols=["fight_id","date","event_id","target","fighter_id",
                                         "opponent_id","fighter","opponent"])
    fights["experience"] = history(fights)
    locked = DATA/"market/paper_settlements.jsonl"
    settlements = pd.read_json(locked, lines=True, convert_dates=False)
    prior = set(settlements.fight_id)
    legacy = DATA/"market_history_backfill/current_model_market_replay.csv"
    decisions = DATA/"market/paper_decisions.jsonl"
    quotes = DATA/"market/quote_snapshots.jsonl"
    files = [path, args.archive, args.daily, locked, legacy, decisions, quotes]
    old = pd.read_csv(args.archive, low_memory=False)
    extra = pd.DataFrame()
    if args.extra:
        files.append(args.extra)
        extra = pd.read_csv(args.extra, low_memory=False)
    public = pd.read_csv(args.daily, low_memory=False)
    output = {"input_sha256": {"/".join(p.parts[-3:]): sha256(p.read_bytes()).hexdigest() for p in files}}
    for hours, age in [(24, 24), (72, 24), (24, 168)]:
        def select(raw):
            return clean(archived(raw, fights, f"safe_t{hours}"), fights, age)
        original = select(old)
        archive = select(pd.concat([old, extra], ignore_index=True)) if len(extra) else original
        refreshed = clean(daily(public, fights, hours), fights, age)
        unique = refreshed[~refreshed.fight_id.isin(original.fight_id)]
        supplemental = archive[~archive.fight_id.isin(set(original.fight_id) | set(unique.fight_id))]
        combined = pd.concat([original, unique, supplemental], ignore_index=True)
        sample = offers(combined, fights)
        test = forward(sample)
        key = f"hours_{hours}_max_age_{age}"
        output[key] = dict(archive=original.fight_id.nunique(), extended=archive.fight_id.nunique(),
                           daily=refreshed.fight_id.nunique(), daily_added=unique.fight_id.nunique(),
                           total=len(sample), all_longshots=group_stats(sample[sample.proportional <= .25]),
                           extra_added=supplemental.fight_id.nunique(),
                           market_bands=market_bands(sample), later=report(test))
        print(key, {k:v for k,v in output[key].items() if not isinstance(v,dict)}, len(test))
        if hours == age == 24:
            distinct = test[~test.fight_id.isin(prior)]
            output["additional_probability_check"] = secondary_markets(
                pd.read_csv(legacy), settlements, pd.read_json(decisions, lines=True, convert_dates=False),
                pd.read_json(quotes, lines=True, convert_dates=False), fights, sample)
            output["excluding_prior_fights"] = dict(fights=len(distinct),
                methods=compare(distinct), longshots=group_stats(distinct[distinct.proportional <= .25]))
            output["all_archive_methods"] = compare(sample)
            output["all_book_coverage"] = combined.book.value_counts().to_dict()
            sample.to_csv(args.out/"offers.csv", index=False)
            test.to_csv(args.out/"forward.csv", index=False)
            # Evaluate all daily offers separately, even those already covered.
            # No same-year training and no addition to the pooled sample.
            independent = offers(refreshed, fights)
            for year, g in independent.groupby(independent.date.str[:4]):
                train = sample[sample.date.str[:4] < year]
                for name in ("slope", "context"):
                    independent.loc[g.index, name] = fit(train, g, name == "context")
            output["daily_only"] = report(independent)
    (args.out/"results.json").write_text(json.dumps(output, indent=2, allow_nan=False,
        default=lambda v: v.item())+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
