"""Prospective, fixed-offer comparison of moneyline margin calculations."""
from collections import Counter, defaultdict
from math import isclose, log
from statistics import mean

from market_capture_windows import WINDOWS, quote_rejection, utc, window_for
from ._common import implied_probability

START = "2026-12-15T00:00:00Z"
METHODS = ("proportional", "additive", "power")
SIDES = ("fighter", "opponent")


def probabilities(a, b):
    """Given two break-even probabilities, remove the margin three ways."""
    if not (0 < a < 1 and 0 < b < 1):
        raise ValueError("Invalid break-even probabilities")
    low, high = 0.0, 1.0
    while a**high + b**high > 1:
        high *= 2
    for _ in range(55):
        mid = (low + high) / 2
        if a**mid + b**mid > 1:
            low = mid
        else:
            high = mid
    return dict(proportional=a / (a + b), additive=(1 + a - b) / 2, power=a**high)


def lines(q, d):
    if q["fighter_id"] == d["fighter_id"]:
        return q["fighter_moneyline"], q["opponent_moneyline"]
    return q["opponent_moneyline"], q["fighter_moneyline"]


def consensus(peers, d):
    estimates = [probabilities(*map(implied_probability, lines(q, d))) for q in peers]
    return {name: mean(p[name] for p in estimates) for name in METHODS}


def returns(p, prices):
    return {side: prob * (1 / implied_probability(price)) - 1
            for side, prob, price in zip(SIDES, (p, 1 - p), prices)}


def peers_for(ref, quotes):
    peers = {}
    for q in quotes:
        if (q["capture_id"] != ref["capture_id"]
                or q["observed_at_utc"] != ref["observed_at_utc"]):
            continue
        book = q["book"].casefold()
        if book == ref["book"].casefold():
            continue
        if book in peers:
            raise ValueError("Duplicate book in moneyline comparison")
        peers[book] = q
    return list(peers.values())


def freeze(d, quotes, sources):
    issued = utc(d["decision_issued_at_utc"])
    if window_for((utc(d["event_start_utc"]) - issued).total_seconds()) != "t24":
        raise ValueError("Unexpected moneyline entry window")
    # Mirror the original policy's allowance for provider clock skew at entry.
    fresh = []
    for q in quotes:
        if q["capture_id"] != d["capture_id"] or utc(q["observed_at_utc"]) != issued:
            continue
        source = sources.get(q["quote_id"])
        if source is None:
            continue
        if any(source[k] != q[k] for k in ("book", "source", "event_id", "matchup_id",
                                            "capture_id", "observed_at_utc")):
            raise ValueError("Mismatched entry quote metadata")
        if -300 <= source["source_quote_age_seconds"] <= 1800:
            fresh.append(q)
    ref = next((q for q in fresh if q["quote_id"] == d["reference_quote_id"]), None)
    if ref is None:
        raise ValueError("Missing original moneyline offer")
    peers = peers_for(ref, fresh)
    if len(peers) < 3:
        raise ValueError("Insufficient entry peers")
    fair = consensus(peers, d)
    prices = lines(ref, d)
    if (not isclose(fair["proportional"], d["market_probability"], abs_tol=1e-12, rel_tol=0)
            or prices != tuple(d[s + "_reference_moneyline"] for s in SIDES)):
        raise ValueError("Moneyline comparison does not match frozen inputs")
    methods = {}
    for name, p in fair.items():
        ev = returns(p, prices)
        best = max(ev, key=ev.get)
        action = best if ev[best] >= 0.05 and ev["fighter"] != ev["opponent"] else "pass"
        methods[name] = dict(fighter_probability=round(p, 12),
                             expected_returns={s: round(v, 12) for s, v in ev.items()}, action=action)
    if methods["proportional"]["action"] != d["paper_action"]:
        raise ValueError("Original moneyline decision did not reproduce")
    return dict(decision_id=d["decision_id"], matchup_id=d["matchup_id"], event_id=d["event_id"],
                issued_at=d["decision_issued_at_utc"], start=d["event_start_utc"],
                fighters=[d[s + "_id"] for s in SIDES], book=ref["book"], prices=list(prices),
                reference_quote_id=ref["quote_id"], peer_ids=sorted(q["quote_id"] for q in peers),
                methods=methods)


def final_reference(entry, d, quotes, sources, now):
    start = utc(entry["start"])
    if now < start:
        return {"status": "pending"}
    valid = [q for q in quotes if quote_rejection(q, sources.get(q["quote_id"]), now) is None
             and utc(q["observed_at_utc"]) > utc(entry["issued_at"])
             # Follow the start known at capture, retaining the original
             # pre-card safety cutoff even if the feed moves the card later.
             and (start - utc(q["observed_at_utc"])).total_seconds() >= WINDOWS["final"][0]
             and window_for((utc(q["event_start_utc"]) - utc(q["observed_at_utc"])).total_seconds()) == "final"]
    same = [q for q in valid if q["book"].casefold() == entry["book"].casefold()]
    if not same:
        return {"status": "missing_same_book"}
    ref = max(same, key=lambda q: (utc(q["observed_at_utc"]), q["quote_id"]))
    peers = peers_for(ref, valid)
    movements = {s: implied_probability(end) - implied_probability(initial)
                 for s, initial, end in zip(SIDES, entry["prices"], lines(ref, d))}
    result = dict(status="insufficient_peers", quote_id=ref["quote_id"],
                  reference_start=ref["event_start_utc"],
                  observed_at=ref["observed_at_utc"], prices=list(lines(ref, d)),
                  movement=movements, peer_ids=sorted(q["quote_id"] for q in peers))
    if len(peers) >= 3:
        fair = consensus(peers, d)
        result.update(status="available", fighter_probabilities=fair,
                      returns_at_entry={n: returns(p, entry["prices"]) for n, p in fair.items()})
    return result


def average(values):
    return mean(values) if values else None


def summarize(rows, name, selection):
    bets, movements, fair, profit, losses = [], [], [], [], []
    coverage = Counter()
    cards = defaultdict(list)
    for row in rows:
        entry, final, target = row["entry"], row["final"], row["target"]
        estimate = entry["methods"][name]
        if target is not None:
            p = estimate["fighter_probability"]
            losses.append(-log(p if target else 1-p))
        side = entry["methods"][selection]["action"]
        if side == "pass":
            continue
        bets.append(estimate["expected_returns"][side])
        coverage[final["status"]] += 1
        if "movement" in final:
            movement = final["movement"][side]
            movements.append(movement)
            cards[entry["event_id"]].append(movement)
        if final["status"] == "available":
            fair.append(final["returns_at_entry"][name][side])
        if target is not None:
            line = entry["prices"][SIDES.index(side)]
            profit.append(1/implied_probability(line)-1 if target == int(side == "fighter") else -1)
    return dict(picks=len(bets), final_coverage=dict(coverage), mean_entry_return=average(bets),
                same_book_count=len(movements), better_prices=sum(v > 0 for v in movements),
                unchanged_prices=sum(v == 0 for v in movements), mean_probability_move=average(movements),
                comparable_cards=len(cards), cards_with_positive_mean_move=sum(mean(v)>0 for v in cards.values()),
                final_consensus_count=len(fair), mean_final_fair_return=average(fair),
                settled_bets=len(profit), profit_units=sum(profit), roi=average(profit),
                scored_fights=len(losses), all_fight_log_loss=average(losses))


def track(decisions, settlements, quotes, metadata, now, previous=None):
    sources = {m["quote_id"]: m for m in metadata}
    by_match = defaultdict(list)
    for q in quotes:
        by_match[q["event_id"], q["matchup_id"]].append(q)
    outcomes = {s["decision_id"]: s for s in settlements if utc(s["settled_at_utc"]) <= now}
    prior = {r["entry"]["decision_id"]: r["entry"] for r in (previous or {}).get("records", [])}
    rows, missed = [], []
    for d in sorted(decisions, key=lambda x: (x["decision_issued_at_utc"], x["decision_id"])):
        if not utc(START) <= utc(d["decision_issued_at_utc"]) <= now:
            continue
        # Never count a reconstruction first seen after the card as prospective.
        if d["decision_id"] not in prior and now >= utc(d["event_start_utc"]):
            missed.append(d["decision_id"])
            continue
        match = [q for q in by_match[d["event_id"], d["matchup_id"]]
                 if {q["fighter_id"], q["opponent_id"]} == {d["fighter_id"], d["opponent_id"]}]
        entry = freeze(d, match, sources)
        frozen = prior.pop(d["decision_id"], None)
        recorded = frozen["recorded_at"] if frozen else now.isoformat()
        if not utc(entry["issued_at"]) <= utc(recorded) <= now or utc(recorded) >= utc(entry["start"]):
            raise ValueError("Invalid margin recording time")
        entry["recorded_at"] = recorded
        if frozen is not None and frozen != entry:
            raise ValueError("Previously recorded margin estimate changed")
        final = final_reference(entry, d, match, sources, now)
        result = outcomes.get(d["decision_id"], {}) if now >= utc(entry["start"]) else {}
        rows.append(dict(entry=entry, final=final, target=result.get("target"),
                         settlement_id=result.get("settlement_id")))
    if prior:
        raise ValueError("Previously recorded margin decision disappeared")
    return dict(version=1, start_utc=START, paper_only=True, execution_enabled=False,
                benchmark="Last fresh same-book price 15–90 minutes before the card start recorded at capture, at least 15 minutes before the original start. Positive movement means a better entry price.",
                threshold=0.05, decisions=len(rows), missed_before_start=missed,
                final_coverage=dict(Counter(r["final"]["status"] for r in rows)),
                original_picks={n: summarize(rows, n, "proportional") for n in METHODS},
                method_picks={n: summarize(rows, n, n) for n in METHODS}, records=rows)
