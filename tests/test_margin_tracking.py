import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from market_tracker.margin_tracking import METHODS, probabilities, track, utc

ISSUED = "2027-01-15T20:00:00Z"
START = "2027-01-16T20:00:00Z"
FINAL = "2027-01-16T19:00:00Z"
AFTER = "2027-01-17T20:00:00Z"


class MarginTest(unittest.TestCase):
    def setUp(self):
        self.d = dict(decision_id="pick", matchup_id="m", event_id="e",
                      fighter_id="a", opponent_id="b", event_start_utc=START,
                      decision_issued_at_utc=ISSUED, reference_quote_id="entryA",
                      capture_id="entry", paper_action="fighter",
                      fighter_reference_moneyline=450, opponent_reference_moneyline=-600,
                      market_probability=.2/(.2 + 5/6))
        self.quotes, self.sources = [], []
        for capture, time in (("entry", ISSUED), ("late", FINAL)):
            for book in "ABCD":
                late = time == FINAL
                prices = (450, -600) if book == "A" and not late else (400, -500)
                if late:
                    prices = prices[::-1]
                q = dict(quote_id=capture + book, capture_id=capture, book=book,
                         matchup_id="m", event_id="e", observed_at_utc=time,
                         source="fixture", event_start_utc=START, timing_precision="timestamp",
                         fighter_id="b" if late else "a", opponent_id="a" if late else "b",
                         fighter_moneyline=prices[0], opponent_moneyline=prices[1])
                self.quotes.append(q)
                self.sources.append(dict(q, source_quote_age_seconds=0,
                                         source_quote_updated_at_utc=time, source_commence_time_utc=START))
        self.results = [dict(decision_id="pick", target=1, settled_at_utc=AFTER, settlement_id="s")]

    def report(self, now=ISSUED, prior=None):
        return track([self.d], self.results, self.quotes, self.sources, utc(now), prior)

    def test_freezes_only_pre_card_estimates_and_settles_once(self):
        first = self.report()
        self.assertEqual(first["original_picks"]["power"]["settled_bets"], 0)
        self.assertEqual(first["final_coverage"], {"pending": 1})
        self.assertEqual(first["method_picks"]["power"]["picks"], 0)
        self.assertEqual(first["method_picks"]["additive"]["picks"], 0)
        self.assertEqual(first["method_picks"]["proportional"]["picks"], 1)
        done = self.report(AFTER, first)
        self.assertEqual(first["records"][0]["entry"], done["records"][0]["entry"])
        self.assertEqual(done, self.report(AFTER, done))
        for n in METHODS:
            summary = done["original_picks"][n]
            self.assertEqual(summary["better_prices"], 1)
            self.assertEqual(summary["final_consensus_count"], 1)
            self.assertEqual(summary["profit_units"], 4.5)
            self.assertAlmostEqual(summary["mean_entry_return"], summary["mean_final_fair_return"])
        self.assertEqual(self.report(AFTER)["missed_before_start"], ["pick"])
        self.d["decision_issued_at_utc"] = "2026-11-14T12:00:00Z"
        self.assertEqual(self.report()["decisions"], 0)

    def test_final_uses_updated_start_without_crossing_original_cutoff(self):
        first = self.report()
        for q, source in zip(self.quotes[4:], self.sources[4:]):
            q["event_start_utc"] = "2027-01-16T18:45:00Z"
            q["observed_at_utc"] = source["observed_at_utc"] = "2027-01-16T17:37:00Z"
            source["source_quote_updated_at_utc"] = q["observed_at_utc"]
        final = self.report(AFTER, first)["records"][0]["final"]
        self.assertEqual(final["status"], "available")
        self.assertEqual(final["reference_start"], "2027-01-16T18:45:00Z")
        for q, source in zip(self.quotes[4:], self.sources[4:]):
            q["event_start_utc"] = "2027-01-16T21:00:00Z"
            q["observed_at_utc"] = source["observed_at_utc"] = "2027-01-16T19:50:00Z"
            source["source_quote_updated_at_utc"] = q["observed_at_utc"]
        self.assertEqual(self.report(AFTER, first)["final_coverage"], {"missing_same_book": 1})

    def test_missing_or_stale_prices_are_never_ties(self):
        first = self.report()
        self.sources[-1]["source_quote_updated_at_utc"] = ISSUED
        summary = self.report(AFTER, first)["method_picks"]["proportional"]
        self.assertEqual(summary["same_book_count"], 1)
        self.assertIsNone(summary["mean_final_fair_return"])
        self.sources[4]["source_quote_updated_at_utc"] = ISSUED
        summary = self.report(AFTER, first)["method_picks"]["proportional"]
        self.assertEqual(summary["same_book_count"], 0)
        self.assertIsNone(summary["mean_probability_move"])

    def test_passes_and_voids(self):
        self.d.update(fighter_reference_moneyline=400, paper_action="pass")
        self.quotes[0]["fighter_moneyline"] = 400
        first = self.report()
        self.results[0]["target"] = None
        done = self.report(AFTER, first)
        self.assertEqual(done["decisions"], 1)
        self.assertEqual(done["original_picks"]["power"]["scored_fights"], 0)
        self.assertIsNone(done["method_picks"]["proportional"]["roi"])

    def test_frozen_inputs_and_power_symmetry(self):
        first = self.report()
        first["records"][0]["entry"]["methods"]["power"]["action"] = "fighter"
        with self.assertRaisesRegex(ValueError, "estimate changed"):
            self.report(AFTER, first)
        for n in METHODS:
            self.assertAlmostEqual(probabilities(.8, .25)[n] + probabilities(.25, .8)[n], 1)
