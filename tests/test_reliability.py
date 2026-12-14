import sys
import json
import math
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import requests
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from odds_getter import OddsGetter
from data_handler import DataHandler
from data_handler.data_handler import validate_scraped_event_integrity
from fight_predictor import (
    BayesianLogisticChallenger,
    FightPredictor,
    LogitNormalPrediction,
    PointInTimeDatasetBuilder,
    TemporalFightPredictor,
)
from fight_predictor.point_in_time import (
    ELO_K_FACTORS,
    ELO_NAMES,
    FightRecord,
    REGULARIZATION_C_GRID,
    _metrics,
    training_fingerprint,
)
import fight_stat_helpers
from fight_stat_helpers import (
    calculate_total_fight_time,
    count_losses_losses_before_fight,
    count_wins_wins_before_fight,
    extract_time_format,
    get_kelly_bet_from_ev_and_dk_odds,
)
from ufcstats_client import (
    RequestTimeout,
    UFCStatsClient,
    UFCStatsError,
    UFCStatsEventNotComplete,
)
from validate_data import (
    _records_match_with_float_tolerance,
    _report_metrics_match,
    _paper_decision_reproduces,
    validate_point_in_time,
    validate_raw_fights,
)


def make_response(body: str, url: str = "http://ufcstats.test/events", status: int = 200):
    response = requests.Response()
    response.status_code = status
    response.url = url
    response.encoding = "utf-8"
    response._content = body.encode("utf-8")
    return response


class FakeSession:
    def __init__(self, get_responses):
        self.headers = {}
        self.get_responses = list(get_responses)
        self.post_calls = []

    def mount(self, *_args, **_kwargs):
        return None

    def get(self, _url, **_kwargs):
        return self.get_responses.pop(0)

    def post(self, url, **kwargs):
        self.post_calls.append((url, kwargs))
        return make_response("", url=url, status=204)


@dataclass(frozen=True)
class FloatReproductionFixture:
    decision_id: str
    probability: float
    selection: str


class CrossPlatformReproductionTests(unittest.TestCase):
    def test_paper_replay_keeps_input_identity_action_and_content_hash_exact(self):
        from dataclasses import replace
        from market_tracker import PaperDecision, consensus_as_of
        from market_tracker._common import canonical_hash
        from test_market_first_paper import quote, forecast, OBSERVED
        quotes = [quote(book, -110, -110) for book in ('A', 'B', 'C', 'Target')]
        target = quotes[-1]
        market = consensus_as_of(quotes, capture_id=target.capture_id, matchup_id=target.matchup_id,
            as_of_utc=OBSERVED, min_books=3, exclude_books=('Target',))
        stored = PaperDecision.create(market, target, forecast(), selected_gamma=0,
                                      decision_issued_at_utc=OBSERVED)
        def reseal(**changes):
            body = {**stored.to_mapping(), **changes}
            body.pop('decision_id')
            return replace(stored, **changes, decision_id=canonical_hash(body))
        rounded = reseal(blend_probability=stored.blend_probability + 1e-16,
                         fighter_edge=stored.fighter_edge + 1e-16)
        self.assertNotEqual(rounded.decision_id, stored.decision_id)
        self.assertTrue(_paper_decision_reproduces(stored, rounded))
        self.assertFalse(_paper_decision_reproduces(stored, replace(rounded, decision_id=stored.decision_id)))
        for changed in (reseal(reference_quote_id='changed'), reseal(paper_action='fighter'),
                        reseal(selected_gamma=1e-16), reseal(model_probability=.6000000000000001),
                        reseal(blend_probability=stored.blend_probability + 1e-13)):
            self.assertFalse(_paper_decision_reproduces(stored, changed))

    def test_nested_report_rounding_preserves_exact_contracts(self):
        baseline = {"count": 31, "execution_enabled": False, "input_sha256": "abc",
                    "scores": [{"log_loss": .8363632367906315}]}
        rounded = {**baseline, "scores": [{"log_loss": .8363632367906317}]}
        self.assertTrue(_report_metrics_match(baseline, rounded))
        for changed in ({**rounded, "count": 32}, {**rounded, "count": 31.0},
                        {**rounded, "execution_enabled": 0}, {**rounded, "input_sha256": "def"},
                        {**rounded, "scores": [{"log_loss": .836364}]},
                        {**rounded, "scores": [{"log_loss": float("nan")}]},
                        {**rounded, "extra": None}):
            self.assertFalse(_report_metrics_match(baseline, changed))

    def test_only_machine_precision_float_differences_are_tolerated(self):
        stored = FloatReproductionFixture("stored-hash", 0.45920859794821695, "pass")
        rounded = FloatReproductionFixture("rebuilt-hash", 0.4592085979482169, "pass")
        changed = FloatReproductionFixture("rebuilt-hash", 0.4593, "pass")
        wrong_selection = FloatReproductionFixture(
            "rebuilt-hash", 0.4592085979482169, "over"
        )

        self.assertTrue(
            _records_match_with_float_tolerance(
                stored, rounded, derived_identity_field="decision_id"
            )
        )
        self.assertFalse(
            _records_match_with_float_tolerance(
                stored, changed, derived_identity_field="decision_id"
            )
        )
        self.assertFalse(
            _records_match_with_float_tolerance(
                stored, wrong_selection, derived_identity_field="decision_id"
            )
        )


class UFCStatsClientTests(unittest.TestCase):
    def test_current_fight_rows_parse_names_and_source_fight_ids(self):
        import data_handler.data_handler as handler_module
        html = '<table class="b-fight-details__table"><tr class="row-clickable b-fight-details__table-row__hover b-fight-details__table-row" data-href="/fight-details/abc">' \
               '<p><a href="/fighter-details/a">Alpha</a></p><p><a href="/fighter-details/b">Beta</a></p>' \
               '<p>View Matchup</p><p>Lightweight</p></tr></table>'
        def response():
            page = make_response(html)
            page.url = 'https://www.ufcstats.com/event-details/event'
            return page
        client = UFCStatsClient(session=FakeSession([response(), response()]), min_request_interval=0)
        handler = DataHandler.__new__(DataHandler)
        with patch.object(handler_module, 'ufcstats_client', client):
            fights = handler._upcoming_card_fights('http://ufcstats.com/event-details/event', 'Card')
        self.assertEqual(fights[0][:5], ['Alpha', 'Beta', 'Lightweight',
                                       'http://ufcstats.com/fighter-details/a', 'http://ufcstats.com/fighter-details/b'])
        with patch.object(fight_stat_helpers, 'ufcstats_client', client):
            self.assertEqual(fight_stat_helpers.get_event_fight_urls('http://ufcstats.com/event-details/event'),
                             ['http://ufcstats.com/fight-details/abc'])

    def test_source_relative_and_redirected_links_keep_canonical_identities(self):
        from bs4 import BeautifulSoup
        page = make_response('<a href="/event-details/abc">Event</a>'
                             '<a href="https://www.ufcstats.com:443/fighter-details/def">Fighter</a>'
                             '<tr data-link="/fight-details/ghi"></tr>'
                             '<a href="https://example.com/other">External</a>')
        page.url = 'https://www.ufcstats.com:443/statistics/events/upcoming'
        client = UFCStatsClient(session=FakeSession([page]), min_request_interval=0)
        result = client.get('http://ufcstats.com/statistics/events/upcoming')
        soup = BeautifulSoup(result.text, 'html.parser')
        self.assertEqual([a['href'] for a in soup.find_all('a')], [
            'http://ufcstats.com/event-details/abc', 'http://ufcstats.com/fighter-details/def',
            'https://example.com/other'])
        self.assertEqual(soup.tr['data-link'], 'http://ufcstats.com/fight-details/ghi')

    def test_literal_target_browser_check(self):
        import hashlib
        for target in ('"00"', "'00'"):
            with self.subTest(target=target):
                challenge = make_response(
                    '<p>Checking your browser</p><script>var nonce="fixture", '
                    f'target={target};</script>')
                page = make_response('<table class="expected-table"></table>')
                session = FakeSession([challenge, page])
                client = UFCStatsClient(session=session, min_request_interval=0)
                self.assertIs(client.get('http://ufcstats.test/events', expected_text='expected-table'), page)
                data = session.post_calls[0][1]['data']
                self.assertTrue(hashlib.sha256(f"fixture:{data['n']}".encode()).hexdigest().startswith('00'))

    def test_literal_target_rejects_unknown_or_excessive_difficulty(self):
        for target in ('"000000000"', '"ab"', '""'):
            session = FakeSession([make_response(
                '<p>Checking your browser</p><script>var nonce="fixture", '
                f'target={target};</script>')])
            with self.subTest(target=target), self.assertRaises(UFCStatsError):
                UFCStatsClient(session=session, min_request_interval=0).get('http://ufcstats.test/events')
            self.assertEqual(session.post_calls, [])

    def test_solves_browser_check_and_retries_original_page(self):
        challenge = make_response(
            '<title>Loading…</title><p>Checking your browser…</p>'
            '<script>var nonce="fixture", target=new Array(1+1).join("0");</script>'
        )
        page = make_response('<table class="expected-table"></table>')
        session = FakeSession([challenge, page])
        client = UFCStatsClient(
            session=session,
            timeout=RequestTimeout(1, 1),
            max_pow_attempts=10_000,
            min_request_interval=0,
        )

        result = client.get("http://ufcstats.test/events", expected_text="expected-table")

        self.assertIs(result, page)
        self.assertEqual(len(session.post_calls), 1)
        self.assertEqual(session.post_calls[0][0], "http://ufcstats.test/__c")
        self.assertEqual(session.post_calls[0][1]["data"]["nonce"], "fixture")

    def test_rejects_status_200_wrong_page(self):
        session = FakeSession([make_response("<title>Error</title>")])
        client = UFCStatsClient(session=session, min_request_interval=0)
        with self.assertRaisesRegex(UFCStatsError, "did not contain"):
            client.get("http://ufcstats.test/events", expected_text="expected-table")

    def test_defers_an_incomplete_future_event_instead_of_ingesting_it(self):
        future_date = (pd.Timestamp.today() + pd.Timedelta(days=1)).strftime("%B %d, %Y")
        response = make_response(
            '<table class="b-fight-details__table"></table>'
            f'<li class="b-list__box-list-item">{future_date}</li>'
        )

        class StaticClient:
            def get(self, *_args, **_kwargs):
                return response

        with patch.object(fight_stat_helpers, "ufcstats_client", StaticClient()):
            with self.assertRaises(UFCStatsEventNotComplete):
                fight_stat_helpers.get_fight_card("http://ufcstats.test/event")

    def test_extracts_real_ufcstats_time_format_markup(self):
        soup = fight_stat_helpers.BeautifulSoup(
            '<i class="b-fight-details__text-item">'
            '<i class="b-fight-details__label">Time format:</i>'
            '5 Rnd (5-5-5-5-5)</i>',
            'html.parser',
        )
        self.assertEqual(extract_time_format(soup), '5 Rnd (5-5-5-5-5)')

    def test_rejects_new_non_nc_fight_with_unknown_duration(self):
        response = make_response(
            '<li class="b-list__box-list-item">Date:\n August 14, 2026</li>'
            '<table class="b-fight-details__table">'
            '<tr class="b-fight-details__table-row"></tr>'
            '<tr class="b-fight-details__table-row">'
            '<td><a href="http://ufcstats.test/fight/f1"></a><p>win</p></td>'
            '<td><a href="http://ufcstats.test/fighter/a"></a>'
            '<a href="http://ufcstats.test/fighter/b"></a><p>A</p><p>B</p></td>'
            '<td></td><td></td><td></td><td></td>'
            '<td><p>Lightweight</p></td><td><p>U-DEC</p></td>'
            '<td><p>1</p></td><td><p>N/A</p></td>'
            '</tr></table>'
        )

        class StaticClient:
            def get(self, *_args, **_kwargs):
                return response

        details = pd.DataFrame(
            {'fighter': ['A', 'B'], 'time_format': ['3 Rnd (5-5-5)'] * 2}
        )
        with (
            patch.object(fight_stat_helpers, 'ufcstats_client', StaticClient()),
            patch.object(fight_stat_helpers, 'get_fight_stats', return_value=details),
        ):
            with self.assertRaisesRegex(UFCStatsError, 'calculate elapsed time'):
                fight_stat_helpers.get_fight_card('http://ufcstats.test/event')

    def test_round_markup_failure_does_not_block_aggregate_event_ingestion(self):
        response = make_response(
            '<li class="b-list__box-list-item">Date:\n August 14, 2025</li>'
            '<table class="b-fight-details__table">'
            '<tr class="b-fight-details__table-row"></tr>'
            '<tr class="b-fight-details__table-row">'
            '<td><a href="http://ufcstats.test/fight/f1"></a><p>win</p></td>'
            '<td><a href="http://ufcstats.test/fighter/a"></a>'
            '<a href="http://ufcstats.test/fighter/b"></a><p>A</p><p>B</p></td>'
            '<td></td><td></td><td></td><td></td>'
            '<td><p>Lightweight</p></td><td><p>U-DEC</p></td>'
            '<td><p>1</p></td><td><p>1:00</p></td>'
            '</tr></table>'
        )

        class StaticClient:
            def get(self, *_args, **_kwargs):
                return response

        details = pd.DataFrame(
            {'fighter': ['A', 'B'], 'time_format': ['3 Rnd (5-5-5)'] * 2}
        )
        with (
            patch.object(fight_stat_helpers, 'ufcstats_client', StaticClient()),
            patch.object(
                fight_stat_helpers,
                'get_fight_stats',
                side_effect=[UFCStatsError('changed round markup'), details],
            ) as fetch,
        ):
            fights, rounds, issues = fight_stat_helpers.get_fight_card(
                'http://ufcstats.test/event/e1', include_round_stats=True
            )

        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(len(fights), 2)
        self.assertTrue(rounds.empty)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues.iloc[0]['issue'], 'source_unavailable')
        self.assertIn('changed round markup', issues.iloc[0]['detail'])


class OddsTests(unittest.TestCase):
    def test_consensus_removes_vig_in_probability_space(self):
        row = pd.Series(
            {
                "fighter BookA": "-110",
                "opponent BookA": "-110",
                "fighter BookB": "+120",
                "opponent BookB": "-140",
            }
        )
        consensus = OddsGetter().get_consensus_odds(row, ["BookA", "BookB"])
        fighter_probability = OddsGetter.odds_to_probability(consensus[0])
        self.assertGreater(fighter_probability, 0.46)
        self.assertLess(fighter_probability, 0.48)

    def test_parses_common_moneyline_formats(self):
        self.assertEqual(OddsGetter.parse_american_odds("EVEN"), 100)
        self.assertEqual(OddsGetter.parse_american_odds("−125"), -125)
        self.assertEqual(OddsGetter.parse_american_odds("-110.0"), -110)
        self.assertIsNone(OddsGetter.parse_american_odds("-110.5"))
        self.assertIsNone(OddsGetter.parse_american_odds("inf"))
        self.assertIsNone(OddsGetter.parse_american_odds("+99"))
        self.assertIsNone(OddsGetter.parse_american_odds(""))

    def test_bet_sizing_is_fractional_nonnegative_and_capped(self):
        fighter, opponent = get_kelly_bet_from_ev_and_dk_odds(-1000, 300, -350)
        self.assertGreaterEqual(fighter, 0)
        self.assertGreaterEqual(opponent, 0)
        self.assertLessEqual(fighter, 5.0)
        self.assertLessEqual(opponent, 5.0)


class RawValidationTests(unittest.TestCase):

    def test_partial_recent_event_refresh_is_quarantined(self):
        scraped = pd.DataFrame({'fight_url': ['fight-1', 'fight-1']})
        with self.assertRaisesRegex(UFCStatsError, 'Refusing to shrink stored event'):
            validate_scraped_event_integrity(
                'event-1',
                scraped,
                ['fight-1'],
                ['fight-1', 'fight-2'],
            )
    def make_raw(self):
        return pd.DataFrame(
            [
                {
                    "date": "2025-01-01",
                    "fight_url": "fight-1",
                    "event_url": "event-1",
                    "result": "W",
                    "fighter": "A",
                    "opponent": "B",
                    "fighter_url": "fighter-a",
                    "opponent_url": "fighter-b",
                    "division": "Lightweight",
                    "method": "U-DEC",
                    "round": 3,
                    "time": "5:00",
                    "total_fight_time": 900,
                    "sig_strikes_landed": 20,
                    "sig_strikes_attempts": 30,
                },
                {
                    "date": "2025-01-01",
                    "fight_url": "fight-1",
                    "event_url": "event-1",
                    "result": "L",
                    "fighter": "B",
                    "opponent": "A",
                    "fighter_url": "fighter-b",
                    "opponent_url": "fighter-a",
                    "division": "Lightweight",
                    "method": "U-DEC",
                    "round": 3,
                    "time": "5:00",
                    "total_fight_time": 900,
                    "sig_strikes_landed": 10,
                    "sig_strikes_attempts": 25,
                },
            ]
        )

    def test_accepts_valid_doubled_fight(self):
        self.assertEqual(validate_raw_fights(self.make_raw()).errors, [])

    def test_rejects_broken_pair_and_impossible_stats(self):
        raw = self.make_raw()
        raw.loc[1, "fighter_url"] = "fighter-a"
        raw.loc[0, "sig_strikes_landed"] = 31
        errors = validate_raw_fights(raw).errors
        self.assertTrue(any("fighter IDs" in error for error in errors))
        self.assertTrue(any("exceeds" in error for error in errors))

    def test_rejects_inconsistent_strike_partitions_and_pair_control(self):
        raw = self.make_raw()
        for column in (
            "head_strikes_landed", "body_strikes_landed", "leg_strikes_landed",
            "distance_strikes_landed", "clinch_strikes_landed", "ground_strikes_landed",
        ):
            raw[column] = 0
        raw["total_strikes_landed"] = raw["sig_strikes_landed"]
        raw["control"] = [500, 500]
        raw.loc[0, "head_strikes_landed"] = 19
        raw.loc[1, "head_strikes_landed"] = 10
        raw.loc[0, "total_strikes_landed"] = 18

        errors = validate_raw_fights(raw).errors

        self.assertTrue(any("target landed partition" in error for error in errors))
        self.assertTrue(any("exceeds total_strikes_landed" in error for error in errors))
        self.assertTrue(any("combined mirrored control" in error for error in errors))


class PointInTimeFeatureTests(unittest.TestCase):

    def test_regularization_grid_extends_below_the_legacy_boundary(self):
        self.assertEqual(
            REGULARIZATION_C_GRID,
            (0.001, 0.003, 0.01, 0.03, 0.1),
        )
        self.assertLess(min(REGULARIZATION_C_GRID), 0.01)
    @staticmethod
    def make_fight(
        fight_id,
        event_id,
        fight_date,
        fighter_id,
        opponent_id,
        fighter_result,
        *,
        bout_order=0,
        source_card_index=0,
        fighter_sig=0,
        opponent_sig=0,
    ):
        common = {
            "date": fight_date,
            "fight_url": f"http://ufcstats.test/fight-details/{fight_id}",
            "event_url": f"http://ufcstats.test/event-details/{event_id}",
            "division": "Lightweight",
            "method": "U-DEC",
            "round": 3,
            "time": "5:00",
            "total_fight_time": 900,
            "source_card_index": source_card_index,
            "bout_order": bout_order,
            "knockdowns": 0,
            "sig_strikes_attempts": 40,
            "total_strikes_landed": 0,
            "total_strikes_attempts": 40,
            "takedowns_landed": 0,
            "takedowns_attempts": 0,
            "sub_attempts": 0,
            "reversals": 0,
            "control": 0,
        }
        first = {
            **common,
            "fighter": fighter_id.upper(),
            "opponent": opponent_id.upper(),
            "fighter_url": f"http://ufcstats.test/fighter-details/{fighter_id}",
            "opponent_url": f"http://ufcstats.test/fighter-details/{opponent_id}",
            "result": fighter_result,
            "sig_strikes_landed": fighter_sig,
        }
        second = {
            **common,
            "fighter": opponent_id.upper(),
            "opponent": fighter_id.upper(),
            "fighter_url": f"http://ufcstats.test/fighter-details/{opponent_id}",
            "opponent_url": f"http://ufcstats.test/fighter-details/{fighter_id}",
            "result": "L" if fighter_result == "W" else "W",
            "sig_strikes_landed": opponent_sig,
        }
        return [first, second]

    @staticmethod
    def make_profiles(*fighter_ids):
        return pd.DataFrame(
            [
                {
                    "name": fighter_id.upper(),
                    "height": "5' 10\"",
                    "reach": '70"',
                    "stance": "Orthodox",
                    "dob": "Jan 01, 1990",
                    "url": f"http://ufcstats.test/fighter-details/{fighter_id}",
                }
                for fighter_id in fighter_ids
            ]
        )

    def test_future_rows_do_not_change_prior_second_degree_features(self):
        base = pd.DataFrame(
            [
                {"fighter": "Opponent", "opponent": "X", "result": "W"},
                {"fighter": "Fighter", "opponent": "Opponent", "result": "W"},
                {"fighter": "Fighter", "opponent": "Y", "result": "W"},
            ]
        ).set_index(pd.to_datetime(["2020-01-01", "2020-02-01", "2020-06-01"]))
        future = pd.DataFrame(
            [
                {"fighter": "Opponent", "opponent": "Z", "result": "W"},
                {"fighter": "Fighter", "opponent": "Q", "result": "W"},
            ]
        ).set_index(pd.to_datetime(["2021-01-01", "2021-02-01"]))
        extended = pd.concat([base, future])

        before = count_wins_wins_before_fight(base, "Fighter", "l1y")
        after = count_wins_wins_before_fight(extended, "Fighter", "l1y")

        self.assertEqual(before.tolist(), after[: len(before)].tolist())
        self.assertEqual(before[-1], 1)

    def test_losses_losses_uses_each_fight_date(self):
        history = pd.DataFrame(
            [
                {"fighter": "Opponent", "opponent": "X", "result": "L"},
                {"fighter": "Fighter", "opponent": "Opponent", "result": "L"},
                {"fighter": "Fighter", "opponent": "Y", "result": "L"},
            ],
            index=pd.to_datetime(["2020-01-01", "2020-02-01", "2020-06-01"]),
        )

        values = count_losses_losses_before_fight(history, "Fighter", "l1y")

        self.assertEqual(values[-1], 1)

    def test_matchup_probability_is_antisymmetric(self):
        predictor = FightPredictor.__new__(FightPredictor)
        predictor.imputer = SimpleImputer(strategy="constant", fill_value=0.0)
        reference = pd.DataFrame([[1.0, 2.0], [-1.0, -2.0]], columns=["a", "b"])
        imputed = predictor.imputer.fit_transform(reference)
        predictor.scaler = StandardScaler(with_mean=False).fit(imputed)
        predictor.theta = [0.25, -0.5]
        predictor.b = 0.0

        forward = pd.DataFrame([[3.0, -1.0]], columns=["a", "b"])
        reverse = -forward

        self.assertAlmostEqual(
            predictor.probability(forward) + predictor.probability(reverse),
            1.0,
            places=12,
        )

    def test_stable_ids_make_features_order_independent_and_point_in_time(self):
        raw = pd.DataFrame(
            self.make_fight("f1", "e1", "2020-01-01", "a", "b", "W", fighter_sig=35)
            + self.make_fight("f2", "e2", "2021-01-01", "a", "c", "L", fighter_sig=10)
        )
        profiles = self.make_profiles("a", "b", "c")
        original_builder = PointInTimeDatasetBuilder(raw, profiles)
        original = original_builder.build()
        shuffled_builder = PointInTimeDatasetBuilder(
            raw.sample(frac=1.0, random_state=9).reset_index(drop=True), profiles
        )
        shuffled = shuffled_builder.build()

        pd.testing.assert_frame_equal(original, shuffled, check_exact=True)
        first = original.loc[original["fight_id"] == "f1"].iloc[0]
        second = original.loc[original["fight_id"] == "f2"].iloc[0]
        self.assertEqual(first["career_sig_landed_per15_diff"], 0.0)
        self.assertNotEqual(second["career_sig_landed_per15_diff"], 0.0)
        self.assertEqual(validate_point_in_time(raw, original).errors, [])

    def test_appending_future_fight_cannot_change_existing_features(self):
        base_raw = pd.DataFrame(
            self.make_fight("f1", "e1", "2020-01-01", "a", "b", "W", fighter_sig=20)
            + self.make_fight("f2", "e2", "2021-01-01", "a", "c", "L", fighter_sig=10)
        )
        future = pd.DataFrame(
            self.make_fight("f3", "e3", "2022-01-01", "b", "c", "W", fighter_sig=25)
        )
        profiles = self.make_profiles("a", "b", "c")
        before = PointInTimeDatasetBuilder(base_raw, profiles).build()
        after = PointInTimeDatasetBuilder(
            pd.concat([base_raw, future], ignore_index=True), profiles
        ).build()

        pd.testing.assert_frame_equal(
            before,
            after[after["fight_id"].isin(before["fight_id"])].reset_index(drop=True),
            check_exact=True,
        )

    def test_same_event_disjoint_matchups_do_not_share_results(self):
        raw = pd.DataFrame(
            self.make_fight(
                "f1", "event", "2020-01-01", "a", "b", "W",
                bout_order=0, source_card_index=1,
            )
            + self.make_fight(
                "f2", "event", "2020-01-01", "c", "d", "W",
                bout_order=1, source_card_index=0,
            )
        )
        point = PointInTimeDatasetBuilder(
            raw, self.make_profiles("a", "b", "c", "d")
        ).build()
        self.assertTrue((point["elo_medium_diff"] == 0.0).all())

    def test_later_tournament_round_sees_earlier_round(self):
        raw = pd.DataFrame(
            self.make_fight(
                "f1", "event", "2020-01-01", "a", "b", "W",
                bout_order=0, source_card_index=1,
            )
            + self.make_fight(
                "f2", "event", "2020-01-01", "a", "c", "W",
                bout_order=1, source_card_index=0,
            )
        )
        point = PointInTimeDatasetBuilder(
            raw, self.make_profiles("a", "b", "c")
        ).build()
        later = point.loc[point["fight_id"] == "f2"].iloc[0]
        self.assertGreater(later["elo_medium_diff"], 0.0)

    def test_no_contest_advances_rating_decay_clock(self):
        first = self.make_fight("f1", "e1", "2019-01-01", "a", "b", "W")
        no_contest = self.make_fight(
            "f2", "e2", "2024-01-01", "a", "c", "W"
        )
        for side in no_contest:
            side["result"] = "NC"
            side["method"] = "Overturned"
        builder = PointInTimeDatasetBuilder(
            pd.DataFrame(first + no_contest), self.make_profiles("a", "b", "c")
        )
        builder.build()

        expected = builder._decayed_rating(
            1532.0, pd.Timestamp("2019-01-01"), pd.Timestamp("2024-01-01")
        )
        self.assertAlmostEqual(
            builder.states["a"].ratings["elo_medium"], expected, places=12
        )

    def test_no_contest_may_have_unknown_round_and_duration(self):
        no_contest = self.make_fight(
            "f1", "e1", "2024-01-01", "a", "b", "W"
        )
        for side in no_contest:
            side["result"] = "NC"
            side["method"] = "CNC"
            side["round"] = np.nan
            side["total_fight_time"] = np.nan
        builder = PointInTimeDatasetBuilder(
            pd.DataFrame(no_contest), self.make_profiles("a", "b")
        )
        with self.assertRaisesRegex(ValueError, "No terminal W/L"):
            builder.build()

    def test_historical_round_formats_drive_elapsed_seconds(self):
        self.assertEqual(
            calculate_total_fight_time(2, "5:00", "2 Rnd (15-3)"), 1200
        )
        self.assertEqual(
            calculate_total_fight_time(3, "5:00", "3 Rnd (5-5)"), 900
        )
        self.assertEqual(
            calculate_total_fight_time(5, "5:00", "5 Rnd (5-5)"), 1500
        )
        self.assertEqual(
            calculate_total_fight_time(1, "17:00", "No Time Limit"), 1020
        )
        self.assertTrue(
            np.isnan(calculate_total_fight_time(np.nan, "N/A", "1 Rnd (5)"))
        )

    def test_historical_ad_hoc_matchup_is_rejected_after_replay(self):
        raw = pd.DataFrame(
            self.make_fight("f1", "e1", "2020-01-01", "a", "b", "W")
        )
        builder = PointInTimeDatasetBuilder(raw, self.make_profiles("a", "b"))
        builder.build()
        with self.assertRaisesRegex(ValueError, "Historical matchup"):
            builder.matchup_features("a", "b", "2020-01-01", "Lightweight")

    def test_missing_stat_does_not_add_zero_exposure(self):
        first = self.make_fight("f1", "e1", "2020-01-01", "a", "b", "W")
        first[0]["control"] = np.nan
        second = self.make_fight("f2", "e2", "2021-01-01", "a", "c", "W")
        second[0]["control"] = 90
        third = self.make_fight("f3", "e3", "2022-01-01", "a", "d", "W")
        point = PointInTimeDatasetBuilder(
            pd.DataFrame(first + second + third),
            self.make_profiles("a", "b", "c", "d"),
        ).build()
        third_row = point.loc[point["fight_id"] == "f3"].iloc[0]
        self.assertAlmostEqual(third_row["career_control_per15_diff"], 45.0)

    def test_builder_rejects_nonfinite_stats(self):
        raw = pd.DataFrame(
            self.make_fight("f1", "e1", "2020-01-01", "a", "b", "W")
        )
        raw["control"] = raw["control"].astype(object)
        raw.loc[0, "control"] = "inf"
        with self.assertRaisesRegex(ValueError, "non-finite"):
            PointInTimeDatasetBuilder(raw, self.make_profiles("a", "b")).build()

    def test_builder_rejects_fractional_card_order(self):
        raw = pd.DataFrame(
            self.make_fight(
                "f1", "e1", "2020-01-01", "a", "b", "W",
                bout_order=0.2, source_card_index=0.8,
            )
        )
        with self.assertRaisesRegex(ValueError, "bout_order.*integers"):
            PointInTimeDatasetBuilder(raw, self.make_profiles("a", "b")).build()

    def test_point_in_time_validator_rejects_missing_or_corrupt_lineage(self):
        raw = pd.DataFrame(
            self.make_fight("f1", "e1", "2020-01-01", "a", "b", "W")
            + self.make_fight("f2", "e2", "2021-01-01", "a", "c", "L")
            + self.make_fight("f3", "e3", "2022-01-01", "b", "c", "W")
        )
        point = PointInTimeDatasetBuilder(
            raw, self.make_profiles("a", "b", "c")
        ).build()
        corrupt = point[point["fight_id"] != "f2"].copy().reset_index(drop=True)
        corrupt.loc[0, "target"] = 1 - int(corrupt.loc[0, "target"])
        corrupt.loc[0, "fighter_url"] = (
            "http://ufcstats.test/fighter-details/not-the-fighter"
        )
        errors = validate_point_in_time(raw, corrupt).errors
        self.assertTrue(any("exact set" in error for error in errors))
        self.assertTrue(any("target disagrees" in error for error in errors))
        self.assertTrue(any("fighter_url disagrees" in error for error in errors))

    def test_point_in_time_validator_recomputes_every_feature(self):
        raw = pd.DataFrame(
            self.make_fight("f1", "e1", "2020-01-01", "a", "b", "W", fighter_sig=20)
            + self.make_fight("f2", "e2", "2021-01-01", "a", "c", "L", fighter_sig=10)
        )
        profiles = self.make_profiles("a", "b", "c")
        point = PointInTimeDatasetBuilder(raw, profiles).build()
        corrupt = point.copy(deep=True)
        corrupt.loc[1, "career_sig_landed_per15_diff"] += 0.25

        report = validate_point_in_time(raw, corrupt, profiles)

        self.assertTrue(
            any("feature values differ from a full source replay" in error for error in report.errors)
        )

    def test_production_feature_contract_and_formula_families(self):
        raw = pd.DataFrame(
            self.make_fight("f1", "e1", "2020-01-01", "a", "b", "W")
        )
        builder = PointInTimeDatasetBuilder(raw, self.make_profiles("a", "b"))
        expected_base = [
            *ELO_NAMES,
            *(f"division_{name}" for name in ELO_NAMES),
            "elo_medium_reliable",
            "rating_uncertainty",
            "average_opponent_elo",
            "days_since_fight_log",
            "has_history",
            "age",
            "age_squared",
            "age_known",
            "height",
            "height_known",
            "reach",
            "reach_known",
        ]
        record_suffixes = (
            "fights_log", "wins_log", "losses_log", "win_rate",
            "finish_win_rate", "ko_win_rate", "sub_win_rate", "finish_loss_rate",
        )
        performance_suffixes = (
            "sig_landed_per15", "sig_absorbed_per15", "sig_accuracy", "sig_defence",
            "total_landed_per15", "total_absorbed_per15", "td_landed_per15",
            "td_absorbed_per15", "td_accuracy", "td_defence", "control_per15",
            "control_absorbed_per15", "knockdowns_per15",
            "knockdowns_absorbed_per15", "sub_attempts_per15", "reversals_per15",
        )
        expected = [
            *expected_base,
            *(f"{scope}_{suffix}" for scope in ("career", "recent_1y", "recent_3y", "division") for suffix in record_suffixes),
            *(f"{scope}_{suffix}" for scope in ("career", "recent_3y") for suffix in performance_suffixes),
        ]
        self.assertEqual(list(builder.side_feature_names), expected)
        self.assertEqual(len(builder.feature_columns), 82)
        self.assertEqual(
            list(builder.feature_columns), [f"{name}_diff" for name in expected]
        )

        records = [
            FightRecord(
                date=pd.Timestamp("2024-01-01"), result=1.0, method="KO/TKO",
                division="Lightweight", opponent_rating=1600.0, seconds=900.0,
                own_stats={
                    "sig_strikes_landed": 30.0, "sig_strikes_attempts": 60.0,
                    "total_strikes_landed": 45.0, "total_strikes_attempts": 80.0,
                    "takedowns_landed": 2.0, "takedowns_attempts": 5.0,
                    "control": 180.0, "knockdowns": 1.0, "sub_attempts": 0.0,
                    "reversals": 1.0,
                },
                opponent_stats={
                    "sig_strikes_landed": 20.0, "sig_strikes_attempts": 50.0,
                    "total_strikes_landed": 25.0, "total_strikes_attempts": 65.0,
                    "takedowns_landed": 1.0, "takedowns_attempts": 4.0,
                    "control": 90.0, "knockdowns": 0.0, "sub_attempts": 1.0,
                    "reversals": 0.0,
                },
            ),
            FightRecord(
                date=pd.Timestamp("2024-06-01"), result=0.0, method="SUB",
                division="Lightweight", opponent_rating=1500.0, seconds=450.0,
                own_stats={
                    "sig_strikes_landed": 10.0, "sig_strikes_attempts": 20.0,
                    "total_strikes_landed": 12.0, "total_strikes_attempts": 25.0,
                    "takedowns_landed": 0.0, "takedowns_attempts": 1.0,
                    "control": math.nan, "knockdowns": 0.0, "sub_attempts": 1.0,
                    "reversals": 0.0,
                },
                opponent_stats={
                    "sig_strikes_landed": 15.0, "sig_strikes_attempts": 25.0,
                    "total_strikes_landed": 18.0, "total_strikes_attempts": 30.0,
                    "takedowns_landed": 1.0, "takedowns_attempts": 1.0,
                    "control": 120.0, "knockdowns": 0.0, "sub_attempts": 2.0,
                    "reversals": 0.0,
                },
            ),
            FightRecord(
                date=pd.Timestamp("2024-07-01"), result=0.5, method="DRAW",
                division="Lightweight", opponent_rating=1400.0, seconds=900.0,
                own_stats=dict.fromkeys(builder.state_count_stats, math.nan),
                opponent_stats=dict.fromkeys(builder.state_count_stats, math.nan),
            ),
        ]
        record = builder._record_features(records, "x")
        self.assertAlmostEqual(record["x_fights_log"], math.log1p(3))
        self.assertAlmostEqual(record["x_wins_log"], math.log(2))
        self.assertAlmostEqual(record["x_losses_log"], math.log(2))
        self.assertAlmostEqual(record["x_win_rate"], 0.5)
        self.assertAlmostEqual(record["x_finish_win_rate"], 2 / 6)
        self.assertAlmostEqual(record["x_ko_win_rate"], 1.75 / 6)
        self.assertAlmostEqual(record["x_sub_win_rate"], 0.75 / 6)
        self.assertAlmostEqual(record["x_finish_loss_rate"], 2 / 6)

        performance = builder._performance_features(records, "x")
        self.assertAlmostEqual(performance["x_sig_landed_per15"], 40 / 2.5)
        self.assertAlmostEqual(performance["x_sig_absorbed_per15"], 35 / 2.5)
        self.assertAlmostEqual(performance["x_sig_accuracy"], (40 + 18) / (80 + 40))
        self.assertAlmostEqual(performance["x_sig_defence"], 1 - (35 + 18) / (75 + 40))
        self.assertAlmostEqual(performance["x_td_accuracy"], (2 + 2.8) / (6 + 8))
        self.assertAlmostEqual(performance["x_td_defence"], 1 - (2 + 2.8) / (5 + 8))
        self.assertAlmostEqual(performance["x_control_per15"], 180 / 2)
        self.assertAlmostEqual(performance["x_control_absorbed_per15"], 210 / 2.5)
        self.assertAlmostEqual(builder._rating_probability(1500, 1500), 0.5)
        self.assertAlmostEqual(
            builder._decayed_rating(1600, pd.Timestamp("2020-01-01"), pd.Timestamp("2021-01-01")),
            1500 + 100 * (0.92 ** (366 / 365.25)),
        )
        self.assertEqual(ELO_K_FACTORS, (32.0, 64.0, 128.0))

    def test_duplicate_display_names_are_ambiguous_without_a_url(self):
        profiles = self.make_profiles("bruno-one", "bruno-two")
        profiles["name"] = "Bruno Silva"
        raw = pd.DataFrame(
            self.make_fight(
                "f1", "e1", "2020-01-01", "bruno-one", "bruno-two", "W"
            )
        )
        builder = PointInTimeDatasetBuilder(raw, profiles)
        self.assertIsNone(builder.resolve_fighter_id("Bruno Silva"))
        self.assertEqual(
            builder.resolve_fighter_id(
                "Bruno Silva", "http://ufcstats.test/fighter-details/bruno-two"
            ),
            "bruno-two",
        )

    def test_portable_artifact_round_trip_preserves_probability_and_symmetry(self):
        raw = pd.DataFrame(
            self.make_fight("f1", "e1", "2020-01-01", "a", "b", "W")
            + self.make_fight("f2", "e2", "2021-01-01", "a", "b", "L")
        )
        builder = PointInTimeDatasetBuilder(raw, self.make_profiles("a", "b"))
        template = builder.build()
        rows = []
        rng = np.random.default_rng(48)
        for index in range(120):
            row = template.iloc[index % len(template)].copy()
            row["date"] = pd.Timestamp("2020-01-01") + pd.Timedelta(days=index)
            row["fight_id"] = f"synthetic-{index}"
            row["target"] = index % 2
            row[list(builder.feature_columns)] = rng.normal(size=len(builder.feature_columns))
            rows.append(row)
        training = pd.DataFrame(rows).reset_index(drop=True)
        builder.training_data = training.copy()
        predictor = TemporalFightPredictor(training, builder)
        predictor.imputer, predictor.scaler, predictor.model = predictor._fit_pipeline(
            training[list(builder.feature_columns)], training["target"], 0.1
        )
        predictor._artifact_scale = predictor.scaler.scale_.copy()
        predictor._artifact_coefficients = predictor.model.coef_[0].copy()
        predictor.best_c = 0.1
        predictor.calibration_slope = 1.1
        predictor.evaluation = {"fixture": True}
        sample = training.loc[[0], list(builder.feature_columns)]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "winner_model.json"
            matrix_path = Path(directory) / "point_in_time.csv"
            training.to_csv(matrix_path, index=False)
            round_tripped = pd.read_csv(matrix_path, low_memory=False)
            self.assertEqual(
                training_fingerprint(training, builder.feature_columns),
                training_fingerprint(round_tripped, builder.feature_columns),
            )
            predictor.save_artifact(path)
            loaded = TemporalFightPredictor.load_artifact(path, builder)
            self.assertAlmostEqual(predictor.probability(sample), loaded.probability(sample), 14)
            self.assertAlmostEqual(
                loaded.probability(sample) + loaded.probability(-sample), 1.0, 12
            )

            original_training = builder.training_data.copy()
            builder.training_data.loc[0, builder.feature_columns[0]] += 1.0
            with self.assertRaisesRegex(ValueError, "training fingerprint"):
                TemporalFightPredictor.load_artifact(path, builder)
            builder.training_data = original_training

            original_artifact = json.loads(path.read_text(encoding="utf-8"))
            tampered = json.loads(json.dumps(original_artifact))
            tampered["regularization_c_grid"] = [0.01]
            path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "regularization grid"):
                TemporalFightPredictor.load_artifact(path, builder)

            tampered = json.loads(json.dumps(original_artifact))
            tampered["selected_c"] = 0.02
            path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "selected_c.*regularization grid"):
                TemporalFightPredictor.load_artifact(path, builder)

            tampered = json.loads(json.dumps(original_artifact))
            tampered["coefficients"][0] += 1.0
            path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "model_id"):
                TemporalFightPredictor.load_artifact(path, builder)

    def test_one_class_metric_fold_serializes_null_auc(self):
        metrics = _metrics(np.ones(3, dtype=int), np.array([0.6, 0.7, 0.8]))
        self.assertIsNone(metrics["auc"])
        json.dumps(metrics, allow_nan=False)

    def test_bayesian_challenger_round_trip_preserves_posterior_symmetry(self):
        raw = pd.DataFrame(
            self.make_fight("f1", "e1", "2020-01-01", "a", "b", "W")
            + self.make_fight("f2", "e2", "2021-01-01", "a", "b", "L")
        )
        builder = PointInTimeDatasetBuilder(raw, self.make_profiles("a", "b"))
        template = builder.build()
        rows = []
        rng = np.random.default_rng(81)
        for index in range(140):
            row = template.iloc[index % len(template)].copy()
            row["date"] = pd.Timestamp("2020-01-01") + pd.Timedelta(days=index)
            row["fight_id"] = f"bayesian-{index}"
            row["target"] = index % 2
            row[list(builder.feature_columns)] = rng.normal(
                size=len(builder.feature_columns)
            )
            rows.append(row)
        training = pd.DataFrame(rows).reset_index(drop=True)
        builder.training_data = training.copy()
        predictor = TemporalFightPredictor(training, builder)
        predictor.imputer, predictor.scaler, predictor.model = predictor._fit_pipeline(
            training[list(builder.feature_columns)], training["target"], 0.03
        )
        predictor._artifact_scale = predictor.scaler.scale_.copy()
        predictor._artifact_coefficients = predictor.model.coef_[0].copy()
        predictor.best_c = 0.03
        predictor.calibration_slope = 1.05
        predictor.evaluation = {"fixture": True}

        challenger = BayesianLogisticChallenger.fit(predictor, evaluate=False)
        sample = training.loc[[3], list(builder.feature_columns)]
        prediction = challenger.prediction(sample)
        changed = sample.assign(age_known_diff=1, reach_known_diff=-1, height_known_diff=0)
        self.assertEqual(predictor.probability(sample), predictor.probability(changed))
        self.assertEqual(prediction, challenger.prediction(changed))
        inverse = challenger.prediction(-sample)
        self.assertAlmostEqual(
            prediction.posterior_mean_probability
            + inverse.posterior_mean_probability,
            1.0,
            12,
        )
        self.assertAlmostEqual(
            prediction.lower_probability + inverse.upper_probability,
            1.0,
            12,
        )
        self.assertGreater(prediction.calibrated_logit_scale, 0.0)
        ev = prediction.expected_return(+150)
        self.assertTrue(0.0 <= ev["probability_positive_expected_return"] <= 1.0)
        price_frame = pd.DataFrame(
            [
                {
                    "fighter name": "A",
                    "opponent name": "B",
                    "bayesian status": "paper_only_challenger",
                    "bayesian posterior mean": prediction.posterior_mean_probability,
                    "bayesian posterior median": prediction.posterior_median_probability,
                    "bayesian probability lower": prediction.lower_probability,
                    "bayesian probability upper": prediction.upper_probability,
                    "bayesian credible level": prediction.credible_level,
                    "bayesian calibrated logit location": prediction.calibrated_logit_location,
                    "bayesian calibrated logit scale": prediction.calibrated_logit_scale,
                    "fighter TestBook": +200,
                    "opponent TestBook": -220,
                }
            ]
        )
        priced = challenger.annotate_best_price_expected_returns(
            price_frame, ["TestBook"]
        )
        self.assertEqual(priced.loc[0, "bayesian decision policy"], "bayesian-moneyline-shadow-v1")
        self.assertIn(
            priced.loc[0, "bayesian paper action"],
            {"fighter", "opponent", "pass"},
        )
        self.assertTrue(
            np.isfinite(priced.loc[0, "bayesian posterior mean ev"])
        )

        # A newly built card is schema-aligned with the previous prediction
        # table, so these columns can exist but contain blanks.  Pricing must
        # initialize the new rows rather than preserve those stale blanks.
        blank_decisions = price_frame.copy()
        for column in (
            "bayesian decision policy",
            "bayesian paper action",
            "bayesian paper threshold met",
            "bayesian decision status",
        ):
            blank_decisions[column] = ""
        repriced = challenger.annotate_best_price_expected_returns(
            blank_decisions, ["TestBook"]
        )
        self.assertEqual(
            repriced.loc[0, "bayesian decision policy"],
            "bayesian-moneyline-shadow-v1",
        )
        self.assertIn(
            repriced.loc[0, "bayesian paper action"],
            {"fighter", "opponent", "pass"},
        )
        self.assertIsInstance(
            repriced.loc[0, "bayesian paper threshold met"],
            (bool, np.bool_),
        )
        self.assertTrue(repriced.loc[0, "bayesian decision status"])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bayesian.json"
            challenger.save_artifact(path)
            loaded = BayesianLogisticChallenger.load_artifact(
                path,
                builder=builder,
                base_artifact=predictor.artifact(),
            )
            loaded_prediction = loaded.prediction(sample)
            self.assertAlmostEqual(
                prediction.posterior_mean_probability,
                loaded_prediction.posterior_mean_probability,
                14,
            )
            tampered = json.loads(path.read_text(encoding="utf-8"))
            tampered["posterior_cholesky_lower"][0] *= 2
            path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "model_id"):
                BayesianLogisticChallenger.load_artifact(
                    path,
                    builder=builder,
                    base_artifact=predictor.artifact(),
                )

    def test_logit_normal_expected_return_is_an_affine_probability_transform(self):
        prediction = LogitNormalPrediction(
            posterior_mean_probability=0.60,
            posterior_median_probability=0.60,
            lower_probability=0.50,
            upper_probability=0.70,
            calibrated_logit_location=np.log(1.5),
            calibrated_logit_scale=0.20,
        )
        expected = prediction.expected_return(+100)
        self.assertAlmostEqual(expected["posterior_mean_expected_return"], 0.20)
        self.assertAlmostEqual(expected["lower_expected_return"], 0.0)
        self.assertAlmostEqual(expected["upper_expected_return"], 0.40)


class PredictionHistoryTests(unittest.TestCase):
    def test_extreme_forecast_odds_settle_without_relaxing_book_price_checks(self):
        handler = DataHandler.__new__(DataHandler)
        handler.odds_getter = OddsGetter()
        for odds in (148557, -148557):
            with self.subTest(odds=odds):
                history = pd.DataFrame([{
                    'date': '2026-10-17', 'fighter name': 'Cody Chovancek',
                    'opponent name': 'SuYoung You', 'forecast fighter odds': odds,
                    'predicted fighter odds': odds, 'best fighter bookie': 'test',
                    'best opponent bookie': '', 'fighter test': odds,
                    'fighter bet bankroll percentage': 1.0,
                    'opponent bet bankroll percentage': 0.0,
                }])
                completed = pd.DataFrame([{'date': '2026-10-17',
                    'fighter': 'Cody Chovancek', 'opponent': 'SuYoung You', 'result': 'L'}])
                result = handler.update_prediction_correctness(history, completed, 300.0)
                self.assertEqual(result.loc[0, 'forecast status'], 'completed')
                self.assertEqual(result.loc[0, 'correct?'], int(odds > 0))
                self.assertEqual(result.loc[0, 'model correct?'], int(odds > 0))
                self.assertEqual(result.loc[0, 'fighter bet'], 0.0)
                self.assertIsNone(handler.odds_getter.parse_american_odds(odds))
        for invalid in ('garbage', float('inf'), float('nan'), 1, 150.5):
            self.assertIsNone(handler.odds_getter.parse_american_odds(invalid, max_absolute=None))

    def test_draws_and_missing_predictions_are_retained_as_not_scored(self):
        history = pd.DataFrame(
            [
                {
                    "date": "2025-01-01",
                    "fighter name": "A",
                    "opponent name": "B",
                    "predicted fighter odds": "-150",
                    "best fighter bookie": "",
                    "best opponent bookie": "",
                    "fighter bet bankroll percentage": 0.0,
                    "opponent bet bankroll percentage": 0.0,
                },
                {
                    "date": "2025-01-01",
                    "fighter name": "C",
                    "opponent name": "D",
                    "predicted fighter odds": "",
                    "best fighter bookie": "",
                    "best opponent bookie": "",
                    "fighter bet bankroll percentage": 0.0,
                    "opponent bet bankroll percentage": 0.0,
                },
            ]
        )
        completed = pd.DataFrame(
            [
                {"date": "2025-01-01", "fighter": "A", "opponent": "B", "result": "D"},
                {"date": "2025-01-01", "fighter": "B", "opponent": "A", "result": "D"},
            ]
        )
        handler = DataHandler.__new__(DataHandler)
        handler.odds_getter = OddsGetter()

        result = handler.update_prediction_correctness(history, completed, 300.0)

        self.assertEqual(len(result), 2)
        self.assertEqual(result.loc[0, "forecast status"], "draw")
        self.assertEqual(result.loc[1, "forecast status"], "no_prediction")
        self.assertEqual(result.loc[0, "correct?"], "N/A")
        self.assertEqual(result.loc[1, "correct?"], "N/A")

    def test_primary_forecast_and_independent_model_are_scored_separately(self):
        history = pd.DataFrame(
            [
                {
                    "date": "2025-01-01",
                    "fighter name": "A",
                    "opponent name": "B",
                    "forecast fighter odds": "-150",
                    "predicted fighter odds": "+130",
                    "best fighter bookie": "",
                    "best opponent bookie": "",
                    "fighter bet bankroll percentage": 0.0,
                    "opponent bet bankroll percentage": 0.0,
                }
            ]
        )
        completed = pd.DataFrame(
            [
                {"date": "2025-01-01", "fighter": "A", "opponent": "B", "result": "W"},
                {"date": "2025-01-01", "fighter": "B", "opponent": "A", "result": "L"},
            ]
        )
        handler = DataHandler.__new__(DataHandler)
        handler.odds_getter = OddsGetter()

        result = handler.update_prediction_correctness(history, completed, 300.0)

        self.assertEqual(result.loc[0, "correct?"], 1)
        self.assertEqual(result.loc[0, "model correct?"], 0)

    def test_new_history_uses_stable_ids_and_records_result_lineage(self):
        history = pd.DataFrame(
            [
                {
                    "date": "2025-01-01",
                    "fighter name": "A",
                    "opponent name": "B",
                    "fighter id": "fighter-a",
                    "opponent id": "fighter-b",
                    "forecast fighter odds": "-150",
                    "predicted fighter odds": "-150",
                    "best fighter bookie": "",
                    "best opponent bookie": "",
                    "fighter bet bankroll percentage": 0.0,
                    "opponent bet bankroll percentage": 0.0,
                }
            ]
        )
        completed = pd.DataFrame(
            [
                {
                    "date": "2025-01-01",
                    "fighter": "A",
                    "opponent": "B",
                    "fighter_url": "http://ufcstats.com/fighter-details/not-a",
                    "opponent_url": "http://ufcstats.com/fighter-details/not-b",
                    "fight_url": "http://ufcstats.com/fight-details/wrong-fight",
                    "result": "L",
                },
                {
                    "date": "2025-01-01",
                    "fighter": "Renamed A",
                    "opponent": "Renamed B",
                    "fighter_url": "http://ufcstats.com/fighter-details/fighter-a",
                    "opponent_url": "http://ufcstats.com/fighter-details/fighter-b",
                    "fight_url": "http://ufcstats.com/fight-details/right-fight",
                    "result": "W",
                },
            ]
        )
        handler = DataHandler.__new__(DataHandler)
        handler.odds_getter = OddsGetter()

        result = handler.update_prediction_correctness(history, completed, 300.0)

        self.assertEqual(result.loc[0, "correct?"], 1)
        self.assertEqual(result.loc[0, "fight id"], "right-fight")
        self.assertEqual(result.loc[0, "actual result"], "W")

    def test_odds_outage_does_not_abort_core_predictions(self):
        class BrokenOddsGetter:
            def make_odds_df(self):
                raise RuntimeError("fixture outage")

        predictions = pd.DataFrame(
            [{"fighter name": "A", "opponent name": "B"}]
        )
        handler = DataHandler.__new__(DataHandler)
        handler.odds_getter = BrokenOddsGetter()

        result = handler.save_fightoddsio_to_vegas_odds_json_and_merge_with_predictions_df(
            predictions
        )

        self.assertEqual(result.loc[0, "odds source status"], "unavailable")

    def test_ambiguous_odds_match_does_not_abort_core_predictions(self):
        class AmbiguousOddsGetter:
            def make_odds_df(self):
                return pd.DataFrame(
                    [
                        {
                            "fighter name": "A",
                            "opponent name": "B",
                            "average bookie odds": [-110, -110],
                        },
                        {
                            "fighter name": "A",
                            "opponent name": "B",
                            "average bookie odds": [-105, -115],
                        },
                    ]
                )

        predictions = pd.DataFrame(
            [{"fighter name": "A", "opponent name": "B"}]
        )
        handler = DataHandler.__new__(DataHandler)
        handler.odds_getter = AmbiguousOddsGetter()
        handler.bookies = []
        handler.json_data = {"vegas_odds": pd.DataFrame()}

        result = handler.save_fightoddsio_to_vegas_odds_json_and_merge_with_predictions_df(
            predictions
        )

        self.assertEqual(result.loc[0, "odds source status"], "ambiguous")

    def test_malformed_odds_schema_does_not_abort_core_predictions(self):
        class MalformedOddsGetter:
            def make_odds_df(self):
                return pd.DataFrame([{"unexpected": "field"}])

        predictions = pd.DataFrame(
            [{"fighter name": "A", "opponent name": "B"}]
        )
        handler = DataHandler.__new__(DataHandler)
        handler.odds_getter = MalformedOddsGetter()
        handler.bookies = []
        handler.json_data = {"vegas_odds": pd.DataFrame()}

        result = handler.save_fightoddsio_to_vegas_odds_json_and_merge_with_predictions_df(
            predictions
        )

        self.assertEqual(result.loc[0, "odds source status"], "unavailable")

    def test_timestamped_market_consensus_is_primary_without_enabling_bets(self):
        class StaticOddsGetter(OddsGetter):
            def make_odds_df(self):
                return pd.DataFrame(
                    [
                        {
                            "fighter name": "A",
                            "opponent name": "B",
                            "fighter BookA": "+120",
                            "opponent BookA": "-140",
                            "average bookie probability": 0.47,
                            "average bookie odds": [113, -113],
                        }
                    ]
                )

        predictions = pd.DataFrame(
            [
                {
                    "date": "2025-01-01",
                    "fighter name": "A",
                    "opponent name": "B",
                    "model id": "model-fixture",
                    "model probability": 0.6,
                    "predicted fighter odds": "-150",
                    "predicted opponent odds": "+150",
                    "forecast probability": 0.6,
                    "forecast source": "stats_model",
                }
            ]
        )
        handler = DataHandler.__new__(DataHandler)
        handler.odds_getter = StaticOddsGetter()
        handler.bookies = ["BookA"]
        handler.json_data = {"vegas_odds": pd.DataFrame()}

        result = handler.save_fightoddsio_to_vegas_odds_json_and_merge_with_predictions_df(
            predictions
        )

        self.assertEqual(result.loc[0, "forecast source"], "market_no_vig_consensus")
        self.assertAlmostEqual(result.loc[0, "forecast probability"], 0.47)
        self.assertEqual(
            result.loc[0, "betting status"],
            "disabled_pending_market_relative_validation",
        )
        self.assertTrue(result.loc[0, "odds observed at"])
        self.assertTrue(pd.isna(result.loc[0, "fighter bet bankroll percentage"]))


if __name__ == "__main__":
    unittest.main()
