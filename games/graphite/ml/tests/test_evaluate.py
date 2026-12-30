import unittest
from dataclasses import replace

from game import Game
from game_types import BLUE, GREEN, NEUTRAL, RED, BaseDefinition, EdgeDefinition, MapDefinition, SendAction
from loading import load_map

from ml.evaluation.evaluate import (
    FIRST_EVALUATION_SEED,
    Evaluation,
    MatchPlan,
    MatchResult,
    evaluate,
    evaluation_maps,
    placements,
    play_match,
)


def duel_map():
    return MapDefinition(
        name="duel",
        width=300,
        height=100,
        bases=(
            BaseDefinition("left", RED, 20, 0, 20, 50),
            BaseDefinition("right", BLUE, 5, 0, 280, 50),
        ),
        edges=(EdgeDefinition("left", "right", 0.2),),
    )


def wait(state):
    return None


def results_with(outcomes, opponent="aggressive_ai", map_set="generated"):
    results = {"win": 1.0, "draw": 0.0, "loss": -1.0}
    return [
        MatchResult(MatchPlan(map_set, str(index), RED, opponent, 0), results[outcome], 60.0, outcome == "draw")
        for index, outcome in enumerate(outcomes)
    ]


class PlacementTests(unittest.TestCase):
    def test_a_1v1_is_won_lost_or_drawn(self):
        def attack(state):
            return SendAction("left", "right", 20) if state.tick == 0 else None

        won, results = play_match(duel_map(), (attack, wait))
        self.assertEqual(results, {RED: 1.0, BLUE: -1.0})
        self.assertLess(won.time_seconds, 1.0)

        timed_out, results = play_match(duel_map(), (wait, wait), max_seconds=2.0)
        self.assertEqual(results, {RED: 0.0, BLUE: 0.0})
        self.assertAlmostEqual(timed_out.time_seconds, 2.0)
        # A map with a time limit of its own keeps it.
        longer, _ = play_match(replace(duel_map(), time_limit=3.0), (wait, wait), max_seconds=2.0)
        self.assertAlmostEqual(longer.time_seconds, 3.0)

    def test_more_players_are_ranked_by_knockout_then_production(self):
        game = Game(load_map("triangle"))
        for base in game.bases.values():
            if base.owner == RED:
                base.owner = NEUTRAL
        # Out first is last; the two still in share the two places above while level.
        self.assertEqual(placements(game, {RED: 5}), {RED: -1.0, BLUE: 0.5, GREEN: 0.5})
        # At the time limit the one with more production places first, so waiting does not pay.
        next(base for base in game.bases.values() if base.owner == GREEN).production_rate += 1
        self.assertEqual(placements(game, {RED: 5}), {RED: -1.0, BLUE: 0.0, GREEN: 1.0})


class SummaryTests(unittest.TestCase):
    def test_score_counts_draws_as_half(self):
        summary = Evaluation("x", results_with(["win", "win", "draw", "loss"])).summary()
        self.assertEqual((summary.games, summary.wins), (4, 2))
        self.assertAlmostEqual(summary.score, 0.625)
        self.assertAlmostEqual(summary.decided, 0.75)

    def test_margin_shrinks_with_more_games_and_is_never_zero(self):
        few = Evaluation("x", results_with(["loss"] * 10)).summary()
        many = Evaluation("x", results_with(["loss"] * 1000)).summary()
        self.assertGreater(few.margin, many.margin)
        self.assertGreater(many.margin, 0)

    def test_summary_can_be_split_by_opponent_and_map_set(self):
        results = results_with(["win", "win"], "aggressive_ai", "bundled")
        results += results_with(["loss", "loss", "loss"], "strategic_ai", "generated")
        evaluation = Evaluation("x", results)
        self.assertEqual(evaluation.summary(opponent="aggressive_ai").score, 1.0)
        self.assertEqual(evaluation.summary(opponent="strategic_ai").score, 0.0)
        self.assertEqual(evaluation.summary(map_set="bundled").games, 2)
        self.assertEqual(evaluation.summary().games, 5)
        self.assertIn("vs strategic_ai", evaluation.table())
        self.assertIn("overall", evaluation.table())


class EvaluateTests(unittest.TestCase):
    def test_evaluation_maps_seat_the_players_and_are_reserved(self):
        maps = evaluation_maps(generated_maps=5)
        bundled = [key for map_set, key in maps if map_set == "bundled"]
        generated = [int(key) for map_set, key in maps if map_set == "generated"]
        self.assertIn("classic", bundled)
        self.assertNotIn("triangle", bundled)
        self.assertIn(("bundled", "triangle"), evaluation_maps(players=3))
        self.assertFalse(any(name.startswith("generated_") for name in bundled))
        self.assertEqual(generated, list(range(FIRST_EVALUATION_SEED, FIRST_EVALUATION_SEED + 5)))
        # Skipping the usual maps reaches fresh ones.
        fresh = evaluation_maps(5, bundled_maps=False, skip_generated=30)
        self.assertEqual(fresh, [("generated", str(FIRST_EVALUATION_SEED + 30 + i)) for i in range(5)])

    def test_every_pairing_is_played_from_every_seat(self):
        seen = []
        evaluation = evaluate(
            "strategic_ai",
            opponents=["aggressive_ai", "careful_ai"],
            generated_maps=2,
            bundled_maps=False,
            workers=1,
            players=(2, 3),
            on_progress=lambda results, total: seen.append((len(results), total)),
        )
        games = 2 * 2 * (2 + 3)  # opponents, maps and seats
        self.assertEqual(seen, [(count, games) for count in range(1, games + 1)])
        plans = {(r.plan.opponent, r.plan.map_key, r.plan.players, r.plan.candidate_seat) for r in evaluation.results}
        self.assertEqual(len(plans), games)
        self.assertIn("with 3 players", evaluation.table())
        # The strongest scripted AI should clearly beat the two simple ones.
        self.assertGreater(evaluation.summary().score, 0.7)

    def test_parallel_run_matches_a_single_worker(self):
        settings = dict(opponents=["aggressive_ai"], generated_maps=2, bundled_maps=False, max_seconds=30)
        single = evaluate("untrained", workers=1, **settings)
        parallel = evaluate("untrained", workers=2, **settings)
        self.assertEqual(single.results, parallel.results)


if __name__ == "__main__":
    unittest.main()
