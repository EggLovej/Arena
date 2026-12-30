import copy
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from game import Game
from game_types import PLAYERS as SEATS
from game_types import RED, BaseDefinition, EdgeDefinition
from ml.evaluation.evaluate import FIRST_EVALUATION_SEED, rank
from ml.map_generator import generate_map
from ml.models.interface import padded_length
from ml.models.orders import measure
from ml.play.players import keeps_memory, load_player
from ml.tests import example_network
from ml.tests.test_selfplay import fake_trajectory
from ml.training.all_seats import (
    FORECASTS,
    AllSeatsSettings,
    holders_later,
    judge,
    learn,
    train_all_seats,
)
from ml.training.matches import Matches, pieces, read
from ml.training.runlog import read_metrics
from ml.training.selfplay import SelfPlaySettings, judge_moves


PLAYERS = (2, 3, 2, 4)
FOLDER = ("ml.networks.example.network", "ml.networks.example.numpy_network")  # as if it had one


def record(network, matches=12, looks=80, seconds=12.0):
    """Matches short enough to end while they are recorded. With three players they start as good as
    decided: one base each, of very different strength."""

    def short(seed, players, wedges):
        generated = generate_map(seed, players=players, wedges=wedges)
        definition = replace(generated.definition, time_limit=seconds)
        if players == 3:
            strength = zip("abc", SEATS, (30, 4, 5), (3.0, 0.1, 0.2))
            bases = tuple(BaseDefinition(name, seat, units, rate, 0, 0) for name, seat, units, rate in strength)
            edges = tuple(EdgeDefinition(*ends, 1.0) for ends in ("ab", "bc", "ca"))
            definition = replace(definition, bases=bases, edges=edges)
        return replace(generated, definition=definition)

    with mock.patch("ml.training.matches.generate_map", short):
        running = Matches(matches, PLAYERS, np.random.default_rng(0))
        return running.play(network, looks, torch.Generator().manual_seed(0))


def odds(network, recording):
    """The log-probability of every order recorded, [looks, matches, players]."""

    found = np.zeros_like(recording.chance)
    for look in range(len(found)):
        for piece in pieces(recording.boards, recording.where[look]):
            inputs, start, _ = read(network, recording.boards, recording.where[look, piece], found.shape[2], "cpu")
            orders = (torch.from_numpy(part[look, piece]).long() for part in (recording.routes, recording.units))
            with torch.no_grad():
                chance, _ = measure(network, network.look(inputs), start, *orders)
            found[look, piece] = chance.sum(dim=1)
    return found


class RecordingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.network = example_network.Network()
        cls.recording = record(cls.network)

    def position(self, look, match):
        board, row = self.recording.where[look, match]
        engine, positions = self.recording.boards[board]
        return engine, positions[row : row + 1].copy()

    def test_every_position_leads_to_the_next_until_the_match_ends(self):
        recording, lengths, knocked_out = self.recording, [], 0
        looks, matches = recording.ended.shape
        for match in range(matches):
            for look in range(looks):
                engine, position = self.position(look, match)
                count = len(engine.players)
                self.assertEqual(count, PLAYERS[match % len(PLAYERS)])
                playing = position["held"][0, 1:] > 0
                engine.play(position, *(part[look, match, :, :count][None] for part in (recording.routes, recording.units)))
                np.testing.assert_array_equal(recording.owner[look, match, : len(engine.growth)], position["owner"][0])
                self.assertTrue((recording.owner[look, match, len(engine.growth) :] == -1).all())

                over, fell = bool(position["over"][0]), position["fell"]
                self.assertEqual(recording.ended[look, match], over)
                out = playing & ((fell[0] > 0) | over)
                knocked_out += (out & (fell[0] > 0)).sum()
                self.assertEqual(recording.settled[look, match, :count].tolist(), out.tolist())
                production = np.bincount(position["owner"][0], engine.growth, minlength=count + 1)[None, 1:]
                placed = np.where(out, rank(fell, production)[0], 0)
                np.testing.assert_allclose(np.where(out, recording.result[look, match, :count], 0), placed, atol=1e-6)
                following, after = self.position(look + 1, match)
                if over:
                    lengths.append((count, position["tick"][0], (fell == 0).sum() > 1))
                    self.assertEqual(after["tick"][0], 0)
                else:
                    self.assertIs(following, engine)
                    self.assertEqual(after.tobytes(), position.tobytes())
        self.assertGreater(len(lengths), matches)
        self.assertEqual(sorted(recording.lengths), sorted(lengths))
        self.assertEqual({timed_out for *_, timed_out in lengths}, {True, False})
        self.assertGreater(knocked_out, matches // 4)
        # Several matches share a map, though not all of them.
        self.assertIn(len(recording.boards), range(4, len(lengths)))

    def test_the_odds_recorded_are_those_measured_again(self):
        np.testing.assert_allclose(odds(self.network, self.recording), self.recording.chance, atol=1e-4)

    def test_the_network_reads_only_a_few_shapes_and_not_too_much_at_once(self):
        boards, places = self.recording.boards, self.recording.where.reshape(-1, 2)[::7]
        most = 16 * 20**2
        with mock.patch("ml.training.matches.PIECE", 16), mock.patch("ml.training.matches.PAIRS", most):
            parts = pieces(boards, places)
        self.assertEqual(sorted(np.concatenate(parts)), list(range(len(places))))
        for part in parts:
            inputs, start, bases = read(self.network, boards, places[part], 4, "cpu")
            for length in (bases, start["source"].shape[1]):
                self.assertEqual(length, padded_length(length))
            self.assertEqual(inputs["players"].shape[1], 4)
            self.assertLessEqual(len(part) * max(len(boards[board][0].growth) for board in places[part, 0]) ** 2, most)

    def test_orders_are_judged_as_todays_trainer_judges_moves(self):
        recording, random = copy.copy(self.recording), np.random.default_rng(0)
        recording.value = random.uniform(-1, 1, recording.value.shape).astype(np.float32)
        settings = {"discount": 0.99, "lookahead": 0.9}
        length = 4  # ticks between looks
        advantage, expected = judge(recording, length, AllSeatsSettings(**settings))
        looks, matches, players = advantage.shape
        judged = 0
        for match, player in np.ndindex(matches, players):
            begins = 0
            for end in np.flatnonzero(recording.settled[:, match, player]):
                seat = slice(begins, end + 1), match, player
                ticks = [length * look for look in range(begins, end + 1)]
                result = float(recording.result[end, match, player])
                trajectory = fake_trajectory(ticks, recording.value[seat], result, end_tick=length * (end + 1))
                today = judge_moves(trajectory, 2, SelfPlaySettings(**settings))
                np.testing.assert_allclose((advantage[seat], expected[seat]), today, atol=1e-5)
                judged += 1
                begins = np.flatnonzero(np.append(recording.ended[end:, match], True))[0] + end + 1
        self.assertGreater(judged, matches)
        # Cut off before the result: what the network expects at the end is as good as a result there.
        last = np.where(recording.settled[-1], recording.result[-1], recording.value[-1])
        np.testing.assert_allclose(expected[-1], 0.99**length * last, rtol=1e-5)

    def test_a_lesson_is_told_who_holds_the_bases_later(self):
        looks, matches = self.recording.ended.shape
        holders = holders_later(self.recording, example_network.TICKS)
        for number, ahead in enumerate(FORECASTS):
            ahead //= example_network.TICKS
            self.assertLess(ahead, looks)
            for look, match in np.ndindex(looks, matches):
                expected = -1  # not recorded, or not for longer matches
                if look + ahead <= looks:
                    ended = np.flatnonzero(self.recording.ended[look : look + ahead, match])
                    expected = self.recording.owner[look + (ended[0] if len(ended) else ahead - 1), match]
                self.assertTrue((holders[look, match, :, number] == expected).all(), (look, match, number))


class LearningTests(unittest.TestCase):
    settings = AllSeatsSettings(batch_size=64, passes=3, max_policy_change=1.0)

    def setUp(self):
        torch.manual_seed(0)
        self.network = example_network.Network()
        self.recording = record(self.network)

    def learn(self, network, settings, optimizer=torch.optim.Adam, rate=0.01, bonus=0.0):
        rng = np.random.default_rng(0)
        return learn(network, optimizer(network.parameters(), rate), self.recording, settings, bonus, rng, "cpu")

    def test_orders_that_turned_out_well_become_more_likely_and_the_value_learns(self):
        # As if every look settled everything: in the first quarter of the matches well for whoever waited
        # and badly for all others, in the rest a little the other way, which is too little to learn from.
        waited, matches = self.recording.routes[:, :, 0] < 0, np.arange(12)[None, :, None]
        self.recording.value[:] = 0
        self.recording.settled[:] = True
        self.recording.result[:] = np.where(waited, 1, -1) * np.where(matches < 3, 1, -0.2)
        learned = self.learn(self.network, self.settings)
        change = odds(self.network, self.recording) - self.recording.chance
        chose = self.recording.chance < 0
        self.assertGreater(change[chose & waited].mean(), 0.01)
        self.assertLess(change[chose & ~waited].mean(), -0.01)
        self.assertGreater(learned["policy change/per update"], 0)
        self.assertGreater(learned["value error/always saying 0"], 0)
        self.assertEqual(learned["value error/of the network"], learned["value error/always saying 0"])

        # Each from its own share of the positions: without it, only the other one is learned.
        for off in ("moves_share", "lesson_share"):
            network = copy.deepcopy(self.network)
            self.learn(network, replace(self.settings, **{off: 0.0}))
            for name, weight in network.state_dict().items():
                stays = torch.equal(weight, self.network.state_dict()[name])
                self.assertEqual(stays, name.startswith("placement") == (off == "lesson_share"), (off, name))

    def test_the_entropy_bonus_keeps_the_network_undecided(self):
        self.recording.value[:] = self.recording.result[:] = 0  # nothing turned out better than anything else
        before, after = (self.learn(self.network, self.settings, bonus=1.0)["entropy/of the policy"] for _ in range(2))
        self.assertGreater(after, before)

    def test_the_policy_moves_only_so_far_in_an_update(self):
        steps = []
        for limit in (1.0, 1e-6):
            network = copy.deepcopy(self.network)
            with mock.patch.object(torch.optim.Adam, "step", autospec=True, side_effect=torch.optim.Adam.step) as step:
                self.learn(network, replace(self.settings, max_policy_change=limit))
            steps.append(step.call_count)
        self.assertGreater(steps[0], steps[1])

    def test_a_batch_is_learned_the_same_in_pieces(self):
        def weights(piece):
            network = copy.deepcopy(self.network)
            with mock.patch("ml.training.matches.PIECE", piece):
                self.learn(network, self.settings, torch.optim.SGD, 0.1)
            return torch.nn.utils.parameters_to_vector(network.parameters())

        torch.testing.assert_close(weights(5), weights(64), rtol=0, atol=1e-4)

    def test_a_batch_with_broken_numbers_is_skipped(self):
        self.recording.value[:] = np.nan
        before = copy.deepcopy(self.network.state_dict())
        learned = self.learn(self.network, self.settings)
        self.assertGreater(learned["learning problems/batches skipped"], 0)
        for name, weight in self.network.state_dict().items():
            self.assertTrue(torch.equal(weight, before[name]))


@mock.patch.dict(sys.modules, dict.fromkeys(FOLDER, example_network))
class RunTests(unittest.TestCase):
    def test_a_run_ramps_up_stops_goes_on_and_its_network_plays(self):
        settings = AllSeatsSettings(
            updates=3, matches=8, looks=6, players=(2,), batch_size=16, ramp=("1:4:1", "2:2:2"), averaged_updates=2,
            evaluate_every=2, evaluation_maps=1, evaluation_opponents=("aggressive_ai",), workers=1,
        )  # fmt: skip
        with tempfile.TemporaryDirectory() as folder, mock.patch("ml.training.runlog.RUNS_DIRECTORY", Path(folder)), mock.patch("builtins.print"), mock.patch("ml.training.matches.generate_map", wraps=generate_map) as maps:
            with self.assertRaises(ValueError):  # and no folder that keeps the run from starting
                train_all_seats("run", settings)
            how = {"model_name": "example", "device": "cpu"}
            latest = train_all_seats("run", settings, stop_after=1, **how)
            saved = [torch.load(latest, weights_only=True)]
            self.assertEqual(train_all_seats("run", settings, resume=True, **how), latest)
            saved.append(torch.load(latest, weights_only=True))
            self.assertEqual([(part["ticks"], part["orders"]) for part in saved], [(4, 1), (2, 2)])
            self.assertEqual([len(part["history"]) for part in saved], [2, 2])
            self.assertEqual(saved[1]["history"][-1]["updates"], 3)
            self.assertEqual([entry["round"] for entry in read_metrics("run")], [1, 2, 3])
            self.assertIn("score/vs aggressive_ai", read_metrics("run")[1])
            self.assertEqual(sorted(path.name for path in latest.parent.glob("*.pt")), ["latest.pt", "round_0002.pt", "round_0003.pt"])
            # What plays is the average, here of the last update's weights and the average before.
            for name, weight in saved[1]["training_state"]["weights"].items():
                self.assertFalse(torch.equal(weight, saved[1]["weights"][name]), name)

            # Going on starts from the last update's weights. Here without positions to learn from.
            idle = replace(settings, updates=4, moves_share=0.0, lesson_share=0.0, evaluation_maps=0)
            train_all_seats("run", idle, resume=True, **how)
            for name, weight in torch.load(latest, weights_only=True)["training_state"]["weights"].items():
                self.assertTrue(torch.equal(weight, saved[1]["training_state"]["weights"][name]), name)

            # No map comes twice, also when going on, and none is one of those for measuring.
            seeds = [call.args[0] for call in maps.call_args_list]
            self.assertEqual(len(set(seeds)), len(seeds))
            self.assertLess(max(seeds), FIRST_EVALUATION_SEED)

            game, name = Game(generate_map(3).definition), f"network:{latest}?temperature=0.5"
            player = load_player(name, seed=0)
            self.assertEqual((player.network.ticks, player.network.orders), (2, 2))
            self.assertTrue(keeps_memory(name))
            for _ in range(200):
                game.step({RED: player(game.view_for(RED))})
            self.assertTrue(game.fleets)

            again = train_all_seats("next", replace(settings, updates=1, ramp=(), evaluation_maps=0), init=latest, device="cpu")
            self.assertEqual(torch.load(again, weights_only=True)["orders"], 2)


if __name__ == "__main__":
    unittest.main()
