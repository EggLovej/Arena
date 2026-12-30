"""What Tempo promises beyond what every network of its kind has to do (test_networks.py)."""

import dataclasses
import unittest

import numpy as np
import torch

from ml.engine import Engine
from ml.looks import launches, stack
from ml.map_generator import generate_map
from ml.models.orders import measure
from ml.networks.tempo.network import Network
from ml.tests.test_networks import play, tensors


class TempoTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.network = Network(width=32, layers=2, heads=4).eval()

    @torch.no_grad()
    def judge(self, engine, positions, routes, units, results):
        """The value, the odds and the entropy of these orders, and the lesson with the owners of now."""

        look = self.network.look(tensors(self.network.inputs(engine, positions)))
        start = tensors(launches(engine, positions, self.network.orders))
        odds = measure(self.network, look, start, torch.from_numpy(routes), torch.from_numpy(units))
        owners = torch.from_numpy(positions["owner"][..., None].repeat(2, axis=2))
        return self.network.value(look), *odds, self.network.lesson(look, start["players"], results, owners)

    def test_every_player_is_judged_alike(self):
        """Who sits in which seat makes no difference: with two of three seats swapped, so is all it says.
        After 20 s of play the players differ enough that a mix-up would show."""

        definition = generate_map(0, players=3).definition
        first, second, _ = Engine(definition).players
        swap = {first: second, second: first}
        bases = tuple(dataclasses.replace(base, owner=swap.get(base.owner, base.owner)) for base in definition.bases)
        engine, swapped = Engine(definition), Engine(dataclasses.replace(definition, bases=bases))
        others, order, results = swapped.start(2), [1, 0, 2], torch.tensor([[1.0, 0.0, -1.0], [-1.0, 0.5, 0.0]])
        for positions, *orders in play(self.network, engine, matches=2, looks=40):
            swapped_orders = [part[..., order] for part in orders]
            *here, lesson = self.judge(engine, positions, *orders, results)
            *there, other_lesson = self.judge(swapped, others, *swapped_orders, results[:, order])
            for found, other in zip((*here, lesson), (*(part[..., order] for part in there), other_lesson)):
                torch.testing.assert_close(found, other, atol=1e-5, rtol=1e-5)
            swapped.play(others, *swapped_orders)

    @torch.no_grad()
    def test_the_lesson_counts_what_is_known(self):
        """It is least when the results are what the network said, and unknown bases and players who are
        out add nothing."""

        engines = [Engine(generate_map(seed, players=2 + seed).definition) for seed in range(3)]
        parts = [(engine, play(self.network, engine, matches=4, looks=7)[-1][0]) for engine in engines]
        look = self.network.look(tensors(stack([self.network.inputs(*part) for part in parts])))
        players = torch.from_numpy(stack([launches(*part, 1) for part in parts])["players"])
        said = self.network.value(look)
        owners = [np.repeat(positions["owner"][..., None], 2, axis=2) + 1 for _, positions in parts]
        owners = torch.from_numpy(stack([{"owners": part} for part in owners])["owners"]) - 1

        right = self.network.lesson(look, players, said, owners)
        wrong = self.network.lesson(look, players, said + 0.5, owners)
        torch.testing.assert_close(wrong - right, torch.full_like(right, 0.5 * 0.5**2))
        self.assertTrue((right > 0).all())
        out = self.network.lesson(look, players, torch.where(players, said, 9.0), torch.full_like(owners, -1))
        torch.testing.assert_close(out, torch.zeros_like(out))


if __name__ == "__main__":
    unittest.main()
