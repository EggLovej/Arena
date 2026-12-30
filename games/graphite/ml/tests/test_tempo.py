"""What Tempo promises beyond what every network of its kind has to do (test_networks.py)."""

import dataclasses
import unittest

import numpy as np
import torch

from ml.engine import Engine
from ml.looks import launches, stack
from ml.map_generator import generate_map
from ml.models.orders import draw
from ml.networks.tempo.network import Network
from ml.tests.test_networks import tensors


class TempoTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.network = Network(width=32, layers=2, heads=4).eval()

    def look(self, engine, positions):
        return self.network.look(tensors(self.network.inputs(engine, positions)))

    @torch.no_grad()
    def busy(self, engine):
        """Four matches of the network against itself, three seconds in."""

        positions, generator = engine.start(4), torch.Generator().manual_seed(0)
        for _ in range(6):
            start = tensors(launches(engine, positions, self.network.orders))
            routes, units = draw(self.network, self.look(engine, positions), start, generator=generator)
            engine.play(positions, routes.numpy(), units.numpy())
        return positions

    @torch.no_grad()
    def test_every_player_is_judged_alike(self):
        """Who sits in which seat makes no difference: with two of three seats swapped, so are the values."""

        definition = generate_map(0, players=3).definition
        first, second, _ = Engine(definition).players
        swap = {first: second, second: first}
        bases = tuple(dataclasses.replace(base, owner=swap.get(base.owner, base.owner)) for base in definition.bases)
        engine, swapped = Engine(definition), Engine(dataclasses.replace(definition, bases=bases))
        positions, others = engine.start(1), swapped.start(1)
        order = [1, 0, 2]
        for _ in range(8):
            look, other = self.look(engine, positions), self.look(swapped, others)
            torch.testing.assert_close(self.network.value(look), self.network.value(other)[:, order], atol=1e-5, rtol=0)
            start = tensors(launches(engine, positions, self.network.orders))
            routes, units = (part.numpy() for part in draw(self.network, look, start))
            engine.play(positions, routes, units)
            swapped.play(others, routes[..., order], units[..., order])

    @torch.no_grad()
    def test_the_lesson_counts_what_is_known(self):
        """It is least when the results are what the network said, unknown bases and players who are out
        add nothing, and a position learns the same in a batch with larger maps."""

        engines = [Engine(generate_map(seed, players=2 + seed).definition) for seed in range(3)]
        parts = [(engine, self.busy(engine)) for engine in engines]
        batch = self.network.look(tensors(stack([self.network.inputs(*part) for part in parts])))
        players = torch.from_numpy(stack([launches(*part, 1) for part in parts])["players"])
        said = self.network.value(batch)
        owners = [np.repeat(positions["owner"][..., None], 2, axis=2) + 1 for _, positions in parts]
        owners = torch.from_numpy(stack([{"owners": part} for part in owners])["owners"]) - 1

        right = self.network.lesson(batch, players, said, owners)
        wrong = self.network.lesson(batch, players, said + 0.5, owners)
        torch.testing.assert_close(wrong - right, torch.full_like(right, 0.5 * 0.5**2))
        self.assertTrue((right > 0).all())
        out = self.network.lesson(batch, players, torch.where(players, said, 9.0), torch.full_like(owners, -1))
        torch.testing.assert_close(out, torch.zeros_like(out))

        row = 0
        for engine, positions in parts:
            rows, bases, seats = slice(row, row + len(positions)), len(engine.growth), len(engine.players)
            look = self.look(engine, positions)
            alone = self.network.lesson(look, players[rows, :seats], said[rows, :seats] + 0.5, owners[rows, :bases])
            torch.testing.assert_close(alone, wrong[rows], atol=1e-4, rtol=1e-4)
            row = rows.stop


if __name__ == "__main__":
    unittest.main()
