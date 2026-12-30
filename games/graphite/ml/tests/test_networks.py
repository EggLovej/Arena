"""What a network that answers for every player at once has to do for the shared code to train and play it."""

import unittest
from collections import Counter

import numpy as np
import torch

from game import Game
from loading import load_map
from ml.engine import Engine
from ml.looks import launches, stack
from ml.map_generator import generate_map
from ml.models.orders import draw, measure
from ml.networks.relay.network import Network as Relay
from ml.networks.relay.numpy_network import NumpyNetwork as NumpyRelay
from ml.networks.tempo.network import Network as Tempo
from ml.networks.tempo.numpy_network import NumpyNetwork as NumpyTempo
from ml.play.order_agent import OrderAgent
from ml.play.order_agent import draw as numpy_draw
from ml.tests import example_network
from ml.tests.test_engine import crossing


EXAMPLE = (example_network.Network, example_network.NumpyNetwork)
NETWORKS = (
    EXAMPLE,
    (Relay, NumpyRelay),
    (Tempo, NumpyTempo),
    # A new folder in ml/networks/ joins here.
)


def build(pair):
    """The network with random weights, the same every time, and its numpy copy."""

    Network, NumpyNetwork = pair
    torch.manual_seed(0)
    network = Network().eval()
    return network, NumpyNetwork({name: weight.numpy() for name, weight in network.state_dict().items()})


def tensors(arrays):
    return {name: torch.from_numpy(array) for name, array in arrays.items()}


@torch.no_grad()
def play(network, engine, matches, looks):
    """The network against itself: per look the positions, and the routes and units everyone orders."""

    generator, positions, played = torch.Generator().manual_seed(0), engine.start(matches), []
    for _ in range(looks):
        look = network.look(tensors(network.inputs(engine, positions)))
        start = tensors(launches(engine, positions, network.orders))
        routes, units = (part.numpy() for part in draw(network, look, start, generator=generator)[:2])
        played.append((positions.copy(), routes, units))
        engine.play(positions, routes, units)
    return played


class NetworkTests(unittest.TestCase):
    def setUp(self):
        generated = (generate_map(seed, players=2 + seed).definition for seed in range(3))
        self.engines = [Engine(definition) for definition in (load_map("crossroads"), crossing(), *generated)]

    def busy_looks(self, network):
        """Positions with fleets on their way, a list of (engine, positions) for maps of several sizes and
        player counts, and all of them as one batch: inputs, launches, and the routes and units ordered."""

        parts, orders = [], []
        for engine in self.engines:
            positions, routes, units = map(np.concatenate, zip(*play(network, engine, matches=2, looks=30)[9::10]))
            parts.append((engine, positions))
            orders.append({"routes": routes + 1, "units": units})
        inputs = stack([network.inputs(*part) for part in parts])
        start = stack([launches(*part, network.orders) for part in parts])
        orders = tensors(stack(orders))
        return parts, tensors(inputs), tensors(start), orders["routes"] - 1, orders["units"]

    def play_on(self, engine, positions, routes, units):
        """Play a look's orders, each of which its player must be able to give when it leaves."""

        for order in range(routes.shape[1]):
            route, sent = routes[:, order], (routes[:, order] >= 0) & (positions["over"] == 0)[:, None]
            source = engine.routes[route, 0]
            holder, there = (np.take_along_axis(positions[name], source, axis=1) for name in ("owner", "units"))
            self.assertTrue((holder == np.arange(1, len(engine.players) + 1))[sent].all())
            self.assertTrue((there + 1e-9 >= units[:, order])[sent].all())
            self.assertFalse((sent[:, None] & (routes[:, :order] == route[:, None])).any(), "a route twice")
            engine.play(positions, route[:, None], units[:, order : order + 1])

    def test_every_order_can_leave_as_drawn(self):
        for network, _ in map(build, NETWORKS):
            for engine in self.engines:
                for positions, routes, units in play(network, engine, matches=8, looks=60):
                    self.play_on(engine, positions, routes, units)
                    waited = np.maximum.accumulate(routes < 0, axis=1)
                    self.assertTrue((routes[waited] < 0).all(), "an order after a wait")
                self.assertTrue((routes >= 0).any())

    def test_scores_are_the_same_in_numpy_and_in_a_batch(self):
        random = np.random.default_rng(0)
        for network, copy in map(build, NETWORKS):
            parts, inputs, start, *_ = self.busy_looks(network)
            shape = start["source"].shape
            most, sent = (torch.from_numpy(random.integers(0, high, shape).astype(np.float32)) for high in (40, 4))
            sent[start["holder"] == 0] = 0
            for order in range(network.orders):
                with torch.no_grad():
                    batch = network.score(network.look(inputs), order, most, sent)
                row = 0
                for engine, positions in parts:
                    for position in np.split(positions, len(positions)):
                        routes, players = len(engine.routes), len(engine.players)
                        look = copy.look(copy.inputs(engine, position))
                        alone = copy.score(look, order, *(part[row : row + 1, :routes].numpy() for part in (most, sent)))
                        for name, size in (("wait", players), ("route", routes), ("curves", routes)):
                            found, expected = getattr(alone, name)[0], getattr(batch, name)[row, :size].numpy()
                            np.testing.assert_allclose(found, expected, rtol=1e-4, atol=1e-4, err_msg=name)
                        row += 1

    def test_a_players_odds_do_not_tell_what_the_others_order(self):
        for network, _ in map(build, NETWORKS):
            _, inputs, start, routes, units = self.busy_looks(network)
            with torch.no_grad():
                look = network.look(inputs)
                together, _ = measure(network, look, start, routes, units)
                self.assertTrue((together[routes[:, : network.orders] >= 0] < 0).all())
                for player in range(routes.shape[2]):
                    others = torch.arange(routes.shape[2]) != player
                    alone, _ = measure(network, look, start, routes.masked_fill(others, -1), units)
                    torch.testing.assert_close(alone[..., player], together[..., player])

    def test_a_lesson_is_the_same_in_a_batch(self):
        """Whatever the values of players who are out say, and the bases a smaller map doesn't have."""

        for network, _ in map(build, NETWORKS):
            parts, inputs, start, *_ = self.busy_looks(network)
            players, random = start["players"], torch.Generator().manual_seed(0)
            size = max(len(engine.growth) for engine, _ in parts)
            results = 2 * torch.rand(players.shape, generator=random) - 1
            owners = torch.randint(-1, 3, (len(players), size, 2), generator=random)
            sizes = [(len(engine.players), len(engine.growth)) for engine, positions in parts for _ in positions]
            for row, (_, bases) in enumerate(sizes):
                owners[row, bases:] = -1
            look = network.look(inputs)
            values, wrong = network.value(look), network.lesson(look, players, results, owners)
            wrong.sum().backward()
            self.assertTrue(all(torch.isfinite(weight.grad).all() for weight in network.parameters() if weight.grad is not None))
            row = 0
            for engine, positions in parts:
                for position in np.split(positions, len(positions)):
                    count, bases = sizes[row]
                    here = slice(row, row + 1)
                    alone = network.look(tensors(network.inputs(engine, position)))
                    known = (players[here, :count], results[here, :count], owners[here, :bases])
                    still_in = players[row, :count]
                    torch.testing.assert_close(network.value(alone)[0][still_in], values[row, :count][still_in], rtol=1e-4, atol=1e-4)
                    torch.testing.assert_close(network.lesson(alone, *known), wrong[here], rtol=1e-4, atol=1e-4)
                    row += 1

    def test_orders_are_drawn_as_often_as_measured(self):
        """In PyTorch and in numpy: the ten lists a player draws most often, against their probabilities.
        That is up to the shared code, so one network is enough."""

        (network, copy), engine, draws = build(EXAMPLE), self.engines[0], 6000
        position = engine.start(1)
        inputs, start = (
            tensors({name: np.repeat(array, draws, axis=0) for name, array in arrays.items()})
            for arrays in (network.inputs(engine, position), launches(engine, position, network.orders))
        )
        with torch.no_grad():
            look = network.look(inputs)
            routes, units, _ = draw(network, look, start, generator=torch.Generator().manual_seed(0))
            chance = measure(network, look, start, routes, units)[0][..., 0].sum(dim=1).exp().tolist()
        lists = [
            tuple((route, amount) for route, amount in zip(*rows) if route >= 0)
            for rows in zip(routes[..., 0].tolist(), units[..., 0].tolist())
        ]
        generator = np.random.default_rng(0)
        in_numpy = Counter(tuple(numpy_draw(copy, engine, position, 1, generator=generator)) for _ in range(draws))
        for orders, count in Counter(lists).most_common(10):
            expected = draws * chance[lists.index(orders)]
            for found in (count, in_numpy[orders]):
                self.assertLess(abs(found - expected), 4 * expected**0.5, orders)

    def test_a_bot_orders_the_same_from_its_view_as_from_the_engine(self):
        for _, copy in map(build, NETWORKS):
            definition = generate_map(1, players=3).definition
            engine, game = Engine(definition), Game(definition)
            position, seats = engine.start(1), len(engine.players)
            bots = {player: OrderAgent(copy, seed=seat) for seat, player in enumerate(engine.players)}
            generators = [np.random.default_rng(seat) for seat in range(seats)]
            for _ in range(100):
                moves = np.full((2, 1, copy.ticks, seats), -1)
                for seat, generator in enumerate(generators):
                    orders = numpy_draw(copy, engine, position, seat + 1, generator=generator)
                    moves[:, 0, : len(orders), seat] = np.reshape(orders, (-1, 2)).T
                self.play_on(engine, position, *moves)
                for _ in range(copy.ticks):
                    refused = game.step({player: bot(game.view_for(player)) for player, bot in bots.items()})
                    self.assertEqual(refused, {})
                self.assertEqual(position["units"][0].tolist(), [base.units for base in game.bases.values()])
            self.assertTrue(game.fleets)


if __name__ == "__main__":
    unittest.main()
