"""What Relay reads and learns from. That it plays is tested with every other network, in test_networks.py."""

import unittest

import numpy as np
import torch

from game import Game
from game_types import NEUTRAL
from loading import load_ai, load_map
from ml.encoding.action_encoder import JUST_ENOUGH, legal_actions
from ml.encoding.state_encoder import BASE_FEATURES, GLOBAL_FEATURES, HORIZON_TICKS, PAIR_FEATURES, ROUTE_FEATURES
from ml.encoding.state_encoder import encode_state, layout_for
from ml.engine import Engine
from ml.looks import stack
from ml.map_generator import generate_map
from ml.networks.relay.inputs import BASE_COLUMNS, PLAYER_COLUMNS, ROUTE_COLUMNS, inputs
from ml.networks.relay.network import Network


# Relay's columns, and the ones they restate when the base, the route's source or the player is "mine".
BASES = {
    "units": "units_linear",
    "production": "production_linear",
    "coming_from_holder": "incoming_mine_linear",
    "coming_from_others": "incoming_enemy_linear",
    "coming_from_largest_other": "incoming_largest_enemy_linear",
    "border": "has_non_mine_neighbour",
    "distance_to_other": "distance_to_enemy",
    **{
        f"in_{ticks}_ticks_{part}": f"in_{ticks}_ticks_{theirs}"
        for ticks in HORIZON_TICKS
        for part, theirs in (("holder", "is_mine"), ("nobody", "is_neutral"), ("other", "is_enemy"), ("units", "units"))
    },
}
ROUTES = {"capture_cost": "capture_cost_linear", "capture_cost_share": "capture_cost_share", "forward": "forward"}
TRAVEL = {"travel": "travel_time"}
PLAYERS = {
    "production_share_vs_strongest": "my_production_share_vs_strongest",
    "units_share_vs_strongest": "my_units_share_vs_strongest",
    "production_share": "my_production_of_all",
    "neutral_production_share": "neutral_production_share",
    "production_rank": "my_production_rank",
    "time": "time",
}


def played(definition, ticks):
    """A match between scripted bots, so many ticks in."""

    game = Game(definition)
    bots = {player: load_ai("strategic_ai") for player in game.players}
    for _ in range(ticks):
        game.step({player: bots[player](game.view_for(player)) for player in game.living_players()})
    return game


class RelayTests(unittest.TestCase):
    def test_reads_of_every_player_what_apex_reads_of_itself(self):
        for definition in (load_map("crossroads"), generate_map(1, players=3).definition):
            game, engine = played(definition, 250), Engine(definition)
            for number, player in enumerate(engine.players, 1):
                view = game.view_for(player)
                layout, position = layout_for(view), engine.position_of(view)
                state, legal = encode_state(view, layout), legal_actions(view, layout)
                found = {name: table[0] for name, table in inputs(engine, position).items()}
                mine = position["owner"][0] == number
                out = mine[engine.routes[:, 0]]
                (source, target), routes = engine.routes[out].T, found["routes"][out]
                back = found["routes"][[engine.routes.tolist().index([b, a]) for a, b in zip(source, target)]]
                self.assertTrue(mine.any() and position["fleets"]["units"].any())
                for table, columns, theirs, names, restated in (
                    (found["bases"][mine], BASE_COLUMNS, state.base_features[mine], BASE_FEATURES, BASES),
                    (routes, ROUTE_COLUMNS, state.route_features[source, target], ROUTE_FEATURES, ROUTES),
                    (routes, ROUTE_COLUMNS, state.pair_features[source, target], PAIR_FEATURES, TRAVEL),
                    (routes, ROUTE_COLUMNS, legal.allowed[source, target], range(99), {"can_capture": JUST_ENOUGH}),
                    (found["players"][number - 1], PLAYER_COLUMNS, state.global_features, GLOBAL_FEATURES, PLAYERS),
                ):
                    for column, name in restated.items():
                        np.testing.assert_allclose(
                            table[..., columns.index(column)], theirs[..., names.index(name)], atol=1e-5, err_msg=column
                        )
                owners = [base.owner for base in view.bases]
                flying = sum(fleet.units for fleet in view.fleets if fleet.owner == player)
                landed = sum(base.units for base in view.bases if base.owner == player)
                for table, columns, column, expected in (
                    (found["bases"], BASE_COLUMNS, "held", [owner != NEUTRAL for owner in owners]),
                    (found["routes"], ROUTE_COLUMNS, "same_owner", [owners[a] == owners[b] for a, b in engine.routes]),
                    (found["players"][number - 1], PLAYER_COLUMNS, "flying_share", flying / (flying + landed)),
                ):
                    np.testing.assert_allclose(table[..., columns.index(column)], expected, atol=1e-5, err_msg=column)
                for column in (*ROUTES, "can_capture"):
                    there = routes[:, ROUTE_COLUMNS.index(f"back_{column}")]
                    np.testing.assert_array_equal(there, back[:, ROUTE_COLUMNS.index(column)], err_msg=column)

    @torch.no_grad()
    def test_learns_from_what_is_known_about_players_who_are_in(self):
        torch.manual_seed(0)
        network, parts = Network().eval(), []
        for definition in (load_map("crossroads"), generate_map(1, players=3).definition):
            game = played(definition, 100)
            engine = Engine(definition)
            parts.append(inputs(engine, engine.position_of(game.view_for(game.players[0]))))
        alone, look = (
            network.look({name: torch.from_numpy(array) for name, array in arrays.items()})
            for arrays in (parts[0], stack(parts))
        )
        value, playing = network.value(look), look.inputs["living"] > 0
        self.assertEqual(playing.sum(dim=1).tolist(), [2, 3])
        torch.testing.assert_close(value[0, :2], network.value(alone)[0])
        self.assertAlmostEqual(value[0, :2].sum().item(), 0, places=6)

        unknown = torch.full((*look.bases.shape[:2], 2), -1)
        self.assertEqual(network.lesson(look, playing, value + ~playing, unknown).tolist(), [0, 0])
        self.assertTrue((network.lesson(look, playing, value + playing, unknown) > 0).all())

        # A network sure that every base stays with its holder for 10 s and is someone else's after 30.
        network.forecast_out.bias.copy_(torch.tensor((50.0, 0, 0, 0, 0, 50)))
        holder = (look.inputs["holds"] * torch.arange(1, 4)).sum(dim=2)
        kept, taken = (torch.where(holder > 0, owner, -1) for owner in (holder, holder % 3 + 1))
        for moments, right in (((kept, taken), True), ((taken, kept), False), ((kept, kept * 0), False)):
            error = network.lesson(look, playing, value, torch.stack(moments, dim=2).long())
            self.assertEqual((error < 0.01).tolist(), [right, right])


if __name__ == "__main__":
    unittest.main()
