"""``ml/engine.c`` against ``game.py``: the same moves have to give the same match, to the last bit."""

import random
import unittest
from dataclasses import replace

import numpy as np

from game import Game
from game_types import BLUE, GREEN, NEUTRAL, PLAYERS, RED, BaseDefinition, EdgeDefinition, MapDefinition, SendAction
from loading import load_map
from ml.encoding.forecast import ticks_until_arrival
from ml.engine import Engine
from ml.map_generator import generate_map


def crossing(time_limit: float | None = None) -> MapDefinition:
    """Four players around one base, all equally far: many fleets meet there, often as large as each other."""

    owners = (RED, BLUE, GREEN, PLAYERS[3])
    return MapDefinition(
        name="crossing",
        width=300,
        height=300,
        bases=(BaseDefinition("middle", NEUTRAL, 2, 0.7, 150, 150),)
        + tuple(BaseDefinition(f"home {owner}", owner, 3, 1.3, 10, 10) for owner in owners),
        edges=tuple(EdgeDefinition("middle", f"home {owner}", 0.6) for owner in owners),
        time_limit=time_limit,
    )


def random_moves(engine: Engine, game: Game, rng: random.Random) -> tuple[list[int], list[int]]:
    """A route and units per player: small and large sends, some along a route that is not theirs, some too large."""

    routes, units = [], []
    bases = list(game.bases.values())
    for player in engine.players:
        own = [r for r, (source, _) in enumerate(engine.routes) if bases[source].owner == player]
        move = rng.random()
        if move < 0.3 or not own:
            routes.append(-1)
        else:
            routes.append(rng.randrange(len(engine.routes)) if move < 0.35 else rng.choice(own))
        units.append(rng.randint(1, rng.choice((1, 3, 40))))
    return routes, units


def as_action(engine: Engine, game: Game, route: int, units: int) -> SendAction | None:
    """The move as game.py takes it, cut to the units there are, as the engine does."""

    if route < 0:
        return None
    source, target = (list(game.bases.values())[base] for base in engine.routes[route])
    return SendAction(source.id, target.id, min(units, int(source.units)))


class EngineTests(unittest.TestCase):
    def assert_same(self, engine: Engine, position: np.void, game: Game) -> None:
        number = {NEUTRAL: 0} | {player: seat for seat, player in enumerate(engine.players, 1)}
        base = {name: i for i, name in enumerate(game.bases)}
        self.assertEqual(position["tick"], game.tick)
        self.assertEqual(position["units"].tolist(), [b.units for b in game.bases.values()])
        self.assertEqual(position["owner"].tolist(), [number[b.owner] for b in game.bases.values()])
        flying = position["fleets"][position["fleets"]["units"] > 0]
        self.assertEqual(
            sorted(zip(*(flying[name].tolist() for name in ("owner", "target", "units", "lands")))),
            sorted(
                (number[f.owner], base[f.target_id], f.units, game.tick + ticks_until_arrival(f.remaining_time, 0.1))
                for f in game.fleets
            ),
        )

    def play_both(self, definition: MapDefinition, seed: int, ticks: int) -> tuple[Engine, np.ndarray, np.ndarray]:
        """Random moves in game.py and in the engine, compared after every tick. Returns them and the last position."""

        engine, game, rng = Engine(definition), Game(definition), random.Random(seed)
        position, moves, fell = engine.start(1), [], dict.fromkeys(engine.players, 0)
        limit = round((definition.time_limit or 180) * 10)
        while not position["over"][0] and game.tick < ticks:
            routes, units = random_moves(engine, game, rng)
            moves.append((routes, units))
            game.step({p: as_action(engine, game, r, n) for p, r, n in zip(engine.players, routes, units)})
            engine.play(position, [[routes]], [[units]])
            self.assert_same(engine, position[0], game)
            for player in set(engine.players) - set(game.living_players()):
                fell[player] = fell[player] or game.tick
            self.assertEqual(position["fell"][0].tolist(), list(fell.values()))
            self.assertEqual(position["over"][0], game.is_finished() or game.tick == limit)
        return engine, np.array(moves), position

    def test_plays_as_the_game_does(self):
        maps = [
            *(load_map(name) for name in ("crossroads", "clockwork_citadel")),
            *(generate_map(seed, players=players).definition for players in (2, 3, 4) for seed in range(3)),
            *(crossing(time_limit) for time_limit in (5, 20, None, None)),
        ]
        for seed, definition in enumerate(maps):
            with self.subTest(map=definition.name, seed=seed):
                self.play_both(definition, seed, ticks=600)

    def test_plays_many_matches_and_ticks_in_one_call(self):
        played = [self.play_both(crossing(20), seed, ticks=200) for seed in range(8)]
        engine = played[0][0]
        plans = np.full((len(played), 200, 2, len(engine.players)), -1)
        for plan, (_, moves, _) in zip(plans, played):
            plan[: len(moves)] = moves
        positions = engine.start(len(played))
        engine.play(positions, plans[:, :, 0], plans[:, :, 1])
        for name in ("tick", "units", "owner", "fell"):
            np.testing.assert_array_equal(positions[name], [position[name][0] for _, _, position in played])

    def test_a_position_from_a_bots_view_plays_on_like_the_match(self):
        for definition in (generate_map(7, players=3).definition, crossing(20)):
            _, moves, end = self.play_both(definition, seed=2, ticks=200)
            game = Game(definition)
            engine = Engine(game.view_for(BLUE))
            for tick, (routes, units) in enumerate(moves.tolist()):
                if tick % 20 == 0:
                    position = engine.position_of(game.view_for(BLUE))
                    engine.play(position, *moves[None, tick:].transpose(2, 0, 1, 3))
                    for name in ("tick", "units", "owner", "held", "over"):
                        np.testing.assert_array_equal(position[name], end[name], err_msg=name)
                game.step({p: as_action(engine, game, r, n) for p, r, n in zip(engine.players, routes, units)})

    def busy_positions(self, definition: MapDefinition) -> tuple[Engine, np.ndarray]:
        """Eight positions of one match, 25 ticks apart, with fleets on their way."""

        engine, moves, _ = self.play_both(definition, seed=1, ticks=200)
        position, kept = engine.start(1), []
        for routes, units in moves:
            engine.play(position, [[routes]], [[units]])
            if position["tick"][0] % 25 == 0:
                kept.append(position.copy())
        return engine, np.concatenate(kept)

    def test_look_ahead_is_the_match_left_alone(self):
        engine, positions = self.busy_positions(generate_map(4, players=3).definition)
        owner, units = engine.look_ahead(positions, 60)
        idle = np.full((len(positions), 1, len(engine.players)), -1)
        for tick in range(60):
            engine.play(positions, idle, idle)
            np.testing.assert_array_equal(owner[:, tick], positions["owner"])
            np.testing.assert_array_equal(units[:, tick], positions["units"])

    def test_travel_takes_the_fastest_chain_of_routes(self):
        definition = crossing()  # 0.6 s from each home to the middle
        slow, fast = (EdgeDefinition(f"home {RED}", f"home {player}", seconds) for player, seconds in ((BLUE, 3), (GREEN, 0.7)))
        travel = Engine(replace(definition, edges=(*definition.edges, slow, fast))).travel
        self.assertEqual(travel[1].tolist(), [6, 0, 12, 7, 12])
        np.testing.assert_array_equal(travel, travel.T)

    def test_the_way_to_rivals_leads_to_the_nearest_base_of_somebody_else(self):
        engine, positions = self.busy_positions(generate_map(5, players=3).definition)
        ticks = engine.to_rivals(positions)
        for position, found in zip(positions, ticks):
            for owner in range(4):
                rivals = (position["owner"] > 0) & (position["owner"] != owner)
                np.testing.assert_array_equal(found[owner], engine.travel[:, rivals].min(axis=1, initial=np.inf))
        self.assertGreater(len(np.unique(ticks)), 2)

    def test_landings_hold_every_fleet_in_its_window(self):
        engine, positions = self.busy_positions(generate_map(5, players=2).definition)
        width, windows = 5, 1 + engine.flight.max() // 5
        expected = np.zeros((len(positions), len(positions["owner"][0]), len(engine.players), windows))
        for i, position in enumerate(positions):
            for fleet in position["fleets"]:
                if fleet["units"]:
                    window = (fleet["lands"] - position["tick"] - 1) // width
                    expected[i, fleet["target"], fleet["owner"] - 1, window] += fleet["units"]
        self.assertGreater(expected.sum(), 0)
        np.testing.assert_array_equal(engine.landings(positions, windows, width), expected)
        np.testing.assert_array_equal(engine.landings(positions, 2, width), expected[..., :2])

    def test_a_capture_takes_exactly_the_units_it_says(self):
        waits = 5
        for definition in (generate_map(6, players=3).definition, crossing()):
            engine, positions = self.busy_positions(definition)
            needed = engine.captures(positions, *engine.look_ahead(positions, engine.flight.max() + waits - 1), waits)
            # One match for every position, route and wait: its send must take the target, and one unit fewer must not.
            start, route, wait = (axis.ravel() for axis in np.indices(needed.shape))
            match, needed = np.arange(len(start)), needed.ravel()
            source, target = engine.routes[route].T
            sender = positions["owner"][start, source]
            self.assertFalse(needed[sender == 0].any())
            for fewer in (0, 1):
                after = positions[start]
                after["units"][match, source] += 10_000
                plan = np.full((2, len(match), waits, len(engine.players)), -1)
                plan[:, match, wait, sender - 1] = route, needed - fewer
                engine.play(after, *plan)
                owner, _ = engine.look_ahead(after, engine.flight.max())
                taken = owner[match, engine.flight[route] + wait - waits - 1, target] == sender
                asked = (sender > 0) & (needed >= fewer)
                self.assertGreater(asked.sum(), 0)
                np.testing.assert_array_equal(taken[asked], fewer == 0)


if __name__ == "__main__":
    unittest.main()
