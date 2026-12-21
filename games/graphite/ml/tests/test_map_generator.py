import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from game import Game
from game_types import BLUE, NEUTRAL, PLAYERS, RED, BaseDefinition, EdgeDefinition, MapDefinition
from loading import load_ai, validate_map
from main import play_headless

from ml.map_generator import DEFAULT_PARAMS, MapGenParams, generate_map, map_to_json, save_map


SEEDS = range(300)
# (players, wedges): the usual 1v1, round maps, and maps with empty wedges.
LAYOUTS = ((2, 2), (3, 3), (2, 3), (4, 6), (8, 8))


def layouts(seeds=SEEDS):
    """Every (players, wedges, seed); fewer seeds for the larger maps."""

    for players, wedges in LAYOUTS:
        for seed in seeds if wedges == 2 else seeds[:15]:
            yield players, wedges, seed


def routes_by_base(definition):
    routes = {base.id: {} for base in definition.bases}
    for edge in definition.edges:
        routes[edge.a][edge.b] = edge.travel_time
        routes[edge.b][edge.a] = edge.travel_time
    return routes


def is_mirrored(definition):
    """True when swapping left and right turns the map into itself with colours swapped."""

    by_position = {(base.x, base.y): base for base in definition.bases}
    twin = {}
    for base in definition.bases:
        other = by_position.get((definition.width - base.x, base.y))
        if other is None:
            return False
        if other.owner != -base.owner:  # RED is -1, BLUE is 1, NEUTRAL is 0
            return False
        if (other.units, other.production_rate) != (base.units, base.production_rate):
            return False
        twin[base.id] = other.id

    routes = routes_by_base(definition)
    return all(
        routes[twin[a]].get(twin[b]) == travel_time
        for a, neighbours in routes.items()
        for b, travel_time in neighbours.items()
    )


def is_fair(definition):
    """True when every player starts with the same bases: the same units, production and
    routes (by travel time) from each of them."""

    routes = routes_by_base(definition)
    starts = {}
    for base in definition.bases:
        if base.owner != NEUTRAL:
            own = (base.units, base.production_rate, tuple(sorted(routes[base.id].values())))
            starts.setdefault(base.owner, []).append(own)
    return len({tuple(sorted(own)) for own in starts.values()}) == 1


def crosses(definition, first, second):
    if {first.a, first.b} & {second.a, second.b}:
        return False
    at = {base.id: (base.x, base.y) for base in definition.bases}

    def side(a, b, point):
        return (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])

    a, b, c, d = at[first.a], at[first.b], at[second.a], at[second.b]
    return side(c, d, a) * side(c, d, b) < 0 and side(a, b, c) * side(a, b, d) < 0


class MapGeneratorTests(unittest.TestCase):
    def test_the_seed_decides_the_map(self):
        for seed in (0, 1, 99):
            self.assertEqual(generate_map(seed), generate_map(seed))
            self.assertEqual(generate_map(seed, asymmetry=0.4), generate_map(seed, asymmetry=0.4))
        maps = {map_to_json(generate_map(seed).definition) for seed in range(50)}
        self.assertEqual(len(maps), 50)

    def test_every_map_seats_the_players_asked_for(self):
        for players, wedges, seed in layouts():
            definition = generate_map(seed, players=players, wedges=wedges).definition
            validate_map(definition)
            self.assertEqual(Game(definition).players, PLAYERS[:players], seed)
            self.assertTrue(any(base.owner == NEUTRAL for base in definition.bases), seed)
            # Matches with more players get longer; two players keep the usual three minutes.
            limit = None if players == 2 else DEFAULT_PARAMS.seconds_per_player * players
            self.assertEqual(definition.time_limit, limit)
        with self.assertRaises(ValueError):
            generate_map(0, players=3, wedges=2)

    def test_everything_stays_inside_the_limits(self):
        params = DEFAULT_PARAMS
        # For a two-wedge map; a map with more wedges has as many bases per wedge.
        smallest = 2 * params.min_bases_per_side
        largest = 2 * params.max_bases_per_side + params.max_centre_bases
        for players, wedges, seed in layouts():
            for asymmetry in (None, 1.0):
                definition = generate_map(seed, asymmetry=asymmetry, players=players, wedges=wedges).definition
                for base in definition.bases:
                    self.assertGreaterEqual(base.production_rate, params.min_production)
                    self.assertLessEqual(base.production_rate, params.max_production)
                    if base.owner == NEUTRAL:
                        low, high = params.min_neutral_units, params.max_neutral_units
                    else:
                        low, high = params.min_starting_units, params.max_starting_units
                    self.assertGreaterEqual(base.units, low)
                    self.assertLessEqual(base.units, high)
                    self.assertEqual(base.units, int(base.units))
                    if wedges > 2:
                        continue  # a round map: validate_map keeps its bases on the map
                    self.assertGreaterEqual(base.x, params.field_margin_x)
                    self.assertLessEqual(base.x, params.width - params.field_margin_x)
                    self.assertGreaterEqual(base.y, params.field_top)
                    self.assertLessEqual(base.y, params.field_bottom)
                for edge in definition.edges:
                    self.assertGreaterEqual(edge.travel_time, params.min_travel_time)
                    self.assertLessEqual(edge.travel_time, params.max_travel_time)
                self.assertGreaterEqual(len(definition.bases), smallest * wedges // 2)
                self.assertLessEqual(len(definition.bases), largest * wedges // 2)
                for neighbours in routes_by_base(definition).values():
                    self.assertLessEqual(len(neighbours), params.max_routes_at_one_base)

    def test_asymmetry_zero_is_an_exact_mirror_and_fair_to_every_player(self):
        for seed in SEEDS:
            definition = generate_map(seed, asymmetry=0.0).definition
            self.assertTrue(is_mirrored(definition), seed)
        for players, wedges, seed in layouts():
            definition = generate_map(seed, asymmetry=0.0, players=players, wedges=wedges).definition
            self.assertTrue(is_fair(definition), (players, wedges, seed))

    def test_asymmetry_breaks_the_mirror(self):
        broken = sum(
            not is_mirrored(generate_map(seed, asymmetry=0.3).definition)
            for seed in range(50)
        )
        self.assertEqual(broken, 50)

    def test_usual_mix_contains_both_kinds(self):
        levels = [generate_map(seed).asymmetry for seed in SEEDS]
        mirrored = sum(level == 0 for level in levels)
        self.assertGreater(mirrored, 0.35 * len(levels))
        self.assertLess(mirrored, 0.65 * len(levels))
        self.assertLessEqual(max(levels), DEFAULT_PARAMS.max_asymmetry)

    def test_routes_never_cross_or_crowd(self):
        for players, wedges, seed in layouts(range(100)):
            for asymmetry in (0.0, 1.0):
                definition = generate_map(seed, asymmetry=asymmetry, players=players, wedges=wedges).definition
                edges = definition.edges
                for index, first in enumerate(edges):
                    for second in edges[index + 1 :]:
                        self.assertFalse(crosses(definition, first, second), (players, wedges, seed, asymmetry))
                bases = definition.bases
                for index, first in enumerate(bases):
                    for second in bases[index + 1 :]:
                        distance = math.dist((first.x, first.y), (second.x, second.y))
                        self.assertGreaterEqual(distance, DEFAULT_PARAMS.min_base_distance)

    def test_each_player_can_afford_a_first_capture(self):
        for players, wedges, seed in layouts():
            for asymmetry in (0.0, 1.0):
                definition = generate_map(seed, asymmetry=asymmetry, players=players, wedges=wedges).definition
                owners = {base.id: base for base in definition.bases}
                for player in PLAYERS[:players]:
                    waits = []
                    for source_id, neighbours in routes_by_base(definition).items():
                        source = owners[source_id]
                        if source.owner != player:
                            continue
                        for target_id in neighbours:
                            target = owners[target_id]
                            if target.owner != NEUTRAL:
                                continue
                            shortfall = target.units + 1 - source.units
                            if shortfall <= 0:
                                waits.append(0.0)
                            elif source.production_rate > 0:
                                waits.append(shortfall / source.production_rate)
                    self.assertTrue(waits, (seed, asymmetry))
                    self.assertLessEqual(min(waits), DEFAULT_PARAMS.max_opening_wait_seconds)

    def test_names_and_order_do_not_reveal_roles(self):
        first_owner = {generate_map(seed).definition.bases[0].owner for seed in range(100)}
        self.assertEqual(first_owner, {RED, NEUTRAL, BLUE})

    def test_custom_limits_are_respected_and_inverted_ones_refused(self):
        params = replace(
            DEFAULT_PARAMS,
            max_production=1.0,
            max_neutral_units=10,
            max_starting_units=20,
            min_bases_per_side=3,
            max_bases_per_side=4,
            max_centre_bases=0,
        )
        for seed in range(100):
            definition = generate_map(seed, params).definition
            self.assertIn(len(definition.bases), (6, 8))
            for base in definition.bases:
                self.assertLessEqual(base.production_rate, 1.0)
                self.assertLessEqual(base.units, 10 if base.owner == NEUTRAL else 20)
        with self.assertRaises(ValueError):
            MapGenParams(min_production=5, max_production=1)

    def test_saved_map_loads_back_identically(self):
        for players, name in ((2, "generated_5.json"), (3, "generated_3of4_5.json")):
            definition = generate_map(5, players=players, wedges=4 if players == 3 else 2).definition
            with tempfile.TemporaryDirectory() as directory:
                path = save_map(definition, Path(directory))
                self.assertEqual(path.name, name)
                data = json.loads(path.read_text())

            # Rebuilt the same way loading.load_map does.
            loaded = MapDefinition(
                name=data["name"],
                width=data["width"],
                height=data["height"],
                bases=tuple(BaseDefinition(**base) for base in data["bases"]),
                edges=tuple(EdgeDefinition(**edge) for edge in data["edges"]),
                time_limit=data.get("time_limit"),
            )
            self.assertEqual(loaded, definition)

    def test_scripted_ais_can_play_generated_maps(self):
        strategic = load_ai("strategic_ai")
        aggressive = load_ai("aggressive_ai")
        decided = 0
        for seed in range(5):
            game = Game(generate_map(seed).definition)
            decided += play_headless(game, strategic, aggressive, max_ticks=1800) is not None
            self.assertGreater(game.tick, 0)
        self.assertGreater(decided, 2)


if __name__ == "__main__":
    unittest.main()
