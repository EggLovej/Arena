"""Random map generator for any number of players.

A map is made of identical wedges, one per seat: two wedges are the left and
right halves of a mirrored map; three or more are slices of a round map,
rotated about its centre. Each wedge is one player's share of the map, so maps
grow with the number of wedges. A map may seat fewer players than it has
wedges; the empty wedges start neutral, so the number of players cannot be
read off the map's size.

Every map is built in the same steps, each a small function below:

1. place one wedge's bases, copy them into every other wedge, add centre bases
2. connect them with routes that do not cross
3. choose starting bases and seat the players
4. draw units and production for every base
5. optionally break the symmetry by a controlled amount

Every tunable number lives in ``MapGenParams``. The same seed and parameters
always produce the same map.
"""

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

from game_types import (
    NEUTRAL,
    PLAYERS,
    BaseDefinition,
    EdgeDefinition,
    MapDefinition,
)
from loading import MAPS_DIRECTORY, validate_map


@dataclass(frozen=True)
class MapGenParams:
    """Every number the generator uses.

    Edit a default here, or make a variant without touching this file:
    ``replace(DEFAULT_PARAMS, max_production=5)``.
    """

    # ---- Size -------------------------------------------------------------
    # A map has this many bases on each side of the mirror line, plus a few
    # bases that sit on the line itself and belong to neither side.
    min_bases_per_side: int = 2
    max_bases_per_side: int = 13
    max_centre_bases: int = 3
    # Each player starts with one base. Each further starting base is added
    # with this chance, up to the maximum.
    max_starting_bases: int = 2
    extra_starting_base_chance: float = 0.25

    # ---- Layout, in pixels --------------------------------------------------
    width: int = 1000
    height: int = 800
    # Bases stay inside this frame so the header, footer, and labels fit.
    field_margin_x: int = 90
    field_top: int = 140
    field_bottom: int = 670
    # Bases are spaced out as far as the map allows, between these two limits.
    min_base_distance: int = 85
    preferred_base_distance: int = 150
    # A route may not pass closer than this to a base it does not connect.
    min_route_clearance: int = 50

    # ---- Routes ---------------------------------------------------------------
    # Routes per base decides how connected a map is: 1.0 is a bare tree,
    # 2.0 is a dense mesh. Each map draws one value in this range.
    min_routes_per_base: float = 1.3
    max_routes_per_base: float = 1.9
    max_routes_at_one_base: int = 6
    # Travel time is route length divided by speed; each map draws one speed.
    # A map whose longest route would exceed the maximum is sped up to fit.
    min_travel_time: float = 1.0
    max_travel_time: float = 8.0
    min_pixels_per_second: float = 35.0
    max_pixels_per_second: float = 100.0

    # ---- Values: hard limits ------------------------------------------------
    min_production: float = 0.0
    max_production: float = 10.0
    min_starting_units: int = 0
    max_starting_units: int = 250
    min_neutral_units: int = 1
    max_neutral_units: int = 250

    # ---- Values: what is common inside those limits -------------------------
    # Half of all draws land below the typical value and half above it.
    typical_production: float = 1.2
    typical_starting_production: float = 1.2
    typical_starting_units: float = 25.0
    typical_neutral_units: float = 15.0
    # Spread works by multiplication: 0.5 means about two thirds of draws land
    # between 0.6x and 1.65x the typical value. 0 means no variation.
    map_spread: float = 0.5  # how much whole maps differ from each other
    base_spread: float = 0.5  # how much bases differ within one map
    # 0 = what a neutral base costs is unrelated to what it produces,
    # 1 = richer bases always cost more.
    cost_follows_production: float = 0.6
    production_step: float = 0.05

    # ---- Playability ----------------------------------------------------------
    # Each player must be able to afford a first capture within this long.
    max_opening_wait_seconds: float = 30.0

    # ---- Several players ---------------------------------------------------------
    # A match on a map with more than two players lasts at most this many seconds per
    # player; two-player maps keep the game's usual three minutes.
    seconds_per_player: float = 90.0

    # ---- Asymmetry --------------------------------------------------------------
    # This share of maps are perfect mirrors. The rest draw an asymmetry level
    # between 0 and the maximum.
    mirrored_share: float = 0.5
    max_asymmetry: float = 0.3
    # What asymmetry 1.0 means; lower levels scale these down in proportion.
    asymmetry_shift_pixels: float = 120.0  # how far a base may move
    asymmetry_value_spread: float = 1.0  # spread applied to units and production
    asymmetry_route_drop_chance: float = 0.3  # chance that a route is removed

    def __post_init__(self) -> None:
        ranges = (
            ("bases_per_side", self.min_bases_per_side, self.max_bases_per_side),
            ("routes_per_base", self.min_routes_per_base, self.max_routes_per_base),
            ("travel_time", self.min_travel_time, self.max_travel_time),
            ("pixels_per_second", self.min_pixels_per_second, self.max_pixels_per_second),
            ("production", self.min_production, self.max_production),
            ("starting_units", self.min_starting_units, self.max_starting_units),
            ("neutral_units", self.min_neutral_units, self.max_neutral_units),
            ("base_distance", self.min_base_distance, self.preferred_base_distance),
        )
        for name, low, high in ranges:
            if low > high:
                raise ValueError(f"min {name} is larger than max {name}")
        if self.min_bases_per_side < 1 or self.max_starting_bases < 1:
            raise ValueError("A map needs at least one base per side")
        if self.min_travel_time <= 0 or self.min_pixels_per_second <= 0:
            raise ValueError("Travel times and speeds must be positive")
        if self.min_production < 0 or self.min_starting_units < 0 or self.min_neutral_units < 0:
            raise ValueError("Units and production cannot be negative")
        if not 0 <= self.cost_follows_production <= 1:
            raise ValueError("cost_follows_production must be between 0 and 1")


DEFAULT_PARAMS = MapGenParams()


@dataclass(frozen=True)
class GeneratedMap:
    seed: int
    asymmetry: float
    definition: MapDefinition


# Internal knobs that shape the search, not the maps.
_MAX_ATTEMPTS = 200
_PLACEMENT_TRIES = 300
_VALUE_TRIES = 20
_SPACING_FACTOR = 0.8
_ROUTE_ORDER_JITTER = 1.3

_BASE_NAMES = (
    "alder", "amber", "aspen", "basalt", "birch", "briar", "cedar", "clay",
    "cobalt", "dune", "elm", "ember", "fern", "flint", "gorse", "grove",
    "hazel", "heath", "iris", "ivy", "jade", "juniper", "kelp", "larch",
    "lichen", "marl", "moss", "nettle", "oak", "ochre", "onyx", "peat",
    "pine", "quartz", "reed", "rowan", "sage", "slate", "thorn", "umber",
    "vale", "willow", "wren", "yarrow", "zinc",
)  # fmt: skip

Point = tuple[float, float]  # whole pixels, except copies of a round map's first wedge
Route = tuple[int, int]


@dataclass
class _Draft:
    """A map under construction. Bases are plain indexes until the very end."""

    positions: list[Point]
    # Each base's image in every wedge, itself first; a centre base is its own image.
    images: list[tuple[int, ...]]
    routes: set[Route]
    owners: list[int]
    units: list[int]
    production: list[float]
    pixels_per_second: float
    field: "_Field"


@dataclass(frozen=True)
class _Field:
    """Where bases may stand: the frame of a mirrored map, or the disc of a round one."""

    width: int
    height: int
    centre: Point | None = None  # a round map's centre; None for a mirrored map
    radius: float = 0.0

    def holds(self, params: "MapGenParams", point: Point) -> bool:
        x, y = point
        if self.centre is None:
            return (
                params.field_margin_x <= x <= self.width - params.field_margin_x
                and params.field_top <= y <= params.field_bottom
            )
        return math.dist(point, self.centre) <= self.radius


def generate_map(
    seed: int,
    params: MapGenParams = DEFAULT_PARAMS,
    asymmetry: float | None = None,
    players: int = 2,
    wedges: int | None = None,
) -> GeneratedMap:
    """Build one map for ``players`` players, in ``wedges`` wedges (by default one per player).

    Leave ``asymmetry`` unset to draw it from the usual mix. Two-player maps are
    the same as they always were for each seed.
    """

    wedges = players if wedges is None else wedges
    if not 2 <= players <= min(wedges, len(PLAYERS)):
        raise ValueError(f"A map seats 2 to {len(PLAYERS)} players, in at least as many wedges")

    # Separate random streams, so one seed gives the same underlying map at
    # every asymmetry level.
    layout_rng = random.Random(f"{seed}:layout")
    asymmetry_rng = random.Random(f"{seed}:asymmetry")

    name = "generated_" if wedges == 2 else f"generated_{players}of{wedges}_"
    if asymmetry is None:
        name += f"{seed}"
        asymmetry = _draw_asymmetry(random.Random(f"{seed}:mix"), params)
    else:
        name += f"{seed}_a{round(asymmetry * 100):03d}"

    # The wedges the players sit in, in seat order around the map.
    taken = sorted(random.Random(f"{seed}:seats").sample(range(wedges), players))
    seats = dict(zip(taken, PLAYERS))

    for _ in range(_MAX_ATTEMPTS):
        draft = _symmetric_draft(layout_rng, params, wedges, seats)
        if draft is None:
            continue
        if asymmetry > 0:
            _break_symmetry(asymmetry_rng, params, draft, asymmetry)
            if not _opening_is_playable(draft, params):
                continue

        time_limit = None if players == 2 else params.seconds_per_player * players
        definition = _to_definition(layout_rng, params, draft, name, time_limit)
        validate_map(definition)
        return GeneratedMap(seed=seed, asymmetry=asymmetry, definition=definition)

    raise RuntimeError(f"Could not build a map for seed {seed} with these parameters")


def map_to_json(map_definition: MapDefinition) -> str:
    """Serialize in the same layout as the hand-written files in ``maps/``."""

    bases = ",\n".join(
        "    " + json.dumps(
            {
                "id": base.id,
                "owner": base.owner,
                "units": base.units,
                "production_rate": base.production_rate,
                "x": base.x,
                "y": base.y,
            }
        )
        for base in map_definition.bases
    )
    edges = ",\n".join(
        "    " + json.dumps({"a": edge.a, "b": edge.b, "travel_time": edge.travel_time})
        for edge in map_definition.edges
    )
    time_limit = "" if map_definition.time_limit is None else f'  "time_limit": {map_definition.time_limit},\n'
    return (
        "{\n"
        f'  "name": {json.dumps(map_definition.name)},\n'
        f'  "width": {map_definition.width},\n'
        f'  "height": {map_definition.height},\n'
        f"{time_limit}"
        f'  "bases": [\n{bases}\n  ],\n'
        f'  "edges": [\n{edges}\n  ]\n'
        "}\n"
    )


def save_map(map_definition: MapDefinition, directory: Path = MAPS_DIRECTORY) -> Path:
    """Write the map where the game looks for maps, so it can be played."""

    path = Path(directory) / f"{map_definition.name}.json"
    path.write_text(map_to_json(map_definition))
    return path


def _draw_asymmetry(rng: random.Random, params: MapGenParams) -> float:
    if rng.random() < params.mirrored_share:
        return 0.0
    return rng.uniform(0.0, params.max_asymmetry)


def _symmetric_draft(
    rng: random.Random,
    params: MapGenParams,
    wedges: int,
    seats: dict[int, int],
) -> _Draft | None:
    """Steps 1–4: a perfectly symmetric map, or None if this attempt got stuck."""

    placed = _place_mirrored(rng, params) if wedges == 2 else _place_rotated(rng, params, wedges)
    if placed is None:
        return None
    positions, images, own, field = placed

    routes = _build_routes(rng, params, positions, images)
    if routes is None:
        return None

    pixels_per_second = rng.uniform(params.min_pixels_per_second, params.max_pixels_per_second)
    longest = max(math.dist(positions[a], positions[b]) for a, b in routes)
    pixels_per_second = max(pixels_per_second, longest / params.max_travel_time)

    owners = _choose_starting_bases(rng, params, own, images, seats)
    draft = _Draft(positions, images, routes, owners, [], [], pixels_per_second, field)

    for _ in range(_VALUE_TRIES):
        draft.units, draft.production = _draw_values(rng, params, owners, images)
        if _opening_is_playable(draft, params):
            return draft
    return None


def _place_mirrored(
    rng: random.Random,
    params: MapGenParams,
) -> tuple[list[Point], list[tuple[int, ...]], list[int], _Field] | None:
    """Step 1 for two wedges. Scatter bases on the left, copy them to the right.

    Returns the positions, each base's images, the left side's bases outermost
    first, and the field.
    """

    side_count = rng.randint(params.min_bases_per_side, params.max_bases_per_side)
    centre_count = rng.randint(0, params.max_centre_bases)
    axis = params.width // 2

    # Small maps get roomy spacing; crowded maps pack closer, down to the minimum.
    half_area = (axis - params.field_margin_x) * (params.field_bottom - params.field_top)
    spacing = _SPACING_FACTOR * math.sqrt(half_area / (side_count + centre_count / 2))
    spacing = min(max(spacing, params.min_base_distance), params.preferred_base_distance)

    left_edge = params.field_margin_x
    # Staying half a spacing away from the line keeps a base clear of its own mirror image.
    right_edge = axis - math.ceil(spacing / 2)
    if right_edge < left_edge:
        return None

    placed: list[Point] = []
    for index in range(centre_count + side_count):
        on_axis = index < centre_count
        for _ in range(_PLACEMENT_TRIES):
            x = axis if on_axis else rng.randint(left_edge, right_edge)
            y = rng.randint(params.field_top, params.field_bottom)
            if all(math.dist((x, y), other) >= spacing for other in placed):
                placed.append((x, y))
                break
        else:
            return None

    # Order: centre bases, then the left side, then the right side.
    left = placed[centre_count:]
    right = [(params.width - x, y) for x, y in left]
    positions = placed + right

    images = [(index,) for index in range(centre_count)]
    images += [(index, index + side_count) for index in range(centre_count, centre_count + side_count)]
    images += [(index, index - side_count) for index in range(centre_count + side_count, len(positions))]
    # The left side's bases furthest from the mirror line come first.
    own = sorted(range(centre_count, centre_count + side_count), key=lambda i: positions[i])
    return positions, images, own, _Field(params.width, params.height)


def _place_rotated(
    rng: random.Random,
    params: MapGenParams,
    wedges: int,
) -> tuple[list[Point], list[tuple[int, ...]], list[int], _Field] | None:
    """Step 1 for three or more wedges: a round map. Scatter bases in one slice and
    rotate copies of it about the centre; at most one base sits at the centre itself.

    Each slice is as large as one side of a mirrored map, so a player's share of
    the map does not depend on how many wedges there are. Returns what
    ``_place_mirrored`` does.
    """

    side_count = rng.randint(params.min_bases_per_side, params.max_bases_per_side)
    centre_count = rng.randint(0, min(1, params.max_centre_bases))
    side_area = (params.width // 2 - params.field_margin_x) * (params.field_bottom - params.field_top)
    radius = math.sqrt(wedges * side_area / math.pi)
    spacing = _SPACING_FACTOR * math.sqrt(side_area / side_count)
    spacing = min(max(spacing, params.min_base_distance), params.preferred_base_distance)
    margin = params.field_margin_x
    size = math.ceil(2 * (radius + margin))
    centre = (size // 2, size // 2)
    turns = [(math.cos(2 * math.pi * w / wedges), math.sin(2 * math.pi * w / wedges)) for w in range(wedges)]

    # Copies keep their fractions of a pixel until the map is written, so every wedge's
    # routes take exactly as long as the first wedge's.
    def rotations(point: Point) -> list[Point]:
        dx, dy = point[0] - centre[0], point[1] - centre[1]
        return [(centre[0] + c * dx - s * dy, centre[1] + s * dx + c * dy) for c, s in turns]

    placed: list[Point] = [centre] * centre_count
    taken: list[Point] = list(placed)  # every copy of every base placed so far
    inner = spacing if centre_count else spacing / 2
    for _ in range(side_count):
        for _ in range(_PLACEMENT_TRIES):
            angle = rng.uniform(0, 2 * math.pi / wedges)
            distance = math.sqrt(rng.uniform(inner * inner, radius * radius))
            copies = rotations((centre[0] + distance * math.cos(angle), centre[1] + distance * math.sin(angle)))
            if all(math.dist(a, b) >= spacing for a in copies for b in taken + copies if a is not b):
                placed.append(copies[0])
                taken += copies
                break
        else:
            return None

    # Order: the centre base, then wedge after wedge.
    slice_ = placed[centre_count:]
    positions = placed[:centre_count] + [rotations(point)[w] for w in range(wedges) for point in slice_]
    images = [(index,) for index in range(centre_count)]
    for w in range(wedges):
        for index in range(side_count):
            images.append(tuple(centre_count + ((w + turn) % wedges) * side_count + index for turn in range(wedges)))
    # The first slice's bases furthest from the centre come first.
    own = sorted(range(centre_count, centre_count + side_count), key=lambda i: -math.dist(positions[i], centre))
    return positions, images, own, _Field(size, size, centre, radius)


def _build_routes(
    rng: random.Random,
    params: MapGenParams,
    positions: list[Point],
    images: list[tuple[int, ...]],
) -> set[Route] | None:
    """Step 2. Short routes first, always adding a route together with its images in every wedge."""

    count = len(positions)
    wedges = max(len(image) for image in images)

    # A candidate is a route plus its images (fewer routes if it maps onto itself).
    candidates = []
    seen = set()
    # Every candidate has a copy that starts in the centre or the first wedge.
    for a in range(count):
        if a != min(images[a]):
            continue
        for b in range(count):
            if b == a:
                continue
            route = _route(a, b)
            pair = tuple(sorted({_route(images[a][w % len(images[a])], images[b][w % len(images[b])]) for w in range(wedges)}))
            if pair in seen:
                continue
            seen.add(pair)

            length = math.dist(positions[a], positions[b])
            if any(_routes_cross(positions, first, second) for first in pair for second in pair):
                continue
            if not _route_is_clear(positions, route, params.min_route_clearance):
                continue
            # The jitter varies which routes win, so maps are not all nearest-neighbour meshes.
            candidates.append((length * rng.uniform(1.0, _ROUTE_ORDER_JITTER), pair))
    candidates.sort()

    routes: set[Route] = set()
    degree = [0] * count

    def try_add(pair: tuple[Route, ...]) -> bool:
        added = [0] * count
        for a, b in pair:
            added[a] += 1
            added[b] += 1
        if any(degree[i] + added[i] > params.max_routes_at_one_base for i in range(count)):
            return False
        if any(_routes_cross(positions, new, old) for new in pair for old in routes):
            return False
        routes.update(pair)
        for i in range(count):
            degree[i] += added[i]
        return True

    # First pass: only routes that join two separate groups, until everything is connected.
    group = list(range(count))

    def find(i: int) -> int:
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    spare = []
    for _, pair in candidates:
        if any(find(a) != find(b) for a, b in pair) and try_add(pair):
            for a, b in pair:
                group[find(a)] = find(b)
        else:
            spare.append(pair)
    if len({find(i) for i in range(count)}) > 1:
        return None

    # Second pass: extra routes, shortest first, up to this map's target density.
    routes_per_base = rng.uniform(params.min_routes_per_base, params.max_routes_per_base)
    target = round(routes_per_base * count)
    for pair in spare:
        if len(routes) >= target:
            break
        try_add(pair)
    return routes


def _choose_starting_bases(
    rng: random.Random,
    params: MapGenParams,
    own: list[int],
    images: list[tuple[int, ...]],
    seats: dict[int, int],
) -> list[int]:
    """Step 3. Starting bases in the first wedge, far from the others (``own`` lists its
    bases outermost first), and their images in every wedge; each player takes the ones in
    its seat's wedge, and the starts of empty wedges stay neutral."""

    side_count = len(own)
    centre_count = sum(len(image) == 1 for image in images)
    start_count = 1
    while (
        start_count < params.max_starting_bases
        and rng.random() < params.extra_starting_base_chance
    ):
        start_count += 1
    # Always leave at least one base to capture.
    if centre_count == 0:
        start_count = min(start_count, side_count - 1)
    start_count = max(1, min(start_count, side_count))

    outermost = own[: max(start_count, math.ceil(side_count / 3))]

    owners = [NEUTRAL] * len(images)
    for index in rng.sample(outermost, start_count):
        for wedge, player in seats.items():
            owners[images[index][wedge]] = player
    return owners


def _draw_values(
    rng: random.Random,
    params: MapGenParams,
    owners: list[int],
    images: list[tuple[int, ...]],
) -> tuple[list[int], list[float]]:
    """Step 4. Units and production for every base, identical in every wedge.

    A base's images copy the first of them; an empty wedge's starting bases keep their
    values, so they are neutral bases that are cheap to take."""

    # One scale per map, so some maps are rich or expensive throughout.
    unit_scale = math.exp(rng.gauss(0, params.map_spread))
    production_scale = math.exp(rng.gauss(0, params.map_spread))
    tie = params.cost_follows_production

    units = [0] * len(owners)
    production = [0.0] * len(owners)
    for index in range(len(owners)):
        first = min(images[index])
        if first < index:
            units[index] = units[first]
            production[index] = production[first]
            continue

        rich = rng.gauss(0, 1)
        costly = tie * rich + math.sqrt(1 - tie * tie) * rng.gauss(0, 1)
        if all(owners[image] == NEUTRAL for image in images[index]):
            production[index] = _production(
                params,
                params.typical_production * production_scale * math.exp(params.base_spread * rich),
            )
            units[index] = _neutral_units(
                params,
                params.typical_neutral_units * unit_scale * math.exp(params.base_spread * costly),
            )
        else:
            production[index] = _production(
                params,
                params.typical_starting_production
                * production_scale
                * math.exp(params.base_spread * rich),
            )
            units[index] = _starting_units(
                params,
                params.typical_starting_units
                * unit_scale
                * math.exp(params.base_spread * rng.gauss(0, 1)),
            )
    return units, production


def _break_symmetry(
    rng: random.Random,
    params: MapGenParams,
    draft: _Draft,
    asymmetry: float,
) -> None:
    """Step 5. Nudge bases, values, and routes on both sides independently."""

    positions = draft.positions
    count = len(positions)

    # Every base draws one direction; if the full move does not fit, try shorter ones.
    reach = asymmetry * params.asymmetry_shift_pixels
    for index in range(count):
        angle = rng.uniform(0, 2 * math.pi)
        distance = reach * math.sqrt(rng.random())
        home = positions[index]
        for scale in (1.0, 0.5, 0.25):
            positions[index] = (
                round(home[0] + math.cos(angle) * distance * scale),
                round(home[1] + math.sin(angle) * distance * scale),
            )
            if _position_is_valid(params, draft, index):
                break
        else:
            positions[index] = home

    spread = asymmetry * params.asymmetry_value_spread
    for index in range(count):
        production = draft.production[index] * math.exp(rng.gauss(0, spread))
        units = draft.units[index] * math.exp(rng.gauss(0, spread))
        draft.production[index] = _production(params, production)
        if draft.owners[index] == NEUTRAL:
            draft.units[index] = _neutral_units(params, units)
        else:
            draft.units[index] = _starting_units(params, units)

    drop_chance = asymmetry * params.asymmetry_route_drop_chance
    for route in sorted(draft.routes):
        if rng.random() < drop_chance and _connected(count, draft.routes - {route}):
            draft.routes.discard(route)


def _position_is_valid(params: MapGenParams, draft: _Draft, moved: int) -> bool:
    """Check one moved base: inside the field, not crowding, no crossed routes."""

    positions = draft.positions
    if not draft.field.holds(params, positions[moved]):
        return False
    if any(
        math.dist(positions[moved], positions[other]) < params.min_base_distance
        for other in range(len(positions))
        if other != moved
    ):
        return False

    for route in draft.routes:
        if moved in route:
            if not _route_is_clear(positions, route, params.min_route_clearance):
                return False
            if any(_routes_cross(positions, route, other) for other in draft.routes):
                return False
        elif _distance_to_route(positions, moved, route) < params.min_route_clearance:
            return False
    return True


def _opening_is_playable(draft: _Draft, params: MapGenParams) -> bool:
    return all(
        _opening_wait(draft, player) <= params.max_opening_wait_seconds
        for player in set(draft.owners) - {NEUTRAL}
    )


def _opening_wait(draft: _Draft, player: int) -> float:
    """Seconds until the player can afford to capture some neighbouring neutral base."""

    shortest = math.inf
    for a, b in draft.routes:
        for source, target in ((a, b), (b, a)):
            if draft.owners[source] != player or draft.owners[target] != NEUTRAL:
                continue
            shortfall = draft.units[target] + 1 - draft.units[source]
            if shortfall <= 0:
                return 0.0
            if draft.production[source] > 0:
                shortest = min(shortest, shortfall / draft.production[source])
    return shortest


def _to_definition(
    rng: random.Random,
    params: MapGenParams,
    draft: _Draft,
    name: str,
    time_limit: float | None,
) -> MapDefinition:
    """Give bases names, shuffle the order, and turn route lengths into travel times."""

    count = len(draft.positions)
    if count <= len(_BASE_NAMES):
        names = rng.sample(_BASE_NAMES, count)
    else:
        names = [f"base_{index:02d}" for index in range(count)]
    # Neither names nor list order may hint at a base's role.
    order = list(range(count))
    rng.shuffle(order)

    bases = tuple(
        BaseDefinition(
            id=names[index],
            owner=draft.owners[index],
            units=draft.units[index],
            production_rate=draft.production[index],
            x=round(draft.positions[index][0]),
            y=round(draft.positions[index][1]),
        )
        for index in order
    )

    routes = sorted(draft.routes)
    rng.shuffle(routes)
    edges = []
    for a, b in routes:
        seconds = math.dist(draft.positions[a], draft.positions[b]) / draft.pixels_per_second
        seconds = min(max(seconds, params.min_travel_time), params.max_travel_time)
        # Rounded twice, so copies of a route that differ by float noise round alike.
        edges.append(EdgeDefinition(a=names[a], b=names[b], travel_time=round(round(seconds, 6), 1)))

    return MapDefinition(
        name=name,
        width=draft.field.width,
        height=draft.field.height,
        bases=bases,
        edges=tuple(edges),
        time_limit=time_limit,
    )


def _production(params: MapGenParams, value: float) -> float:
    value = min(max(value, params.min_production), params.max_production)
    step = params.production_step
    # The second rounding removes float noise such as 1.2000000000000002.
    return round(round(value / step) * step, 6)


def _neutral_units(params: MapGenParams, value: float) -> int:
    return min(max(round(value), params.min_neutral_units), params.max_neutral_units)


def _starting_units(params: MapGenParams, value: float) -> int:
    return min(max(round(value), params.min_starting_units), params.max_starting_units)


def _route(a: int, b: int) -> Route:
    return (a, b) if a < b else (b, a)


def _routes_cross(positions: list[Point], first: Route, second: Route) -> bool:
    """True when two routes intersect somewhere other than a shared base."""

    if set(first) & set(second):
        return False
    a, b = positions[first[0]], positions[first[1]]
    c, d = positions[second[0]], positions[second[1]]
    return _side(c, d, a) * _side(c, d, b) < 0 and _side(a, b, c) * _side(a, b, d) < 0


def _side(a: Point, b: Point, point: Point) -> int:
    """Positive on one side of the line a-b, negative on the other, zero on it."""

    return (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])


def _route_is_clear(positions: list[Point], route: Route, clearance: float) -> bool:
    return all(
        _distance_to_route(positions, index, route) >= clearance
        for index in range(len(positions))
        if index not in route
    )


def _distance_to_route(positions: list[Point], index: int, route: Route) -> float:
    point = positions[index]
    a, b = positions[route[0]], positions[route[1]]
    dx, dy = b[0] - a[0], b[1] - a[1]
    along = ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / (dx * dx + dy * dy)
    along = min(max(along, 0.0), 1.0)
    return math.dist(point, (a[0] + along * dx, a[1] + along * dy))


def _connected(count: int, routes: set[Route]) -> bool:
    neighbours: dict[int, list[int]] = {index: [] for index in range(count)}
    for a, b in routes:
        neighbours[a].append(b)
        neighbours[b].append(a)
    visited = {0}
    stack = [0]
    while stack:
        for neighbour in neighbours[stack.pop()]:
            if neighbour not in visited:
                visited.add(neighbour)
                stack.append(neighbour)
    return len(visited) == count
