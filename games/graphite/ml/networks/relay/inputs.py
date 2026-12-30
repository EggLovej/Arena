"""What Relay reads: a table of the bases, one of the routes and one of the players.

A number about a base is told from the side of whoever holds it, and one about a route from the side of
whoever holds its source. Scales are those of ml/encoding/state_encoder.py: units in hundreds, travel along
one route in units of 5 seconds, and along several in units of 15.
"""

import numpy as np

from ml.encoding.state_encoder import (
    COST_SHARE_LIMIT,
    HORIZON_TICKS,
    LINEAR_UNITS_REFERENCE,
    PATH_SECONDS_REFERENCE,
    TRAVEL_SECONDS_REFERENCE,
)
from ml.engine import SECONDS_PER_TICK, Engine


BASE_COLUMNS = (
    "held",  # 0: neutral
    "units",
    "production",  # units per tick
    "coming_from_holder",  # units on their way here
    "coming_from_others",
    "coming_from_largest_other",
    "border",  # 1 if a route leads to a base of another owner
    "distance_to_other",  # to the nearest base of another player; the map's longest journey if there is none
    # Who has the base after so many ticks if nobody sends anything more, and with how many units.
    *(f"in_{ticks}_ticks_{part}" for ticks in HORIZON_TICKS for part in ("holder", "nobody", "other", "units")),
)
ONE_WAY = (
    "capture_cost",  # units that make the target theirs, sent now; 0 if it will be anyway or the source is neutral
    "capture_cost_share",  # as a share of the units at the source
    "can_capture",  # 1 if the target needs capturing and the source has the units
    "forward",  # how much nearer the target is to a base of another player than the source
)
# A route hears of both directions: its own, and the way back.
ROUTE_COLUMNS = ("travel", "same_owner", *ONE_WAY, *(f"back_{name}" for name in ONE_WAY))
PLAYER_COLUMNS = (
    "production_share_vs_strongest",  # out of theirs and the strongest other player's: 0.5 is level
    "units_share_vs_strongest",  # fleets included
    "production_share",  # out of all production on the map
    "neutral_production_share",
    "production_rank",  # 0 for whoever produces most, 1 for the least, among the players still in
    "flying_share",  # their units on the way, out of all of theirs
    "time",  # how much of the match is over
)
# How long a base's list of routes is, the 0 at its end included, unless a map needs more. No map has so far,
# and learning on the Apple GPU wants few tensor shapes.
ROUTES_PER_BASE = 8


def inputs(engine: Engine, positions: np.ndarray) -> dict[str, np.ndarray]:
    """Everything Relay reads, one row per position:

    - ``bases``, ``routes``, ``players``: the tables, [looks, rows, columns], with the columns named above.
    - ``source``, ``target``, [looks, routes]: the bases each route joins.
    - ``incoming``, [looks, bases, ROUTES_PER_BASE or more]: the routes that lead to each base, counted from
      1. The rest of the row is 0, at least once.
    - ``holds``, [looks, bases, players]: 1 where this player holds the base.
    - ``living``, [looks, players]: 1 for a player who is still in.
    - ``needed``, [looks, routes]: the units a capture takes, which the amount curves start from.
    - ``duel``, [looks]: whether the match is one of two players.
    """

    owner, units, (source, target) = positions["owner"], positions["units"], engine.routes.T
    looks, bases, routes, players = len(positions), len(engine.growth), len(source), len(engine.players)
    longest = int(engine.flight.max())
    later_owner, later_units = engine.look_ahead(positions, max(longest, *HORIZON_TICKS))
    cost = engine.captures(positions, later_owner, later_units, 1)[..., 0]
    coming = engine.landings(positions, 1, longest)[..., 0]  # [looks, bases, players], every fleet
    holds = owner[..., None] == np.arange(1, players + 1)  # [looks, bases, players]
    living = positions["held"][:, 1:] > 0
    incoming = _incoming(target, bases)

    row, from_others = np.arange(looks)[:, None], coming * ~holds
    away = _distances(engine, owner)
    same_owner = np.ones((looks, 1 + routes), bool)  # the first column stands for "no route"
    same_owner[:, 1:] = owner[:, source] == owner[:, target]
    base_columns = [
        owner > 0,
        units / LINEAR_UNITS_REFERENCE,
        engine.growth,
        (coming * holds).sum(axis=2) / LINEAR_UNITS_REFERENCE,
        from_others.sum(axis=2) / LINEAR_UNITS_REFERENCE,
        from_others.max(axis=2) / LINEAR_UNITS_REFERENCE,
        ~same_owner[:, incoming].all(axis=2),
        away[row, owner, np.arange(bases)],
    ]
    for ticks in HORIZON_TICKS:
        then = later_owner[:, ticks - 1]
        kept, nobody = (then == owner) & (then > 0), then == 0
        base_columns += [kept, nobody, ~(kept | nobody), later_units[:, ticks - 1] / LINEAR_UNITS_REFERENCE]

    holder, there = owner[:, source], np.floor(units[:, source])
    one_way = [
        cost / LINEAR_UNITS_REFERENCE,
        np.minimum(cost / np.maximum(there, 1), COST_SHARE_LIMIT),
        (cost > 0) & (cost <= there),
        (away[row, holder, source] - away[row, holder, target]) * (holder > 0),
    ]
    way_back = np.arange(routes) ^ 1
    travel = engine.flight * SECONDS_PER_TICK / TRAVEL_SECONDS_REFERENCE
    route_columns = [travel, same_owner[:, 1:], *one_way, *(column[:, way_back] for column in one_way)]

    production, flying = engine.growth @ holds, coming.sum(axis=1)  # [looks, players], as all that follow
    all_units, all_production = (holds * units[..., None]).sum(axis=1) + flying, max(engine.growth.sum(), 1e-9)
    ahead = (production[:, None] > production[..., None] + 1e-6).sum(axis=2)
    player_columns = [
        _share_vs_strongest(production),
        _share_vs_strongest(all_units),
        production / all_production,
        1 - production.sum(axis=1, keepdims=True) / all_production,
        ahead / np.maximum(living.sum(axis=1, keepdims=True) - 1, 1),
        flying / np.maximum(all_units, 1),
        positions["tick"][:, None] / engine.limit,
    ]
    return {
        "bases": _table(base_columns, looks, bases),
        "routes": _table(route_columns, looks, routes),
        "players": _table(player_columns, looks, players),
        "source": np.tile(source.astype(np.int64), (looks, 1)),
        "target": np.tile(target.astype(np.int64), (looks, 1)),
        "incoming": np.tile(incoming, (looks, 1, 1)),
        "holds": holds.astype(np.float32),
        "living": living.astype(np.float32),
        "needed": cost.astype(np.float32),
        "duel": np.full(looks, players == 2),
    }


def _table(columns: list[np.ndarray], *shape: int) -> np.ndarray:
    table = np.empty((*shape, len(columns)), np.float32)
    for number, column in enumerate(columns):
        table[..., number] = column
    return table


def _incoming(target: np.ndarray, bases: int) -> np.ndarray:
    """``incoming`` for one look, see ``inputs``."""

    count = np.bincount(target, minlength=bases)
    incoming = np.zeros((bases, max(ROUTES_PER_BASE, count.max() + 1)), np.int64)
    incoming[np.arange(incoming.shape[1]) < count[:, None]] = 1 + np.argsort(target, kind="stable")
    return incoming


def _distances(engine: Engine, owner: np.ndarray) -> np.ndarray:
    """From every base to the nearest one that a player other than this owner holds: [looks, owners, bases]."""

    seats = np.arange(len(engine.players) + 1)[:, None]
    others = (owner[:, None] != seats) & (owner[:, None] > 0)  # [looks, owners, bases]
    ticks = np.where(others[:, :, None], engine.travel, np.inf).min(axis=3, initial=engine.travel.max())
    return ticks * (SECONDS_PER_TICK / PATH_SECONDS_REFERENCE)


def _share_vs_strongest(amounts: np.ndarray) -> np.ndarray:
    """Each player's amount out of theirs and the largest of the others', 0.5 where both have none."""

    others = np.where(np.eye(amounts.shape[1], dtype=bool), 0, amounts[:, None]).max(axis=2)
    both = amounts + others
    return np.divide(amounts, both, out=np.full_like(both, 0.5), where=both > 0)
