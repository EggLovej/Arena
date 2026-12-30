"""What Tempo reads of a position, and Tempo's settings.

No number says "mine" or "enemy", because one look serves every player. A base carries the numbers of
the player who holds it, and the network works out which bases belong together from ``owner``.

Units are divided by 100, ticks along one route by 80 (8 s, the longest a generated map has) and ticks
along a chain of routes by 150, which brings them all to about 0 to 1.
"""

from dataclasses import dataclass

import numpy as np

from ml.engine import Engine
from ml.looks import against_the_strongest, table


WINDOW = 5  # ticks: the forecast is read every half second
WINDOWS = 16  # for 8 s, in which every fleet lands
WAITS = 5  # a capture's price is worked out for an order that leaves now, one tick later, and so on
BASE_COLUMNS = 6 + 3 * WINDOWS
PLAYER_COLUMNS = 6
ROUTE_COLUMNS = 4
FAR = 300  # ticks to the nearest rival base when there is none


@dataclass(frozen=True)
class Config:
    width: int = 128  # how many numbers describe a base or a player inside the network
    layers: int = 8
    heads: int = 8
    ticks: int = 5  # from one look to the next, at most WAITS
    orders: int = 5  # that a player may give after a look, at most ``ticks``


def inputs(engine: Engine, positions: np.ndarray) -> dict[str, np.ndarray]:
    """The tables, one row per position. Filling them up with zeros adds bases, players and routes that
    the network leaves out."""

    owner, units = positions["owner"], positions["units"]
    looks, bases = owner.shape
    players = len(engine.players)
    source, target = engine.routes.T
    every_look = np.arange(looks)[:, None]
    assert engine.flight.max() <= WINDOWS * WINDOW, "fleets that land after the last window would be left out"

    ticks = max(WINDOWS * WINDOW, int(engine.flight.max()) + WAITS - 1)
    owner_then, units_then = engine.look_ahead(positions, ticks)
    landing = engine.landings(positions, WINDOWS, WINDOW)
    needed = engine.captures(positions, owner_then, units_then, WAITS)
    # After each window: [looks, bases, WINDOWS].
    owner_then, units_then = (
        part[:, WINDOW - 1 : WINDOWS * WINDOW : WINDOW].transpose(0, 2, 1) for part in (owner_then, units_then)
    )

    # The way to the nearest base of a rival, for whoever holds this base (0: nobody).
    to_rivals = np.minimum(engine.to_rivals(positions), FAR)
    to_rival = to_rivals[every_look, owner, np.arange(bases)]
    sender, goal = owner[:, source], owner[:, target]
    front = np.zeros((looks, bases), bool)  # whether a route leads to a rival's base
    look, route = np.nonzero((goal > 0) & (goal != sender))
    front[look, source[route]] = True

    holds = owner[:, None] == np.arange(1, 1 + players)[:, None]  # [looks, players, bases]
    flying = landing.sum(axis=(1, 3))
    all_units = units.sum(axis=1) + flying.sum(axis=1)
    now = table(
        (looks, bases),
        owner == 0,
        units / 100,
        engine.growth,  # units a tick: production / 10
        units / np.maximum(all_units, 1)[:, None],
        to_rival / 150,
        front,
    )
    later = (owner_then == owner[:, :, None], owner_then == 0, units_then / 100)

    production = holds @ engine.growth
    force = (holds * units[:, None]).sum(axis=2) + flying
    player_table = table(
        (looks, players),
        production / engine.growth.sum(),
        force / np.maximum(all_units, 1)[:, None],
        holds.sum(axis=2) / bases,
        *against_the_strongest(np.stack((production, force))),
        positions["tick"][:, None] / engine.limit,
    )
    route_table = table(
        (looks, len(source)),
        1,
        engine.flight / 80,
        needed[..., 0] / 100,
        to_rivals[every_look, sender, target] < to_rival[:, source],  # towards the front
    )
    return {
        "bases": np.concatenate((now, *later), axis=2, dtype=np.float32),  # [looks, bases, BASE_COLUMNS]
        "owner": 1 + owner.astype(np.int64),  # [looks, bases]: 0 no base, 1 nobody, 1 + a player's number
        "players": player_table,  # [looks, players, PLAYER_COLUMNS]
        "living": positions["held"][:, 1:] > 0,  # [looks, players]
        "landing": landing / 100,  # [looks, bases, players, WINDOWS]
        "travel": np.repeat(np.minimum(engine.travel, FAR)[None] / 150, looks, axis=0),  # [looks, bases, bases]
        "ends": np.repeat(engine.routes[None].astype(np.int64), looks, axis=0),  # [looks, routes, 2]
        "routes": route_table,  # [looks, routes, ROUTE_COLUMNS]
        "needed": needed.astype(np.float32),  # [looks, routes, WAITS]
    }
