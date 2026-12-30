"""What Tempo reads of a position, and Tempo's settings.

No number says "mine" or "enemy", because one look serves every player. A base carries the numbers of
the player who holds it, and the network works out which bases belong together from ``owner``.

Units are divided by 100, ticks along one route by 80 (8 s, the longest a generated map has) and ticks
along a chain of routes by 150, which brings them all to about 0 to 1.
"""

from dataclasses import dataclass

import numpy as np

from ml.engine import Engine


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

    ticks = max(WINDOWS * WINDOW, int(engine.flight.max()) + WAITS - 1)
    owner_then, units_then = engine.look_ahead(positions, ticks)
    landing = engine.landings(positions, WINDOWS, WINDOW)
    needed = engine.captures(positions, owner_then, units_then, WAITS)
    owner_then, units_then = (part[:, WINDOW - 1 : WINDOWS * WINDOW : WINDOW] for part in (owner_then, units_then))

    # For whoever holds a base (0: nobody), the bases that somebody else holds and the way to the nearest.
    holds = owner[:, None] == np.arange(1 + players)[:, None]  # [looks, holders, bases]
    rival = ~holds & (owner > 0)[:, None]
    to_rival = np.where(rival[:, :, None], engine.travel, FAR).min(axis=3, initial=FAR)
    front = np.zeros((looks, bases), bool)
    look, route = np.nonzero(rival[every_look, owner[:, source], target])
    front[look, source[route]] = True

    flying = landing.sum(axis=(1, 3))
    all_units = units.sum(axis=1) + flying.sum(axis=1)
    base_columns = [
        owner == 0,
        units / 100,
        np.tile(engine.growth, (looks, 1)),  # units a tick: production / 10
        units / np.maximum(all_units, 1)[:, None],
        to_rival[every_look, owner, np.arange(bases)] / 150,
        front,
    ]
    for window in range(WINDOWS):
        then = owner_then[:, window]
        base_columns += [then == owner, then == 0, units_then[:, window] / 100]

    production = holds[:, 1:] @ engine.growth
    force = (holds[:, 1:] * units[:, None]).sum(axis=2) + flying
    player_columns = [
        production / engine.growth.sum(),
        force / np.maximum(all_units, 1)[:, None],
        holds[:, 1:].mean(axis=2),
        _against_the_strongest(production),
        _against_the_strongest(force),
        np.repeat(positions["tick"][:, None] / engine.limit, players, axis=1),
    ]

    sender = owner[:, source]
    route_columns = [
        np.ones((looks, len(source))),
        np.tile(engine.flight / 80, (looks, 1)),
        needed[..., 0] / 100,
        to_rival[every_look, sender, target] < to_rival[every_look, sender, source],  # towards the front
    ]
    return {
        "bases": np.stack(base_columns, axis=-1).astype(np.float32),  # [looks, bases, BASE_COLUMNS]
        "owner": 1 + owner.astype(np.int64),  # [looks, bases]: 0 no base, 1 nobody, 1 + a player's number
        "players": np.stack(player_columns, axis=-1).astype(np.float32),  # [looks, players, PLAYER_COLUMNS]
        "living": positions["held"][:, 1:] > 0,  # [looks, players]
        "landing": landing / 100,  # [looks, bases, players, WINDOWS]
        "travel": np.tile(np.minimum(engine.travel, FAR) / 150, (looks, 1, 1)),  # [looks, bases, bases]
        "ends": np.tile(engine.routes.astype(np.int64), (looks, 1, 1)),  # [looks, routes, 2]
        "routes": np.stack(route_columns, axis=-1).astype(np.float32),  # [looks, routes, ROUTE_COLUMNS]
        "needed": needed.astype(np.float32),  # [looks, routes, WAITS]
    }


def _against_the_strongest(amount: np.ndarray) -> np.ndarray:
    """Each player's share of what they and their strongest rival have together: [looks, players]."""

    themselves = np.eye(amount.shape[1], dtype=bool)
    strongest = np.where(themselves, 0, amount[:, None]).max(axis=2)
    both = amount + strongest
    return np.where(both > 0, amount / np.where(both > 0, both, 1), 0.5)
