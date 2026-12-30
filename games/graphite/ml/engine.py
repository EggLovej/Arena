"""Graphite's rules for many matches at once: ``game.py`` in C, for training and for the networks' inputs.

    engine = Engine(definition)
    positions = engine.start(1024)
    engine.play(positions, routes, units)
    positions["owner"], positions["units"]      # (matches, bases)
    earlier = positions.copy()

Positions are a numpy array with one entry per match, so keeping, copying and picking them is numpy's
job. ``tests/test_engine.py`` plays the engine against ``game.py``, which stays the rules everyone
reads: a change there has to be made in ``engine.c`` too.

Players are numbered from 1 in seat order, and 0 is neutral. Bases and edges keep the map's order.
An edge is two routes: route 2e runs from edge e's a to its b, and route 2e + 1 back.
"""

import ctypes
import functools
import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np

from game_types import MATCH_SECONDS, NEUTRAL, PLAYERS, GameView, MapDefinition
from ml.encoding.forecast import ticks_until_arrival


SECONDS_PER_TICK = 0.1
SOURCE = Path(__file__).with_suffix(".c")
FLEET = np.dtype(
    [("units", "i4"), ("target", "i2"), ("lands", "i2"), ("next", "i2"), ("owner", "i1")], align=True
)


@functools.cache
def _library() -> ctypes.CDLL:
    """engine.c, compiled on first use and after every change, which takes under a second."""

    built = SOURCE.parent / "__pycache__" / f"engine-{hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16]}.so"
    if not built.exists():
        built.parent.mkdir(exist_ok=True)
        own = built.with_suffix(f".{os.getpid()}")  # several processes may compile at once
        # Contracting a * b + c into one instruction would round differently from Python.
        subprocess.run(["cc", "-O3", "-ffp-contract=off", "-shared", "-fPIC", SOURCE, "-o", own], check=True)
        own.replace(built)
    return ctypes.CDLL(str(built))


class _Map(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int32) for name in ("bases", "routes", "players", "ring", "limit", "size")] + [
        (name, ctypes.c_void_p) for name in ("growth", "from", "to", "flight")
    ]


class Engine:
    """One map's matches. ``players`` holds the game's ids in seat order, ``routes`` each route's source and
    target base, ``flight`` the ticks a fleet takes along it, ``growth`` the units each base makes per tick
    for its owner, and ``limit`` a match's last tick. A bot, which isn't given the map, can use its first
    view of a match instead."""

    def __init__(self, definition: MapDefinition | GameView):
        index = {base.id: i for i, base in enumerate(definition.bases)}
        owners = [base.owner for base in definition.bases]
        self.players = tuple(player for player in PLAYERS if player in owners)
        ends = np.array([(index[edge.a], index[edge.b]) for edge in definition.edges], np.int32)
        self.routes = np.stack([ends, ends[:, ::-1]], 1).reshape(-1, 2)
        ticks = [ticks_until_arrival(edge.travel_time, SECONDS_PER_TICK) for edge in definition.edges]
        self.flight = np.repeat(np.array(ticks, np.int32), 2)
        self._number = {NEUTRAL: 0} | {player: number for number, player in enumerate(self.players, 1)}
        self._owner = np.array([self._number[owner] for owner in owners], np.int8)
        self._units = np.array([base.units for base in definition.bases], float)

        bases, players, ring = len(owners), len(self.players), int(self.flight.max())
        # One match: see engine.c for how fleets are kept. Its parts are in the order engine.c has them.
        self.position = np.dtype(
            [
                ("units", "f8", bases),
                ("fleets", FLEET, ring * players),
                ("tick", "i4"),
                ("over", "i4"),  # 1 once one player or none is left, or time is up
                ("fell", "i4", players),  # the tick each player lost their last base and fleet, 0 before
                ("held", "i4", players + 1),  # how many bases and fleets each owner has
                ("first", "i2", ring),  # per landing tick, the first fleet and the last; -1: none
                ("last", "i2", ring),
                ("owner", "i1", bases),
            ],
            align=True,
        )
        self.growth = np.array([base.production_rate for base in definition.bases]) * SECONDS_PER_TICK
        self.limit = round((definition.time_limit or MATCH_SECONDS) / SECONDS_PER_TICK)
        assert self.limit + ring <= 2**15, "a fleet's landing tick has 16 bits"
        # The map's arrays, which C reads where they are.
        self._arrays = (self.growth, *self.routes.T.copy(), self.flight)
        sizes = (bases, len(self.routes), players, ring, self.limit, self.position.itemsize)
        self._map = _Map(*sizes, *(array.ctypes.data for array in self._arrays))

    @functools.cached_property
    def travel(self) -> np.ndarray:
        """The ticks from every base to every other along the fastest chain of routes, (bases, bases)."""

        ticks = np.full((len(self._owner),) * 2, np.inf, np.float32)
        np.fill_diagonal(ticks, 0)
        ticks[tuple(self.routes.T)] = self.flight
        for stop in range(len(ticks)):
            ticks = np.minimum(ticks, ticks[:, stop, None] + ticks[stop])
        return ticks

    def start(self, matches: int) -> np.ndarray:
        """The first position of this many matches."""

        positions = np.zeros(matches, self.position)
        positions["units"] = self._units
        positions["owner"] = self._owner
        positions["held"] = np.bincount(self._owner, minlength=len(self.players) + 1)
        positions["first"] = -1
        return positions

    def position_of(self, view: GameView) -> np.ndarray:
        """The position a bot is shown, as one match. ``fell`` stays 0, because a view doesn't say when a
        player fell; whoever has nothing left is out (``held``)."""

        positions = np.zeros(1, self.position)
        position, ring = positions[0], self._map.ring
        fleets, first, last = position["fleets"], position["first"], position["last"]
        position["tick"] = view.tick
        position["units"] = [base.units for base in view.bases]
        position["owner"] = [self._number[base.owner] for base in view.bases]
        first[:] = -1
        base = {base.id: number for number, base in enumerate(view.bases)}
        for fleet in view.fleets:
            owner = self._number[fleet.owner]
            left = ticks_until_arrival(fleet.remaining_time, SECONDS_PER_TICK)
            launched = view.tick + left - ticks_until_arrival(fleet.total_time, SECONDS_PER_TICK)
            number, slot = launched % ring * len(self.players) + owner - 1, (view.tick + left - 1) % ring
            fleets[number] = fleet.units, base[fleet.target_id], view.tick + left, -1, owner
            if first[slot] < 0:
                first[slot] = number
            else:
                fleets["next"][last[slot]] = number
            last[slot] = number

        owners = np.concatenate((position["owner"], fleets["owner"][fleets["units"] > 0]))
        position["held"] = np.bincount(owners, minlength=len(self.players) + 1)
        return positions

    def play(self, positions: np.ndarray, routes: np.ndarray, units: np.ndarray) -> None:
        """Play the matches on, in place, by every player's moves for the next ticks.

        Both arrays are (matches, ticks, players); route -1 is no move. Two things differ from
        ``Game.step``: a send of more units than its base holds is cut to what is there, since a
        plan can be overtaken by an attack, and a match that is over stays as it is.
        """

        routes, units = np.ascontiguousarray(routes, np.int32), np.ascontiguousarray(units, np.int32)
        ticks = routes.shape[1]
        assert routes.shape == units.shape == (len(positions), ticks, len(self.players))
        self._call("play", positions, ticks, routes, units)

    def look_ahead(self, positions: np.ndarray, ticks: int) -> tuple[np.ndarray, np.ndarray]:
        """Every base's owner and units, (matches, ticks, bases), after each of the next ticks if nobody
        sends anything more. The forecast plays on past the end of a match."""

        shape = (len(positions), ticks, len(self._owner))
        owner, units = np.empty(shape, np.int8), np.empty(shape)
        self._call("look_ahead", positions, ticks, owner, units)
        return owner, units

    def landings(self, positions: np.ndarray, windows: int, width: int) -> np.ndarray:
        """The units on their way, (matches, bases, players, windows). The first window is the next
        ``width`` ticks; fleets landing after the last one are left out."""

        units = np.zeros((len(positions), len(self._owner), len(self.players), windows), np.float32)
        self._call("landings", positions, windows, width, units)
        return units

    def to_rivals(self, positions: np.ndarray) -> np.ndarray:
        """The ticks from every base to the nearest one of a player other than this owner, (matches,
        players + 1, bases): first for neutral, then for each player. Infinite if there is none."""

        ticks = np.empty((len(positions), len(self.players) + 1, len(self._owner)), np.float32)
        self._call("to_rivals", positions, self.travel, ticks)
        return ticks

    def captures(self, positions: np.ndarray, owner: np.ndarray, units: np.ndarray, waits: int) -> np.ndarray:
        """The fewest units that, sent along a route by its base's owner, make the target theirs when they land.

        (matches, routes, waits): sent now, after one tick, and so on. 0 if the target will be
        theirs anyway or the base is neutral. ``owner`` and ``units`` are what ``look_ahead``
        returned, for at least the longest flight and the longest wait together.
        """

        ticks = owner.shape[1]
        assert owner.shape == units.shape and len(owner) == len(positions) and ticks >= self._map.ring + waits - 1
        needed = np.empty((len(positions), len(self.routes), waits), np.int32)
        self._call("captures", positions, ticks, owner, units, waits, needed)
        return needed

    def _call(self, function: str, positions: np.ndarray, *arguments: int | np.ndarray) -> None:
        assert positions.dtype == self.position
        passed = [ctypes.byref(self._map)]
        for value in (positions, len(positions), *arguments):
            if isinstance(value, np.ndarray):
                assert value.flags.c_contiguous
                passed.append(ctypes.c_void_p(value.ctypes.data))
            else:
                passed.append(ctypes.c_int32(value))
        getattr(_library(), function)(*passed)
