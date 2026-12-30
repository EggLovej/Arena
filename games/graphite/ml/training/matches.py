"""Matches that never stop, to train the networks that answer for every player at once (ml/looks.py).

``Matches`` keeps a fixed number of them running, with the network in every seat, or in one against
another player in all others. Where one ends, another of the same kind starts, so every recording holds
beginnings, middles and ends, and the same share of each kind. A ``Recording`` keeps the positions
themselves, and ``read`` works out what a network is shown of any of them, while playing and again while
learning.
"""

import functools
import json
from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from game_types import NEUTRAL, PLAYERS, BaseDefinition, EdgeDefinition, MapDefinition
from ml.engine import Engine
from ml.evaluation.evaluate import FIRST_EVALUATION_SEED, rank
from ml.looks import launches, stack
from ml.map_generator import DEFAULT_PARAMS, generate_map
from ml.models.interface import padded_length
from ml.models.orders import draw
from ml.training.opponents import Opponents
from ml.training.selfplay import EARLIER, SELF


# Working out a network's inputs costs time per map, and so does making the map.
MATCHES_PER_MAP = 8
# The network reads this many positions at once, on maps of about the same size. Always as many, because
# on the Apple GPU every new tensor shape costs memory that is never given back (see ``padded_length``).
PIECE = 256
# Fewer on large maps: a piece has at most this many pairs of bases, on which attention spends most of the
# GPU's time and memory. That makes 128 positions from 41 bases on, and 64 from 57. On an M2 Pro,
# learning took a quarter less time than with 128 everywhere.
PAIRS = PIECE * 40**2
MOST_BASES = 256


@dataclass
class _Board:
    """A map and the matches that run on it now."""

    kind: tuple[int, bool]  # its number of players, and whether it is one of ``AllSeatsSettings.other_maps``
    definition: MapDefinition
    engine: Engine
    positions: np.ndarray
    places: np.ndarray  # which of the running matches each position is
    room: int = MATCHES_PER_MAP  # how many more matches may start here
    kept: list[np.ndarray] = field(default_factory=list)  # the positions recorded so far


@dataclass
class Recording:
    """What happened over a number of looks. The arrays are [looks, matches, ...], where a match that ends
    is followed by another, and players and bases count up to the most there can be."""

    boards: list[tuple[Engine, np.ndarray]]  # every map, with all the positions recorded on it
    where: np.ndarray  # [looks + 1, matches, 2]: the board of each position, and which one it is there
    value: np.ndarray  # [looks + 1, matches, players]: what the network expected
    routes: np.ndarray  # [looks, matches, ticks, players]: what everyone ordered, as Engine.play takes it
    units: np.ndarray
    # [looks, matches, players]: the log-probability of what the network drew for a player. 0 if they had no
    # choice, or if the network doesn't learn from what they ordered.
    chance: np.ndarray
    settled: np.ndarray  # [looks, matches, players]: whether these orders led to the player's result
    result: np.ndarray  # and which: their placement (evaluate.rank)
    ended: np.ndarray  # [looks, matches]: whether they ended the match
    owner: np.ndarray  # [looks, matches, bases]: who holds each base after them, -1: no such base
    lengths: list[tuple[int, int, bool]]  # per match that ended: its players, ticks, and whether time was up


class Matches:
    def __init__(self, settings, rng: np.random.Generator):
        """As the ``AllSeatsSettings`` (ml/training/all_seats.py) say."""

        self.settings, self.rng = settings, rng
        self.count, self.most_players = settings.matches, max(settings.players)
        self.opponents = np.resize([settings.teacher] if settings.teacher else settings.opponents, self.count)
        self.earlier = np.flatnonzero(self.opponents == EARLIER)
        self.named = np.flatnonzero(~np.isin(self.opponents, (SELF, EARLIER)))
        self.others = Opponents(settings.workers) if len(self.named) else None
        self.learns = np.ones((self.count, self.most_players), bool)  # from whose orders
        self.on_other_map = np.zeros(self.count, bool)
        self.boards: list[_Board] = []
        # The next number of players comes once every opponent had this one.
        turns = np.arange(self.count) // len(settings.opponents) % len(settings.players)
        for players in sorted(set(settings.players)):
            places = rng.permutation(np.flatnonzero(np.array(settings.players)[turns] == players))
            others = round(settings.other_maps_share * len(places)) if settings.other_maps else 0
            self.on_other_map[places[:others]] = True
            self._start(places[:others], (players, True))
            self._start(places[others:], (players, False))

    def _start(self, places: np.ndarray, kind: tuple[int, bool]) -> None:
        """Start a match in each of these places, on a map of this kind (see ``_Board``)."""

        players, _ = kind
        while len(places):
            board = next((board for board in self.boards if board.room and board.kind == kind), None)
            if board is None:
                definition = self._make_map(*kind)
                engine = Engine(definition)
                board = _Board(kind, definition, engine, engine.start(0), places[:0])
                self.boards.append(board)
            here, places = places[: board.room], places[board.room :]
            board.positions = np.concatenate((board.positions, board.engine.start(len(here))))
            board.places = np.concatenate((board.places, here))
            board.room -= len(here)
            for place, opponent in zip(here.tolist(), self.opponents[here].tolist()):
                if opponent == SELF:
                    continue
                seats = list(range(players))
                if not self.settings.teacher:
                    del seats[self.rng.integers(players)]
                    self.learns[place] = True
                    self.learns[place, seats] = False
                if opponent != EARLIER:
                    names = {seat + 1: opponent for seat in seats}
                    self.others.start(np.searchsorted(self.named, place), board.definition, names)

    def _make_map(self, players: int, other: bool) -> MapDefinition:
        # As make_matchups (ml/training/selfplay.py): now and then a spare wedge stays neutral.
        how = {"wedges": players if players == 2 else players + int(self.rng.integers(2)), "time_limit": None}
        if other:
            how |= json.loads(self.settings.other_maps)
        wedges, time_limit = how.pop("wedges"), how.pop("time_limit")
        seed = int(self.rng.integers(FIRST_EVALUATION_SEED))
        definition = generate_map(seed, replace(DEFAULT_PARAMS, **how), players=players, wedges=wedges).definition
        return replace(definition, time_limit=time_limit or definition.time_limit)

    @torch.no_grad()
    def play(self, network, generator: torch.Generator, before=None) -> Recording:
        """Play on, the network drawing its orders on the generator's device. ``before`` is its earlier version."""

        looks, temperature = self.settings.looks, self.settings.temperature
        self.boards = [board for board in self.boards if board.room or len(board.places)]
        for board in self.boards:
            board.kept = []
        shape = (looks, self.count)
        players = (*shape, self.most_players)
        where = np.zeros((looks + 1, self.count, 2), np.int64)
        value = np.zeros((looks + 1, self.count, self.most_players), np.float32)
        routes, units = np.zeros((2, *shape, network.ticks, self.most_players), np.int32)
        chance, result = np.zeros((2, *players), np.float32)
        settled, ended = np.zeros(players, bool), np.zeros(shape, bool)
        owner, lengths = np.full((*shape, MOST_BASES), -1, np.int8), []

        def ask(network, boards, where: np.ndarray, places: np.ndarray, temperature: float = 1.0):
            # The other maps on their own, or a few large ones would have all positions filled up to their
            # size. A place stays on its kind of map, so these groups are as large at every look.
            for group in (places[~self.on_other_map[places]], places[self.on_other_map[places]]):
                for piece in pieces(boards, where[group]) if len(group) else ():
                    piece = group[piece]
                    inputs, start, _ = read(network, boards, where[piece], self.most_players, generator.device)
                    seen = network.look(inputs)
                    yield piece, seen, draw(network, seen, start, generator=generator, temperature=temperature)

        recorded = Counter()  # per board, how many of its positions
        for look in range(looks + 1):
            now = np.zeros((self.count, 2), np.int64)  # as ``where``, but counting only the running matches
            for number, board in enumerate(self.boards):
                rows = np.arange(len(board.places))
                now[board.places] = np.stack((np.full_like(rows, number), rows), axis=1)
                where[look, board.places] = now[board.places] + (0, recorded[number])
                recorded[number] += len(rows)
                board.kept.append(board.positions.copy())
            current = [(board.engine, board.positions) for board in self.boards]
            asked = ask(network, current, now, np.arange(self.count))
            answers = [(piece, network.value(seen), *orders) for piece, seen, orders in asked]
            # Fetched once all are asked for: a GPU answers while the inputs of the next piece are worked out.
            for piece, expected, *_ in answers:
                value[look, piece] = expected.cpu()
            if look == looks:
                break
            for piece, _, some_routes, some_units, chances in answers:
                routes[look, piece], units[look, piece] = some_routes.cpu(), some_units.cpu()
                chance[look, piece] = chances.sum(dim=1).cpu()
            chance[look, ~self.learns] = 0
            for piece, _, (some_routes, some_units, _) in ask(before, current, now, self.earlier, temperature):
                theirs = ~self.learns[piece, None]
                routes[look, piece] = np.where(theirs, some_routes.cpu(), routes[look, piece])
                units[look, piece] = np.where(theirs, some_units.cpu(), units[look, piece])
            if len(self.named):
                orders = (part[look, self.named] for part in (routes, units))
                routes[look, self.named], units[look, self.named] = self.others.play(*orders)

            leaving = []
            for board in self.boards:
                positions, places, count = board.positions, board.places, len(board.engine.players)
                playing = positions["held"][:, 1:] > 0
                board.engine.play(positions, *(part[look, places, :, :count] for part in (routes, units)))
                owner[look, places, : positions["owner"].shape[1]] = positions["owner"]
                over, fell = positions["over"] > 0, positions["fell"]
                if not (over.any() or fell.any()):
                    continue
                settled[look, places, :count] = playing & (over[:, None] | (fell > 0))
                holds = positions["owner"][:, None] == np.arange(1, count + 1)[:, None]
                result[look, places, :count] = rank(fell, (holds * board.engine.growth).sum(axis=2))
                ended[look, places] = over
                timed_out = (fell == 0).sum(axis=1) > 1
                lengths += zip([count] * over.sum(), positions["tick"][over].tolist(), timed_out[over].tolist())
                leaving.append((places[over], board.kind))
                board.positions, board.places = positions[~over], places[~over]
            for places, kind in leaving:
                self._start(places, kind)

        boards = [(board.engine, np.concatenate(board.kept)) for board in self.boards]
        return Recording(boards, where, value, routes, units, chance, settled, result, ended, owner, lengths)


def pieces(boards: list[tuple[Engine, np.ndarray]], where: np.ndarray) -> list[np.ndarray]:
    """The positions at ``where``, [positions, 2], in groups that ``read`` can take: which ones go together."""

    number = where[:, 0]
    size = np.array([len(engine.growth) for engine, _ in boards])[number]
    order = np.lexsort((number, size))

    def cut(piece: np.ndarray) -> list[np.ndarray]:
        if len(piece) == 1 or len(piece) * size[piece[-1]] ** 2 <= PAIRS:
            return [piece]
        half = len(piece) // 2
        return cut(piece[:half]) + cut(piece[half:])

    return [part for piece in np.split(order, range(PIECE, len(order), PIECE)) for part in cut(piece)]


def read(network, boards, where: np.ndarray, players: int, device) -> tuple[dict, dict, int]:
    """The network's inputs and the ``launches`` of the positions at ``where``, one of ``pieces``, as tensors.
    They are filled up to one of a few sizes: maps with a ``padded_length`` of bases and routes, and
    ``players``. Also returns that number of bases."""

    first = np.flatnonzero(np.diff(where[:, 0], prepend=-1))
    parts = [(boards[rows[0, 0]][0], boards[rows[0, 0]][1][rows[:, 1]]) for rows in np.split(where, first[1:])]
    bases, routes = (max(len(getattr(engine, name)) for engine, _ in parts) for name in ("growth", "routes"))
    bases = padded_length(bases)
    largest = _blank(bases, padded_length(routes), players)
    parts.append((largest, largest.start(1)))
    inputs = stack([network.inputs(*part) for part in parts])
    start = stack([launches(*part, network.orders) for part in parts])
    inputs, start = (
        {name: torch.from_numpy(rows[:-1]).to(device) for name, rows in part.items()} for part in (inputs, start)
    )
    return inputs, start, bases


@functools.cache
def _blank(bases: int, routes: int, players: int) -> Engine:
    """A map of exactly this size, which nobody plays on."""

    owners = PLAYERS[:players] + (NEUTRAL,) * (bases - players)
    ends = ((number % bases, (number + 1 + number // bases) % bases) for number in range(routes // 2))
    return Engine(
        MapDefinition(
            name="blank",
            width=1,
            height=1,
            bases=tuple(BaseDefinition(str(number), owner, 1, 1, 0, 0) for number, owner in enumerate(owners)),
            edges=tuple(EdgeDefinition(str(a), str(b), 1.0) for a, b in ends),
        )
    )
