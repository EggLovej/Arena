"""The seats of training matches (ml/training/matches.py) that other players take: AI files and checkpoints,
by any name that ``load_player`` takes.

They want a ``GameView`` on every tick, one at a time, so they play in processes of their own, where
``game.py`` keeps their matches in step with the engine.
"""

import functools
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from game import Game
from game_types import MapDefinition, SendAction
from ml.play.players import keeps_memory, load_player
from ml.play.workers import worker_context


class Opponents:
    def __init__(self, processes: int):
        # One executor for each process, so that a match stays where it started.
        self.processes = [ProcessPoolExecutor(1, worker_context()) for _ in range(processes)]
        self.starting = [{} for _ in self.processes]

    def start(self, match: int, definition: MapDefinition, names: dict[int, str]) -> None:
        """Take these seats, numbered from 1, in a new match. Matches are counted from 0, and a new one
        replaces the one with its number."""

        self.starting[match % len(self.processes)][match // len(self.processes)] = definition, names

    def play(self, routes: np.ndarray, units: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Play all matches on by the orders for the next ticks, [matches, ticks, players] as ``Engine.play``
        takes them. Returns them with those of the seats taken here filled in."""

        shares = [slice(number, None, len(self.processes)) for number in range(len(self.processes))]
        jobs = [
            process.submit(_play, starting, routes[share], units[share])
            for process, starting, share in zip(self.processes, self.starting, shares)
        ]
        for share, job in zip(shares, jobs):
            routes[share], units[share] = job.result()
        self.starting = [{} for _ in self.processes]
        return routes, units


class _Match:
    def __init__(self, definition: MapDefinition, names: dict[int, str]):
        self.game = Game(definition)
        self.ends = [ends for edge in definition.edges for ends in ((edge.a, edge.b), (edge.b, edge.a))]
        self.players = {
            seat: load_player(name) if keeps_memory(name) else _shared(name) for seat, name in names.items()
        }

    def play(self, routes: np.ndarray, units: np.ndarray) -> None:
        for some_routes, some_units in zip(routes, units):
            actions = {}
            for number, seat in enumerate(self.game.players):
                if number + 1 in self.players:
                    action = self.players[number + 1](self.game.view_for(seat))
                    some_routes[number] = -1
                    if action is not None:
                        some_routes[number] = self.ends.index((action.source_id, action.target_id))
                        some_units[number] = action.units
                if some_routes[number] >= 0:
                    source, target = self.ends[some_routes[number]]
                    # As the engine: an attack can overtake an order. If nothing is left, the game refuses it.
                    held = int(self.game.bases[source].units)
                    actions[seat] = SendAction(source, target, min(int(some_units[number]), held))
            self.game.step(actions)


_matches: dict[int, _Match] = {}  # in a process of ``Opponents``: its share of the matches
_shared = functools.cache(load_player)


def _play(starting: dict, routes: np.ndarray, units: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    for match, (definition, names) in starting.items():
        _matches[match] = _Match(definition, names)
    for match, orders in enumerate(zip(routes, units)):
        _matches[match].play(*orders)
    return routes, units
