"""Measure a player against fixed opponents on fixed maps.

The maps are ones training never sees: the hand-made maps in ``maps/`` plus
generated maps from seeds reserved for evaluation. Every pairing is played
from every seat, so an unfair map cannot flatter any side. With more than two
players the measured player takes one seat, the opponent all the others.

A player is named by a short text (all of them are in ml/play/players.py):

    untrained            a network with random weights (untrained:7 picks the seed)
    path/to/model.pt     a saved checkpoint
    strategic_ai         any AI file in ais/

From the game directory:

    .venv/bin/python -m ml evaluate --candidate untrained
    .venv/bin/python -m ml evaluate --candidate ml/runs/demo/random.pt --opponents strategic_ai
    .venv/bin/python -m ml evaluate --candidate strategic_ai --quick
    .venv/bin/python -m ml evaluate --candidate beast_ai --players 2 3 4
"""

import argparse
import os
import statistics
import sys
import time
import zlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from multiprocessing import Pool

import numpy as np

from game import Game
from game_types import MATCH_SECONDS, PLAYERS, MapDefinition
from loading import available_maps, load_map

from ml.map_generator import generate_map
from ml.play.players import UNTRAINED, Controller, load_player


# Generated maps from these seeds are for evaluation only. Training must draw
# its maps from seeds below the first one.
FIRST_EVALUATION_SEED = 900_000
DEFAULT_GENERATED_MAPS = 30
DEFAULT_OPPONENTS = ("aggressive_ai", "careful_ai", "strategic_ai")
TRAINING = "network in training"  # how ``evaluate_model`` names the network it measures


@dataclass(frozen=True)
class MatchPlan:
    """One game to play: which map, which seat the candidate takes, against whom.

    The opponent takes every other seat of a map for ``players``."""

    map_set: str  # "bundled" or "generated"
    map_key: str  # map name, or the seed as text
    candidate_seat: int
    opponent: str
    repeat: int
    players: int = 2


@dataclass(frozen=True)
class MatchResult:
    plan: MatchPlan
    result: float  # the candidate's placement, +1 first to -1 last (see ``placements``)
    seconds: float  # game time when the match ended
    timed_out: bool  # the game reached its time limit


@dataclass(frozen=True)
class Summary:
    games: int
    wins: int  # games the candidate placed first in
    # Placements from 0 (last) to 1 (first); a 1v1 draw counts 1/2.
    score: float
    margin: float  # the score would likely land within this much if replayed (95%)
    decided: float  # share of games that ended before the time limit
    median_seconds: float


class Evaluation:
    def __init__(self, candidate: str, results: list[MatchResult]):
        self.candidate = candidate
        self.results = results

    def summary(self, opponent: str | None = None, map_set: str | None = None, players: int | None = None) -> Summary:
        """Totals over all games, or only those against one opponent, on one map set or with one player count."""

        chosen = [
            result
            for result in self.results
            if opponent in (None, result.plan.opponent)
            and map_set in (None, result.plan.map_set)
            and players in (None, result.plan.players)
        ]
        games = len(chosen)
        points = sum((result.result + 1) / 2 for result in chosen)
        # Two imaginary wins and two losses keep the margin honest when every game went the same way.
        adjusted = (points + 2) / (games + 4)
        return Summary(
            games=games,
            wins=sum(result.result == 1 for result in chosen),
            score=points / games if games else 0.0,
            margin=1.96 * (adjusted * (1 - adjusted) / (games + 4)) ** 0.5,
            decided=1 - sum(result.timed_out for result in chosen) / games if games else 0.0,
            median_seconds=statistics.median(result.seconds for result in chosen) if chosen else 0.0,
        )

    def table(self) -> str:
        opponents = sorted({result.plan.opponent for result in self.results})
        map_sets = sorted({result.plan.map_set for result in self.results})
        counts = sorted({result.plan.players for result in self.results})
        rows = [(f"vs {opponent}", self.summary(opponent=opponent)) for opponent in opponents]
        rows += [(f"on {map_set} maps", self.summary(map_set=map_set)) for map_set in map_sets]
        rows += [(f"with {count} players", self.summary(players=count)) for count in counts if len(counts) > 1]
        rows.append(("overall", self.summary()))

        lines = [f"{'':22}{'games':>6}{'wins':>6}{'score':>16}{'decided':>9}{'median length':>15}"]
        for label, s in rows:
            score = f"{s.score:6.1%} ± {s.margin:4.1%}"
            lines.append(f"{label:22}{s.games:6d}{s.wins:6d}{score:>16}{s.decided:9.0%}{s.median_seconds:14.0f}s")
        return "\n".join(lines)


def evaluate(
    candidate: str,
    opponents: Iterable[str] = DEFAULT_OPPONENTS,
    generated_maps: int = DEFAULT_GENERATED_MAPS,
    bundled_maps: bool = True,
    repeats: int = 1,
    greedy: bool = False,
    workers: int | None = None,
    max_seconds: float = MATCH_SECONDS,
    on_progress: Callable[[list[MatchResult], int], None] | None = None,
    skip_generated: int = 0,
    players: Iterable[int] = (2,),
) -> Evaluation:
    """Play every pairing, with each number of ``players``, and return the results.

    ``on_progress`` is called after each finished game with the results so far
    and the total number of games.
    """

    plans = _plans(players, opponents, generated_maps, bundled_maps, skip_generated, repeats)
    jobs = [(plan, candidate, greedy, max_seconds) for plan in plans]
    if workers is None:
        workers = max(1, (os.cpu_count() or 2) - 2)

    results: list[MatchResult] = []
    if workers == 1:
        finished = map(_play, jobs)
        for result in finished:
            results.append(result)
            if on_progress:
                on_progress(results, len(plans))
    else:
        with Pool(workers, initializer=_prepare_worker) as pool:
            for result in pool.imap_unordered(_play, jobs):
                results.append(result)
                if on_progress:
                    on_progress(results, len(plans))

    # Finishing order depends on timing; sort so the same run always reports the same list.
    results.sort(key=lambda result: repr(result.plan))
    return Evaluation(candidate, results)


def evaluate_model(
    pool,
    model,
    generated_maps: int,
    opponents: Iterable[str] = DEFAULT_OPPONENTS,
    models: dict | None = None,
    min_send_gap: int = 0,
    seed: int = 0,
    players: Iterable[int] = (2,),
) -> Evaluation:
    """``evaluate`` for a network in training, played by its trainer's ``RolloutPool``: every
    seat of the first ``generated_maps`` evaluation maps for each player count against each
    opponent, which takes the other seats.

    ``models`` holds the opponents that are networks, by name. Every network here plays under
    ``min_send_gap``; the scripted AIs play as always. The same seed every time compares
    rounds on equal luck.
    """

    # Imported here, as the rollouts import this module.
    from ml.play.rollout import Matchup, Seat

    networks = {TRAINING: model, **(models or {})}
    plans = _plans(players, opponents, generated_maps, bundled_maps=False)
    matchups = []
    for plan in plans:
        opponent = Seat(plan.opponent, min_send_gap=min_send_gap if plan.opponent in networks else 0)
        seats = tuple(
            Seat(TRAINING, min_send_gap=min_send_gap) if player == plan.candidate_seat else opponent
            for player in PLAYERS[: plan.players]
        )
        matchups.append(Matchup(generate_map(int(plan.map_key), players=plan.players).definition, seats))

    results = []
    for plan, record in zip(plans, pool.play(matchups, networks, seed=seed)):
        results.append(MatchResult(plan, record.results[plan.candidate_seat], record.ticks * 0.1, record.timed_out))
    return Evaluation(TRAINING, results)


def _plans(
    players: Iterable[int],
    opponents: Iterable[str],
    generated_maps: int,
    bundled_maps: bool,
    skip_generated: int = 0,
    repeats: int = 1,
) -> list[MatchPlan]:
    """Every seat of every map against every opponent, for each number of players."""

    return [
        MatchPlan(map_set, map_key, seat, opponent, repeat, count)
        for count in players
        for opponent in opponents
        for map_set, map_key in evaluation_maps(generated_maps, bundled_maps, skip_generated, count)
        for seat in PLAYERS[:count]
        for repeat in range(repeats)
    ]


def evaluation_maps(
    generated_maps: int = DEFAULT_GENERATED_MAPS,
    bundled_maps: bool = True,
    skip_generated: int = 0,
    players: int = 2,
) -> list[tuple[str, str]]:
    """The maps to evaluate on with that many ``players``. ``skip_generated`` passes over that many generated maps first.

    Trainers pick a run's best model by its results on the first few generated
    maps. Skipping past those gives a verdict on maps that played no part in
    the choice.
    """

    maps = []
    if bundled_maps:
        for name in available_maps():
            # Maps saved from the viewer are generated, not hand-made, so they do not belong here.
            if not name.startswith("generated_") and len(Game(load_map(name)).players) == players:
                maps.append(("bundled", name))
    first = FIRST_EVALUATION_SEED + skip_generated
    maps += [("generated", str(first + index)) for index in range(generated_maps)]
    return maps


def play_match(
    definition: MapDefinition,
    controllers: Iterable[Controller],
    max_seconds: float = MATCH_SECONDS,
) -> tuple[Game, dict[int, float]]:
    """Play one match to the end, or to the map's time limit (``max_seconds`` for maps without one).

    ``controllers`` holds one player per seat, in the order of PLAYERS. Returns the finished
    game and every seat's placement.
    """

    game = Game(definition)
    seats = dict(zip(game.players, controllers, strict=True))
    max_ticks = round((definition.time_limit or max_seconds) / game.seconds_per_tick)
    knocked_out = {}
    while not game.is_finished() and game.tick < max_ticks:
        game.step({player: controller(game.view_for(player)) for player, controller in seats.items()})
        for player in seats.keys() - game.living_players():
            knocked_out.setdefault(player, game.tick)
    return game, placements(game, knocked_out)


def placements(game: Game, knocked_out: dict[int, int]) -> dict[int, float]:
    """``rank`` for one game. ``knocked_out`` holds the tick each player who is out went out."""

    production = dict.fromkeys(game.players, 0.0)
    for base in game.bases.values():
        if base.owner in production:
            production[base.owner] += base.production_rate
    fell = [knocked_out.get(player, 0) for player in game.players]
    ranked = rank(np.array([fell]), np.array([list(production.values())]))
    return dict(zip(game.players, ranked[0].tolist()))


def rank(fell: np.ndarray, production: np.ndarray) -> np.ndarray:
    """Every player's result, evenly spaced from +1 for first place to -1 for last: [matches, players],
    as are the tick each was knocked out, 0 for whoever is still in, and what their bases produce.

    The last player standing comes first. Knocked-out players come last, the later out the
    higher. Players still in at the time limit come before them: in a 1v1 they share both
    places, a draw worth 0 as on the leaderboard; with more players they are ranked by
    production, so waiting for the clock does not pay. Players level on a rank share its places.
    """

    last = fell.shape[1] - 1
    # Above every tick. Rounded, because the same bases can add up differently in another order.
    still_in = 1e6 + (production.round(6) if last > 1 else 0)
    standing = np.where(fell == 0, still_in, fell)
    other, own = standing[:, None], standing[:, :, None]
    return 1 - (2 * (other > own).sum(axis=2) + (other == own).sum(axis=2) - 1) / last


def _prepare_worker() -> None:
    import torch

    # One thread per worker; the workers themselves already use every core.
    torch.set_num_threads(1)


def _play(job: tuple) -> MatchResult:
    plan, candidate, greedy, max_seconds = job
    if plan.map_set == "bundled":
        definition = load_map(plan.map_key)
    else:
        definition = generate_map(int(plan.map_key), players=plan.players).definition

    # The same plan always gets the same seed, so a run can be repeated exactly.
    seed = zlib.crc32(repr(plan).encode())
    controllers = [load_player(plan.opponent, greedy, seed + number) for number in range(1, plan.players)]
    controllers.insert(PLAYERS.index(plan.candidate_seat), load_player(candidate, greedy, seed))
    game, results = play_match(definition, controllers, max_seconds)
    return MatchResult(plan, results[plan.candidate_seat], game.time_seconds, not game.is_finished())


def _print_progress(results: list[MatchResult], total: int, started: float) -> None:
    wins = sum(result.result == 1 for result in results)
    score = statistics.fmean((result.result + 1) / 2 for result in results)
    line = f"  {len(results):4d}/{total} games   {wins} wins, score {score:.1%}   {time.perf_counter() - started:4.0f}s"
    if sys.stdout.isatty():
        print("\r" + line, end="\n" if len(results) == total else "", flush=True)
    elif len(results) % 25 == 0 or len(results) == total:
        print(line, flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--candidate", default=UNTRAINED)
    parser.add_argument("--opponents", nargs="+", default=list(DEFAULT_OPPONENTS))
    parser.add_argument("--generated-maps", type=int, default=DEFAULT_GENERATED_MAPS)
    parser.add_argument("--no-bundled-maps", action="store_true")
    parser.add_argument(
        "--skip-generated",
        type=int,
        default=0,
        help="Pass over this many generated maps first, for a verdict on maps no trainer has looked at",
    )
    parser.add_argument("--players", type=int, nargs="+", default=[2], help="Players per match, such as 2 3 4")
    parser.add_argument("--repeats", type=int, default=1, help="Games per map, seat, and opponent")
    parser.add_argument("--greedy", action="store_true", help="Networks always play their most likely choice")
    parser.add_argument("--quick", action="store_true", help="Generated maps only, and just 8 of them")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--max-seconds", type=float, default=MATCH_SECONDS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generated = 8 if args.quick else args.generated_maps
    bundled = not (args.quick or args.no_bundled_maps)

    print(f"Candidate: {args.candidate}" + (" (greedy)" if args.greedy else ""))
    for count in args.players:
        bundled_count = len(evaluation_maps(0, bundled, players=count))
        print(f"{count} players: {bundled_count} bundled + {generated} generated maps, every seat")
    print()
    started = time.perf_counter()
    evaluation = evaluate(
        args.candidate,
        args.opponents,
        generated,
        bundled,
        args.repeats,
        args.greedy,
        args.workers,
        args.max_seconds,
        on_progress=lambda results, total: _print_progress(results, total, started),
        skip_generated=args.skip_generated,
        players=args.players,
    )
    print("\n" + evaluation.table())


if __name__ == "__main__":
    main()
