"""Self-play for the networks that answer for every player at once (ml/looks.py).

The network plays every seat of many matches that never stop (ml/training/matches.py). Each update

1. plays all of them on for a number of looks at the board,
2. judges every player's orders by how things went afterwards compared with what was expected, and
3. learns: orders that turned out better than expected become a little more likely (PPO), and the
   network gets its lesson, which is its own rule for what else there is to learn from a position.

Orders are learned from the positions with the largest surprises, the lesson from a random share: only
surprises would teach the network that a safe position isn't safe. A position picked for both is looked at
once.

Other players can take seats too. As opponents they keep the network from learning only what works against
itself. As a teacher, one plays every seat and the network copies its orders, for a quick start: it learns
them as orders that all turned out equally well.

Started through ``ml/training/train.py``, from random weights with the settings of ``Network``, or from
a checkpoint:

    .venv/bin/python -m ml train all_seats --run first --model NAME
    .venv/bin/python -m ml train all_seats --run second --init ml/runs/first/latest.pt
    .venv/bin/python -m ml train all_seats --run copy --model NAME --teacher network:checkpoints/beast_ai.pt
"""

import copy
import importlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ml.device import default_device, release_cached_memory
from ml.evaluation.evaluate import evaluate
from ml.models.checkpoint import RANDOM, history_entry, write_checkpoint
from ml.models.orders import measure
from ml.play.players import load_player
from ml.training import runlog
from ml.training.matches import Matches, Recording, pieces, read
from ml.training.selfplay import EARLIER, SELF, adapted_learning_rate, entropy_bonus


FORECASTS = (100, 300)  # in ticks: a lesson is told who holds each base 10 and 30 s later


@dataclass(frozen=True)
class AllSeatsSettings:
    updates: int = 1000
    config: str = "{}"  # the settings of a network with random weights, as JSON
    # From an update on, the ticks between looks and the orders per look, as "update:ticks:orders".
    # Learning is easier with few orders at first. Empty: the network's own numbers.
    ramp: tuple[str, ...] = ()

    # ---- Matches -----------------------------------------------------------------
    matches: int = 1024  # always running
    looks: int = 128  # at each of them per update; only recordings longer than ``FORECASTS`` teach them
    players: tuple[int, ...] = (2, 2, 2, 2, 2, 2, 3, 3, 4, 4)  # of the matches, taken in turn
    # Who takes every seat but one, taken in turn: "self" (the network has every seat), "earlier model"
    # (one of the run's numbered files, another for each update) or a player by name.
    opponents: tuple[str, ...] = (SELF,)
    # A player by name who takes every seat of every match, for a network that looks at every tick: it
    # learns the teacher's orders and not its own.
    teacher: str = ""
    # Another kind of map for this share of the matches, whatever their number of players: changes to
    # MapGenParams (ml/map_generator/generator.py) as JSON, and also "wedges" and "time_limit" in seconds.
    other_maps: str = ""
    other_maps_share: float = 0.1

    # ---- Judging -----------------------------------------------------------------
    # As in SelfPlaySettings (ml/training/selfplay.py), per tick, whatever the ticks between looks.
    discount: float = 0.999
    lookahead: float = 0.99

    # ---- Learning ----------------------------------------------------------------
    moves_share: float = 0.25  # of the positions: those with the largest advantage of any player
    lesson_share: float = 0.25  # of the positions, at random
    passes: int = 1
    batch_size: int = 1024
    # These work as in SelfPlaySettings, but a policy change is measured on an update's last batch, and is
    # that of all the orders a player gives after one look.
    learning_rate: float = 1e-4
    min_learning_rate: float = 1e-5
    max_learning_rate: float = 1e-3
    target_policy_change: float = 0.015
    max_policy_change: float = 0.03
    clip: float = 0.2
    entropy_weight: float = 0.001
    entropy_half_life: int = 200
    entropy_floor: float = 0.0002
    max_gradient: float = 0.5
    # In the first updates of a run that starts from a teacher's copy only the lesson is learned, so that
    # orders aren't judged by a value that knows only the teacher's matches. The orders are held where they
    # are, with this much force.
    value_only_updates: int = 0
    hold_weight: float = 1.0
    # The network that is saved, and so played, has the average weights of about this many updates.
    averaged_updates: int = 50

    # ---- Feedback ----------------------------------------------------------------
    # Every few updates the network is saved under its number and plays every seat of this many
    # evaluation maps, for every number of players, against each opponent. 0 maps: saved only.
    evaluate_every: int = 50
    evaluation_maps: int = 8
    evaluation_opponents: tuple[str, ...] = ("strategic_ai", "beast_ai")
    temperature: float = 0.2  # the network plays them at this one, and so does its earlier version
    workers: int = 6  # processes, for these matches and for opponents with a name

    seed: int = 0


def train_all_seats(
    run_name: str,
    settings: AllSeatsSettings = AllSeatsSettings(),
    init: str | Path = RANDOM,
    model_name: str = "",
    overwrite: bool = False,
    device: torch.device | str | None = None,
    resume: bool = False,
    stop_after: int | None = None,
) -> Path:
    """Run the training and return the path of its newest checkpoint.

    ``model_name`` is the folder in ml/networks/ that a network with random weights comes from; a
    checkpoint knows its own. ``resume`` and ``stop_after`` are as in ``train_selfplay``; the matches
    of a resumed run start anew.
    """

    if not resume and str(init) == RANDOM and not model_name:
        raise ValueError("A start from random weights needs the network's folder in ml/networks/: --model")
    # Whatever can't work is found before the run's folder is made: a wrong name of an opponent in the
    # evaluations would otherwise end the run after hours.
    for name in {settings.teacher, *settings.opponents, *settings.evaluation_opponents} - {"", SELF, EARLIER}:
        load_player(name)
    device = torch.device(device) if device else default_device()
    latest = runlog.RUNS_DIRECTORY / run_name / "latest.pt"
    ramp = [tuple(map(int, stage.split(":"))) for stage in settings.ramp]
    torch.manual_seed(settings.seed)
    if resume or str(init) != RANDOM:
        saved = torch.load(latest if resume else init, map_location="cpu", weights_only=True)
    else:
        start = history_entry("random start", model=model_name, seed=settings.seed)
        saved = {"model_name": model_name, "model_config": json.loads(settings.config), "history": [start]}
    network = importlib.import_module(f"ml.networks.{saved['model_name']}.network").Network(**saved["model_config"])
    if "weights" in saved:
        network.load_state_dict(saved["weights"])
        network.ticks, network.orders = saved["ticks"], saved["orders"]
    if settings.teacher and max([network.ticks, *(ticks for _, ticks, _ in ramp)]) > 1:
        raise ValueError("A teacher orders on every tick, so only a network that looks at every tick can copy it")
    log = runlog.RunLog(run_name, settings, overwrite, resume)
    # The one that is saved to play, and the one that plays as an earlier model: at first as the run began.
    average, before = (copy.deepcopy(network.to(device)) for _ in range(2))
    optimizer = torch.optim.Adam(network.parameters(), lr=settings.learning_rate)
    done, learning_rate, history = 0, settings.learning_rate, saved["history"]
    if resume:
        state = saved["training_state"]
        network.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        done, learning_rate, history = state["update"], state["learning_rate"], history[:-1]
    # A resumed run goes on with other random numbers, so that no maps are repeated.
    rng = np.random.default_rng([settings.seed, done])
    generator = torch.Generator(device).manual_seed(int(rng.integers(2**31)))
    matches = Matches(settings, rng)
    log.say(f"Run '{run_name}': all seats from {'update ' + str(done) if resume else init}, learning on {device}")

    last = min(settings.updates, done + (stop_after or settings.updates))
    for update in range(done + 1, last + 1):
        for first, ticks, orders in ramp:
            if first <= update:
                network.ticks, network.orders = ticks, orders
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        started = time.time()
        earlier = sorted(log.folder.glob("round_*.pt")) if EARLIER in settings.opponents else []
        if earlier:
            before.load_state_dict(torch.load(rng.choice(earlier), map_location="cpu", weights_only=True)["weights"])
        before.ticks, before.orders = network.ticks, network.orders
        recording = matches.play(network, generator, before)
        played = time.time()
        hold = update <= settings.value_only_updates
        bonus = 0.0 if hold or settings.teacher else entropy_bonus(settings, update)
        learned = learn(network, optimizer, recording, settings, bonus, rng, device, hold)
        with torch.no_grad():
            share = max(1 / settings.averaged_updates, 1 / (update + 1))  # at first the mean of all so far
            for mean, weight in zip(average.parameters(), network.parameters()):
                mean.lerp_(weight, share)

        metrics = {
            **match_statistics(recording), **learned,
            "learning rate": learning_rate, "entropy bonus/weight": bonus,
            "seconds/playing": played - started, "seconds/learning": time.time() - played,
        }  # fmt: skip
        summary = (
            f"update {update:4d}/{settings.updates}  {len(recording.lengths)} matches ended  "
            f"policy change {learned['policy change/per update']:.3f} at step size {learning_rate:.1e}  "
            f"undecided {learned['entropy/of the policy']:.2f}  orders unlikely {learned['orders/how unlikely']:.2f}  "
            f"value error {learned['value error/of the network']:.3f} "
            f"(always saying 0: {learned['value error/always saying 0']:.3f})"
        )
        if not (hold or settings.teacher):
            learning_rate = adapted_learning_rate(learning_rate, learned["policy change/per update"], settings)

        checkpoint = {
            "model_name": saved["model_name"],
            "model_config": saved["model_config"],
            "ticks": network.ticks,
            "orders": network.orders,
            "weights": _on_cpu(average),
            "history": [*history, history_entry("all seats", updates=update, run=run_name)],
        }
        state = {
            "update": update,
            "learning_rate": learning_rate,
            "weights": _on_cpu(network),
            "optimizer": optimizer.state_dict(),
        }
        write_checkpoint(latest, {**checkpoint, "training_state": state})
        if update % settings.evaluate_every == 0 or update == settings.updates:
            path = write_checkpoint(log.folder / f"round_{update:04d}.pt", checkpoint)
            if settings.evaluation_maps:
                scores = evaluation_scores(path, settings)
                metrics.update(scores)
                summary += "  |  " + "  ".join(f"{name.removeprefix('score/')} {score:.0%}" for name, score in scores.items())
        log.log(update, metrics, summary)
    return latest


def judge(recording: Recording, ticks: int, settings: AllSeatsSettings) -> tuple[np.ndarray, np.ndarray]:
    """``selfplay.judge_moves`` for every player of every match, [looks, matches, players]: the advantage of
    their orders, and what the network should have expected. Where the recording stops before a result is
    known, what the network expects there stands in for it."""

    discount, looks = settings.discount**ticks, len(recording.settled)
    advantage, expected = np.zeros((2, *recording.result.shape), np.float32)
    credit, outcome = np.zeros_like(recording.value[0]), recording.value[looks]
    for look in reversed(range(looks)):
        settled, result = recording.settled[look], recording.result[look]
        surprise = discount * np.where(settled, result, recording.value[look + 1]) - recording.value[look]
        credit = surprise + discount * settings.lookahead**ticks * np.where(settled, 0, credit)
        outcome = discount * np.where(settled, result, outcome)
        advantage[look], expected[look] = credit, outcome
    return advantage, expected


def holders_later(recording: Recording, ticks: int) -> np.ndarray:
    """Who holds each base ``FORECASTS`` after each look, [looks, matches, bases, forecasts], as player
    numbers: 0 for nobody, -1 after the end of the recording. Bases stay as they are when a match ends."""

    looks, matches = recording.ended.shape
    holders = np.full((*recording.owner.shape, len(FORECASTS)), -1, np.int8)
    last = np.full(matches, looks)  # the look that ended the match
    for look in reversed(range(looks)):
        last = np.where(recording.ended[look], look, last)
        for number, ahead in enumerate(FORECASTS):
            then = look + round(ahead / ticks) - 1
            # Also unknown where the match ended before: near the end of a recording, only such matches
            # would teach the forecast, and it would learn to expect an end.
            if then < looks:
                holders[look, ..., number] = recording.owner[np.minimum(then, last), np.arange(matches)]
    return holders


def learn(
    network,
    optimizer: torch.optim.Optimizer,
    recording: Recording,
    settings: AllSeatsSettings,
    entropy_weight: float,
    rng: np.random.Generator,
    device: torch.device | str,
    hold: bool = False,
) -> dict[str, float]:
    """Learn from what was played. Returns numbers describing what changed. ``hold`` keeps the orders as
    they are, against what the lesson does to the parts of the network they share."""

    advantage, expected = judge(recording, network.ticks, settings)
    holders = holders_later(recording, network.ticks)
    chose = recording.chance < 0
    error, nothing = (float(np.mean((guess - expected)[chose] ** 2)) for guess in (recording.value[:-1], 0))
    advantage = np.where(chose, (advantage - advantage[chose].mean()) / (advantage[chose].std() + 1e-8), 0)

    looks, matches, players = advantage.shape
    count = looks * matches  # positions, numbered look by look
    by_surprise = np.argsort(np.abs(advantage).max(axis=2), axis=None)
    for_moves, for_lesson = np.zeros((2, count), bool)
    for_moves[by_surprise[count - round(settings.moves_share * count) :]] = True
    for_lesson[rng.choice(count, round(settings.lesson_share * count), replace=False)] = True
    if hold or settings.teacher:
        for_moves = for_lesson
    chosen = np.flatnonzero(for_moves | for_lesson)

    def tensor(array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(array).to(device)

    def add_gradients(batch: np.ndarray) -> np.ndarray:
        """Returns how far the policy has moved since it played, the share of orders whose odds moved
        beyond the clip range, how undecided it is, how unlikely it finds the orders, and how wrong the
        lesson says the network is."""

        look, match = np.divmod(batch, matches)
        learned = chose[look, match] & for_moves[batch, None]
        orders, lessons = max(learned.sum(), 1), max(for_lesson[batch].sum(), 1)
        measured = np.zeros(5)
        for piece in pieces(recording.boards, recording.where[look, match]):
            at = look[piece], match[piece]
            inputs, start, bases = read(network, recording.boards, recording.where[at], players, device)
            seen = network.look(inputs)
            given = (tensor(part[at].astype(np.int64)) for part in (recording.routes, recording.units))
            chance, entropy = (part.sum(dim=1) for part in measure(network, seen, start, *given))
            counts = tensor(learned[piece])
            played, better = tensor(recording.chance[at]), tensor(advantage[at])
            if settings.teacher:  # its orders all turned out equally well, and the recorded odds are not theirs
                played, better = chance.detach(), torch.ones_like(better)
            shift = torch.where(counts, chance - played, 0)
            ratio = torch.exp(shift)
            # PPO, as in ``selfplay.update``.
            gain = torch.min(ratio * better, ratio.clamp(1 - settings.clip, 1 + settings.clip) * better)
            if hold:
                gain = -settings.hold_weight * shift**2
            move_loss = -((gain + entropy_weight * entropy) * counts).sum() / orders
            owners = tensor(holders[at][:, :bases].astype(np.int64))
            wrong = network.lesson(seen, start["players"], tensor(expected[at]), owners)
            lesson_loss = (wrong * tensor(for_lesson[batch[piece]])).sum() / lessons
            (move_loss + lesson_loss).backward()
            with torch.no_grad():
                # Never below 0, so the picked orders can't hide a change by having turned out well.
                change = (ratio - 1 - shift).sum() / orders
                clipped = ((ratio - 1).abs() > settings.clip).sum() / orders
                undecided = (entropy * counts).sum() / orders
                unlikely = -(chance * counts).sum() / orders
                measured += torch.stack((change, clipped, undecided, unlikely, lesson_loss)).tolist()
        return measured

    # The last batch is filled up with positions from the first, to be as large as the others: see ``PIECE``.
    size = (-(-len(chosen) // settings.batch_size), settings.batch_size)
    measured, skipped = [], 0
    for batch in np.concatenate([np.resize(rng.permutation(chosen), size) for _ in range(settings.passes)]):
        optimizer.zero_grad()
        found = add_gradients(batch)
        # Numbers that are not finite were seen once, on the Apple GPU.
        if not torch.isfinite(torch.nn.utils.clip_grad_norm_(network.parameters(), settings.max_gradient)):
            skipped += 1
            continue
        measured.append(found)
        if found[0] > settings.max_policy_change and not hold:
            break
        optimizer.step()
        release_cached_memory(device)

    measured = measured or [np.zeros(5)]
    _, clipped, undecided, unlikely, lesson = np.mean(measured, axis=0).tolist()
    return {
        "policy change/per update": float(measured[-1][0]),
        "clipped share": clipped,
        "entropy/of the policy": undecided,
        "orders/how unlikely": unlikely,  # minus their log-probability: with a teacher, what is learned
        "lesson/loss": lesson,
        "value error/of the network": error,
        "value error/always saying 0": nothing,
        "positions learned from": float(len(chosen)),
        "learning problems/batches skipped": float(skipped),
    }


def match_statistics(recording: Recording) -> dict[str, float]:
    """The matches that ended, for each number of players."""

    sent = (recording.routes >= 0).sum(axis=2)
    metrics = {"orders/per player and look": float(sent[recording.chance < 0].mean())}
    for players in sorted({players for players, *_ in recording.lengths}):
        ticks, timed_out = zip(*(rest for number, *rest in recording.lengths if number == players))
        metrics[f"match length/{players} players, seconds"] = float(np.mean(ticks)) / 10
        metrics[f"time limit reached/{players} players"] = float(np.mean(timed_out))
    return metrics


def evaluation_scores(checkpoint: Path, settings: AllSeatsSettings) -> dict[str, float]:
    """The network's score against each opponent and with each number of players."""

    results = evaluate(
        f"network:{checkpoint}?temperature={settings.temperature}",
        settings.evaluation_opponents,
        settings.evaluation_maps,
        bundled_maps=False,
        workers=settings.workers,
        players=sorted(set(settings.players)),
    )
    return {
        **{f"score/vs {name}": results.summary(opponent=name).score for name in settings.evaluation_opponents},
        **{f"score/with {n} players": results.summary(players=n).score for n in sorted(set(settings.players))},
    }


def _on_cpu(network) -> dict[str, torch.Tensor]:
    return {name: weight.detach().cpu() for name, weight in network.state_dict().items()}
