"""Draw a move from a network's scores without PyTorch, one position at a time.

It repeats ``choose`` (ml/models/policy.py) and its amount maths (ml/models/amounts.py), whichever
network made the scores. ml/tests/test_numpy_model.py checks that both have the same odds.
"""

from dataclasses import dataclass

import numpy as np


ILLEGAL = -1e9  # as ml/models/interface.py
CURVES, PARAMETERS, MIN_WIDTH = 3, 5, 0.05  # as ml/models/amounts.py


@dataclass(frozen=True)
class NumpyOutput:
    """``ModelOutput`` for one position (ml/models/interface.py), without the batch axis."""

    route_logits: np.ndarray  # [1 + routes]: wait, then every route
    amount_logits: np.ndarray | None  # [routes, amount options]; None with free amounts
    value: float | None  # None where only the choices matter
    amount_curves: np.ndarray | None = None  # [routes, curves, 3], finished, with free amounts
    most: np.ndarray | None = None  # [routes]


def choose(
    output: NumpyOutput,
    greedy: bool = False,
    generator: np.random.Generator | None = None,
    temperature: float = 1.0,
) -> tuple[int, int]:
    """One choice, as ``ml/models/policy.choose`` makes it: the route column (0 is waiting) and its amount."""

    if temperature <= 0:
        raise ValueError(f"temperature must be above 0, not {temperature}")
    generator = generator or np.random.default_rng()
    sharpen = 1.0 / temperature
    column = _pick(output.route_logits * sharpen, greedy, generator)
    if column == 0:
        return 0, 0
    route = column - 1
    if output.amount_curves is None:
        return column, _pick(output.amount_logits[route] * sharpen, greedy, generator)
    curves, most = output.amount_curves[route], float(output.most[route])
    if greedy:
        return column, int(on_grid(curves, most, max(int(most), 1)).argmax()) + 1
    if sharpen != 1.0:
        probability = on_grid(curves, most, max(int(most), 1)) ** sharpen
        return column, int(generator.choice(len(probability), p=probability / probability.sum())) + 1
    return column, _sample_amount(curves, most, generator)


def finish(parameters: np.ndarray, most: np.ndarray, needed: np.ndarray) -> np.ndarray:
    """``amounts.finish``: each route's curves, [routes, curves, 3], as log-weight, centre and width."""

    parameters, most, needed = (part.astype(np.float64) for part in (parameters, most[:, None], needed[:, None]))
    log_weight = parameters[..., 0] - _logsumexp(parameters[..., 0])[:, None]
    fraction = 1 / (1 + np.exp(-parameters[..., 1]))
    share = 2 / (1 + np.exp(-parameters[..., 2]))
    centre = fraction * most + share * needed + parameters[..., 3]
    width = np.logaddexp(0, parameters[..., 4]) + MIN_WIDTH
    return np.stack((log_weight, centre, width), axis=-1)


def on_grid(curves: np.ndarray, most: float, size: int) -> np.ndarray:
    """``amounts.on_grid`` for one route: the probabilities of sending 1, 2, ..., ``size`` units."""

    units = np.arange(1, size + 1, dtype=np.float64)
    log_weight, centre, width = curves.T
    per_curve = _log_area(units[:, None], centre[None, :], width[None, :], min(most, size))
    probability = np.exp(_logsumexp(log_weight[None, :] + per_curve))
    return probability * (units <= most)


def _sample_amount(curves: np.ndarray, most: float, generator: np.random.Generator) -> int:
    """``amounts.sample``: a curve by its weight, then a point on it."""

    log_weight, centre, width = curves.T
    curve = generator.choice(len(log_weight), p=np.exp(log_weight) / np.exp(log_weight).sum())
    uniform = min(max(generator.random(), 1e-7), 1 - 1e-7)
    point = centre[curve] + width[curve] * (np.log(uniform) - np.log1p(-uniform))  # a logistic draw
    return int(min(max(round(point), 1), max(most, 1)))


def _log_area(units: np.ndarray, centre: np.ndarray, width: np.ndarray, most: float) -> np.ndarray:
    """``amounts._log_area``: one curve's area over a whole number of units, the edges taking the tails."""

    upper = (units + 0.5 - centre) / width
    lower = (units - 0.5 - centre) / width
    with np.errstate(divide="ignore", invalid="ignore"):
        area = _log_sigmoid_difference(upper, lower)
    area = np.where(units <= 1, _log_sigmoid(upper), area)
    area = np.where(units >= most, _log_sigmoid(-lower), area)
    return np.where((units <= 1) & (units >= most), 0.0, area)


def _log_sigmoid_difference(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    mirror = low > 0
    high, low = np.where(mirror, -low, high), np.where(mirror, -high, low)
    gap = np.minimum(_log_sigmoid(low) - _log_sigmoid(high), -1e-30)
    return _log_sigmoid(high) + np.where(gap > -0.693, np.log(-np.expm1(gap)), np.log1p(-np.exp(gap)))


def _log_sigmoid(values: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0, -values)


def _logsumexp(values: np.ndarray) -> np.ndarray:
    largest = values.max(axis=-1, keepdims=True)
    return (largest + np.log(np.exp(values - largest).sum(axis=-1, keepdims=True)))[..., 0]


def _pick(logits: np.ndarray, greedy: bool, generator: np.random.Generator) -> int:
    if greedy:
        return int(logits.argmax())
    probability = softmax(logits.astype(np.float64))
    return int(generator.choice(len(probability), p=probability))


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = np.exp(values - values.max(axis=-1, keepdims=True))
    return shifted / shifted.sum(axis=-1, keepdims=True)
