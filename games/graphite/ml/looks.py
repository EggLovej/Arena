"""What a network that answers for every player at once gets from a look at the board, and gives back.

Such a network has a folder of its own, ml/networks/<name>/. Everything around it is shared: the rules
(ml/engine.py), drawing and measuring its orders with PyTorch (ml/models/orders.py) and playing it in a
match without PyTorch (ml/play/order_agent.py), and training it (ml/training/all_seats.py). The folder
brings the network twice: in network.py as the PyTorch module that trains, ``Network(**config)``, and in
numpy_network.py as the numpy copy that plays, ``NumpyNetwork(weights, **config)``. Both have

- ``ticks``: how many ticks pass from one look to the next.
- ``orders``: how many orders each player may give after a look, at most ``ticks``. One leaves on each
  tick.
- ``inputs(engine, positions)``: what the network reads, a dictionary of arrays with one row per
  position. ``stack`` fills them up with zeros, which must not change a score.
- ``look(inputs)``: the work that all of a look's orders share, in any form.
- ``score(look, order, most, sent)``: ``RouteScores`` for every player's next order, the first one being
  order 0. For each route, [looks, routes], ``most`` is the units that can still be ordered along it (0:
  none may) and ``sent`` those that an earlier order of this look sends. A player's scores must not
  depend on what the others order.

Training may change ``ticks`` and ``orders`` on the way, to begin with fewer decisions. For training, the
PyTorch module also has

- ``value(look)``: the placement each player can expect, [looks, players], from +1 for first to -1 for
  last. Anything for players who are out.
- ``lesson(look, players, results, owners)``: how wrong the look was about each position, [looks], in
  everything the network learns besides its orders. ``players``, [looks, players], tells who is still
  in, ``results``, [looks, players], what ``value`` should have said, and ``owners``, [looks, bases, 2],
  who holds each base 10 and 30 s later, as player numbers: 0 for nobody, -1 where that isn't known or
  a smaller map has no such base.

ml/tests/test_networks.py is the test every such network has to pass, and ml/tests/example_network.py
the smallest one that does.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from ml.engine import Engine


@dataclass(frozen=True)
class RouteScores:
    """How much every player wants each choice, as PyTorch tensors or numpy arrays. A route is scored for
    whoever holds its source at the look. Choices that are not allowed are taken out later."""

    wait: Any  # [looks, players]
    route: Any  # [looks, routes]
    curves: Any  # [looks, routes, curves, 3]: finished amount curves (ml/models/amounts.py)


def launches(engine: Engine, positions: np.ndarray, orders: int) -> dict[str, np.ndarray]:
    """What the rules let each player order after a look: who is still in, every route's source, who holds
    that base, and how many whole units they will have there when each order leaves. A base that changes
    hands before the next look gives its new holder no orders until then. Fleets sent after the look are
    not in it: they are still on their way when its last order leaves, or cut that order short."""

    source, held = engine.routes[:, 0], positions["owner"][:, None]
    owner, units = engine.look_ahead(positions, orders - 1)
    units = np.concatenate((positions["units"][:, None], np.where(owner == held, units, 0)), axis=1)
    return {
        "players": positions["held"][:, 1:] > 0,  # [looks, players]
        "source": np.tile(source, (len(positions), 1)).astype(np.int64),  # [looks, routes]
        "holder": held[:, 0, source],  # [looks, routes]
        "units": np.floor(units[:, :, source]).astype(np.float32),  # [looks, orders, routes]
    }


def stack(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Looks at different maps as one batch, each array filled up with zeros to its largest map. Orders
    can't be stacked like this: 0 is a route."""

    batch = {}
    for name in parts[0]:
        arrays = [part[name] for part in parts]
        shape = np.max([array.shape[1:] for array in arrays], axis=0)
        whole = batch[name] = np.zeros((sum(map(len, arrays)), *shape), arrays[0].dtype)
        row = 0
        for array in arrays:  # np.pad would take 15 times as long
            whole[(slice(row, row + len(array)), *map(slice, array.shape[1:]))] = array
            row += len(array)
    return batch


def table(shape: tuple[int, int], *columns: float | np.ndarray) -> np.ndarray:
    """A table of what a network reads, [*shape, columns], from numbers or arrays that fit the shape."""

    whole = np.empty((*shape, len(columns)), np.float32)
    for number, column in enumerate(columns):
        whole[..., number] = column
    return whole


def against_the_strongest(amounts: np.ndarray) -> np.ndarray:
    """Every player's share of what they and their strongest rival have together, [..., players]: 0.5 is level."""

    rivals = np.where(np.eye(amounts.shape[-1], dtype=bool), 0, amounts[..., None, :]).max(axis=-1)
    both = amounts + rivals
    return np.divide(amounts, both, out=np.full_like(both, 0.5), where=both > 0)
