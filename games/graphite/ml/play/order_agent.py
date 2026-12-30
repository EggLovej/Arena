"""Play a network that answers for every player at once (ml/looks.py): GameView in, SendAction out.

It plays the network's numpy copy everywhere, with or without PyTorch, so a bot moves alike in the
browser and outside it.
"""

import numpy as np

from game_types import GameView, SendAction
from ml.engine import Engine
from ml.looks import launches
from ml.play.numpy_policy import ILLEGAL, NumpyOutput, choose


class OrderAgent:
    """One player in one match, from its first tick on: a look at the board, then its orders, one a tick,
    until the next look."""

    def __init__(self, network, greedy: bool = False, seed: int | None = None, temperature: float = 1.0):
        """``greedy`` and ``temperature`` are those of ``choose``."""

        self.network = network
        self.how = {"greedy": greedy, "generator": np.random.default_rng(seed), "temperature": temperature}
        self.engine: Engine | None = None

    def choose_action(self, view: GameView) -> SendAction | None:
        if self.engine is None:
            self.engine = Engine(view)
        order = view.tick % self.network.ticks
        if order == 0:
            player = self.engine.players.index(view.player_id) + 1
            self.orders = draw(self.network, self.engine, self.engine.position_of(view), player, **self.how)
        if order >= len(self.orders):
            return None
        route, units = self.orders[order]
        source, target = (view.bases[base] for base in self.engine.routes[route])
        units = min(units, int(source.units))
        # As the engine: an attack can overtake an order.
        return SendAction(source.id, target.id, units) if source.owner == view.player_id and units else None

    __call__ = choose_action


def draw(network, engine: Engine, position: np.ndarray, player: int, **how) -> list[tuple[int, int]]:
    """``ml/models/orders.draw`` for one player, numbered from 1, of one position: the route and units of
    each order, up to the first wait. ``how`` goes to ``choose``."""

    start = launches(engine, position, network.orders)
    source, holder, units = (start[name][0] for name in ("source", "holder", "units"))
    look = network.look(network.inputs(engine, position))
    sent, taken, orders = np.zeros(len(source), np.float32), np.zeros(len(source), np.float32), []
    kept = holder > 0  # no order has left the source too weak for an attack
    for order in range(network.orders):
        left = units[order] - taken
        kept &= left >= 0
        most = np.where(kept & (sent == 0), left, 0)
        scores = network.score(look, order, most[None], sent[None])
        allowed = (holder == player) & (most > 0)
        logits = np.append(scores.wait[0, player - 1], np.where(allowed, scores.route[0], ILLEGAL))
        column, amount = choose(NumpyOutput(logits, None, None, scores.curves[0], most), **how)
        if column == 0:
            break
        orders.append((column - 1, amount))
        sent[column - 1] = amount
        taken[source == source[column - 1]] += amount
    return orders
