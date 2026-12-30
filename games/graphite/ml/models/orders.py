"""Draw every player's orders after one look at the board, and measure how likely given ones are.

The rule is the same for every network of the kind ml/looks.py describes. Each player gets a list with
one order for each of the next ticks: a route from a base they hold and a number of units. A list takes
a route at most once, and no more units from a base than it will have when the order leaves. A wait ends
the list, and so does the network's limit, ``orders``.

Orders are two arrays, [looks, ticks, players], as ``Engine.play`` takes them: routes (-1 for no order)
and units. ml/play/order_agent.py repeats ``draw`` in numpy for one player.
"""

import torch
from torch import Tensor

from ml.models import policy
from ml.models.interface import ILLEGAL, ModelOutput


def draw(
    network,
    look,
    launches: dict[str, Tensor],
    greedy: bool = False,
    generator: torch.Generator | None = None,
    temperature: float = 1.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Every player's orders, drawn one after another as ``policy.choose`` draws a move, and the
    log-probability of each as ``measure`` gives it. ``launches`` is what ``ml.looks.launches``
    returned for the same positions as ``look``."""

    lists = _Lists(network, look, launches)
    looks, players = lists.open.shape
    routes = torch.full((looks, network.ticks, players), -1, device=lists.open.device)
    units, chances = torch.zeros_like(routes), []
    for order in range(network.orders):
        output = lists.next_output(order)
        column, amount = policy.choose(output, greedy, generator, temperature)
        chances.append(policy.log_probability(output, column, amount).view(looks, players))
        routes[:, order] = column.view(looks, players) - 1
        units[:, order] = amount.view(looks, players)
        lists.add(routes[:, order], units[:, order])
    return routes, units, torch.stack(chances, dim=1)


def measure(network, look, launches: dict[str, Tensor], routes: Tensor, units: Tensor) -> tuple[Tensor, Tensor]:
    """The log-probability of each given order, and how undecided the network was about it
    (``policy.entropy``): [looks, orders, players] each, 0 once a list has ended."""

    lists, outputs = _Lists(network, look, launches), []
    routes, units = (part[:, : network.orders].transpose(0, 1) for part in (routes, units))
    for route, amount in zip(routes, units):
        outputs.append(lists.next_output(len(outputs)))
        lists.add(route, amount)
    # The odds of all orders at once: on the Apple GPU they take many small steps, which cost about the
    # same for one order as for five.
    fields = {name: torch.cat([getattr(output, name) for output in outputs]) for name in ("route_logits", "amount_curves", "most")}
    output = ModelOutput(amount_logits=None, value=None, **fields)
    chance = policy.log_probability(output, routes.flatten() + 1, units.flatten())
    return tuple(part.view_as(routes).transpose(0, 1) for part in (chance, policy.entropy(output)))


class _Lists:
    """Every player's list so far, and what it leaves to choose from."""

    def __init__(self, network, look, launches: dict[str, Tensor]):
        self.network, self.look, self.launches = network, look, launches
        self.open = launches["players"]  # [looks, players]: whose list goes on
        self.sent = torch.zeros_like(launches["units"][:, 0])  # [looks, routes]: units ordered along each
        self.taken = torch.zeros_like(self.sent)  # and from its source, along any route
        self.kept = launches["holder"] > 0  # [looks, routes]: no order has left the source too weak for an attack

    def next_output(self, order: int) -> ModelOutput:
        """The network's scores for the next order, one row per player of every look."""

        holder = self.launches["holder"]
        left = self.launches["units"][:, order] - self.taken
        self.kept = self.kept & (left >= 0)
        most = torch.where(self.kept & (self.sent == 0), left, 0)
        scores = self.network.score(self.look, order, most, self.sent)

        players = self.open.shape[1]
        seat = torch.arange(1, players + 1, device=holder.device)[:, None]
        allowed = (holder[:, None] == seat) & (most[:, None] > 0) & self.open[..., None]
        route = scores.route[:, None].masked_fill(~allowed, ILLEGAL)
        return ModelOutput(
            route_logits=torch.cat((scores.wait[..., None], route), dim=2).flatten(0, 1),
            amount_logits=None,
            value=None,
            amount_curves=scores.curves.repeat_interleave(players, dim=0),
            most=(most[:, None] * allowed).flatten(0, 1),
        )

    def add(self, route: Tensor, units: Tensor) -> None:
        self.open = route >= 0
        route, units = route.clamp(min=0), (units * self.open).to(self.sent.dtype)
        self.sent = self.sent.scatter_add(1, route, units)
        source = self.launches["source"]
        same_base = source[:, None] == source.gather(1, route)[..., None]
        self.taken = self.taken + (same_base * units[..., None]).sum(dim=1)
