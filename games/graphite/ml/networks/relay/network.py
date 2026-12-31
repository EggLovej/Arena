"""Relay in PyTorch, the network that trains.

numpy_network.py repeats what a move needs of it, so a change here has to be made there too;
ml/tests/test_networks.py fails until it is.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn.functional import cross_entropy, embedding

from ml.looks import RouteScores
from ml.models import amounts
from ml.models.graph_transformer import two_layers
from ml.networks.relay import LAYERS, ORDERS, TICKS
from ml.networks.relay.inputs import BASE_COLUMNS, PLAYER_COLUMNS, ROUTE_COLUMNS, inputs


WIDTH = 96  # how many numbers describe a base, and a player
ROUTE_WIDTH = 32  # and a route
MOMENTS = 2  # the forecast is about this many moments, see ``Network.lesson``
VALUE_WEIGHT, FORECAST_WEIGHT = 0.5, 0.1  # next to the moves' own weight of 1 in the loss


@dataclass(frozen=True)
class Look:
    """What one look works out for every answer."""

    inputs: dict[str, Tensor]
    routes: Tensor  # finished descriptions, as the next two: [looks, routes, ROUTE_WIDTH]
    bases: Tensor  # [looks, bases, WIDTH]
    players: Tensor  # [looks, players, WIDTH]


class Network(nn.Module):
    """Relay: ``look`` describes the board, and the other methods read their answers from it (ml/looks.py)."""

    ticks, orders = TICKS, ORDERS
    inputs = staticmethod(inputs)

    def __init__(self):
        super().__init__()
        self.describe_bases = nn.Linear(len(BASE_COLUMNS), WIDTH)
        self.describe_routes = two_layers(len(ROUTE_COLUMNS), ROUTE_WIDTH, ROUTE_WIDTH)
        self.describe_players = nn.Linear(len(PLAYER_COLUMNS), WIDTH)
        self.layers = nn.ModuleList(Layer() for _ in range(LAYERS))
        self.base_norm = nn.LayerNorm(WIDTH)
        self.player_norm = nn.LayerNorm(WIDTH)

        self.as_source = nn.Linear(WIDTH, WIDTH)
        self.as_target = nn.Linear(WIDTH, WIDTH)
        self.as_route = nn.Linear(ROUTE_WIDTH, WIDTH)
        self.route_out = nn.Linear(WIDTH, 1 + amounts.CURVES * amounts.PARAMETERS)
        self.wait_out = nn.Linear(WIDTH, 1)
        self.value_out = nn.Linear(WIDTH, 1)
        self.forecast_out = nn.Linear(WIDTH, MOMENTS * 3)
        # Start undecided, with the curves on "just enough", "half" and "everything".
        for layer in (self.route_out, self.wait_out, self.value_out, self.forecast_out):
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)
        with torch.no_grad():
            self.route_out.bias[1:] = amounts.starting_biases().flatten()

    def look(self, inputs: dict[str, Tensor]) -> Look:
        routes = self.describe_routes(inputs["routes"])
        bases = self.describe_bases(inputs["bases"])
        players = self.describe_players(inputs["players"])
        for layer in self.layers:
            bases, players = layer(bases, players, routes, inputs)
        return Look(inputs, routes, self.base_norm(bases), self.player_norm(players))

    def score(self, look: Look, order: int, most: Tensor, sent: Tensor) -> RouteScores:
        """``order`` and ``sent`` say nothing here: Relay gives one order per look."""

        source = _rows(self.as_source(look.bases), look.inputs["source"])
        target = _rows(self.as_target(look.bases), look.inputs["target"])
        scores = self.route_out(torch.relu(source + target + self.as_route(look.routes)))
        parameters = scores[..., 1:].unflatten(2, (amounts.CURVES, amounts.PARAMETERS))
        curves = amounts.finish(parameters, most, look.inputs["needed"])
        return RouteScores(self.wait_out(look.players)[..., 0], scores[..., 0], curves)

    def value(self, look: Look) -> Tensor:
        """The placement each player can expect, [looks, players]: from +1 for first to -1 for last."""

        value = torch.tanh(self.value_out(look.players)[..., 0])
        # Of two players, one gains what the other loses.
        return torch.where(look.inputs["duel"][:, None], value - value[:, :2].mean(dim=1, keepdim=True), value)

    def lesson(self, look: Look, players: Tensor, results: Tensor, owners: Tensor) -> Tensor:
        """How wrong each look was, [looks], about everything but the moves.

        ``players`` [looks, players] says who is still in and ``results`` what ``value`` should have said.
        ``owners`` [looks, bases, MOMENTS] is who holds each base 10 and 30 seconds later: 0 for nobody, and
        -1 for not known or no base. Relay forecasts whether that is still its holder, nobody or someone
        else. No move uses the forecast: it is there to teach the layers where a position is heading.
        """

        value_error = _mean((self.value(look) - results) ** 2, players)
        holds = look.inputs["holds"]
        holder = (holds * torch.arange(1, holds.shape[2] + 1, device=holds.device)).sum(dim=2)[..., None]
        fate = torch.where(owners == 0, 1, torch.where(owners == holder, 0, 2))
        forecast = self.forecast_out(look.bases).unflatten(2, (MOMENTS, 3))
        forecast_error = cross_entropy(forecast.movedim(3, 1), fate, reduction="none")
        forecast_error = _mean(forecast_error.flatten(1), (owners >= 0).flatten(1))
        return VALUE_WEIGHT * value_error + FORECAST_WEIGHT * forecast_error


class Layer(nn.Module):
    """Three steps, each of which adds to the descriptions: along the routes, through the players, and
    every base for itself."""

    def __init__(self):
        super().__init__()
        self.norm_before_routes = nn.LayerNorm(WIDTH)
        self.message = nn.Linear(WIDTH, WIDTH)
        self.gate = nn.Linear(ROUTE_WIDTH, WIDTH)
        self.after_routes = nn.Linear(2 * WIDTH, WIDTH)
        self.norm_before_players = nn.LayerNorm(WIDTH)
        self.report = nn.Linear(WIDTH, WIDTH)
        self.player_norm = nn.LayerNorm(WIDTH)
        self.player_thinking = two_layers(3 * WIDTH, WIDTH, WIDTH)
        self.after_players = nn.Linear(WIDTH, WIDTH)
        self.norm_before_thinking = nn.LayerNorm(WIDTH)
        self.thinking = two_layers(WIDTH, 2 * WIDTH, WIDTH)

    def forward(self, bases: Tensor, players: Tensor, routes: Tensor, inputs: dict[str, Tensor]):
        # A route lets through as much of its source's message as its own description allows. The target
        # adds the messages up, because units add up too, and keeps the largest one apart. No message
        # is a message of 0, so a base with few routes is like one whose other routes are closed.
        message = _rows(self.message(self.norm_before_routes(bases)), inputs["source"])
        message = message * torch.sigmoid(self.gate(routes))
        message = torch.cat((torch.zeros_like(message[:, :1]), message), dim=1)
        incoming = inputs["incoming"]
        heard = _rows(message, incoming.flatten(1)).unflatten(1, incoming.shape[1:])
        bases = bases + self.after_routes(torch.cat((heard.sum(dim=2), heard.amax(dim=2)), dim=2))

        # A player adds up what their own bases report, and hears of the other players. Their bases then hear
        # of the player, and neutral ones of the average player still in. On a large map the plain sum of
        # 100 bases would drown the player's own numbers, such as the clock, and then what each base knows
        # of its surroundings. So it is divided by the root of their count, which hides a single base less
        # than an average does, and what the bases hear is normalised.
        holds, living = inputs["holds"], inputs["living"][..., None]
        held = holds.sum(dim=1)[..., None].clamp(min=1)
        reports = holds.transpose(1, 2) @ self.report(self.norm_before_players(bases)) / held.sqrt()
        known = self.player_norm(players) * living
        others = known.sum(dim=1, keepdim=True) - known
        players = players + self.player_thinking(torch.cat((known, reports, others), dim=2))
        heard_back = self.player_norm(players) * living
        average = heard_back.sum(dim=1, keepdim=True) / living.sum(dim=1, keepdim=True).clamp(min=1)
        neutral = 1 - holds.sum(dim=2, keepdim=True)
        bases = bases + self.after_players(holds @ heard_back + neutral * average)

        return bases + self.thinking(self.norm_before_thinking(bases)), players


def _rows(values: Tensor, index: Tensor) -> Tensor:
    """For each look, the rows of ``values`` [looks, rows, width] that ``index`` [looks, picked] names."""

    # Picked from one long list of all rows: ``gather`` makes a look three times as slow on the Apple GPU.
    looks, rows, width = values.shape
    first = torch.arange(0, looks * rows, rows, device=index.device)[:, None]
    return embedding(first + index, values.reshape(-1, width))


def _mean(values: Tensor, counted: Tensor) -> Tensor:
    """Each look's mean over the ``counted`` ones, 0 without any."""

    return (values * counted).sum(dim=1) / counted.sum(dim=1).clamp(min=1)
