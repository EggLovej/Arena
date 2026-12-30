"""Tempo's network in PyTorch, which training uses. ``numpy_network.py`` repeats what playing needs of it.

1. Every base and every player becomes a token of ``width`` numbers. A base's also holds its owner's
   numbers and, per player with units on their way there, when they land.
2. In several attention layers every token listens to every other. How strongly is learned, and nudged
   by what is known about the pair: the route between them, the shortest way, who holds them.
3. Only for learning, a player's token gives the value, and a base's token against each player's gives
   who will hold that base later.
4. A route is scored from its two bases, their pair and what the orders before this one changed.
   The score for ending the list comes from the player's token.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn.functional import conv2d, cross_entropy

from ml.looks import RouteScores
from ml.models import amounts
from ml.models.graph_transformer import AttentionBlock, two_layers
from ml.models.interface import ILLEGAL
from ml.networks.tempo.inputs import BASE_COLUMNS, PLAYER_COLUMNS, ROUTE_COLUMNS, WAITS, WINDOWS, Config, inputs


PAIR_COLUMNS = ROUTE_COLUMNS + 4
LIVE_COLUMNS = 5
HORIZONS = 2  # the forecast is for two moments, 10 and 30 s after the look
VALUE_WEIGHT = 0.5
FORECAST_WEIGHT = 0.5


@dataclass(frozen=True)
class Look:
    """What one look works out for all orders."""

    bases: Tensor  # [looks, bases, width]
    players: Tensor  # [looks, players, width]
    routes: Tensor  # [looks, routes, width]: both ends of each route
    pairs: Tensor  # [looks, routes, PAIR_COLUMNS]
    needed: Tensor  # [looks, routes, WAITS]
    sender: Tensor  # [looks, routes]: who holds the source, as ``owner`` has it
    goal: Tensor  # [looks, routes]: the same number wherever one player can send to one base


class Network(nn.Module):
    inputs = staticmethod(inputs)

    def __init__(self, **config):
        super().__init__()
        self.config = config = Config(**config)
        self.ticks, self.orders = config.ticks, config.orders
        width = config.width

        self.embed_bases = nn.Linear(BASE_COLUMNS + PLAYER_COLUMNS, width)
        self.embed_players = nn.Linear(PLAYER_COLUMNS, width)
        self.embed_landing = two_layers(WINDOWS + PLAYER_COLUMNS + 1, width, width)
        self.pair_bias = two_layers(PAIR_COLUMNS, width // 2, config.layers * config.heads)
        self.blocks = nn.ModuleList(AttentionBlock(width, config.heads) for _ in range(config.layers))
        self.final_norm = nn.LayerNorm(width)

        self.value_out = two_layers(width, width, 1)
        self.as_held = nn.Linear(width, HORIZONS * (width // 2))
        self.as_holder = nn.Linear(width, HORIZONS * (width // 2))
        self.held_by_nobody = nn.Linear(width, HORIZONS)

        self.as_source = nn.Linear(width, width)
        self.as_target = nn.Linear(width, width)
        self.as_pair = nn.Linear(PAIR_COLUMNS + LIVE_COLUMNS, width)
        self.route_out = two_layers(width, width, 1 + amounts.CURVES * amounts.PARAMETERS)
        self.wait_out = two_layers(width + 2, width, 1)

        # Start undecided: near-equal scores for every choice and a value near zero. Except the curves:
        # they start on "just enough", "half" and "everything".
        for layers in (self.value_out, self.route_out, self.wait_out):
            nn.init.normal_(layers[-1].weight, std=0.01)
            nn.init.zeros_(layers[-1].bias)
        with torch.no_grad():
            self.route_out[-1].bias[1:] = amounts.starting_biases().flatten()

    def look(self, inputs: dict[str, Tensor]) -> Look:
        owner, players, living = inputs["owner"], inputs["players"], inputs["living"]
        looks, bases = owner.shape
        every_look = torch.arange(looks, device=owner.device)[:, None]

        numbers = torch.arange(2, 2 + players.shape[1], device=owner.device)  # the players, as ``owner`` has them
        holds = (owner[:, :, None] == numbers).float()  # [looks, bases, players]
        described = torch.cat((inputs["bases"], holds @ players), dim=2)
        landing = inputs["landing"]
        lander = players[:, None].expand(-1, bases, -1, -1)
        arrivals = self.embed_landing(torch.cat((landing, lander, holds[..., None]), dim=3))
        arrivals = (arrivals * (landing > 0).any(dim=3, keepdim=True)).sum(dim=2)
        tokens = torch.cat((self.embed_bases(described) + arrivals, self.embed_players(players)), dim=1)

        pairs = self._pairs(inputs, holds)
        real = torch.cat((owner > 0, living), dim=1)
        bias = self._nudges(pairs).masked_fill(~real[:, None, None], ILLEGAL)
        for block, block_bias in zip(self.blocks, bias.chunk(self.config.layers, dim=1)):
            tokens = block(tokens, block_bias)
        tokens = self.final_norm(tokens)
        of_bases, of_players = tokens[:, :bases], tokens[:, bases:]

        source, target = inputs["ends"].unbind(dim=2)
        sender = owner[every_look, source]
        return Look(
            bases=of_bases,
            players=of_players,
            routes=self.as_source(of_bases)[every_look, source] + self.as_target(of_bases)[every_look, target],
            pairs=pairs[every_look, source, target],
            needed=inputs["needed"],
            sender=sender,
            goal=sender * bases + target,
        )

    def score(self, look: Look, order: int, most: Tensor, sent: Tensor) -> RouteScores:
        owners = 2 + look.players.shape[1]
        by_goal = sent.new_zeros(len(sent), owners * look.bases.shape[1]).scatter_add(1, look.goal, sent)
        there = by_goal.gather(1, look.goal)  # what this player already ordered to the same base
        still = (look.needed[..., order] - there).clamp(min=0)
        place = torch.full_like(most, order / WAITS)
        live = torch.stack((most / 100, still / 100, (most >= still).float(), there / 100, place), dim=2)
        judged = torch.relu(look.routes + self.as_pair(torch.cat((look.pairs, live), dim=2)))
        scored = self.route_out(judged)
        curves = scored[..., 1:].unflatten(2, (amounts.CURVES, amounts.PARAMETERS))

        by_player = sent.new_zeros(len(sent), owners).scatter_add(1, look.sender, sent)[:, 2:]
        so_far = torch.stack((by_player / 100, torch.full_like(by_player, order / WAITS)), dim=2)
        wait = self.wait_out(torch.cat((look.players, so_far), dim=2))
        return RouteScores(wait[..., 0], scored[..., 0], amounts.finish(curves, most, still))

    def value(self, look: Look) -> Tensor:
        """The placement each player can expect, from 1 for first to -1 for last: [looks, players]."""

        return torch.tanh(self.value_out(look.players))[..., 0]

    def lesson(self, look: Look, players: Tensor, results: Tensor, owners: Tensor) -> Tensor:
        """How wrong the look was about each position, in all it learns except the moves: [looks].

        ``players`` [looks, players] says who is still in, ``results`` [looks, players] what ``value``
        should have said, and ``owners`` [looks, bases, HORIZONS] who holds each base later: a player's
        number, 0 for nobody, -1 for not known or no base.
        """

        error = (self.value(look) - results) ** 2 * players
        error = error.sum(dim=1) / players.sum(dim=1).clamp(min=1)

        held, holder = (
            part.unflatten(2, (HORIZONS, -1)).transpose(1, 2)
            for part in (self.as_held(look.bases), self.as_holder(look.players))
        )
        by_players = held @ holder.transpose(2, 3) / held.shape[3] ** 0.5  # [looks, HORIZONS, bases, players]
        by_players = by_players.masked_fill(~players[:, None, None], ILLEGAL)
        by_nobody = self.held_by_nobody(look.bases).transpose(1, 2)[..., None]
        scores = torch.cat((by_nobody, by_players), dim=3)
        owners = owners.transpose(1, 2).long()
        missed = cross_entropy(scores.flatten(0, 2), owners.flatten(), ignore_index=-1, reduction="none")
        missed = missed.view_as(owners).sum(dim=(1, 2)) / (owners >= 0).sum(dim=(1, 2)).clamp(min=1)
        return VALUE_WEIGHT * error + FORECAST_WEIGHT * missed

    def _nudges(self, pairs: Tensor) -> Tensor:
        """``pair_bias`` of every two tokens: [looks, layers * heads, listener, speaker].

        As a convolution that looks at one pair at a time, which gives its numbers in the order attention
        reads them. Learning from tables turned into that order takes the Apple GPU twice as long.
        """

        first, _, last = self.pair_bias
        pairs = pairs.permute(0, 3, 1, 2).contiguous()
        hidden = torch.relu(conv2d(pairs, first.weight[..., None, None], first.bias))
        return conv2d(hidden, last.weight[..., None, None], last.bias)

    @staticmethod
    def _pairs(inputs: dict[str, Tensor], holds: Tensor) -> Tensor:
        """What is known about every two tokens, bases first: [looks, tokens, tokens, PAIR_COLUMNS]."""

        owner, (source, target) = inputs["owner"], inputs["ends"].unbind(dim=2)
        looks, bases, players = holds.shape
        held = (owner[:, :, None] > 1) & (owner[:, None] > 1)
        same = owner[:, :, None] == owner[:, None]
        pairs = holds.new_zeros(looks, bases + players, bases + players, PAIR_COLUMNS)
        # Routes that only fill the table up are zeros from base 0 to itself, where no route runs.
        pairs[torch.arange(looks, device=owner.device)[:, None], source, target, :ROUTE_COLUMNS] = inputs["routes"]
        pairs[:, :bases, :bases, ROUTE_COLUMNS] = inputs["travel"]
        pairs[:, :bases, :bases, ROUTE_COLUMNS + 1] = (held & same).float()
        pairs[:, :bases, :bases, ROUTE_COLUMNS + 2] = (held & ~same).float()
        pairs[:, :bases, bases:, ROUTE_COLUMNS + 3] = holds
        pairs[:, bases:, :bases, ROUTE_COLUMNS + 3] = holds.transpose(1, 2)
        return pairs
