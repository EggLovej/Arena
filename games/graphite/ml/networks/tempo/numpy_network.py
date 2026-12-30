"""Tempo's network worked out with numpy, for one position at a time: what a bot plays.

It repeats ``network.py`` without the value and the forecast, which only learning needs.
ml/tests/test_networks.py checks that both give the same scores.
"""

import numpy as np

from ml.looks import RouteScores
from ml.networks.tempo.inputs import ROUTE_COLUMNS, WAITS, Config, inputs
from ml.play.numpy_layers import NumpyLayers, relu
from ml.play.numpy_policy import ILLEGAL, finish


CURVES = 3  # as ml/models/amounts.py
PARAMETERS = 5


class NumpyNetwork(NumpyLayers):
    inputs = staticmethod(inputs)

    def __init__(self, weights: dict[str, np.ndarray], **config):
        super().__init__(weights)
        self.config = config = Config(**config)
        self.ticks, self.orders = config.ticks, config.orders

    def look(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """What ``Look`` holds of the same names, without the axis for looks."""

        inputs = {name: table[0] for name, table in inputs.items()}
        owner, players, landing = inputs["owner"], inputs["players"], inputs["landing"]
        bases, count = len(owner), len(owner) + len(players)
        holds = owner[:, None] == np.arange(2, 2 + len(players))  # [bases, players]

        tokens = np.empty((count, self.config.width), np.float32)
        tokens[:bases] = self.linear("embed_bases", np.concatenate((inputs["bases"], holds @ players), axis=1))
        tokens[bases:] = self.linear("embed_players", players)
        base, player = np.nonzero((landing > 0).any(axis=2))
        arrivals = np.concatenate((landing[base, player], players[player], holds[base, player, None]), axis=1)
        np.add.at(tokens, base, self.two_layers("embed_landing", arrivals))

        source, target = inputs["ends"].T
        held, same = (owner[:, None] > 1) & (owner > 1), owner[:, None] == owner
        pairs = np.zeros((count, count, ROUTE_COLUMNS + 4), np.float32)
        pairs[source, target, :ROUTE_COLUMNS] = inputs["routes"]
        pairs[:bases, :bases, ROUTE_COLUMNS] = inputs["travel"]
        pairs[:bases, :bases, ROUTE_COLUMNS + 1] = held & same
        pairs[:bases, :bases, ROUTE_COLUMNS + 2] = held & ~same
        pairs[:bases, bases:, ROUTE_COLUMNS + 3] = holds
        pairs[bases:, :bases, ROUTE_COLUMNS + 3] = holds.T

        bias = self.two_layers("pair_bias", pairs)
        bias = bias.reshape(count, count, self.config.layers, self.config.heads).transpose(2, 3, 0, 1)
        bias = np.where(np.append(owner > 0, inputs["living"]), bias, np.float32(ILLEGAL))
        for layer in range(self.config.layers):
            tokens = self.attention_block(f"blocks.{layer}", tokens, bias[layer])
        tokens = self.layer_norm("final_norm", tokens)

        return {
            "players": tokens[bases:],
            "routes": self.linear("as_source", tokens[:bases])[source] + self.linear("as_target", tokens[:bases])[target],
            "pairs": pairs[source, target],
            "needed": inputs["needed"],
            "sender": owner[source],
            "goal": owner[source] * bases + target,
        }

    def score(self, look: dict[str, np.ndarray], order: int, most: np.ndarray, sent: np.ndarray) -> RouteScores:
        most, sent, place = most[0], sent[0], order / WAITS
        there = np.bincount(look["goal"], sent)[look["goal"]]
        still = np.maximum(look["needed"][:, order] - there, 0)
        live = np.stack((most / 100, still / 100, most >= still, there / 100, np.full(len(most), place)), axis=1)
        judged = relu(look["routes"] + self.linear("as_pair", np.concatenate((look["pairs"], live), axis=1, dtype=np.float32)))
        scored = self.two_layers("route_out", judged)
        curves = finish(scored[:, 1:].reshape(-1, CURVES, PARAMETERS), most, still)

        players = look["players"]
        by_player = np.bincount(look["sender"], sent, minlength=2 + len(players))[2:]
        so_far = np.stack((by_player / 100, np.full(len(players), place)), axis=1)
        wait = self.two_layers("wait_out", np.concatenate((players, so_far), axis=1, dtype=np.float32))
        return RouteScores(wait[None, :, 0], scored[None, :, 0], curves[None])
