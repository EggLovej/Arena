"""Relay worked out with numpy alone, one position at a time, for playing without PyTorch.

It repeats ``Network.look`` and ``Network.score`` (network.py), where the steps are explained. What Relay
only needs to learn, the value and the forecast, is left out.
"""

import numpy as np

from ml.looks import RouteScores
from ml.networks.relay import LAYERS, ORDERS, TICKS
from ml.networks.relay.inputs import inputs
from ml.play.numpy_layers import NumpyLayers, relu
from ml.play.numpy_model import CURVES, PARAMETERS
from ml.play.numpy_policy import finish
from ml.play.products import multiply


class NumpyNetwork(NumpyLayers):
    """The part of ``Network`` that plays."""

    ticks, orders = TICKS, ORDERS
    inputs = staticmethod(inputs)

    def look(self, inputs):
        inputs = {name: array[0] for name, array in inputs.items()}
        routes = self.two_layers("describe_routes", inputs["routes"])
        bases = self.linear("describe_bases", inputs["bases"])
        players = self.linear("describe_players", inputs["players"])
        for number in range(LAYERS):
            bases, players = self._layer(f"layers.{number}", bases, players, routes, inputs)
        return inputs, routes, self.layer_norm("base_norm", bases), self.layer_norm("player_norm", players)

    def score(self, look, order, most, sent):
        inputs, routes, bases, players = look
        source = self.linear("as_source", bases)[inputs["source"]]
        target = self.linear("as_target", bases)[inputs["target"]]
        scores = self.linear("route_out", relu(source + target + self.linear("as_route", routes)))
        curves = finish(scores[:, 1:].reshape(-1, CURVES, PARAMETERS), most[0], inputs["needed"])
        return RouteScores(self.linear("wait_out", players).T, scores[None, :, 0], curves[None])

    def _layer(self, name, bases, players, routes, inputs):
        message = self.linear(f"{name}.message", self.layer_norm(f"{name}.norm_before_routes", bases))
        message = message[inputs["source"]] / (1 + np.exp(-self.linear(f"{name}.gate", routes)))
        heard = np.concatenate((np.zeros_like(message[:1]), message))[inputs["incoming"]]
        heard = np.concatenate((heard.sum(axis=1), heard.max(axis=1)), axis=1)
        bases = bases + self.linear(f"{name}.after_routes", heard)

        holds, living = inputs["holds"], inputs["living"][:, None]
        reports = self.linear(f"{name}.report", self.layer_norm(f"{name}.norm_before_players", bases))
        reports = multiply(holds.T, reports) / np.sqrt(np.maximum(holds.sum(axis=0), 1))[:, None]
        known = self.layer_norm(f"{name}.player_norm", players) * living
        others = known.sum(axis=0) - known
        heard = np.concatenate((known, reports, others), axis=1)
        players = players + self.two_layers(f"{name}.player_thinking", heard)
        known = self.layer_norm(f"{name}.player_norm", players) * living
        average = known.sum(axis=0) / max(living.sum(), 1)
        neutral = 1 - holds.sum(axis=1, keepdims=True)
        bases = bases + self.linear(f"{name}.after_players", multiply(holds, known) + neutral * average)

        thought = self.two_layers(f"{name}.thinking", self.layer_norm(f"{name}.norm_before_thinking", bases))
        return bases + thought, players
