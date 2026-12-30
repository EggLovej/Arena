"""The smallest network that ml/looks.py allows: one linear layer. A template for a new one, and what
ml/tests/test_networks.py tries the shared code with."""

import numpy as np
import torch
from torch import nn

from ml.engine import Engine
from ml.models import amounts
from ml.looks import RouteScores
from ml.play import numpy_policy
from ml.play.products import multiply


TICKS, ORDERS = 4, 3
CURVES = 2


def inputs(engine: Engine, positions: np.ndarray) -> dict[str, np.ndarray]:
    owner, units = positions["owner"], positions["units"]
    source, target = engine.routes.T
    flight = np.broadcast_to(engine.flight / 50, (len(positions), len(source)))
    same = owner[:, source] == owner[:, target]
    columns = (np.log1p(units[:, source]), np.log1p(units[:, target]), flight, same)
    return {
        "routes": np.stack(columns, axis=-1).astype(np.float32),  # [looks, routes, 4]
        "players": positions["held"][:, 1:].astype(np.float32),  # [looks, players]
        # [looks, routes]: equal for the routes on which one player can send to one base
        "goal": target * (1 + len(engine.players)) + owner[:, source].astype(np.int64),
    }


class Network(nn.Module):
    ticks, orders = TICKS, ORDERS
    inputs = staticmethod(inputs)

    def __init__(self):
        super().__init__()
        self.wait = nn.Linear(1, 1)
        self.route = nn.Linear(7, 1 + CURVES * amounts.PARAMETERS)
        self.placement = nn.Linear(1, 1)

    def look(self, inputs):
        return inputs

    def value(self, look):
        return torch.tanh(self.placement(torch.log1p(look["players"])[..., None])[..., 0])

    def lesson(self, look, players, results, owners):
        return ((self.value(look) - results) ** 2 * players).sum(dim=1) / players.sum(dim=1).clamp(min=1)

    def score(self, look, order, most, sent):
        goal = look["goal"]
        helping = ((goal[:, :, None] == goal[:, None]) * sent[:, None]).sum(dim=2)  # what this player already sent there
        live = torch.stack((torch.log1p(most), torch.log1p(helping), torch.full_like(most, order)), dim=2)
        scores = self.route(torch.cat((look["routes"], live), dim=2))
        parameters = scores[..., 1:].unflatten(2, (CURVES, amounts.PARAMETERS))
        curves = amounts.finish(parameters, most, torch.zeros_like(most))
        return RouteScores(self.wait(look["players"][..., None])[..., 0], scores[..., 0], curves)


class NumpyNetwork:
    ticks, orders = TICKS, ORDERS
    inputs = staticmethod(inputs)

    def __init__(self, weights):
        self.weights = weights

    def look(self, inputs):
        return inputs

    def score(self, look, order, most, sent):
        goal = look["goal"]
        helping = ((goal[:, :, None] == goal[:, None]) * sent[:, None]).sum(axis=2)
        live = np.stack((np.log1p(most), np.log1p(helping), np.full_like(most, order)), axis=2)
        scores = self._linear("route", np.concatenate((look["routes"], live), axis=2, dtype=np.float32))
        parameters = scores[0, :, 1:].reshape(-1, CURVES, amounts.PARAMETERS)
        curves = numpy_policy.finish(parameters, most[0], np.zeros_like(most[0]))[None]
        return RouteScores(self._linear("wait", look["players"][..., None])[..., 0], scores[..., 0], curves)

    def _linear(self, name, values):
        return multiply(values, self.weights[f"{name}.weight"].T) + self.weights[f"{name}.bias"]
