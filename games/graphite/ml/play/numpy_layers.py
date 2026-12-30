"""The layers that networks share, worked out with numpy for the copies that play without PyTorch."""

import numpy as np

from ml.play.numpy_policy import softmax
from ml.play.products import multiply


LAYER_NORM_EPSILON = 1e-5  # PyTorch's default


class NumpyLayers:
    """A network's weights, by their names in PyTorch, and the layers made of them."""

    def __init__(self, weights: dict[str, np.ndarray]):
        self.weights = {name: np.asarray(weight, dtype=np.float32) for name, weight in weights.items()}

    def linear(self, name: str, values: np.ndarray) -> np.ndarray:
        return multiply(values, self.weights[f"{name}.weight"].T) + self.weights[f"{name}.bias"]

    def two_layers(self, name: str, values: np.ndarray) -> np.ndarray:
        """``nn.Sequential`` of a linear layer, a ReLU and another linear layer."""

        return self.linear(f"{name}.2", relu(self.linear(f"{name}.0", values)))

    def layer_norm(self, name: str, values: np.ndarray) -> np.ndarray:
        mean = values.mean(axis=-1, keepdims=True)
        variance = ((values - mean) ** 2).mean(axis=-1, keepdims=True)
        normal = (values - mean) / np.sqrt(variance + LAYER_NORM_EPSILON)
        return normal * self.weights[f"{name}.weight"] + self.weights[f"{name}.bias"]

    def attention_block(self, name: str, described: np.ndarray, bias: np.ndarray) -> np.ndarray:
        """``AttentionBlock`` (ml/models/graph_transformer.py) for one position: ``described`` is
        [tokens, width], ``bias`` [heads, listener, speaker]."""

        tokens, width = described.shape
        heads = len(bias)
        size = width // heads
        parts = self.linear(f"{name}.query_key_value", self.layer_norm(f"{name}.norm_before_attention", described))
        query, key, value = parts.reshape(tokens, 3, heads, size).transpose(1, 2, 0, 3)  # each [heads, tokens, size]
        scores = multiply(query, key.transpose(0, 2, 1)) / np.sqrt(np.float32(size)) + bias
        heard = multiply(softmax(scores), value)
        described = described + self.linear(f"{name}.after_attention", heard.transpose(1, 0, 2).reshape(tokens, width))
        return described + self.two_layers(f"{name}.thinking", self.layer_norm(f"{name}.norm_before_thinking", described))


def relu(values: np.ndarray) -> np.ndarray:
    return np.maximum(values, 0)
