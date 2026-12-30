"""The graph transformer worked out with numpy alone, for playing where PyTorch is not installed.

The website plays bots in the visitor's browser, which runs Python but not
PyTorch, and the game itself can play the learned bots without it too. This
file repeats, for one position at a time and without learning, exactly what
``GraphTransformer.scores`` (ml/models/graph_transformer.py) and
``PolicyValueModel.forward`` (ml/models/interface.py) do: the scores of every
choice, illegal ones removed.

``ml/play/numpy_policy.py`` then draws a move from them. ml/tests/test_numpy_model.py
checks that both give the same scores for the committed networks and for every
setting of the architecture, so a change to the network in one place and not
the other fails there.
"""

from pathlib import Path

import numpy as np

from ml.encoding.action_encoder import AMOUNT_OPTIONS, JUST_ENOUGH, LegalActions
from ml.encoding.state_encoder import (
    BASE_FEATURES,
    COLUMNS_BEFORE_V2,
    GLOBAL_FEATURES,
    PAIR_FEATURES,
    ROUTE_FEATURES,
    EncodedState,
    feature_columns,
)
from ml.play.numpy_checkpoint import read_checkpoint
from ml.play.numpy_policy import NumpyOutput, finish, softmax
from ml.play.products import multiply


ILLEGAL = -1e9  # as ml/models/interface.py
LAYER_NORM_EPSILON = 1e-5  # PyTorch's default
CURVES = 3  # as ml/models/amounts.py
PARAMETERS = 5

# The settings of GraphTransformerConfig and their defaults; a checkpoint stores the ones it changed.
DEFAULTS = {
    "width": 64,
    "layers": 3,
    "heads": 4,
    "route_layers": 1,
    "base_features": COLUMNS_BEFORE_V2["base_features"],
    "pair_features": len(PAIR_FEATURES),
    "route_features": COLUMNS_BEFORE_V2["route_features"],
    "global_features": len(GLOBAL_FEATURES),
    "amount_options": len(AMOUNT_OPTIONS),
    "amounts": "options",
    "amount_curves": CURVES,
    "feature_set": "",
    "same_owner": False,
}
_OWNER_LABEL = BASE_FEATURES.index("owner_label")


class NumpyModel:
    """A saved graph transformer, ready to score positions."""

    def __init__(self, config: dict, weights: dict[str, np.ndarray]):
        self.config = {**DEFAULTS, **config}
        if self.config["feature_set"]:
            for table, columns in feature_columns(self.config["feature_set"]).items():
                self.config[table] = len(columns)
        self.columns = feature_columns(self.config["feature_set"]) if self.config["feature_set"] else None
        self.weights = {name: np.asarray(weight, dtype=np.float32) for name, weight in weights.items()}

    @property
    def free_amounts(self) -> bool:
        return self.config["amounts"] == "free"

    @classmethod
    def from_file(cls, path: str | Path) -> "NumpyModel":
        """Load a checkpoint, refusing one trained on other features than the encoders produce now."""

        contents = read_checkpoint(path)
        if contents["model_name"] != "graph_transformer":
            raise ValueError(f"{path} holds a '{contents['model_name']}' model; only graph_transformer plays without PyTorch")
        current = {
            "base_features": BASE_FEATURES,
            "pair_features": PAIR_FEATURES,
            "route_features": ROUTE_FEATURES,
            "global_features": GLOBAL_FEATURES,
            "amount_options": AMOUNT_OPTIONS,
        }
        saved = contents["encoding"]
        changed = [name for name, names in saved.items() if list(names) != list(current.get(name, ()))[: len(names)]]
        if changed:
            raise ValueError(f"{path} was trained with different {', '.join(changed)} than the encoders produce now")
        config = dict(contents["model_config"])
        # A table that did not exist when the model was saved is one it never reads.
        for table in current.keys() - saved.keys():
            if table in DEFAULTS:
                config.setdefault(table, 0)
        return cls(config, contents["weights"])

    def __call__(self, state: EncodedState, legal: LegalActions) -> NumpyOutput:
        config = self.config
        bases = len(state.base_ids)
        heads = config["heads"]
        allowed = legal.allowed
        usable = allowed.any(axis=-1)

        pairs = [
            self._read(state.pair_features, "pair_features"),
            self._read(state.route_features, "route_features"),
            allowed[..., JUST_ENOUGH : JUST_ENOUGH + 1].astype(np.float32),
        ]
        if config["same_owner"]:
            label = state.base_features[:, _OWNER_LABEL]
            pairs.append(((label[:, None] == label[None, :]) & (label[:, None] > 0)).astype(np.float32)[..., None])
        pairs = np.concatenate(pairs, axis=-1)
        # One attention nudge per layer and head: [layers, heads, listener, speaker].
        bias = self._linear("pair_bias.2", _relu(self._linear("pair_bias.0", pairs)))
        bias = bias.reshape(bases, bases, config["layers"], heads).transpose(2, 3, 0, 1)

        described = self._linear("embed_bases", self._read(state.base_features, "base_features"))
        described = described + self._linear("embed_globals", self._read(state.global_features, "global_features"))
        for layer in range(config["layers"]):
            described = self._attention_block(f"blocks.{layer}", described, bias[layer])
        described = self._layer_norm("final_norm", described)

        # Only the usable routes are scored; every other one is illegal.
        source, target = np.nonzero(usable)
        judged = _relu(
            self._linear("as_source", described)[source]
            + self._linear("as_target", described)[target]
            + self._linear("as_pair", pairs[source, target])
        )
        for layer in range(config["route_layers"] - 1):
            judged = _relu(self._linear(f"route_thinking.{2 * layer}", judged))
        scored = self._linear("route_out", judged)
        listed = source * bases + target

        summary = described.mean(axis=0)
        wait = self._linear("wait_out.2", _relu(self._linear("wait_out.0", summary)))[0]
        value = float(np.tanh(self._linear("value_out.2", _relu(self._linear("value_out.0", summary)))[0]))
        route_logits = np.full(1 + bases * bases, ILLEGAL, np.float32)
        route_logits[0] = wait
        route_logits[1 + listed] = scored[:, 0]

        if self.free_amounts:
            parameters = scored[:, 1:].reshape(-1, config["amount_curves"], PARAMETERS)
            curves = np.zeros((bases * bases, config["amount_curves"], 3))
            curves[listed] = finish(parameters, legal.most[source, target], legal.needed[source, target])
            return NumpyOutput(route_logits, None, value, curves, legal.most.reshape(-1))
        # Options added after this network was built are never chosen.
        amount_logits = np.full((bases * bases, allowed.shape[-1]), ILLEGAL, np.float32)
        known = scored.shape[-1] - 1
        amount_logits[listed, :known] = np.where(allowed[source, target, :known], scored[:, 1:], ILLEGAL)
        return NumpyOutput(route_logits, amount_logits, value)

    def _attention_block(self, name: str, described: np.ndarray, bias: np.ndarray) -> np.ndarray:
        bases, width = described.shape
        heads = self.config["heads"]
        size = width // heads
        parts = self._linear(f"{name}.query_key_value", self._layer_norm(f"{name}.norm_before_attention", described))
        query, key, value = parts.reshape(bases, 3, heads, size).transpose(1, 2, 0, 3)  # each [heads, bases, size]
        scores = multiply(query, key.transpose(0, 2, 1)) / np.sqrt(np.float32(size)) + bias
        heard = multiply(softmax(scores), value)
        described = described + self._linear(f"{name}.after_attention", heard.transpose(1, 0, 2).reshape(bases, width))
        thought = self._linear(f"{name}.thinking.0", self._layer_norm(f"{name}.norm_before_thinking", described))
        return described + self._linear(f"{name}.thinking.2", _relu(thought))

    def _linear(self, name: str, values: np.ndarray) -> np.ndarray:
        return multiply(values, self.weights[f"{name}.weight"].T) + self.weights[f"{name}.bias"]

    def _layer_norm(self, name: str, values: np.ndarray) -> np.ndarray:
        mean = values.mean(axis=-1, keepdims=True)
        variance = ((values - mean) ** 2).mean(axis=-1, keepdims=True)
        normal = (values - mean) / np.sqrt(variance + LAYER_NORM_EPSILON)
        return normal * self.weights[f"{name}.weight"] + self.weights[f"{name}.bias"]

    def _read(self, values: np.ndarray, table: str) -> np.ndarray:
        """The columns of one input table that this network reads."""

        if self.columns is not None:
            return values[..., list(self.columns[table])]
        return values[..., : self.config[table]]


def _relu(values: np.ndarray) -> np.ndarray:
    return np.maximum(values, 0)
