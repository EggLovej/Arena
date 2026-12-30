"""``NeuralAgent`` without PyTorch: the same network, worked out with numpy.

Where PyTorch is not installed, ``ais/neural_ai.py`` and ``ais/beast_ai.py``
play through this agent instead. The Arena website runs its bots in the
visitor's browser, where PyTorch cannot run, so this is how people play
against Instinct and Apex there. It makes its choices exactly as
``NeuralAgent`` does (ml/play/numpy_model.py has the network and
ml/play/numpy_policy.py the choosing), drawing them from its own random numbers.
"""

import numpy as np

from ml.encoding.action_encoder import LegalActions, SendChoice
from ml.encoding.state_encoder import EncodedState
from ml.play.numpy_model import NumpyModel
from ml.play.numpy_policy import choose
from ml.play.players import NetworkAgent


class NumpyAgent(NetworkAgent):
    @staticmethod
    def load(init, seed: int | None) -> NumpyModel:
        if str(init) == "random":
            raise ValueError("An untrained network needs PyTorch; without it, only a saved checkpoint plays")
        return NumpyModel.from_file(init)

    def reseed(self, seed: int | None) -> None:
        self.generator = np.random.default_rng(seed)

    def decide(self, state: EncodedState, legal: LegalActions) -> SendChoice | None:
        route, amount = choose(self.model(state, legal), self.greedy, self.generator, self.temperature)
        return None if route == 0 else SendChoice(*divmod(route - 1, len(legal.base_ids)), amount)
