"""Test stand-in for the model: GR00T N1.6's own server and validators, echoing the state as the action.

Run with the N1.6 venv and PYTHONPATH=Isaac-GR00T: fake_server.py PORT
The instructions "nan", "zero" and "fail" produce broken replies for policy_client.py --self-test.
"""

import sys

import numpy as np

import g1_sort_config  # noqa: F401  (registers new_embodiment)
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.policy.gr00t_policy import Gr00tPolicy
from gr00t.policy.policy import BasePolicy
from gr00t.policy.server_client import PolicyServer


class FakePolicy(BasePolicy):
    check_observation = Gr00tPolicy.check_observation
    check_action = Gr00tPolicy.check_action

    def __init__(self):
        super().__init__(strict=True)
        self.modality_configs = MODALITY_CONFIGS["new_embodiment"]

    def _get_action(self, observation, options=None):
        text = observation["language"]["annotation.human.task_description"][0][0]
        assert text != "fail", "requested failure"
        out = {k: np.repeat(v, 16, axis=1) for k, v in observation["state"].items()}
        out["hands"][0, :, 0] += np.arange(16, dtype=np.float32)  # marks the step order
        if text == "nan":
            out["hands"][0, 5, 3] = np.nan
        if text == "zero":
            out["left_wrist_eef_9d"][0, 2, 3:] = 0
        return out, {}

    def get_modality_config(self):
        return self.modality_configs

    def reset(self, options=None):
        return {}


if __name__ == "__main__":
    PolicyServer(FakePolicy(), host="127.0.0.1", port=int(sys.argv[1])).run()
