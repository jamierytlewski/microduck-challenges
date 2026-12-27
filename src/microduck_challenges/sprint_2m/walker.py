"""Warm-start actor for the 2 m Sprint.

Loads `base_policy.onnx` in this directory if present, otherwise falls back to
the Arena's reference walker (`sock_heist_6m/walker.onnx`). This lets future
runs warm-start from your own fastest checkpoint by placing it at
`src/microduck_challenges/sprint_2m/base_policy.onnx`.

Pass `--agent.actor.class-name MLPModel` to train from scratch instead.
"""

from pathlib import Path

import torch
from rsl_rl.models import MLPModel

from ..tug_of_war.opponent import load_actor

BASE_POLICY = Path(__file__).with_name("base_policy.onnx")
DEFAULT_WALKER = Path(__file__).resolve().parent.parent / "sock_heist_6m" / "walker.onnx"
WALKER_SEEN = 502 * 24 * 4096
WARM_START_STD = 0.45


def _resolve_base_policy() -> Path:
    return BASE_POLICY if BASE_POLICY.exists() else DEFAULT_WALKER


class SprintActor(MLPModel):
    """Actor initialized from `base_policy.onnx` or the reference walker.

    Pass `--agent.actor.class-name MLPModel` to train from scratch instead.
    Its MLP layers and observation normalizer are loaded from the ONNX file,
    with action noise std reset to `WARM_START_STD` and a fresh critic.
    """

    def __init__(self, *args, distribution_cfg: dict, **kwargs):
        super().__init__(*args, distribution_cfg={**distribution_cfg, "init_std": WARM_START_STD}, **kwargs)
        normalize, *layers = load_actor(_resolve_base_policy())
        self.mlp.load_state_dict(torch.nn.Sequential(*layers).state_dict())
        std = normalize.std - self.obs_normalizer.eps
        self.obs_normalizer.load_state_dict(
            {"_mean": normalize.mean, "_var": std**2, "_std": std, "count": torch.tensor(WALKER_SEEN)}
        )
