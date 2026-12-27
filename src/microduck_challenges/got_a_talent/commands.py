"""Command generator for the Got a Talent Hokey Pokey policy.

Subclasses `SitStandCommand` / `SitStandCommandCfg` so existing contract checks
(`isinstance(..., SitStandCommandCfg)`) continue to pass while sampling all
six discrete Hokey Pokey modes on `twist = [sit_flag, foot_cmd, spin_or_shake]`:

  - STAND       : [0.0,  0.0,  0.0]  (prob 0.20)
  - SIT         : [1.0,  0.0,  0.0]  (prob 0.15)
  - RIGHT_IN    : [0.0,  1.0,  0.0]  (prob 0.20)
  - RIGHT_OUT   : [0.0, -1.0,  0.0]  (prob 0.15)
  - RIGHT_SHAKE : [0.0,  1.0, -1.0]  (prob 0.15)
  - TURN_AROUND : [0.0,  0.0,  2.2]  (prob 0.15)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab_microduck.tasks import mdp as microduck_mdp

_MODES = (
    (0.0, 0.0, 0.0),    # STAND
    (1.0, 0.0, 0.0),    # SIT
    (0.0, 1.0, 0.0),    # RIGHT_IN
    (0.0, -1.0, 0.0),   # RIGHT_OUT
    (0.0, 1.0, -1.0),   # RIGHT_SHAKE
    (0.0, 0.0, 2.2),    # TURN_AROUND
)
_PROBS = (0.20, 0.15, 0.20, 0.15, 0.15, 0.15)


class HokeyPokeyCommand(microduck_mdp.SitStandCommand):
    """Samples discrete Hokey Pokey commands while preserving SitStand's alpha slew."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._mode_table = torch.tensor(_MODES, dtype=torch.float32, device=self.device)
        self._mode_probs = torch.tensor(_PROBS, dtype=torch.float32, device=self.device)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        idx = torch.multinomial(self._mode_probs, num_samples=n, replacement=True)
        self.vel_command_b[env_ids] = self._mode_table[idx]


@dataclass(kw_only=True)
class HokeyPokeyCommandCfg(microduck_mdp.SitStandCommandCfg):
    class_type: type = HokeyPokeyCommand

    def build(self, env) -> HokeyPokeyCommand:
        return HokeyPokeyCommand(self, env)
