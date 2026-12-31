"""Bilateral Sagittal-Plane Symmetry Operator for MicroDuck 15-DoF / 65-D Layout.

100% Pure PyTorch (zero rsl_rl / tensordict dependency).
Matches verified 2026-12 MicroDuck layout:
  Joints (15):
    0: left_hip_yaw     5: neck_pitch    10: right_hip_yaw
    1: left_hip_roll    6: head_pitch    11: right_hip_roll
    2: left_hip_pitch   7: head_yaw      12: right_hip_pitch
    3: left_knee        8: head_roll     13: right_knee
    4: left_ankle       9: mouth         14: right_ankle
  Actor obs (65):
    [0:3]   base_ang_vel       (roll, pitch, yaw)     -> sign [-1, +1, -1]
    [3:6]   projected_gravity  (gx, gy, gz)           -> sign [+1, -1, +1]
    [6:21]  joint_pos_rel      (15 joints)            -> perm + joint_sign
    [21:36] joint_vel_rel      (15 joints)            -> perm + joint_sign
    [36:51] last_action        (15 joints)            -> perm + joint_sign
    [51:54] twist command      (vx, vy, wz)           -> sign [+1, -1, -1]
    [54:58] head command       (np, hp, hy, hr)       -> sign [+1, +1, -1, -1]
    [58:64] body command       (x, y, z, r, p, y)     -> sign [+1, -1, +1, -1, +1, -1]
    [64:65] mouth command      (mouth)                -> sign [+1]

Important:
  ALWAYS apply mirror_obs() to RAW actor observations BEFORE EmpiricalNormalizer,
  so small L-R asymmetries in online running statistics do not break equivariance.
"""

from __future__ import annotations

import torch
import torch.nn as nn

N_JOINTS = 15
OBS_LEN = 65

JOINT_NAMES = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll", "mouth",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)

# Swap left leg (0..4) <-> right leg (10..14); keep midline (5..9) fixed.
_JOINT_PERM = [
    10, 11, 12, 13, 14,
    5, 6, 7, 8, 9,
    0, 1, 2, 3, 4,
]

# Signs after swap: all leg joints negate (yaw/roll flip axis; pitch chains use opposite-sign HOME);
# head_yaw (7) and head_roll (8) negate; neck_pitch (5), head_pitch (6), mouth (9) stay.
_JOINT_SIGN = [
    -1.0, -1.0, -1.0, -1.0, -1.0,
    1.0, 1.0, -1.0, -1.0, 1.0,
    -1.0, -1.0, -1.0, -1.0, -1.0,
]

_OBS_PERM = (
    list(range(0, 3))
    + list(range(3, 6))
    + [6 + j for j in _JOINT_PERM]
    + [21 + j for j in _JOINT_PERM]
    + [36 + j for j in _JOINT_PERM]
    + list(range(51, 54))
    + list(range(54, 58))
    + list(range(58, 64))
    + list(range(64, 65))
)

_OBS_SIGN = (
    [-1.0, 1.0, -1.0]
    + [1.0, -1.0, 1.0]
    + _JOINT_SIGN
    + _JOINT_SIGN
    + _JOINT_SIGN
    + [1.0, -1.0, -1.0]
    + [1.0, 1.0, -1.0, -1.0]
    + [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
    + [1.0]
)

assert len(_JOINT_PERM) == len(_JOINT_SIGN) == N_JOINTS
assert len(_OBS_PERM) == len(_OBS_SIGN) == OBS_LEN
assert sorted(_OBS_PERM) == list(range(OBS_LEN))


class BilateralSymmetry(nn.Module):
    """Differentiable GPU bilateral mirror transform for MicroDuck obs & actions."""

    def __init__(self, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.register_buffer("obs_perm", torch.tensor(_OBS_PERM, dtype=torch.long, device=device))
        self.register_buffer("obs_sign", torch.tensor(_OBS_SIGN, dtype=torch.float32, device=device))
        self.register_buffer("act_perm", torch.tensor(_JOINT_PERM, dtype=torch.long, device=device))
        self.register_buffer("act_sign", torch.tensor(_JOINT_SIGN, dtype=torch.float32, device=device))

    def mirror_obs(self, obs_raw: torch.Tensor) -> torch.Tensor:
        """Mirror raw 65D actor observations across the sagittal plane."""
        return obs_raw.index_select(-1, self.obs_perm) * self.obs_sign

    def mirror_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Mirror 15D joint actions across the sagittal plane."""
        return actions.index_select(-1, self.act_perm) * self.act_sign
