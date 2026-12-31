"""Zero-GPU CPU static & XML probe for MicroDuck (runs safely while server GPUs are 99% busy)."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import mujoco
import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck import layout

print("=== 1. Layout Contract ===")
print(f"N_JOINTS = {layout.N_JOINTS}, OBS_LEN = {layout.OBS_LEN}")
print(f"JOINT_NAMES = {layout.JOINT_NAMES}")
print(f"OBS slices = {layout.OBS}")

for tid in (
    "Mjlab-Velocity-Flat-MicroDuck",
    "Mjlab-Velocity-Rough-MicroDuck",
    "Mjlab-Velocity-Flat-Backlash-MicroDuck",
):
    cfg = load_env_cfg(tid, play=False)
    print(f"\n=== 2. Task Config: {tid} ===")
    print("  actor obs terms :", list(cfg.observations["actor"].terms.keys()))
    print("  critic obs terms:", list(cfg.observations["critic"].terms.keys()))
    print("  reward terms    :", {k: round(v.weight, 4) for k, v in cfg.rewards.items()})
    print("  terminations    :", list(cfg.terminations.keys()))
    print("  curricula       :", list(cfg.curriculum.keys()))
    print("  actions         :", list(cfg.actions.keys()))

# 3. Verify MuJoCo XML loads cleanly on CPU
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
xml_path = os.path.join(ROOT, "vendor/md_env/src/mjlab_microduck/robot/microduck/scene_walk.xml")
if not os.path.exists(xml_path):
    xml_path = os.path.join(ROOT, "vendor/md_env/src/mjlab_microduck/robot/microduck/scene.xml")
m = mujoco.MjModel.from_xml_path(xml_path)
d = mujoco.MjData(m)
mujoco.mj_step(m, d)
print(f"\n=== 3. CPU MuJoCo XML Sanity Check ===")
print(f"  xml={os.path.basename(xml_path)} | nq={m.nq}, nv={m.nv}, nu={m.nu}, nbody={m.nbody}, ngeom={m.ngeom}")
print("  CPU mj_step OK, root z =", round(float(d.qpos[2]), 4))
