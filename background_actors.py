"""Drive the background robots that set_background.py puts in the scene.

They are mocap bodies, so they carry no qpos/qvel/ctrl of their own: adding them
cannot disturb the absolute indices DcmmVecEnv relies on (``qpos[15:21]`` for the
arm, ``qpos[21:37]`` for the hand, ``ctrl`` sized by ``model.nu``). Their pose
lives in ``data.mocap_pos`` / ``data.mocap_quat`` and is a pure function of the
clock, written here before each render. Their geoms are non-colliding, so nothing
they do reaches the physics.

Each actor walks a flat ellipse centred on the position it was declared at in the
XML, which keeps it inside its lane in y (the scenery has to stay beyond the 3 m
depth gate, see set_background.py) and gives it a continuously turning heading --
a straight back-and-forth path would snap the heading round at each end.

    import background_actors
    background_actors.step(model, data)          # uses data.time
    background_actors.step(model, data, t=3.2)   # or an explicit time
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

# actor -> (x semi-axis, y semi-axis, period in seconds, phase in turns)
# The three share one lane in y, so their x spans are kept disjoint: two actors
# meeting at the same spot would simply pass through each other.
PATHS = {
    "act_dog": (0.90, 0.18, 11.0, 0.00),
    "act_amr": (1.00, 0.16, 15.0, 0.37),
    "act_cart": (0.70, 0.14, 8.5, 0.68),
}

DOG_LEGS = 4
GAIT_HZ = 1.45          # leg swings per second
SWING = 0.42            # rad, peak swing of a leg about its hip
BOB = 0.012             # m, vertical bob of the dog's trunk
# trot: the diagonal pairs move together (legs are ordered FL, FR, RL, RR)
LEG_PHASE = (0.0, math.pi, math.pi, 0.0)


def _yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def _pitch_quat(pitch: float) -> np.ndarray:
    return np.array([math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0])


def _mul(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, qa, qb)
    return out


def collect(model) -> dict | None:
    """Resolve the actor bodies once. Returns None for a scene without actors."""
    actors = {}
    for name in PATHS:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0 or model.body_mocapid[bid] < 0:
            continue
        legs = []
        for i in range(DOG_LEGS):
            lid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{name}_leg{i}")
            if lid >= 0 and model.body_mocapid[lid] >= 0:
                # the hip offset is however the leg was declared relative to the trunk
                legs.append((lid, np.array(model.body_pos[lid] - model.body_pos[bid])))
        actors[name] = (bid, legs)
    return actors or None


def step(model, data, t: float | None = None, actors: dict | None = None) -> None:
    """Place every background actor for time ``t`` (default: ``data.time``)."""
    actors = collect(model) if actors is None else actors
    if not actors:
        return
    if t is None:
        t = float(data.time)

    for name, (bid, legs) in actors.items():
        sx, sy, period, phase = PATHS[name]
        x0, y0, z0 = model.body_pos[bid]
        u = 2 * math.pi * (t / period + phase)
        x = x0 + sx * math.cos(u)
        y = y0 + sy * math.sin(u)
        yaw = math.atan2(sy * math.cos(u), -sx * math.sin(u))   # tangent to the path
        quat = _yaw_quat(yaw)

        gait = 2 * math.pi * GAIT_HZ * t
        mid = model.body_mocapid[bid]
        data.mocap_pos[mid] = (x, y, z0 + (BOB * math.sin(2 * gait) if legs else 0.0))
        data.mocap_quat[mid] = quat

        cy, sy_ = math.cos(yaw), math.sin(yaw)
        for i, (lid, hip) in enumerate(legs):
            hx = x + cy * hip[0] - sy_ * hip[1]
            hy = y + sy_ * hip[0] + cy * hip[1]
            data.mocap_pos[model.body_mocapid[lid]] = (hx, hy, z0 + hip[2])
            swing = SWING * math.sin(gait + LEG_PHASE[i % DOG_LEGS])
            data.mocap_quat[model.body_mocapid[lid]] = _mul(quat, _pitch_quat(swing))
