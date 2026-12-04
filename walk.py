"""G1 closed loop. Positions in metres, angles in radians, time in seconds."""
from dataclasses import dataclass, asdict, replace
from pathlib import Path

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
GAIT_PATH = ROOT / "vendor" / "motion.pt"
REST = np.tile([-.1, 0, 0, .3, -.2, 0], 2)
KP = np.tile([100, 100, 100, 150, 40, 40], 2)
KD = np.tile([2, 2, 2, 4, 2, 2], 2)
DECIMATION = 10
FINISH = 2.65
HORIZON = 550
NAV_FIELDS = ["gate_dx_m", "gate_dy_m", "base_y_m", "heading_rad", "world_vy_mps"]
COMMAND_FIELDS = ["forward_mps", "lateral_mps", "yaw_rate_radps"]


@dataclass(frozen=True)
class Course:
    center: float
    friction: float
    height: float
    start_y: float
    start_yaw: float

    @classmethod
    def sample(cls, seed):
        rng = np.random.default_rng(seed)
        return cls(rng.choice([-1, 1]) * rng.uniform(.26, .44),
                   rng.uniform(.25, .75), rng.uniform(.006, .030),
                   rng.uniform(-.05, .05), rng.uniform(-.08, .08))


def expert(obs):
    dx, dy, y, yaw, vy = obs
    # Hold the gate centre until the trailing foot clears it, then return to the aisle centre.
    gate_weight = np.clip((dx + .7) / .32, 0, 1)
    error = gate_weight * dy + (1 - gate_weight) * (-y)
    lateral = np.clip(1.7 * error - .18 * vy, -.34, .34)
    forward = .53 - .16 * min(abs(error) / .36, 1.)
    return np.array([forward, lateral, np.clip(-1.6 * yaw, -.4, .4)], np.float32)


def straight(obs):
    return np.array([.50, 0, 0], np.float32)


def load_gait():
    torch.set_num_threads(1)
    with GAIT_PATH.open("rb") as stream:
        return torch.jit.load(stream, map_location="cpu").eval()


class Passage:
    def __init__(self, protector=None):
        vendor = ROOT / "vendor"
        files = {path.relative_to(ROOT).as_posix(): path.read_bytes()
                 for path in [vendor/"g1_12dof.xml", *(vendor/"meshes").glob("*.STL")]}
        scene = (ROOT/"course.xml").read_text(encoding="utf-8")
        self.protector = protector
        if protector is not None:
            scene = protector.install(scene, files)
        self.model = mujoco.MjModel.from_xml_string(scene, files)
        m = self.model
        self.wall_ids = {m.geom("barrier_left").id, m.geom("barrier_right").id}
        self.robot_geom = np.array([bid != 0 and m.body_mocapid[bid] < 0 for bid in m.geom_bodyid])
        self.gate_x = float(m.body("gate_left").pos[0])
        self.half_opening = float((m.body("gate_left").pos[1] - m.body("gate_right").pos[1]) / 2
                                  - m.geom("barrier_left").size[1])

    def reset(self, course):
        m = self.model
        d = mujoco.MjData(m)
        d.qpos[1] = course.start_y
        d.qpos[3:7] = [np.cos(course.start_yaw/2), 0, 0, np.sin(course.start_yaw/2)]
        for side, sign in (("left", 1), ("right", -1)):
            body = m.body("gate_" + side)
            half_width = m.geom("barrier_" + side).size[1]
            d.mocap_pos[body.mocapid[0], 1] = course.center + sign * (self.half_opening + half_width)
        if self.protector is None:
            d.mocap_pos[m.body("sill").mocapid[0], 2] = course.height - m.geom("threshold").size[2]
        elif not np.isclose(course.height, self.protector.height):
            raise ValueError("Course height must match the installed protector.")
        m.geom("insert").friction[0] = course.friction
        mujoco.mj_forward(m, d)
        return d

    def blocked(self, d):
        pairs = d.contact.geom[:d.ncon]
        for wall in self.wall_ids:
            if np.any((pairs[:, 0] == wall) & self.robot_geom[pairs[:, 1]]) or np.any(
                    (pairs[:, 1] == wall) & self.robot_geom[pairs[:, 0]]):
                return True
        return False

    @torch.inference_mode()
    def run(self, gait, navigator, seed, *, display=None, course=None, record=False, observe_step=None):
        c = Course.sample(seed) if course is None else course
        if course is None and self.protector is not None:
            c = replace(c, height=self.protector.height)
        m = self.model
        d = self.reset(c)
        # Unitree distributes a recurrent gait. The hidden state belongs to this episode.
        gait.reset_memory()
        previous = np.zeros(12, np.float32)
        history = []
        min_height = float(d.qpos[2])
        touched_wall = False
        reason = "timeout"
        passed_gate = False
        max_abs_tilt = 0.
        for tick in range(HORIZON):
            w, x, y, z = d.qpos[3:7]
            yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
            nav = np.array([self.gate_x - d.qpos[0], c.center - d.qpos[1], d.qpos[1],
                            yaw, d.qvel[1]], np.float32)
            command = navigator(nav)
            gravity = [2*(w*y-z*x), -2*(z*y+w*x), 1-2*(w*w+z*z)]
            phase = 2 * np.pi * tick * m.opt.timestep * DECIMATION / .8
            obs = np.concatenate((d.qvel[3:6]*.25, gravity, command*[2., 2., .25],
                                  d.qpos[7:]-REST, d.qvel[6:]*.05, previous,
                                  [np.sin(phase), np.cos(phase)])).astype(np.float32)
            previous = gait(torch.from_numpy(obs)[None, :]).flatten().numpy().copy()
            target = REST + previous*.25
            if record:
                history.append((nav, command.copy(), d.qpos[:7].copy(), previous.copy()))
            last_x = d.qpos[0]
            for _ in range(DECIMATION):
                d.ctrl[:] = KP*(target-d.qpos[7:]) - KD*d.qvel[6:]
                mujoco.mj_step(m, d)
                touched_wall |= self.blocked(d)
                if observe_step is not None:
                    observe_step(m, d)
            min_height = min(min_height, float(d.qpos[2]))
            tilt = np.arccos(np.clip(1-2*np.sum(d.qpos[4:6]**2), -1, 1))
            max_abs_tilt = max(max_abs_tilt, float(tilt))
            if last_x < self.gate_x <= d.qpos[0]:
                passed_gate = abs(d.qpos[1] - c.center) < self.half_opening
            if display is not None and not display(m, d, tick):
                reason = "viewer_closed"
                break
            if not np.all(np.isfinite(d.qpos)) or d.qpos[2] < .47 or tilt > 1.05:
                reason = "fall"
                break
            if touched_wall:
                reason = "barrier_contact"
                break
            if abs(d.qpos[1]) > 1.4:
                reason = "outside_lane"
                break
            if d.qpos[0] >= FINISH:
                reason = "finish" if passed_gate else "missed_gate"
                break
        row = dict(seed=seed, **asdict(c), success=reason == "finish", reason=reason,
                   seconds=round(d.time, 3), final_x_m=float(d.qpos[0]), passed_gate=bool(passed_gate),
                   min_base_z_m=min_height, max_tilt_deg=float(np.rad2deg(max_abs_tilt)))
        return row, history
