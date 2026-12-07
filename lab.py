"""Reproduce the dataset, fit a navigation policy, compare controllers, or watch a trial."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
from torch import nn

from observations import CASES, OUTAGE_START_MS, ObservationStream
from protector import ContactTrace, Protector
from walk import COMMAND_FIELDS, DECIMATION, NAV_FIELDS, ROOT, Course, Passage, expert, load_gait, straight


def collect(folder):
    task, gait = Passage(), load_gait()
    nav, cmd, pose, leg, ends, seeds, rows = [], [], [], [], [], [], []
    for seed in range(64):
        row, history = task.run(gait, expert, seed, record=True)
        rows.append(row)
        if not row["success"]:
            continue
        x, y, p, a = zip(*history)
        nav.extend(x)
        cmd.extend(y)
        pose.extend(p)
        leg.extend(a)
        seeds.append(seed)
        ends.append(len(nav))
    if len(seeds) < 8:
        raise RuntimeError(f"Only {len(seeds)} successful demonstrations. Inspect course and teacher.")
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder/"episodes.npz", observations=np.asarray(nav, np.float32),
                        commands=np.asarray(cmd, np.float32), base_pose=np.asarray(pose, np.float32),
                        leg_actions=np.asarray(leg, np.float32), episode_ends=np.array(ends),
                        seeds=np.array(seeds))
    write_rows(folder/"collection.csv", rows)
    print(f"Recorded {len(seeds)}/{len(rows)} successful episodes, {len(nav)} control ticks.", flush=True)


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def network():
    return nn.Sequential(nn.Linear(5, 48), nn.Tanh(), nn.Linear(48, 48), nn.Tanh(), nn.Linear(48, 3))


def train(folder):
    torch.manual_seed(7)
    torch.set_num_threads(1)
    with np.load(folder/"episodes.npz") as ds:
        x = torch.from_numpy(ds["observations"])
        y = torch.from_numpy(ds["commands"])
        seeds = ds["seeds"]
        frame_seeds = np.repeat(seeds, np.diff(np.r_[0, ds["episode_ends"]]))
    order = np.random.default_rng(7).permutation(seeds)
    train_seeds, val_seeds = np.split(order, [int(.80*len(order))])
    mask = torch.from_numpy(np.isin(frame_seeds, train_seeds))
    xm, xs = x[mask].mean(0), x[mask].std(0).clamp_min(.01)
    ym, ys = y[mask].mean(0), y[mask].std(0).clamp_min(.01)
    x, y = (x-xm)/xs, (y-ym)/ys
    xt, yt, xv, yv = x[mask], y[mask], x[~mask], y[~mask]
    net = network()
    opt = torch.optim.Adam(net.parameters(), lr=.002)
    best = float("inf")
    for epoch in range(1, 41):
        for batch in torch.randperm(len(xt)).split(256):
            loss = (net(xt[batch])-yt[batch]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            val = (net(xv)-yv).square().mean().item()
        if val < best:
            best, best_epoch = val, epoch
            torch.save(dict(weights=net.state_dict(), xm=xm, xs=xs, ym=ym, ys=ys), folder/"navigation.pt")
    metrics = dict(train_seeds=train_seeds.tolist(), validation_seeds=val_seeds.tolist(),
                   train_frames=len(xt), validation_frames=len(xv), best_epoch=best_epoch,
                   validation_normalized_mse=best, observation_fields=NAV_FIELDS, command_fields=COMMAND_FIELDS)
    (folder/"training.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Validation normalized MSE {best:.6f}, epoch {best_epoch}", flush=True)


def load_nav(folder):
    p = torch.load(folder/"navigation.pt", map_location="cpu", weights_only=True)
    net = network().eval()
    net.load_state_dict(p["weights"])

    @torch.inference_mode()
    def navigate(obs):
        output = net((torch.from_numpy(obs)-p["xm"])/p["xs"])*p["ys"]+p["ym"]
        return np.clip(output.numpy(), [0., -.35, -.4], [.58, .35, .4]).astype(np.float32)
    return navigate


def evaluate(folder):
    task, gait = Passage(), load_gait()
    policies = {"straight": straight, "expert": expert, "learned": load_nav(folder)}
    rows = []
    for name, nav in policies.items():
        for seed in range(1000, 1024):
            row, _ = task.run(gait, nav, seed)
            rows.append(dict(policy=name, **row))
        counts = Counter(row["reason"] for row in rows if row["policy"] == name)
        print(f"{name}: {dict(counts)}", flush=True)
    write_rows(folder/"evaluation.csv", rows)


SURFACES = {
    "nominal": {},
    "slick": {"friction": .045},
    "high-sill": {"height": .08},
}


def stress(folder):
    task, gait, nav = Passage(), load_gait(), load_nav(folder)
    rows = []
    for surface, changes in SURFACES.items():
        for seed in range(2000, 2012):
            course = replace(Course.sample(seed), **changes)
            row, _ = task.run(gait, nav, seed, course=course)
            rows.append(dict(surface=surface, **row))
        counts = Counter(row["reason"] for row in rows if row["surface"] == surface)
        print(f"{surface}: {dict(counts)}", flush=True)
    write_rows(folder/"stress.csv", rows)


def observation_test(folder, output):
    task, gait, nav = Passage(), load_gait(), load_nav(folder)
    rows = []
    for label, case in CASES.items():
        group = []
        for seed in range(3000, 3024):
            stream = ObservationStream(case, task.model.opt.timestep * DECIMATION)
            row, _ = task.run(gait, lambda truth: nav(stream.measure(truth)), seed)
            group.append(dict(observation_case=label, **asdict(case),
                              outage_start_ms=OUTAGE_START_MS if case.outage_ms else 0,
                              dropped_frames=stream.dropped,
                              max_observation_age_ms=round(stream.max_age_ticks * stream.period_ms),
                              **row))
        rows.extend(group)
        print(f"{label}: {dict(Counter(row['reason'] for row in group))}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_rows(output, rows)


def camera(cam, d):
    cam.lookat[:] = [d.qpos[0]+.30, d.qpos[1]*.45, .57]
    cam.distance, cam.elevation, cam.azimuth = 2.95, -14, 108


def profile_test(folder, output):
    gait, nav = load_gait(), load_nav(folder)
    rows, paths = [], []
    for height_mm in (40, 80, 87):
        for profile in ("step", "ramp"):
            part = Protector(profile, height_mm / 1000)
            task = Passage(part)
            outcomes = Counter()
            for seed in range(2000, 2012):
                trace = ContactTrace(task.model, profile, keep_path=(seed in (2000, 2001) and height_mm == 80))
                row, _ = task.run(gait, nav, seed, observe_step=trace.observe)
                rows.append(dict(profile=profile, **row, **trace.first, first_tilt15_s=trace.first_tilt15_s))
                outcomes[row["reason"]] += 1
                if trace.path:
                    paths.extend(dict(profile=profile, seed=seed, height_mm=height_mm, **p) for p in trace.path)
            print(f"{height_mm} mm {profile}: {dict(outcomes)}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_rows(output, rows)
    write_rows(output.with_name(output.stem+"_path.csv"), paths)


PROTECTOR_SURFACES = {"cable-ramp": "ramp", "cable-step": "step"}


def demo(folder, seed, policy, output=None, surface="nominal", observation="clean", height_mm=80, ppo_checkpoint=None):
    import mujoco.viewer
    part = Protector(PROTECTOR_SURFACES[surface], height_mm/1000) if surface in PROTECTOR_SURFACES else None
    task, gait = Passage(part), load_gait()
    navigator = {"straight": straight, "expert": expert}.get(policy)
    if navigator is None:
        navigator = load_nav(folder)
    if policy == "ppo":
        from ppo import Navigator, load_network
        navigator = Navigator(navigator, load_network(ppo_checkpoint or folder/"ppo"/"residual.pt"))
    if observation != "clean":
        stream = ObservationStream(CASES[observation], task.model.opt.timestep * DECIMATION)
        policy_fn = navigator
        def navigator(truth):
            return policy_fn(stream.measure(truth))
    course = replace(Course.sample(seed), **({"height": part.height} if part else SURFACES[surface]))
    if output:
        from PIL import Image
        frames = []
        cam = mujoco.MjvCamera()
        with mujoco.Renderer(task.model, height=360, width=600) as renderer:
            def draw(m, d, tick):
                if tick % 5 == 0:
                    camera(cam, d)
                    renderer.update_scene(d, camera=cam)
                    frames.append(Image.fromarray(renderer.render()).resize((540, 324)))
                return True
            row, _ = task.run(gait, navigator, seed, display=draw, course=course)
        frames[0].save(output, save_all=True, append_images=frames[1:], duration=100, loop=0)
    else:
        viewer = None
        try:
            def draw(m, d, tick):
                nonlocal viewer
                if viewer is None:
                    viewer = mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False)
                if not viewer.is_running():
                    return False
                with viewer.lock():
                    camera(viewer.cam, d)
                viewer.sync()
                time.sleep(.018)
                return True
            row, _ = task.run(gait, navigator, seed, display=draw, course=course)
            if viewer and viewer.is_running():
                time.sleep(1.0)
        finally:
            if viewer is not None:
                viewer.close()
    print(json.dumps(row, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["demo", "collect", "train", "eval", "stress", "observation-test", "profile-test", "gif"], nargs="?", default="demo")
    parser.add_argument("--folder", type=Path, help="Artifact directory (evidence for demo/gif/observation-test/profile-test by default)")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--policy", choices=["straight", "expert", "learned", "ppo"], default="learned")
    parser.add_argument("--ppo-checkpoint", type=Path, help="Override the PPO weights for demo/gif")
    parser.add_argument("--surface", choices=[*SURFACES, *PROTECTOR_SURFACES], default="nominal")
    parser.add_argument("--height-mm", type=int, choices=[40, 80, 87], help="Cable protector height for demo/gif (default 80 mm)")
    parser.add_argument("--observation", choices=CASES, default="clean", help="Navigation observation in demo/gif")
    parser.add_argument("--out", type=Path, help="Output CSV for observation-test or profile-test")
    args = parser.parse_args()
    if args.height_mm is not None and (args.mode not in ("demo", "gif") or args.surface not in PROTECTOR_SURFACES):
        parser.error("--height-mm is for demo/gif with cable-ramp or cable-step")
    folder = args.folder or ROOT/("evidence" if args.mode in ("demo", "gif", "observation-test", "profile-test") else "runs")
    if args.mode in ("demo", "gif"):
        name = "demo" if (args.seed, args.policy, args.surface) == (1000, "learned", "nominal") else f"{args.policy}-{args.surface}-{args.seed}"
        if args.observation != "clean":
            name += "-" + args.observation
        if args.surface in PROTECTOR_SURFACES:
            name += f"-{args.height_mm or 80}mm"
        demo(folder, args.seed, args.policy, folder/(name+".gif") if args.mode == "gif" else None, args.surface, args.observation, args.height_mm or 80, args.ppo_checkpoint)
    elif args.mode == "profile-test":
        profile_test(folder, args.out or ROOT/"runs"/"protector_profiles.csv")
    elif args.mode == "observation-test":
        observation_test(folder, args.out or ROOT/"runs"/"navigation_observation.csv")
    else:
        {"collect": collect, "train": train, "eval": evaluate, "stress": stress}[args.mode](folder)
