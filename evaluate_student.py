"""Evaluate one student from teach_box_push.py on many starts, with an optional delay.

Runs the 20 fixed starts, the 100 standard random starts (reset seeds from
3,000,000, as evaluate_box_push.py --random-starts 100) and N new random
starts from the training range (from 10,000,000, used by no training,
validation or other test). Actions are deterministic, and the reset seed of
start i is MODEL_SEED * 1000 + i, as in evaluate_box_push.py. The student runs
as numpy in light worker processes; teach_box_push.student_action matches
model.predict to 1e-7.

The report gives, for each group of starts: the successes with a 95% Wilson
interval, the median and 90th-percentile time of the successes, the
off-centre starts solved (car at least 3 cm to the side of the box), the
episodes with any reversing (throttle below -0.1), and every miss with its
start, final box position and largest gap between car and box.

--latency-steps N holds every command back N control steps (10 ms each)
before it reaches the wheels, as evaluate_box_push.py --latency-steps does
(box_push.ActionLatency: the first N commands of an episode are zeros). The
starts and reset seeds do not change with the delay, so runs at different
delays can be compared start by start.

--action-noise STD adds Gaussian noise to every command (box_push.ActionNoise,
reseeded from each episode's reset seed), as evaluate_box_push.py
--noise-std does.

A student with three commands is a mecanum robot's (teach_box_push.py
--vehicle mecanum) and runs on that robot. The test runs in the teaching
environment (teach_box_push.teaching_settings), or with --as-taught in the
exact settings the student was taught with (MODEL_config.json next to the
model: randomized motors, a spinning lidar, sensor noise and so on); --set
FIELD=VALUE then changes any BoxPushSettings field (repeatable), e.g. --set
motor_friction_scale=2 --set bumper_friction=1. The fixed starts put the
vehicle's own bumper just behind the box.

    python evaluate_student.py MODEL.zip MODEL_SEED N OUT.json [WORKERS] [--latency-steps N] [--action-noise STD] [--as-taught] [--set FIELD=VALUE ...]
    python evaluate_student.py models/box_push_student_seed_14.zip 14 1000 results/box_push_student_seed_14_new1000.json
    python evaluate_student.py models/box_push_student_seed_14.zip 14 1000 results/box_push_student_seed_14_new1000_latency5.json --latency-steps 5
"""

import argparse
import dataclasses
import json
import math
import time
from multiprocessing import get_context

import numpy as np

from box_push import make_environment
from teach_box_push import student_action, teaching_settings

W = {}


def init(settings, student, latency_steps, action_noise_std=0.0):
    W["env"] = make_environment(settings, latency_steps=latency_steps, action_noise_std=action_noise_std)
    W["student"] = student


def run(task):
    group, start_id, start, reset_seed = task
    env = W["env"]
    obs, _ = env.reset(seed=reset_seed, options={"start_pose": start})
    reversing = 0
    max_gap = 0.0
    contact_distance = env.unwrapped.geometry.contact_centre_distance
    while True:
        a = student_action(W["student"], obs)
        reversing += int(a[0] < -0.1)
        obs, r, te, tr, info = env.step(a.astype(np.float32))
        max_gap = max(max_gap, info["car_box_distance"] - contact_distance)
        if te or tr:
            break
    return dict(group=group, start_id=start_id, start=start, success=bool(info["success"]), time=float(info["time"]),
                box=(float(info["box_x"]), float(info["box_y"])), reason=info["termination_reason"],
                reverse_steps=reversing, max_gap=max_gap)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate one student on many starts.")
    parser.add_argument("model", help="the student's .zip")
    parser.add_argument("model_seed", type=int, help="its training seed; reset seeds are MODEL_SEED * 1000 + i")
    parser.add_argument("n", type=int, help="new random starts (reset seeds of the starts from 10,000,000)")
    parser.add_argument("out", help="report .json")
    parser.add_argument("workers", type=int, nargs="?", default=4)
    parser.add_argument("--latency-steps", type=int, default=0, help="control delay in 10 ms control steps")
    parser.add_argument("--action-noise", type=float, default=0.0, help="std of Gaussian noise on every command")
    parser.add_argument("--as-taught", action="store_true",
                        help="start from the settings in MODEL_config.json (as taught), then apply --set")
    parser.add_argument("--set", action="append", metavar="FIELD=VALUE",
                        help="another BoxPushSettings field for the test (repeatable; JSON values)")
    args = parser.parse_args()
    if args.latency_steps < 0 or args.n < 0 or args.workers < 1 or not args.action_noise >= 0:
        parser.error("--latency-steps, --action-noise and N must be >= 0, WORKERS >= 1.")
    from stable_baselines3 import PPO
    from teach_box_push import student_weights
    from evaluate_box_push import fixed_evaluation_starts, random_training_starts, settings_overrides, taught_settings
    from box_push import GEOMETRIES
    path, mseed, n, out, workers = args.model, args.model_seed, args.n, args.out, args.workers
    model = PPO.load(path, device="cpu")
    vehicle = "mecanum" if model.action_space.shape == (3,) else "car"
    try:
        overrides = settings_overrides(args.set)
        if args.as_taught:
            settings = dataclasses.replace(taught_settings(path), **overrides)
            if settings.vehicle != vehicle:
                parser.error(f"{path}'s config is for a {settings.vehicle}, the model drives a {vehicle}.")
        else:
            settings = teaching_settings(getattr(model.policy, "privileged_inputs", None) is not None,
                                         vehicle, **overrides)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    student = student_weights(model.policy)
    del model
    fixed = list(fixed_evaluation_starts(settings.target_x, settings.target_y, GEOMETRIES[vehicle]))
    standard = list(random_training_starts(settings, 100))
    new = list(random_training_starts(settings, n, seed_base=10_000_000)) if n else []
    tasks = [("fixed", i, s, mseed * 1000 + i) for i, s in enumerate(fixed)]
    tasks += [("standard_random", i, s, mseed * 1000 + 20 + i) for i, s in enumerate(standard)]
    tasks += [("new_random", i, s, mseed * 1000 + i) for i, s in enumerate(new)]
    t0 = time.time()
    with get_context("spawn").Pool(workers, initializer=init,
                                   initargs=(settings, student, args.latency_steps, args.action_noise)) as pool:
        results = pool.map(run, tasks, chunksize=4)
    report = {"model": path, "model_seed": mseed, "vehicle": vehicle, "as_taught": args.as_taught,
              "overrides": overrides, "action_noise_std": args.action_noise,
              "environment": dataclasses.asdict(settings),
              "latency_steps": args.latency_steps,
              "delay_ms": args.latency_steps * settings.frame_skip * 2,  # 2 ms physics step (box_push.xml)
              "minutes": round((time.time() - t0) / 60, 1), "groups": {}}
    print(f"delay {report['delay_ms']} ms ({args.latency_steps} control steps)", flush=True)
    for g in ("fixed", "standard_random", "new_random"):
        rr = [r for r in results if r["group"] == g]
        if not rr:
            continue
        k = sum(r["success"] for r in rr)
        lo, hi = wilson(k, len(rr))
        times = [r["time"] for r in rr if r["success"]]
        off = [r for r in rr if abs(r["start"]["car_y"] - r["start"]["box_y"]) >= 0.03]
        report["groups"][g] = dict(success=k, episodes=len(rr), rate=k / len(rr), wilson95=(lo, hi),
            median_time=float(np.median(times)) if times else None, p90_time=float(np.percentile(times, 90)) if times else None,
            off_centre=f"{sum(r['success'] for r in off)}/{len(off)}",
            episodes_reversing=sum(r["reverse_steps"] > 0 for r in rr),
            misses=[dict(start_id=r["start_id"], start=r["start"], box=r["box"], reason=r["reason"], reverse_steps=r["reverse_steps"], max_gap=round(r["max_gap"], 3)) for r in rr if not r["success"]])
        print(f"{g}: {k}/{len(rr)} = {k/len(rr):.1%} (95% CI {lo:.1%}-{hi:.1%}), median {report['groups'][g]['median_time']} s, "
              f"off-centre {report['groups'][g]['off_centre']}, episodes with reversing {report['groups'][g]['episodes_reversing']}", flush=True)
    json.dump(report, open(out, "w"), indent=1)
    print("minutes", report["minutes"])
