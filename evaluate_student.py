"""Evaluate one student from teach_box_push.py with no delay, on many starts.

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

    python evaluate_student.py MODEL.zip MODEL_SEED N OUT.json [WORKERS]
    python evaluate_student.py models/box_push_student_seed_14.zip 14 1000 results/box_push_student_seed_14_new1000.json
"""

import json
import math
import sys
import time
from multiprocessing import get_context

import numpy as np

from box_push import make_environment
from teach_box_push import student_action, teaching_settings

W = {}


def init(settings, student):
    W["env"] = make_environment(settings)
    W["student"] = student


def run(task):
    group, start_id, start, reset_seed = task
    env = W["env"]
    obs, _ = env.reset(seed=reset_seed, options={"start_pose": start})
    reversing = 0
    max_gap = 0.0
    while True:
        a = student_action(W["student"], obs)
        reversing += int(a[0] < -0.1)
        obs, r, te, tr, info = env.step(a.astype(np.float32))
        max_gap = max(max_gap, info["car_box_distance"] - 0.167)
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
    if len(sys.argv) not in (5, 6):
        sys.exit("usage: python evaluate_student.py MODEL.zip MODEL_SEED N OUT.json [WORKERS]")
    from stable_baselines3 import PPO
    from teach_box_push import student_weights
    from evaluate_box_push import fixed_evaluation_starts, random_training_starts
    path, mseed, n, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    model = PPO.load(path, device="cpu")
    settings = teaching_settings(getattr(model.policy, "privileged_inputs", None) is not None)
    student = student_weights(model.policy)
    del model
    fixed = list(fixed_evaluation_starts(settings.target_x, settings.target_y))
    standard = list(random_training_starts(settings, 100))
    new = list(random_training_starts(settings, n, seed_base=10_000_000)) if n else []
    tasks = [("fixed", i, s, mseed * 1000 + i) for i, s in enumerate(fixed)]
    tasks += [("standard_random", i, s, mseed * 1000 + 20 + i) for i, s in enumerate(standard)]
    tasks += [("new_random", i, s, mseed * 1000 + i) for i, s in enumerate(new)]
    t0 = time.time()
    with get_context("spawn").Pool(workers, initializer=init, initargs=(settings, student)) as pool:
        results = pool.map(run, tasks, chunksize=4)
    report = {"model": path, "model_seed": mseed, "minutes": round((time.time() - t0) / 60, 1), "groups": {}}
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
