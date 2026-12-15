"""Teach a policy to drive like the scripted teacher, by DAgger.

Reward analysis doc, "Toward 100% with no delay": the trained cars never
learned to back off and re-centre on the box when they meet it off centre;
box_push_teacher.py does, and solves 996 of 1,000 random starts. This script
copies that driving into a policy that sees only what the car senses (DAgger,
Ross et al. 2011): first the teacher drives and its commands are recorded; then
the student drives, the teacher labels every state the student reaches with the
command it would give there, and the student is retrained on all labels so
far. The student so learns to recover from its own mistakes, not only to
follow the teacher's path. Half the episodes add 0.05 action noise, as PPO
fine-tuning will.

The result is a PPO model with box_push_policy.PrivilegedCriticPolicy: the
actor trained here, the critic still untrained, the observation scale fixed
from the teacher's states, and the action noise at --action-std. It reads the
same 42 inputs as the PPO-trained cars; evaluate or watch it with
--hide-time-left. With --critic-inputs the observation also carries the
critic-only values (box_push.PRIVILEGED_INPUTS), which the actor ignores: only
for PPO fine-tuning with train_box_push.py --resume-from <output>
--privileged-critic --hide-time-left --freeze-actor-steps N (the pilot's
second stage, which added speed but not success), and evaluated or watched
with --privileged-critic --hide-time-left.

    python teach_box_push.py --seed 10

With --vehicle mecanum the student learns to drive the real robot, a mecanum
chassis, from box_push_mecanum_teacher.py: three commands [forward,
sideways, turn] instead of [throttle, steering], the same 42 inputs. The
hardware and sensor options (--motor-spread, --lidar-scan-rate,
--pose-noise and the rest) vary what the student sees and drives in every
episode; the teacher still labels from the true state.

    python teach_box_push.py --seed 10 --vehicle mecanum --output models/box_push_mecanum_student_seed_10.zip

With --wheel-control speed the robot has encoder motors: the commands are
speeds, which its controller holds (box_push.py, MECANUM_SPEED_*).
"""

import argparse
import dataclasses
import json
import math
import multiprocessing
import time
from pathlib import Path

import numpy as np

import box_push_mecanum_teacher
import box_push_teacher
from box_push import (
    PRIVILEGED_INPUTS,
    BoxPushSettings,
    make_environment,
    privileged_input_slice,
)

MODES = ("stop", "reverse", "approach", "push")
# The scripted teacher for each vehicle (BoxPushSettings.vehicle).
TEACHERS = {"car": box_push_teacher, "mecanum": box_push_mecanum_teacher}
# Episode seeds, kept clear of validation (1,000,000+), the evaluation random
# starts (3,000,000+) and the pilot's test starts (10,000,000+).
COLLECTION_SEED_BASE = 60_000_000
CHECK_SEED_BASE = 40_000_000


def collection_seed(seed, iteration, episode):
    return COLLECTION_SEED_BASE + seed * 100_000 + iteration * 1_000 + episode


def check_seed(seed, episode):
    return CHECK_SEED_BASE + seed * 10_000 + episode


def teaching_settings(critic_inputs=False, vehicle="car", **overrides):
    """The environment the student is taught in: evaluation rules, the time
    feature hidden (as --hide-time-left trains), critic-only values only
    with `critic_inputs`, and any other BoxPushSettings fields given."""
    return BoxPushSettings(
        stage="randomized",
        observe_time_left=False,
        target_overshoot_penalty=0.0,
        privileged_critic_inputs=critic_inputs,
        vehicle=vehicle,
        **overrides,
    )


# --- Worker side: numpy and MuJoCo only, so workers stay small. ---

_worker = {}


def _start_worker(settings, student):
    _worker["env"] = make_environment(settings)
    _worker["student"] = student


def student_action(student, observation):
    """The student's deterministic command, as model.predict computes it."""
    x = (np.asarray(observation, dtype=np.float64) - student["mean"]) / student["std"]
    if student["hidden"] is not None:
        x[student["hidden"][0]:student["hidden"][1]] = 0.0
    for weight, bias in student["layers"]:
        x = np.maximum(weight @ x + bias, 0.0)
    weight, bias = student["output"]
    return np.clip(weight @ x + bias, -1.0, 1.0)


def run_episode(task):
    """One episode: the teacher drives if there is no student, else the
    student; the teacher's command is recorded at every `stride`-th step."""
    seed, noise_std, stride = task
    env = _worker["env"]
    student = _worker["student"]
    rng = np.random.default_rng((seed, 1))
    observation, info = env.reset(seed=seed)
    start = info["start_pose"]
    teacher = TEACHERS[env.unwrapped.settings.vehicle]
    action_size = env.action_space.shape[0]
    observations, labels, modes = [], [], []
    throttle_agree = 0
    absolute_error = np.zeros(action_size)
    steps = 0
    while True:
        mode, label = teacher.teacher_mode_and_action(env)
        if steps % stride == 0:
            observations.append(np.asarray(observation, dtype=np.float32))
            labels.append(label)
            modes.append(MODES.index(mode))
        if student is None:
            action = label.astype(np.float64)
        else:
            action = student_action(student, observation)
            absolute_error += np.abs(action - label)
            # Same direction: both reverse, both drive forward, or both
            # (nearly) stopped.
            throttle_agree += int(
                np.sign(np.round(action[0] / 0.05)) == np.sign(np.round(label[0] / 0.05))
            )
        if noise_std > 0:
            action = action + rng.normal(0.0, noise_std, size=action_size)
        observation, _, terminated, truncated, info = env.step(
            np.clip(action, -1.0, 1.0).astype(np.float32)
        )
        steps += 1
        if terminated or truncated:
            break
    return {
        "seed": seed,
        "noise_std": noise_std,
        "start": start,
        "success": bool(info["success"]),
        "time": float(info["time"]),
        "steps": steps,
        "box": (float(info["box_x"]), float(info["box_y"])),
        "observations": np.array(observations, dtype=np.float32),
        "labels": np.array(labels, dtype=np.float32),
        "modes": np.array(modes, dtype=np.int8),
        "throttle_agree": throttle_agree,
        "absolute_error": absolute_error,
    }


def collect(workers, settings, student, tasks):
    context = multiprocessing.get_context("spawn")
    with context.Pool(
        workers, initializer=_start_worker, initargs=(settings, student)
    ) as pool:
        return pool.map(run_episode, tasks, chunksize=2)


# --- Main process side: torch. ---


def student_weights(policy):
    """The actor's layers as numpy arrays, for student_action in workers."""
    from torch import nn

    layers = list(policy.mlp_extractor.policy_net)
    if not all(isinstance(layer, (nn.Linear, nn.ReLU)) for layer in layers):
        raise ValueError("student_action supports Linear + ReLU actors only.")
    extractor = policy.pi_features_extractor

    def as_numpy(tensor):
        return tensor.detach().cpu().numpy().astype(np.float64)

    return {
        "mean": as_numpy(extractor.input_mean),
        "std": as_numpy(extractor.input_std),
        "hidden": extractor.hidden,
        "layers": [
            (as_numpy(layer.weight), as_numpy(layer.bias))
            for layer in layers
            if isinstance(layer, nn.Linear)
        ],
        "output": (as_numpy(policy.action_net.weight), as_numpy(policy.action_net.bias)),
    }


def train_student(policy, observations, labels, steps, batch_size, learning_rate,
                  action_weights, generator, loss_name="l1"):
    """Fit the actor's mean command to the teacher's labels.

    "l1" (absolute error) fits the median label, "mse" the mean. Where the
    student can't tell which side of a teacher's switch it is on (push at
    +0.24 or back off at -0.30, 3 cm off centre), the mean is a weak push
    that moves nothing, so the car stays put for good; the median picks the
    likelier of the two (pilot, first teaching run).
    """
    import torch as th

    parameters = list(policy.mlp_extractor.policy_net.parameters()) + list(
        policy.action_net.parameters()
    )
    optimizer = th.optim.Adam(parameters, lr=learning_rate)
    observations = th.as_tensor(observations)
    labels = th.as_tensor(labels)
    weights = th.as_tensor(action_weights, dtype=th.float32)
    losses = []
    policy.train()
    for _ in range(steps):
        index = th.randint(len(observations), (batch_size,), generator=generator)
        features = policy.pi_features_extractor(observations[index])
        mean = policy.action_net(policy.mlp_extractor.forward_actor(features))
        error = mean - labels[index]
        error = error.abs() if loss_name == "l1" else error**2
        loss = (error * weights).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    policy.eval()
    return float(np.mean(losses[-max(1, steps // 10):]))


def summarise(results, students_drove):
    def rate(group):
        return sum(r["success"] for r in group) / len(group) if group else None

    quiet = [r for r in results if r["noise_std"] == 0]
    noisy = [r for r in results if r["noise_std"] > 0]
    times = [r["time"] for r in quiet if r["success"]]
    modes = np.concatenate([r["modes"] for r in results])
    summary = {
        "episodes": len(results),
        "success_noise_free": rate(quiet),
        "success_with_noise": rate(noisy),
        "median_success_time_s": float(np.median(times)) if times else None,
        "label_shares": {
            mode: float(np.mean(modes == index)) for index, mode in enumerate(MODES)
        },
    }
    if students_drove:
        steps = sum(r["steps"] for r in results)
        summary["throttle_direction_agreement"] = (
            sum(r["throttle_agree"] for r in results) / steps
        )
        summary["mean_absolute_error"] = [
            float(value)
            for value in sum(r["absolute_error"] for r in results) / steps
        ]
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Teach a policy the scripted teacher's driving (DAgger)."
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        help="Model path (default models/box_push_teach_seed_<seed>.zip).",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path(__file__).with_name("runs") / "box_push_teach",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=8,
        help="Rounds the student drives, after the round the teacher drives.",
    )
    parser.add_argument("--teacher-episodes", type=int, default=400)
    parser.add_argument("--episodes", type=int, default=240)
    parser.add_argument(
        "--collect-noise",
        type=float,
        default=0.05,
        help="Action noise in every second episode (the rest have none).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=2,
        help="Record every N-th step (neighbouring steps are nearly the same).",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--train-steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--lr-decay",
        type=float,
        default=0.75,
        help="Each round's learning rate is the previous one's times this.",
    )
    parser.add_argument("--min-learning-rate", type=float, default=1e-4)
    parser.add_argument(
        "--loss",
        choices=("l1", "mse"),
        default="l1",
        help=(
            "l1 fits the median of the teacher's commands, mse their mean. "
            "Near the teacher's switch between pushing and backing off, mse "
            "learned a weak push that left the car stuck at the box."
        ),
    )
    parser.add_argument(
        "--throttle-weight",
        type=float,
        default=4.0,
        help=(
            "Loss weight of throttle errors (the car) or forward errors (the "
            "mecanum robot) relative to the other commands."
        ),
    )
    parser.add_argument(
        "--vehicle",
        choices=("car", "mecanum"),
        default="car",
        help="car: the steered car; mecanum: the real robot (box_push_mecanum.xml).",
    )
    defaults = BoxPushSettings()
    hardware = parser.add_argument_group(
        "hardware and sensors",
        "Vary what the student drives and sees (BoxPushSettings fields of the "
        "same name); the teacher labels from the true state.",
    )
    hardware.add_argument(
        "--wheel-control",
        choices=("voltage", "speed"),
        default=defaults.wheel_control,
        help="mecanum: voltage = plain TT motors; speed = encoder motors holding set speeds.",
    )
    hardware.add_argument(
        "--encoder-counts", type=float, default=defaults.encoder_counts_per_rev,
        help="Encoder counts per wheel revolution (--wheel-control speed).",
    )
    hardware.add_argument("--motor-spread", type=float, default=defaults.motor_spread)
    hardware.add_argument(
        "--motor-friction-spread", type=float, default=defaults.motor_friction_spread
    )
    hardware.add_argument("--bumper-friction", type=float, default=defaults.bumper_friction)
    hardware.add_argument(
        "--lidar-scan-rate", type=float, default=defaults.lidar_scan_rate_hz,
        help="Hz; 0 = every ray new at every step.",
    )
    hardware.add_argument("--lidar-max-range", type=float, default=defaults.lidar_max_range)
    hardware.add_argument("--lidar-noise", type=float, default=defaults.lidar_noise_std)
    hardware.add_argument("--pose-noise", type=float, default=defaults.pose_noise_std)
    hardware.add_argument("--heading-noise", type=float, default=defaults.heading_noise_std)
    hardware.add_argument("--speed-noise", type=float, default=defaults.speed_noise_std)
    hardware.add_argument(
        "--turn-rate-noise", type=float, default=defaults.turn_rate_noise_std
    )
    parser.add_argument(
        "--action-std",
        type=float,
        default=0.05,
        help="Action noise the saved policy starts PPO with.",
    )
    parser.add_argument(
        "--check-episodes",
        type=int,
        default=300,
        help="Noise-free episodes the final student drives on its own seeds.",
    )
    parser.add_argument(
        "--critic-inputs",
        action="store_true",
        help=(
            "Add the critic-only values to the observation (the actor ignores "
            "them), for PPO fine-tuning with --privileged-critic. Off: the "
            "student reads the same 42 inputs as the PPO-trained cars."
        ),
    )
    parser.add_argument("--torch-threads", type=int, default=4)
    args = parser.parse_args()
    if args.output is None:
        args.output = Path(__file__).with_name("models") / (
            f"box_push_teach_seed_{args.seed}.zip"
        )
    if min(args.teacher_episodes, args.episodes) <= 0 or args.episodes > 1000:
        parser.error("Episodes per round must be between 1 and 1000.")
    if args.teacher_episodes > 1000 or args.iterations < 0:
        parser.error("--teacher-episodes at most 1000; --iterations non-negative.")

    import torch as th
    from stable_baselines3 import PPO

    from box_push_policy import PrivilegedCriticPolicy

    th.set_num_threads(args.torch_threads)
    th.manual_seed(args.seed)
    generator = th.Generator().manual_seed(args.seed)
    try:
        settings = teaching_settings(
            args.critic_inputs,
            args.vehicle,
            wheel_control=args.wheel_control,
            encoder_counts_per_rev=args.encoder_counts,
            motor_spread=args.motor_spread,
            motor_friction_spread=args.motor_friction_spread,
            bumper_friction=args.bumper_friction,
            lidar_scan_rate_hz=args.lidar_scan_rate,
            lidar_max_range=args.lidar_max_range,
            lidar_noise_std=args.lidar_noise,
            pose_noise_std=args.pose_noise,
            heading_noise_std=args.heading_noise,
            speed_noise_std=args.speed_noise,
            turn_rate_noise_std=args.turn_rate_noise,
        )
    except ValueError as error:
        parser.error(str(error))
    teacher = TEACHERS[args.vehicle]
    run_dir = args.log_dir / f"seed_{args.seed}"
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    policy_kwargs = {
        "net_arch": {"pi": [256, 256], "vf": [256, 256]},
        "activation_fn": th.nn.ReLU,
        "log_std_init": math.log(args.action_std),
        "privileged_inputs": privileged_input_slice(settings),
    }
    env = make_environment(settings)
    # Same PPO settings as train_box_push.py, which keeps them on resume.
    model = PPO(
        PrivilegedCriticPolicy,
        env,
        learning_rate=1e-4,
        n_steps=1024,
        batch_size=256,
        gamma=0.999,
        gae_lambda=0.95,
        n_epochs=10,
        clip_range=0.2,
        ent_coef=0.005,
        vf_coef=0.5,
        max_grad_norm=0.5,
        seed=args.seed,
        device="cpu",
        policy_kwargs=policy_kwargs,
    )
    action_weights = np.ones(env.action_space.shape[0], dtype=np.float32)
    action_weights[0] = args.throttle_weight
    env.close()
    lidar = slice(7, 7 + settings.lidar_num_rays)
    log_path = run_dir / "teach_log.json"
    rounds = []
    observations = labels = None
    student = None
    started = time.time()
    for iteration in range(args.iterations + 1):
        round_started = time.time()
        count = args.teacher_episodes if iteration == 0 else args.episodes
        tasks = [
            (
                collection_seed(args.seed, iteration, episode),
                args.collect_noise if episode % 2 else 0.0,
                args.stride,
            )
            for episode in range(count)
        ]
        results = collect(args.workers, settings, student, tasks)
        new_observations = np.concatenate([r["observations"] for r in results])
        new_labels = np.concatenate([r["labels"] for r in results])
        if iteration == 0:
            # Fixed input scale from the teacher's states; the LiDAR rays
            # share one scale, so rays that rarely see the box stay modest.
            mean = new_observations.mean(axis=0)
            std = new_observations.std(axis=0)
            mean[lidar] = new_observations[:, lidar].mean()
            std[lidar] = new_observations[:, lidar].std()
            model.policy.set_input_scaling(mean, std)
            observations, labels = new_observations, new_labels
        else:
            observations = np.concatenate((observations, new_observations))
            labels = np.concatenate((labels, new_labels))
        summary = summarise(results, students_drove=iteration > 0)
        summary["env_steps"] = int(sum(r["steps"] for r in results))
        collect_seconds = time.time() - round_started
        learning_rate = max(
            args.learning_rate * args.lr_decay**iteration, args.min_learning_rate
        )
        loss = train_student(
            model.policy,
            observations,
            labels,
            args.train_steps,
            args.batch_size,
            learning_rate,
            action_weights,
            generator,
            args.loss,
        )
        student = student_weights(model.policy)
        checkpoint = run_dir / "checkpoints" / f"{args.output.stem}_round_{iteration}.zip"
        model.save(str(checkpoint))
        summary.update(
            {
                "round": iteration,
                "driver": "teacher" if iteration == 0 else "student",
                "new_samples": int(len(new_labels)),
                "samples": int(len(labels)),
                "learning_rate": learning_rate,
                "train_loss": loss,
                "collect_seconds": round(collect_seconds, 1),
                "train_seconds": round(time.time() - round_started - collect_seconds, 1),
                "checkpoint": str(checkpoint),
            }
        )
        rounds.append(summary)
        with log_path.open("w", encoding="utf-8") as log_file:
            json.dump(rounds, log_file, indent=2)
        shares = ", ".join(
            f"{mode} {share:.0%}" for mode, share in summary["label_shares"].items()
        )
        agreement = (
            f", throttle direction agrees {summary['throttle_direction_agreement']:.1%}"
            if iteration
            else ""
        )
        print(
            f"Round {iteration} ({summary['driver']} drove): success "
            f"{summary['success_noise_free']:.1%} without noise, "
            f"{summary['success_with_noise']:.1%} with; labels {shares}"
            f"{agreement}; {summary['new_samples']} new samples, "
            f"{summary['samples']} in all; loss {loss:.5f} at lr {learning_rate:.1e}; "
            f"{summary['collect_seconds']:.0f} s driving, "
            f"{summary['train_seconds']:.0f} s training",
            flush=True,
        )

    check = collect(
        args.workers,
        settings,
        student,
        [(check_seed(args.seed, episode), 0.0, 10**9) for episode in range(args.check_episodes)],
    )
    check_success = sum(r["success"] for r in check) / len(check)
    check_times = [r["time"] for r in check if r["success"]]
    print(
        f"Final student on {len(check)} new starts without noise: "
        f"{check_success:.1%} success"
        + (f", median {np.median(check_times):.2f} s" if check_times else ""),
        flush=True,
    )
    model.save(str(args.output))
    config_path = args.output.with_name(f"{args.output.stem}_config.json")
    with config_path.open("w", encoding="utf-8") as config_file:
        json.dump(
            {
                "seed": args.seed,
                "method": f"DAgger from {teacher.__name__}.py (reward analysis "
                "doc, 'Toward 100% with no delay')",
                "arguments": {
                    key: (str(value) if isinstance(value, Path) else value)
                    for key, value in vars(args).items()
                },
                "teacher": {
                    name: getattr(teacher, name)
                    for name in dir(teacher)
                    if name.isupper()
                    and isinstance(getattr(teacher, name), (int, float))
                },
                "policy": "box_push_policy.PrivilegedCriticPolicy",
                "policy_kwargs": dict(
                    policy_kwargs, activation_fn=policy_kwargs["activation_fn"].__name__
                ),
                "privileged_inputs": (
                    list(PRIVILEGED_INPUTS) if args.critic_inputs else None
                ),
                # Simulation steps driven while teaching (all rounds), not
                # counting the final check.
                "teaching_env_steps": int(sum(r["env_steps"] for r in rounds)),
                "collection_seed_base": COLLECTION_SEED_BASE,
                "check_seed_base": CHECK_SEED_BASE,
                "rounds": rounds,
                "check_episodes": len(check),
                "check_success_rate": check_success,
                "check_median_success_time_s": (
                    float(np.median(check_times)) if check_times else None
                ),
                "check_misses": [
                    {"seed": r["seed"], "start": r["start"], "box": r["box"]}
                    for r in check
                    if not r["success"]
                ],
                "minutes": round((time.time() - started) / 60, 1),
                "settings": dataclasses.asdict(settings),
            },
            config_file,
            indent=2,
        )
        config_file.write("\n")
    print(f"Saved student -> {args.output}")
    print(f"Saved teaching config -> {config_path}")


if __name__ == "__main__":
    main()
