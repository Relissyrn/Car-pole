import argparse
import csv
import dataclasses
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from box_push import (
    CAR_GEOMETRY,
    GEOMETRIES,
    BoxPushSettings,
    car_x_behind_box,
    make_environment,
)

DEFAULTS = BoxPushSettings()


# Real-size car (box_push.xml): the box starts 350 mm before the target and
# the car is offset sideways by up to 44 mm, behind the box (training samples
# up to 55 mm). These are the earlier grid (1.6 m, +/-0.2 m for a 0.82 m car)
# scaled by 0.22. Results from before 2026-12-06 are not comparable: the car,
# box, arena and grid all changed.
EVAL_BOX_DISTANCE = 0.35
CAR_Y_VALUES = (-0.044, -0.022, 0.0, 0.022, 0.044)
CAR_YAW_VALUES = (-0.25, -0.08, 0.08, 0.25)


def fixed_evaluation_starts(target_x, target_y, geometry=CAR_GEOMETRY):
    """The 20 fixed starts, the vehicle (`geometry`) just behind the box."""
    box_x = target_x - EVAL_BOX_DISTANCE
    return tuple(
        {
            "car_x": car_x_behind_box(box_x, car_yaw, 0.0, geometry),
            "car_y": target_y + car_y,
            "car_yaw": car_yaw,
            "box_x": box_x,
            "box_y": target_y,
            "box_yaw": 0.0,
        }
        for car_yaw in CAR_YAW_VALUES
        for car_y in CAR_Y_VALUES
    )


# Reset seeds for --random-starts: away from the training (small) and
# validation (1,000,000) seeds, and the same for every model.
RANDOM_START_SEED_BASE = 3_000_000


def random_training_starts(settings, count, seed_base=RANDOM_START_SEED_BASE):
    """Sample `count` start poses from the randomized training range."""
    env = make_environment(settings)
    try:
        return tuple(
            env.reset(seed=seed_base + index)[1]["start_pose"]
            for index in range(count)
        )
    finally:
        env.close()


def _spread(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    }


def _heatmap_svg(success_rates):
    cell_width = 110
    cell_height = 72
    left = 105
    top = 64
    width = left + len(CAR_Y_VALUES) * cell_width + 16
    height = top + len(CAR_YAW_VALUES) * cell_height + 42
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="12" y="25" font-family="sans-serif" font-size="16">'
        "Success by fixed start (car dy from target)</text>",
    ]
    for column, car_y in enumerate(CAR_Y_VALUES):
        x = left + column * cell_width
        elements.append(
            f'<text x="{x + cell_width / 2}" y="50" text-anchor="middle" '
            f'font-family="sans-serif" font-size="12">dy={1000 * car_y:+.0f}mm</text>'
        )
    for row, car_yaw in enumerate(CAR_YAW_VALUES):
        y = top + row * cell_height
        elements.append(
            f'<text x="{left - 10}" y="{y + cell_height / 2 + 4}" text-anchor="end" '
            f'font-family="sans-serif" font-size="12">yaw={car_yaw:+.2f}</text>'
        )
        for column in range(len(CAR_Y_VALUES)):
            rate = success_rates[row][column]
            red = int(210 * (1.0 - rate) + 35 * rate)
            green = int(55 * (1.0 - rate) + 155 * rate)
            blue = int(55 * (1.0 - rate) + 70 * rate)
            x = left + column * cell_width
            elements.extend(
                (
                    f'<rect x="{x}" y="{y}" width="{cell_width}" height="{cell_height}" '
                    f'fill="rgb({red},{green},{blue})" stroke="#ffffff"/>',
                    f'<text x="{x + cell_width / 2}" y="{y + 31}" text-anchor="middle" '
                    f'font-family="sans-serif" font-size="17">{rate:.0%}</text>',
                )
            )
    elements.append("</svg>")
    return "\n".join(elements) + "\n"


def settings_overrides(items):
    """BoxPushSettings fields from --set FIELD=VALUE items (JSON values)."""
    fields = {field.name: field for field in dataclasses.fields(BoxPushSettings)}
    overrides = {}
    for item in items or ():
        name, separator, text = item.partition("=")
        name = name.strip().replace("-", "_")
        if not separator or name not in fields:
            raise ValueError(f"--set needs FIELD=VALUE with a BoxPushSettings field: {item!r}")
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            value = text
        overrides[name] = value
    return overrides


def taught_settings(model_path):
    """The BoxPushSettings a student was taught with, from the _config.json
    teach_box_push.py saves next to it (fields this code no longer has are
    skipped)."""
    model_path = Path(model_path)
    config = model_path.with_name(model_path.stem + "_config.json")
    taught = json.loads(config.read_text(encoding="utf-8"))["settings"]
    fields = {field.name for field in dataclasses.fields(BoxPushSettings)}
    return BoxPushSettings(**{k: v for k, v in taught.items() if k in fields})


def evaluate_model(
    model_path, seed, settings, latency_steps, noise_std, evaluation_starts,
    action_history_steps=0,
):
    model = PPO.load(str(model_path), device="cpu")
    env = make_environment(
        settings,
        latency_steps=latency_steps,
        action_noise_std=noise_std,
        noise_seed=seed,
        action_history_steps=action_history_steps,
    )
    episodes = []
    try:
        for start_id, start_pose in enumerate(evaluation_starts):
            observation, _ = env.reset(
                seed=seed * 1000 + start_id,
                options={"start_pose": start_pose},
            )
            total_reward = 0.0
            while True:
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                if terminated or truncated:
                    episodes.append(
                        {
                            "seed": seed,
                            "model": str(model_path),
                            "start_id": start_id,
                            "start_pose": start_pose,
                            "success": bool(info["success"]),
                            "reason": info["termination_reason"],
                            "time_s": float(info["time"]),
                            "episode_return": float(total_reward),
                            "box_target_distance": float(
                                info["box_target_distance"]
                            ),
                            "box_x": float(info["box_x"]),
                            "box_y": float(info["box_y"]),
                        }
                    )
                    break
    finally:
        env.close()

    success_times = [episode["time_s"] for episode in episodes if episode["success"]]
    return {
        "seed": seed,
        "model": str(model_path),
        "success_rate": sum(episode["success"] for episode in episodes) / len(episodes),
        "mean_success_time_s": (
            float(np.mean(success_times)) if success_times else None
        ),
        "mean_episode_return": float(
            np.mean([episode["episode_return"] for episode in episodes])
        ),
        "episodes": episodes,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate >=5 trained seeds on identical, fixed start poses."
    )
    parser.add_argument(
        "--models",
        type=Path,
        nargs="+",
        required=True,
        help="At least five independently trained policy files.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="Training seeds in model order; defaults to 0..N-1.",
    )
    parser.add_argument(
        "--variant",
        choices=("nominal", "latency", "noise", "mismatch"),
        required=True,
    )
    parser.add_argument("--latency-steps", type=int, default=0)
    parser.add_argument(
        "--action-history",
        type=int,
        default=0,
        help="For models trained with --action-history: the same number of steps.",
    )
    parser.add_argument("--noise-std", type=float, default=0.0)
    parser.add_argument("--box-mass-scale", type=float, default=DEFAULTS.box_mass_scale)
    parser.add_argument("--friction-scale", type=float, default=DEFAULTS.friction_scale)
    parser.add_argument("--box-floor-friction", type=float, default=DEFAULTS.box_floor_friction)
    parser.add_argument("--max-box-speed", type=float, default=DEFAULTS.max_box_speed)
    parser.add_argument("--car-speed-limit", type=float, default=DEFAULTS.car_speed_limit)
    parser.add_argument("--car-speed-penalty-per-second", type=float, default=DEFAULTS.car_speed_penalty_per_second)
    parser.add_argument(
        "--hide-time-left",
        action="store_true",
        help="For models trained with --hide-time-left: hold the time-left feature at 0.",
    )
    parser.add_argument(
        "--privileged-critic",
        action="store_true",
        help=(
            "For models trained with --privileged-critic (teach_box_push.py): "
            "add the critic-only values the model's observation carries."
        ),
    )
    parser.add_argument(
        "--throttle-limit",
        type=float,
        default=DEFAULTS.throttle_limit,
        help="For models trained with --throttle-limit: clip the throttle to the same value.",
    )
    parser.add_argument("--target-overshoot-penalty", type=float, default=DEFAULTS.target_overshoot_penalty)
    parser.add_argument("--uncontrolled-box-penalty", type=float, default=DEFAULTS.uncontrolled_box_penalty)
    parser.add_argument("--success-max-box-speed", type=float, default=DEFAULTS.success_max_box_speed)
    parser.add_argument("--lidar-num-rays", type=int, default=DEFAULTS.lidar_num_rays)
    parser.add_argument("--lidar-max-range", type=float, default=DEFAULTS.lidar_max_range)
    parser.add_argument("--lidar-noise-std", type=float, default=DEFAULTS.lidar_noise_std)
    parser.add_argument(
        "--camera",
        action="store_true",
        help="Add the car's forward RGB camera to the observation.",
    )
    parser.add_argument("--camera-width", type=int, default=DEFAULTS.camera_width)
    parser.add_argument("--camera-height", type=int, default=DEFAULTS.camera_height)
    parser.add_argument("--box-progress-reward-scale", type=float, default=DEFAULTS.box_progress_reward_scale)
    parser.add_argument("--target-x", type=float, default=DEFAULTS.target_x)
    parser.add_argument("--target-y", type=float, default=DEFAULTS.target_y)
    parser.add_argument("--success-radius", type=float, default=DEFAULTS.success_radius)
    parser.add_argument("--success-hold-steps", type=int, default=DEFAULTS.success_hold_steps)
    parser.add_argument("--max-steps", type=int, default=DEFAULTS.max_steps)
    parser.add_argument("--frame-skip", type=int, default=DEFAULTS.frame_skip)
    parser.add_argument(
        "--random-starts",
        type=int,
        default=0,
        help=(
            "Evaluate on this many random starts from the training range (the "
            "same starts for every model) instead of the fixed 20-start grid."
        ),
    )
    parser.add_argument(
        "--random-start-seed-base",
        type=int,
        default=RANDOM_START_SEED_BASE,
        help=(
            "First reset seed of the --random-starts set. The default set "
            "has been used to compare models; another base (e.g. 6000000) "
            "gives starts no earlier test has seen."
        ),
    )
    parser.add_argument(
        "--vehicle",
        choices=("car", "mecanum"),
        default="car",
        help="car: the steered car; mecanum: the real robot (box_push_mecanum.xml).",
    )
    parser.add_argument(
        "--set",
        action="append",
        metavar="FIELD=VALUE",
        help=(
            "Any other BoxPushSettings field, e.g. --set lidar_scan_rate_hz=10 "
            "--set motor_spread=0.15 (repeatable; values are JSON)."
        ),
    )
    parser.add_argument("--tuning-runs", type=int, required=True)
    parser.add_argument("--tuning-timesteps", type=int, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("box_push_evaluation.json"),
    )
    args = parser.parse_args()

    if len(args.models) < 5:
        parser.error("Provide at least five independently trained models.")
    seeds = args.seeds if args.seeds is not None else list(range(len(args.models)))
    if len(seeds) != len(args.models) or len(set(seeds)) != len(seeds):
        parser.error("--seeds must contain one unique seed per model.")
    if any(seed < 0 or seed > 2**32 - 1 for seed in seeds):
        parser.error("Seeds must be between 0 and 2^32 - 1.")
    if args.tuning_runs <= 0 or args.tuning_timesteps <= 0:
        parser.error("--tuning-runs and --tuning-timesteps must be positive.")
    if args.random_starts < 0:
        parser.error("--random-starts must be non-negative.")
    if args.latency_steps < 0 or args.noise_std < 0:
        parser.error("Latency and noise settings must be non-negative.")
    if args.action_history < 0:
        parser.error("--action-history must be 0 (off) or positive.")
    if args.action_history and args.camera:
        parser.error("--action-history supports vector observations only, not --camera.")
    if args.random_start_seed_base < 0:
        parser.error("--random-start-seed-base must be non-negative.")
    if not np.isfinite(args.noise_std):
        parser.error("--noise-std must be finite.")
    if not np.all(np.isfinite((args.target_x, args.target_y))):
        parser.error("Target coordinates must be finite.")
    if args.variant == "latency" and args.latency_steps == 0:
        parser.error("The latency variant requires --latency-steps > 0.")
    if args.variant == "noise" and args.noise_std == 0:
        parser.error("The noise variant requires --noise-std > 0.")
    if args.variant == "mismatch" and (
        args.box_mass_scale == 1.0
        and args.friction_scale == 1.0
        and np.isclose(
            args.box_floor_friction, BoxPushSettings().box_floor_friction
        )
    ):
        parser.error("Mismatch evaluation needs non-nominal mass or friction settings.")
    missing = [str(path) for path in args.models if not path.is_file()]
    if missing:
        parser.error(f"Model file(s) not found: {', '.join(missing)}")

    try:
        settings = BoxPushSettings(
            stage="randomized",
            target_x=args.target_x,
            target_y=args.target_y,
            success_radius=args.success_radius,
            success_hold_steps=args.success_hold_steps,
            max_steps=args.max_steps,
            frame_skip=args.frame_skip,
            max_box_speed=args.max_box_speed,
            box_mass_scale=args.box_mass_scale,
            friction_scale=args.friction_scale,
            box_floor_friction=args.box_floor_friction,
            car_speed_limit=args.car_speed_limit,
            car_speed_penalty_per_second=args.car_speed_penalty_per_second,
            target_overshoot_penalty=args.target_overshoot_penalty,
            uncontrolled_box_penalty=args.uncontrolled_box_penalty,
            success_max_box_speed=args.success_max_box_speed,
            lidar_num_rays=args.lidar_num_rays,
            lidar_max_range=args.lidar_max_range,
            lidar_noise_std=args.lidar_noise_std,
            camera=args.camera,
            camera_width=args.camera_width,
            camera_height=args.camera_height,
            box_progress_reward_scale=args.box_progress_reward_scale,
            observe_time_left=not args.hide_time_left,
            throttle_limit=args.throttle_limit,
            privileged_critic_inputs=args.privileged_critic,
            vehicle=args.vehicle,
        )
        overrides = settings_overrides(args.set)
        settings = dataclasses.replace(settings, **overrides)
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    evaluation_starts = (
        random_training_starts(
            settings, args.random_starts, args.random_start_seed_base
        )
        if args.random_starts
        else fixed_evaluation_starts(
            settings.target_x, settings.target_y, GEOMETRIES[settings.vehicle]
        )
    )
    seed_reports = [
        evaluate_model(
            model_path,
            seed,
            settings,
            args.latency_steps,
            args.noise_std,
            evaluation_starts,
            args.action_history,
        )
        for model_path, seed in zip(args.models, seeds)
    ]
    all_episodes = [
        episode
        for seed_report in seed_reports
        for episode in seed_report["episodes"]
    ]
    start_rates = []
    for start_id in range(len(evaluation_starts)):
        episodes = [item for item in all_episodes if item["start_id"] == start_id]
        start_rates.append(
            sum(item["success"] for item in episodes) / len(episodes)
        )
    # The heat map lays the fixed grid out by car yaw and offset; random
    # starts have no grid.
    success_rate_grid = None if args.random_starts else [
        start_rates[row * len(CAR_Y_VALUES) : (row + 1) * len(CAR_Y_VALUES)]
        for row in range(len(CAR_YAW_VALUES))
    ]

    successful_times = [
        seed_report["mean_success_time_s"]
        for seed_report in seed_reports
        if seed_report["mean_success_time_s"] is not None
    ]
    report = {
        "variant": args.variant,
        "settings": {
            "latency_steps": args.latency_steps,
            "action_history_steps": args.action_history,
            "action_noise_std": args.noise_std,
            "box_mass_scale": args.box_mass_scale,
            "friction_scale": args.friction_scale,
            "box_floor_friction": args.box_floor_friction,
            "car_speed_limit": args.car_speed_limit,
            "car_speed_penalty_per_second": (
                args.car_speed_penalty_per_second
            ),
            "target_overshoot_penalty": args.target_overshoot_penalty,
            "hide_time_left": args.hide_time_left,
            "privileged_critic": args.privileged_critic,
            "throttle_limit": args.throttle_limit,
            "uncontrolled_box_penalty": args.uncontrolled_box_penalty,
            "success_max_box_speed": args.success_max_box_speed,
            "lidar_num_rays": args.lidar_num_rays,
            "lidar_max_range": args.lidar_max_range,
            "lidar_noise_std": args.lidar_noise_std,
            "camera": args.camera,
            "camera_width": args.camera_width,
            "camera_height": args.camera_height,
            "box_progress_reward_scale": settings.box_progress_reward_scale,
            "stage": settings.stage,
            "target": [settings.target_x, settings.target_y],
            "success_radius": settings.success_radius,
            "success_hold_steps": settings.success_hold_steps,
            "max_steps": settings.max_steps,
            "max_box_speed": settings.max_box_speed,
            "frame_skip": settings.frame_skip,
            "vehicle": settings.vehicle,
            "overrides": overrides,
            # Every environment setting as used (the fields above come
            # from the command line, before --set).
            "environment": dataclasses.asdict(settings),
        },
        "tuning_effort": {
            "runs_per_variant": args.tuning_runs,
            "timesteps_per_run": args.tuning_timesteps,
            "must_match_for_all_variants": True,
        },
        "evaluation": {
            "start_set": (
                "random_training_range" if args.random_starts else "fixed_grid"
            ),
            "random_start_seed_base": (
                args.random_start_seed_base if args.random_starts else None
            ),
            "start_count": len(evaluation_starts),
            "identical_fixed_starts_for_every_seed_and_variant": True,
            "deterministic_policy": True,
            "seed_count": len(seed_reports),
        },
        "summary_across_seeds": {
            "success_rate": _spread(
                [item["success_rate"] for item in seed_reports]
            ),
            "mean_episode_return": _spread(
                [item["mean_episode_return"] for item in seed_reports]
            ),
            "mean_success_time_s": (
                _spread(successful_times) if successful_times else None
            ),
        },
        "per_seed": [
            {
                key: value
                for key, value in seed_report.items()
                if key != "episodes"
            }
            for seed_report in seed_reports
        ],
        "failures": [item for item in all_episodes if not item["success"]],
        "episode_results": all_episodes,
        "heatmap": None if success_rate_grid is None else {
            "columns_car_y_offset_m": list(CAR_Y_VALUES),
            "rows_car_yaw_rad": list(CAR_YAW_VALUES),
            "success_rate": success_rate_grid,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output_file:
        json.dump(report, output_file, indent=2)
        output_file.write("\n")

    csv_path = args.output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=(
                "seed", "model", "start_id", "success", "reason",
                "time_s", "episode_return", "box_target_distance",
                "box_x", "box_y", "start_pose",
            ),
        )
        writer.writeheader()
        for episode in all_episodes:
            row = episode.copy()
            row["start_pose"] = json.dumps(row["start_pose"], sort_keys=True)
            writer.writerow(row)

    print(json.dumps(report["summary_across_seeds"], indent=2))
    print(f"Full results, including failures -> {args.output}")
    print(f"Episode table -> {csv_path}")
    if success_rate_grid is not None:
        heatmap_path = args.output.with_suffix(".svg")
        heatmap_path.write_text(_heatmap_svg(success_rate_grid), encoding="utf-8")
        print(f"Start-pose heat map -> {heatmap_path}")


if __name__ == "__main__":
    main()
