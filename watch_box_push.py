import argparse
import time
from dataclasses import replace
from pathlib import Path

import mujoco.viewer
from stable_baselines3 import PPO

from box_push import GEOMETRIES, BoxPushSettings, make_environment
from evaluate_box_push import fixed_evaluation_starts, settings_overrides, taught_settings


DEFAULT_MODEL = (
    Path(__file__).with_name("models") / "box_push_lidar_carton035_seed_0.zip"
)

# --video: seen from the side and 55 degrees above, so the zone shows as a
# square and the car's sideways offset from the box stays visible.
VIDEO_CAMERA = {
    "distance": 1.0,
    "azimuth": 90.0,
    "elevation": -55.0,
    "lookat": (0.42, 0.0, 0.0),
}
VIDEO_FRAME_TIME = 0.04  # s of simulation per frame (25 per second), played in real time
VIDEO_HOLD_TIME = 1.5  # s the last frame stays on screen
VIDEO_CRF = 18  # x264 constant quality, lower is better: about 0.2 MB a video


def print_result(args, result):
    print(
        f"Seed {args.seed}, start {args.start_id}: "
        f"success={result['success']}, "
        f"reason={result['termination_reason']}, "
        f"box=({result['box_x']:.2f}, {result['box_y']:.2f}), "
        f"distance={result['box_target_distance']:.2f} m"
    )


class VideoFile:
    """An MP4 file that takes RGB frames.

    With imageio-ffmpeg installed, x264 encodes H.264 at constant quality
    (VIDEO_CRF): about 0.2 MB for a 7 s episode. Without it, OpenCV writes
    H.264 through Windows Media Foundation where that exists, else MPEG-4,
    at a fixed rate of about 2.5 MB per second of video.
    """

    def __init__(self, path, fps, width, height):
        self.ffmpeg = self.opencv = None
        try:
            import imageio_ffmpeg
        except ImportError:
            imageio_ffmpeg = None
        if imageio_ffmpeg is not None:
            self.ffmpeg = imageio_ffmpeg.write_frames(
                str(path),
                (width, height),
                fps=fps,
                codec="libx264",
                quality=None,
                macro_block_size=2,
                output_params=["-crf", str(VIDEO_CRF), "-movflags", "+faststart"],
            )
            self.ffmpeg.send(None)
            self.encoder = "x264 through imageio-ffmpeg"
            return
        import cv2

        size = (width, height)
        if hasattr(cv2, "CAP_MSMF"):
            writer = cv2.VideoWriter(
                str(path), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), fps, size
            )
            if writer.isOpened():
                self.opencv = writer
                self.encoder = "OpenCV, Media Foundation H.264"
                return
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not writer.isOpened():
            raise RuntimeError(f"OpenCV cannot write a video to {path}.")
        self.opencv = writer
        self.encoder = "OpenCV, MPEG-4"

    def write(self, rgb):
        if self.ffmpeg is not None:
            self.ffmpeg.send(rgb)
        else:
            import cv2

            self.opencv.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def close(self):
        if self.ffmpeg is not None:
            self.ffmpeg.close()
        elif self.opencv is not None:
            self.opencv.release()


def record_video(env, policy, observation, args):
    """Drive one episode offscreen and save it, captioned, as an MP4 file."""
    import cv2

    base = env.unwrapped
    model, data = base.model, base.data
    width, height = args.video_width, args.video_height
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    every = max(1, round(VIDEO_FRAME_TIME / base.control_dt))
    fps = 1.0 / (every * base.control_dt)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance = VIDEO_CAMERA["distance"]
    camera.azimuth = VIDEO_CAMERA["azimuth"]
    camera.elevation = VIDEO_CAMERA["elevation"]
    camera.lookat[:] = VIDEO_CAMERA["lookat"]
    title = f"{args.model.stem}, start {args.start_id}"
    args.video.parent.mkdir(parents=True, exist_ok=True)
    writer = VideoFile(args.video, fps, width, height)
    step = 0
    result = None
    try:
        with mujoco.Renderer(model, height, width) as renderer:

            def frame(status):
                renderer.update_scene(data, camera)
                image = renderer.render()
                for row, text in enumerate((title, status)):
                    position = (16, 38 + 36 * row)
                    for colour, thickness in (((0, 0, 0), 4), ((255, 255, 255), 2)):
                        cv2.putText(
                            image,
                            text,
                            position,
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9,
                            colour,
                            thickness,
                            cv2.LINE_AA,
                        )
                return image

            while True:
                if step % every == 0:
                    writer.write(frame(f"t = {step * base.control_dt:.1f} s"))
                action, _ = policy.predict(observation, deterministic=True)
                observation, _, terminated, truncated, result = env.step(action)
                step += 1
                if terminated or truncated:
                    break
            outcome = (
                "success" if result["success"] else result["termination_reason"]
            )
            last = frame(f"t = {step * base.control_dt:.1f} s, {outcome}")
            for _ in range(round(VIDEO_HOLD_TIME * fps)):
                writer.write(last)
    finally:
        writer.close()
    print_result(args, result)
    print(
        f"Saved {args.video} ({args.video.stat().st_size / 1e6:.2f} MB, "
        f"{writer.encoder}): {step * base.control_dt:.1f} s of simulation, "
        f"{width} x {height} at {fps:g} frames per second."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Watch a trained box-pushing policy in MuJoCo."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--start-id",
        type=int,
        default=2,
        help="Fixed evaluation start index (0-19).",
    )
    parser.add_argument(
        "--camera",
        action="store_true",
        help="Add the car's forward RGB camera to the observation.",
    )
    parser.add_argument(
        "--hide-time-left",
        action="store_true",
        help="For models trained with --hide-time-left.",
    )
    parser.add_argument(
        "--privileged-critic",
        action="store_true",
        help="For models trained with --privileged-critic (teach_box_push.py).",
    )
    parser.add_argument(
        "--throttle-limit",
        type=float,
        default=BoxPushSettings().throttle_limit,
        help="For models trained with --throttle-limit.",
    )
    parser.add_argument(
        "--latency-steps",
        type=int,
        default=0,
        help="Control delay in 10 ms steps, as in evaluation.",
    )
    parser.add_argument(
        "--action-history",
        type=int,
        default=0,
        help="For models trained with --action-history: the same number of steps.",
    )
    parser.add_argument("--camera-width", type=int, default=48)
    parser.add_argument("--camera-height", type=int, default=48)
    parser.add_argument(
        "--video",
        type=Path,
        help="Save the episode to this .mp4 file instead of opening the viewer.",
    )
    parser.add_argument(
        "--as-taught",
        action="store_true",
        help=(
            "Run in the settings a student was taught with (its _config.json), "
            "e.g. the mecanum students' 0.6 m lidar and randomized motors; the "
            "other environment flags are then ignored."
        ),
    )
    parser.add_argument(
        "--set",
        action="append",
        metavar="FIELD=VALUE",
        help="Another BoxPushSettings field (repeatable; JSON values), as in evaluation.",
    )
    parser.add_argument("--video-width", type=int, default=1280)
    parser.add_argument("--video-height", type=int, default=720)
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Policy not found: {args.model}")
    if args.video is not None and args.video.suffix.lower() != ".mp4":
        parser.error("--video must name an .mp4 file.")
    if (
        min(args.video_width, args.video_height) < 16
        or args.video_width % 2
        or args.video_height % 2
    ):
        parser.error("--video-width and --video-height must be even and at least 16.")
    if args.latency_steps < 0 or args.action_history < 0:
        parser.error("--latency-steps and --action-history must be non-negative.")
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("--seed must be between 0 and 2^32 - 1.")
    policy = PPO.load(str(args.model), device="cpu")
    # Three commands: a mecanum robot's student (teach_box_push.py --vehicle
    # mecanum); two: the car's.
    vehicle = "mecanum" if policy.action_space.shape == (3,) else "car"
    starts = fixed_evaluation_starts(
        BoxPushSettings().target_x, BoxPushSettings().target_y, GEOMETRIES[vehicle]
    )
    if not 0 <= args.start_id < len(starts):
        parser.error(f"--start-id must be between 0 and {len(starts) - 1}.")

    try:
        if args.as_taught:
            settings = replace(taught_settings(args.model), **settings_overrides(args.set))
        else:
            settings = BoxPushSettings(
                stage="randomized",
                camera=args.camera,
                camera_width=args.camera_width,
                camera_height=args.camera_height,
                observe_time_left=not args.hide_time_left,
                throttle_limit=args.throttle_limit,
                privileged_critic_inputs=args.privileged_critic,
                vehicle=vehicle,
                **settings_overrides(args.set),
            )
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    env = make_environment(
        settings,
        latency_steps=args.latency_steps,
        action_history_steps=args.action_history,
    )
    observation, _ = env.reset(
        seed=args.seed,
        options={"start_pose": starts[args.start_id]},
    )
    if args.video is not None:
        try:
            record_video(env, policy, observation, args)
        finally:
            env.close()
        return
    result = None
    try:
        with mujoco.viewer.launch_passive(env.unwrapped.model, env.unwrapped.data) as viewer:
            viewer.cam.distance = 1.3
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -25
            viewer.cam.lookat[:] = (0.35, 0.0, 0.0)
            while viewer.is_running():
                action, _ = policy.predict(observation, deterministic=True)
                observation, _, terminated, truncated, result = env.step(action)
                viewer.sync()
                if terminated or truncated:
                    break
                time.sleep(env.unwrapped.control_dt)

            if result is not None:
                print_result(args, result)
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)
    finally:
        env.close()


if __name__ == "__main__":
    main()
