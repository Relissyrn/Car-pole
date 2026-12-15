from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np


XML = Path(__file__).with_name("box_push.xml")
FRAME_SKIP = 5
# 15 s at 0.01 s per control step. A controlled push (about 0.3 m/s) from
# the farthest randomized start (2.25 m) needs about 7 s plus the 0.5 s hold.
MAX_STEPS = 1500
# 0.5 s at the default 0.01 s control step.
SUCCESS_HOLD_STEPS = 50
LIDAR_NUM_RAYS = 32
CAMERA_NAME = "front_cam"
DRIVE_ACTUATORS = (
    "drive_front_left",
    "drive_front_right",
    "drive_rear_left",
    "drive_rear_right",
)
STEER_ACTUATORS = ("steer_left", "steer_right")
# SB3's default image encoder (NatureCNN) needs at least 36x36 pixels.
MIN_CAMERA_SIZE = 36

# Geometry of the real-size car and box (box_push.xml). Lengths scale the
# earlier 0.82 m car by about 0.22 (SCALE); speeds scale the same way, so the
# timing of the task (seconds) is unchanged.
SCALE = 0.22
# Planar footprint used to place the car just touching the box at reset.
# The front bumper reaches 92 mm ahead of the car origin and is 65 mm to each
# side. The front tyres reach 84.6 mm (at full steering lock) and 70 mm to each
# side.
BUMPER_FRONT_EXTENT = 0.092
BUMPER_HALF_WIDTH = 0.065
TYRE_FRONT_EXTENT = 0.085
TYRE_HALF_WIDTH = 0.070
BOX_HALF_SIZE = 0.075
# Car-box centre distance when the bumper touches the box face-on. The leave
# rule (BoxPushSettings.leave_box_distance) measures the gap beyond it, which
# does not depend on which way the car faces.
CONTACT_CENTRE_DISTANCE = BUMPER_FRONT_EXTENT + BOX_HALF_SIZE
# Resting heights of the car origin (axle height plus 0.5 mm) and box centre.
CAR_START_HEIGHT = 0.0335
BOX_START_HEIGHT = 0.05
# LiDAR scan plane above the car origin: 84.5 mm above the ground, below the
# box's 100 mm top.
LIDAR_HEIGHT_ABOVE_ORIGIN = 0.051
# Negative = slight overlap. Starting in contact lets the policy push from rest;
# a positive gap makes the car strike the box, which the stiff contact turns
# into a speed-limit violation and repeated contact loss.
START_GAP = -0.001

# Independent stream id for action noise, so it never shares a sequence with
# the environment's np_random (which drives LiDAR noise and start sampling).
ACTION_NOISE_STREAM = 1

# Critic-only observation values (BoxPushSettings.privileged_critic_inputs),
# in order. Box angles use 4x the yaw: the square box looks the same every
# 90 degrees.
PRIVILEGED_INPUTS = (
    "box_forward_of_car",
    "box_left_of_car",
    "sin_4x_box_yaw_from_car",
    "cos_4x_box_yaw_from_car",
    "box_x_from_target",
    "box_y_from_target",
    "sin_4x_box_yaw",
    "cos_4x_box_yaw",
    "box_velocity_x",
    "box_velocity_y",
    "box_yaw_rate",
    "bumper_contact",
    "box_fits_target_zone",
    "success_hold_fraction",
)


def privileged_input_slice(settings):
    """Index range of the critic-only values in the state observation.

    They follow car state (7), LiDAR and target (2), and precede anything a
    wrapper inserts before the time-left feature (ActionHistory), so the
    range is the same with or without command history.
    """
    if not settings.privileged_critic_inputs:
        return None
    start = 7 + settings.lidar_num_rays + 2
    return (start, start + len(PRIVILEGED_INPUTS))


def car_x_behind_box(box_x, car_yaw, box_yaw):
    """Car x whose front is START_GAP from the box rear (negative overlaps)."""
    cos_yaw, sin_yaw = np.cos(car_yaw), abs(np.sin(car_yaw))
    car_front = max(
        BUMPER_FRONT_EXTENT * cos_yaw + BUMPER_HALF_WIDTH * sin_yaw,
        TYRE_FRONT_EXTENT * cos_yaw + TYRE_HALF_WIDTH * sin_yaw,
    )
    box_rear = BOX_HALF_SIZE * (np.cos(box_yaw) + abs(np.sin(box_yaw)))
    return float(box_x - (car_front + box_rear + START_GAP))


def _action_noise_rng(seed):
    if seed is None:
        return np.random.default_rng()
    return np.random.default_rng([int(seed), ACTION_NOISE_STREAM])


@dataclass(frozen=True)
class BoxPushSettings:
    stage: str = "randomized"
    # Box-centre distance before the target in the easy stage. The box fits in
    # the zone once its centre is within 75 mm of the target, so at 90 mm about
    # 15 mm of pushing succeeds (the same share of the task as 7 cm was for
    # the earlier 0.82 m car), and an untrained policy finds the success reward.
    easy_box_distance: float = 0.09
    # Randomized-stage box-centre distance before the target. Starting as
    # close as the easy stage keeps some starts winnable, so stopping in the
    # zone keeps being rewarded as distances grow toward the far starts.
    randomized_box_distance_min: float = 0.09
    randomized_box_distance_max: float = 0.50
    # Largest sideways offset of the box from the target line in randomized
    # starts.
    randomized_box_lateral_max: float = 0.10
    # Largest sideways offset of the car from the box in randomized starts.
    # The task is pushing from behind: at 55 mm the bumper (half-width 65 mm)
    # still overlaps the box (half-width 75 mm) by 85 mm.
    car_lateral_offset_max: float = 0.055
    # Reward per metre the box moves toward (or away from) the target: 5 per
    # metre for the 0.82 m car, divided by SCALE so a full push is worth the
    # same.
    box_progress_reward_scale: float = 22.7
    # Reward analysis doc, option 6: reward per metre the box's sideways
    # offset from the target (|box y - target y|; the zone is axis-aligned and
    # pushes run along +x) shrinks, charged per metre it grows. It is the
    # change in a potential: growth is always charged, shrinking is credited
    # only for a controlled push, so a whole episode pays at most the start
    # offset times the scale. Straight-line
    # progress pays almost nothing for removing an offset far from the target
    # (0.24 for 80 mm at 300 mm out). 0 turns it off.
    alignment_reward_scale: float = 0.0
    target_x: float = 0.66
    target_y: float = 0.0
    # Half-width of the square target zone: the box (half-width 75 mm) has
    # 75 mm of slack, the same proportion to the box as before.
    success_radius: float = 0.15
    success_hold_steps: int = SUCCESS_HOLD_STEPS
    # The box must be nearly at rest in the zone, not sliding through it.
    success_max_box_speed: float = 0.011
    max_steps: int = MAX_STEPS
    frame_skip: int = FRAME_SKIP
    # Box centre 25 mm above its resting height counts as lifted.
    max_box_height: float = 0.075
    max_box_speed: float = 0.11
    box_floor_friction: float = 0.35
    car_speed_limit: float = 0.22
    car_speed_penalty_per_second: float = 22.7
    # Contact must be absent this long before it counts as lost; shorter gaps
    # are bounces from the stiff car-box contact during normal pushing. Push
    # progress is credited while contact is recent. Losing contact carries no
    # penalty of its own: the push reward already stops, and stopping to let
    # the box settle in the zone (the correct ending) always loses contact.
    lost_bumper_contact_grace_s: float = 0.25
    target_overshoot_penalty: float = 2.0
    # Per control step while the box is lifted or above max_box_speed (5x the
    # step cost): kicking never pays, but one slip does not outweigh a push.
    uncontrolled_box_penalty: float = 0.05
    # Training-only cut (reward analysis doc, option 2): end the episode once
    # the car has stayed more than leave_box_distance from the box (the gap
    # beyond face-on contact) for leave_box_time_s. It ends as a time-limit
    # cut (truncated), which PPO bootstraps like the timeout, so leaving keeps
    # the value of idling: training stops spending steps on a car that has
    # driven off, and the incentive is unchanged. A hard end charged with the
    # remaining step cost would not be neutral: under that bootstrapping the
    # critic values idling at about -10 at any time, so leaving late in an
    # episode would cost less than staying. 0 turns the rule off, as in
    # validation and evaluation.
    leave_box_distance: float = 0.0
    leave_box_time_s: float = 1.0
    # Reward analysis doc, run 21: 0 keeps the cut above. A positive value
    # makes it a hard end (terminated) charged this much instead. The
    # bootstrapped cut is neutral only once the critic has learned what
    # idling is worth; early on it still values the cut state near 0, so
    # leaving after 2 s looked better than staying (Stage 2's seed 1 learned
    # just that and never pushed). 10 matches idling's worth at any time,
    # -0.01 / (1 - 0.999) = -10 at 0.01 per step and gamma 0.999. It is a
    # fixed charge, not the remaining step cost, so leaving late is not
    # cheaper than staying either.
    leave_box_penalty: float = 0.0
    # Reward analysis doc, option 3: the throttle command is clipped to
    # +/-throttle_limit. At a steady 0.25 the box stays under max_box_speed
    # (median top speed 0.105 m/s from the fixed starts) and the car under
    # car_speed_limit, so a push can no longer run up the uncontrolled-box and
    # speed charges that put run 23's seed 1's failed pushes below idling.
    # The action space stays [-1, 1], so a model trained without the cap can
    # continue under it; the real car needs the same cap. 1.0 is no cap.
    throttle_limit: float = 1.0
    # Reward analysis doc, option 5: False holds the time-left feature at 0,
    # hiding it from policy and critic alike (the observation keeps its
    # shape). Training and evaluation must use the same value.
    observe_time_left: bool = True
    # Reward analysis doc, "Toward 100% with no delay", option C: True adds
    # PRIVILEGED_INPUTS values the simulator knows but the car does not (true
    # box pose, box motion, bumper contact, zone fit and the success hold
    # count) just before the time-left feature. They are for the critic only:
    # box_push_policy.PrivilegedCriticPolicy zeroes them before the actor
    # sees the observation, so the driving policy uses only what the car
    # senses. Training, evaluation and the viewer must use the same value,
    # since the observation's length changes.
    privileged_critic_inputs: bool = False
    lidar_num_rays: int = LIDAR_NUM_RAYS
    lidar_max_range: float = 1.0
    lidar_noise_std: float = 0.002
    # Forward RGB camera on the car. When enabled the observation becomes a
    # dict: {"state": the vector below, "image": HxWx3 uint8}.
    camera: bool = False
    camera_width: int = 48
    camera_height: int = 48
    box_mass_scale: float = 1.0
    friction_scale: float = 1.0

    def __post_init__(self):
        if self.stage not in {"easy", "randomized"}:
            raise ValueError("stage must be 'easy' or 'randomized'.")
        if (
            not np.isfinite(self.success_radius)
            or self.success_radius <= 0
            or self.success_hold_steps <= 0
        ):
            raise ValueError("Success zone radius and hold steps must be positive.")
        if (
            not np.isfinite(self.success_max_box_speed)
            or self.success_max_box_speed <= 0
        ):
            raise ValueError("success_max_box_speed must be finite and positive.")
        if not (
            np.isfinite(self.randomized_box_distance_min)
            and np.isfinite(self.randomized_box_distance_max)
            and 0 < self.randomized_box_distance_min <= self.randomized_box_distance_max
        ):
            raise ValueError("Randomized box distances must satisfy 0 < min <= max.")
        if (
            not np.isfinite(self.randomized_box_lateral_max)
            or self.randomized_box_lateral_max < 0
        ):
            raise ValueError("randomized_box_lateral_max must be finite and >= 0.")
        if not np.isfinite(self.car_lateral_offset_max) or self.car_lateral_offset_max < 0:
            raise ValueError("car_lateral_offset_max must be finite and >= 0.")
        if not np.isfinite(self.easy_box_distance) or self.easy_box_distance <= 0:
            raise ValueError("easy_box_distance must be finite and positive.")
        if (
            not np.isfinite(self.box_progress_reward_scale)
            or self.box_progress_reward_scale <= 0
        ):
            raise ValueError("box_progress_reward_scale must be finite and positive.")
        if (
            not np.isfinite(self.alignment_reward_scale)
            or self.alignment_reward_scale < 0
        ):
            raise ValueError("alignment_reward_scale must be finite and >= 0.")
        if self.max_steps <= 0 or self.frame_skip <= 0:
            raise ValueError("max_steps and frame_skip must be positive.")
        if (
            not np.isfinite(self.box_mass_scale)
            or not np.isfinite(self.friction_scale)
            or self.box_mass_scale <= 0
            or self.friction_scale <= 0
        ):
            raise ValueError("Physics mismatch scales must be positive.")
        if (
            not np.isfinite(self.max_box_height)
            or not np.isfinite(self.max_box_speed)
            or self.max_box_height <= 0
            or self.max_box_speed <= 0
        ):
            raise ValueError("Box height and speed limits must be positive.")
        if not np.isfinite(self.box_floor_friction) or self.box_floor_friction <= 0:
            raise ValueError("Box-floor friction must be finite and positive.")
        if not np.isfinite(self.car_speed_limit) or self.car_speed_limit <= 0:
            raise ValueError("The car speed limit must be finite and positive.")
        reward_penalties = (
            self.car_speed_penalty_per_second,
            self.target_overshoot_penalty,
            self.uncontrolled_box_penalty,
        )
        if not np.all(np.isfinite(reward_penalties)) or any(
            penalty < 0 for penalty in reward_penalties
        ):
            raise ValueError("Reward penalty settings must be finite and non-negative.")
        if (
            not np.isfinite(self.lost_bumper_contact_grace_s)
            or self.lost_bumper_contact_grace_s < 0
        ):
            raise ValueError("The contact-loss grace time must be finite and >= 0.")
        if (
            not np.isfinite(self.leave_box_distance)
            or self.leave_box_distance < 0
            or not np.isfinite(self.leave_box_time_s)
            or self.leave_box_time_s <= 0
        ):
            raise ValueError(
                "leave_box_distance must be finite and >= 0, and "
                "leave_box_time_s finite and positive."
            )
        if not np.isfinite(self.leave_box_penalty) or self.leave_box_penalty < 0:
            raise ValueError("leave_box_penalty must be finite and >= 0.")
        if not np.isfinite(self.throttle_limit) or not 0 < self.throttle_limit <= 1:
            raise ValueError("throttle_limit must be in (0, 1].")
        if self.lidar_num_rays < 8:
            raise ValueError("The LiDAR scan must contain at least eight rays.")
        if (
            not np.isfinite(self.lidar_max_range)
            or not np.isfinite(self.lidar_noise_std)
            or self.lidar_max_range <= 0
            or self.lidar_noise_std < 0
        ):
            raise ValueError("LiDAR range must be positive and noise non-negative.")
        if self.camera and (
            self.camera_width < MIN_CAMERA_SIZE
            or self.camera_height < MIN_CAMERA_SIZE
        ):
            raise ValueError(
                f"Camera images must be at least {MIN_CAMERA_SIZE}x{MIN_CAMERA_SIZE} pixels."
            )
        if not np.all(np.isfinite((self.target_x, self.target_y))):
            raise ValueError("Target coordinates must be finite.")


def build_model(settings=BoxPushSettings(), xml_path=XML):
    if not xml_path.is_file():
        raise FileNotFoundError(f"MuJoCo box-pushing model not found: {xml_path}")
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    if not np.isclose(model.opt.timestep, 0.002):
        raise ValueError(
            f"Expected a 0.002 s physics timestep, got {model.opt.timestep}."
        )
    if model.nu != 6:
        raise ValueError(f"Expected six car actuators, found {model.nu}.")

    box_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "box")
    if box_id < 0:
        raise RuntimeError("The MuJoCo model is missing the pushable box.")
    model.body_mass[box_id] *= settings.box_mass_scale
    model.body_inertia[box_id] *= settings.box_mass_scale

    friction_geoms = (
        "ground",
        "tire_front_left",
        "tire_front_right",
        "tire_rear_left",
        "tire_rear_right",
        "push_box",
    )
    for name in ("ground", "push_box"):
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if geom_id < 0:
            raise RuntimeError(f"The MuJoCo model is missing geom {name!r}.")
        model.geom_friction[geom_id, 0] = settings.box_floor_friction
    for name in friction_geoms:
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if geom_id < 0:
            raise RuntimeError(f"The MuJoCo model is missing geom {name!r}.")
        model.geom_friction[geom_id] *= settings.friction_scale

    target_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target_zone")
    if target_id < 0:
        raise RuntimeError("The MuJoCo model is missing the target zone.")
    model.geom_pos[target_id, :2] = (settings.target_x, settings.target_y)
    model.geom_size[target_id, :2] = settings.success_radius
    return model


def _yaw_from_quaternion(quaternion):
    w, x, y, z = quaternion
    return float(
        np.arctan2(
            2.0 * (w * z + x * y),
            1.0 - 2.0 * (y * y + z * z),
        )
    )


def _set_free_pose(model, data, joint_name, x, y, z, yaw):
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id < 0:
        raise RuntimeError(f"The MuJoCo model is missing joint {joint_name!r}.")
    address = model.jnt_qposadr[joint_id]
    data.qpos[address : address + 7] = (
        x, y, z, np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)
    )


class BoxPushEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, settings=BoxPushSettings(), xml_path=XML):
        super().__init__()
        self.settings = settings
        self.model = build_model(settings, xml_path)
        self.data = mujoco.MjData(self.model)
        self.car_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "chassis"
        )
        self.box_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "box"
        )
        self.bumper_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "front_bumper"
        )
        self.box_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "push_box"
        )
        if self.bumper_geom_id < 0 or self.box_geom_id < 0:
            raise RuntimeError("The MuJoCo model is missing the bumper or box geom.")
        self.target = np.array(
            (settings.target_x, settings.target_y), dtype=np.float64
        )
        # Car-style controls: [throttle, steering], each in [-1, 1]. Throttle
        # drives all four wheels equally (independent wheel torques let random
        # policies turn the car like a tank); steering spans the full joint
        # limit, so no part of the action range is clipped away.
        def actuator_ids(names):
            ids = [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
                for name in names
            ]
            if min(ids) < 0:
                raise RuntimeError(f"The MuJoCo model is missing actuators {names}.")
            return np.array(ids)

        self._drive_ids = actuator_ids(DRIVE_ACTUATORS)
        self._steer_ids = actuator_ids(STEER_ACTUATORS)
        self._steer_limit = float(
            np.min(np.abs(self.model.actuator_ctrlrange[self._steer_ids]))
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )
        # car (7) + LiDAR + target (2) [+ critic-only values] + time remaining (1)
        privileged_size = (
            len(PRIVILEGED_INPUTS) if settings.privileged_critic_inputs else 0
        )
        observation_size = 10 + settings.lidar_num_rays + privileged_size
        observation_low = np.concatenate(
            (
                np.full(7, -np.inf, dtype=np.float32),
                np.zeros(settings.lidar_num_rays, dtype=np.float32),
                np.full(2, -np.inf, dtype=np.float32),
                np.full(privileged_size, -np.inf, dtype=np.float32),
                np.zeros(1, dtype=np.float32),
            )
        )
        observation_high = np.concatenate(
            (
                np.full(7, np.inf, dtype=np.float32),
                np.full(
                    settings.lidar_num_rays,
                    settings.lidar_max_range,
                    dtype=np.float32,
                ),
                np.full(2, np.inf, dtype=np.float32),
                np.full(privileged_size, np.inf, dtype=np.float32),
                np.ones(1, dtype=np.float32),
            )
        )
        state_space = gym.spaces.Box(
            low=observation_low,
            high=observation_high,
            shape=(observation_size,),
            dtype=np.float32,
        )
        self._renderer = None
        if settings.camera:
            if mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_CAMERA, CAMERA_NAME
            ) < 0:
                raise RuntimeError(f"The MuJoCo model has no '{CAMERA_NAME}' camera.")
            self.observation_space = gym.spaces.Dict(
                {
                    "state": state_space,
                    "image": gym.spaces.Box(
                        low=0,
                        high=255,
                        shape=(settings.camera_height, settings.camera_width, 3),
                        dtype=np.uint8,
                    ),
                }
            )
        else:
            self.observation_space = state_space
        self._lidar_angles = np.linspace(
            -np.pi,
            np.pi,
            settings.lidar_num_rays,
            endpoint=False,
            dtype=np.float64,
        )
        self.control_dt = settings.frame_skip * self.model.opt.timestep
        self.lost_contact_grace_steps = max(
            1, int(np.ceil(settings.lost_bumper_contact_grace_s / self.control_dt - 1e-9))
        )
        self.leave_box_steps = max(
            1, int(np.ceil(settings.leave_box_time_s / self.control_dt - 1e-9))
        )
        self._steps_away_from_box = 0
        self.steps = 0
        self.success_steps = 0
        self._previous_box_target_distance = 0.0
        self._previous_box_lateral_offset = 0.0
        self._previous_box_position = np.zeros(2, dtype=np.float64)
        self._previous_bumper_contact = False
        self._contact_established = False
        self._steps_without_contact = 0

    def _box_crossed_target_zone(self, previous_position, current_position):
        segment = current_position - previous_position
        segment_length_squared = float(np.dot(segment, segment))
        if segment_length_squared == 0.0:
            return False
        # The zone is a square of half-width success_radius around the target.
        # Overshoot: the box centre's path this step touched that square, and
        # the box centre ends the step outside it (pushed through or out).
        half_width = self.settings.success_radius
        lower = self.target - half_width
        upper = self.target + half_width
        if np.all((current_position >= lower) & (current_position <= upper)):
            return False
        # Slab test: the parameter range [t_enter, t_exit] where the segment
        # lies inside the square along both axes.
        t_enter, t_exit = 0.0, 1.0
        for axis in range(2):
            if segment[axis] == 0.0:
                if not lower[axis] <= previous_position[axis] <= upper[axis]:
                    return False
                continue
            t_lower = (lower[axis] - previous_position[axis]) / segment[axis]
            t_upper = (upper[axis] - previous_position[axis]) / segment[axis]
            t_enter = max(t_enter, min(t_lower, t_upper))
            t_exit = min(t_exit, max(t_lower, t_upper))
        return bool(t_enter <= t_exit)

    def _box_fits_target_zone(self, box_position, box_yaw):
        half_box_x, half_box_y = self.model.geom_size[self.box_geom_id, :2]
        cos_yaw = abs(np.cos(box_yaw))
        sin_yaw = abs(np.sin(box_yaw))
        box_half_extent = np.array(
            (
                cos_yaw * half_box_x + sin_yaw * half_box_y,
                sin_yaw * half_box_x + cos_yaw * half_box_y,
            ),
            dtype=np.float64,
        )
        return bool(
            np.all(
                np.abs(box_position - self.target) + box_half_extent
                <= self.settings.success_radius
            )
        )

    def _has_front_bumper_contact(self):
        car_position = self.data.xpos[self.car_id, :2]
        car_yaw = _yaw_from_quaternion(self.data.xquat[self.car_id])
        cos_yaw = np.cos(car_yaw)
        sin_yaw = np.sin(car_yaw)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if {contact.geom1, contact.geom2} != {
                self.bumper_geom_id,
                self.box_geom_id,
            }:
                continue
            relative = contact.pos[:2] - car_position
            local_forward = cos_yaw * relative[0] + sin_yaw * relative[1]
            local_lateral = -sin_yaw * relative[0] + cos_yaw * relative[1]
            # Contact on the bumper's front face (not its sides).
            if (
                local_forward >= BUMPER_FRONT_EXTENT - 0.004
                and abs(local_lateral) <= BUMPER_HALF_WIDTH
            ):
                return True
        return False

    def _body_velocity(self, body_id, local=True):
        """[angular(3), linear(3)] velocity of the body frame's origin.

        mjOBJ_XBODY is the body's own frame. (mjOBJ_BODY would be the inertial
        frame, whose axes follow the mass distribution: adding the low, forward
        bumper rotated the car's inertial axes ~90 degrees, so its forward speed
        was read on the vertical axis.) local=False gives world axes.
        """
        velocity = np.empty(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.model,
            self.data,
            mujoco.mjtObj.mjOBJ_XBODY,
            body_id,
            velocity,
            int(local),
        )
        return velocity

    def _lidar_scan(self, car_position, car_yaw):
        origin = np.array(
            (
                car_position[0],
                car_position[1],
                car_position[2] + LIDAR_HEIGHT_ABOVE_ORIGIN,
            ),
            dtype=np.float64,
        )
        ranges = np.full(
            self.settings.lidar_num_rays,
            self.settings.lidar_max_range,
            dtype=np.float64,
        )
        geom_id = np.empty(1, dtype=np.int32)
        for index, angle in enumerate(self._lidar_angles):
            direction = np.array(
                (np.cos(car_yaw + angle), np.sin(car_yaw + angle), 0.0),
                dtype=np.float64,
            )
            distance = mujoco.mj_ray(
                self.model,
                self.data,
                origin,
                direction,
                None,
                True,
                self.car_id,
                geom_id,
            )
            if 0.0 <= distance < self.settings.lidar_max_range:
                ranges[index] = distance

        hit_mask = ranges < self.settings.lidar_max_range
        if self.settings.lidar_noise_std and np.any(hit_mask):
            ranges[hit_mask] += self.np_random.normal(
                0.0,
                self.settings.lidar_noise_std,
                size=int(np.count_nonzero(hit_mask)),
            )
        return np.clip(ranges, 0.0, self.settings.lidar_max_range)

    def _camera_image(self):
        if self._renderer is None:
            # Created on first use so each vector-env worker owns its GL context.
            self._renderer = mujoco.Renderer(
                self.model,
                height=self.settings.camera_height,
                width=self.settings.camera_width,
            )
        self._renderer.update_scene(self.data, camera=CAMERA_NAME)
        # Shadows cost ~4x the render time on integrated GPUs (a 4096-px shadow
        # map redrawn per frame) and add little the policy needs.
        self._renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        return self._renderer.render().copy()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        super().close()

    def _observation(self):
        state = self._state_observation()
        if self.settings.camera:
            return {"state": state, "image": self._camera_image()}
        return state

    def _privileged_values(self, car_position, car_yaw):
        """Critic-only values (PRIVILEGED_INPUTS), from the simulator's state."""
        box_position = self.data.xpos[self.box_id, :2]
        box_yaw = _yaw_from_quaternion(self.data.xquat[self.box_id])
        offset = box_position - car_position[:2]
        cos_yaw, sin_yaw = np.cos(car_yaw), np.sin(car_yaw)
        box_velocity = self._body_velocity(self.box_id, local=False)
        return np.array(
            (
                cos_yaw * offset[0] + sin_yaw * offset[1],
                -sin_yaw * offset[0] + cos_yaw * offset[1],
                np.sin(4.0 * (box_yaw - car_yaw)),
                np.cos(4.0 * (box_yaw - car_yaw)),
                box_position[0] - self.target[0],
                box_position[1] - self.target[1],
                np.sin(4.0 * box_yaw),
                np.cos(4.0 * box_yaw),
                box_velocity[3],
                box_velocity[4],
                box_velocity[2],
                float(self._previous_bumper_contact),
                float(self._box_fits_target_zone(box_position, box_yaw)),
                self.success_steps / self.settings.success_hold_steps,
            ),
            dtype=np.float64,
        )

    def _state_observation(self):
        car_position = self.data.xpos[self.car_id]
        car_yaw = _yaw_from_quaternion(self.data.xquat[self.car_id])
        car_velocity = self._body_velocity(self.car_id)
        lidar_ranges = self._lidar_scan(car_position, car_yaw)
        privileged = (
            self._privileged_values(car_position, car_yaw)
            if self.settings.privileged_critic_inputs
            else np.zeros(0, dtype=np.float64)
        )
        return np.asarray(
            np.concatenate(
                (
                    np.array(
                        (
                            car_position[0],
                            car_position[1],
                            np.sin(car_yaw),
                            np.cos(car_yaw),
                            car_velocity[3],
                            car_velocity[4],
                            car_velocity[2],
                        ),
                        dtype=np.float64,
                    ),
                    lidar_ranges,
                    self.target,
                    privileged,
                    # Fraction of the episode left (1 at reset, 0 at the time
                    # limit). With gamma 0.999 the value of a state depends on
                    # how much step cost remains, which the policy cannot
                    # otherwise observe.
                    (
                        1.0 - self.steps / self.settings.max_steps
                        if self.settings.observe_time_left
                        else 0.0,
                    ),
                )
            ),
            dtype=np.float32,
        )

    def set_box_distance_max(self, distance_max):
        """Set the farthest randomized box start, for a widening curriculum.

        Training calls it between rollouts through VecEnv.env_method; resets
        after the call sample the box distance from
        [randomized_box_distance_min, distance_max].
        """
        self.settings = replace(
            self.settings, randomized_box_distance_max=float(distance_max)
        )
        return self.settings.randomized_box_distance_max

    def set_leave_box_distance(self, distance):
        """Switch the leave rule on (distance > 0) or off (0) during training.

        Training calls it between rollouts through VecEnv.env_method, to start
        the leave cut only once the critic has learned what idling is worth.
        It applies from the next step; the away-from-box count restarts.
        """
        self.settings = replace(self.settings, leave_box_distance=float(distance))
        self._steps_away_from_box = 0
        return self.settings.leave_box_distance

    def _sample_start(self):
        if self.settings.stage == "easy":
            box_x = self.settings.target_x - self.settings.easy_box_distance
            box_y = self.settings.target_y
            return {
                "car_x": car_x_behind_box(box_x, 0.0, 0.0),
                "car_y": box_y,
                "car_yaw": 0.0,
                "box_x": box_x,
                "box_y": box_y,
                "box_yaw": 0.0,
            }

        # Sampled relative to the target so the training distribution covers
        # the fixed evaluation grid (box 1.6 m before the target, car lateral
        # offsets up to +/-44 mm, car yaw up to +/-0.25 rad).
        box_x = self.settings.target_x - float(
            self.np_random.uniform(
                self.settings.randomized_box_distance_min,
                self.settings.randomized_box_distance_max,
            )
        )
        box_y = self.settings.target_y + float(
            self.np_random.uniform(
                -self.settings.randomized_box_lateral_max,
                self.settings.randomized_box_lateral_max,
            )
        )
        car_yaw = float(self.np_random.uniform(-0.3, 0.3))
        box_yaw = float(self.np_random.uniform(-0.12, 0.12))
        return {
            "car_x": car_x_behind_box(box_x, car_yaw, box_yaw),
            "car_y": box_y
            + float(
                self.np_random.uniform(
                    -self.settings.car_lateral_offset_max,
                    self.settings.car_lateral_offset_max,
                )
            ),
            "car_yaw": car_yaw,
            "box_x": box_x,
            "box_y": box_y,
            "box_yaw": box_yaw,
        }

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        start = self._sample_start()
        if options and "start_pose" in options:
            start = dict(options["start_pose"])
            required = {
                "car_x", "car_y", "car_yaw", "box_x", "box_y", "box_yaw"
            }
            if set(start) != required:
                raise ValueError(
                    f"start_pose must contain exactly {sorted(required)}."
                )
            if not np.all(np.isfinite(tuple(start.values()))):
                raise ValueError("start_pose values must be finite.")

        _set_free_pose(
            self.model,
            self.data,
            "car_root",
            start["car_x"],
            start["car_y"],
            CAR_START_HEIGHT,
            start["car_yaw"],
        )
        _set_free_pose(
            self.model,
            self.data,
            "box_root",
            start["box_x"],
            start["box_y"],
            BOX_START_HEIGHT,
            start["box_yaw"],
        )
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.success_steps = 0
        box_position = self.data.xpos[self.box_id, :2]
        self._previous_box_target_distance = float(
            np.linalg.norm(self.target - box_position)
        )
        self._previous_box_lateral_offset = float(
            abs(box_position[1] - self.target[1])
        )
        self._previous_box_position = box_position.copy()
        self._previous_bumper_contact = self._has_front_bumper_contact()
        # Contact present at reset comes from the start overlap, not from the
        # car; only contact made during the episode can later be "lost".
        self._contact_established = False
        self._steps_without_contact = 0
        self._steps_away_from_box = 0
        return self._observation(), {
            "start_pose": start.copy(),
            "stage": self.settings.stage,
            "bumper_contact": self._previous_bumper_contact,
        }

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape:
            raise ValueError(
                f"Expected action shape {self.action_space.shape}, got {action.shape}."
            )
        if (
            not np.all(np.isfinite(action))
            or np.any(action < -1.0)
            or np.any(action > 1.0)
        ):
            raise ValueError("Actions must be finite values in [-1, 1].")

        throttle_limit = self.settings.throttle_limit
        self.data.ctrl[self._drive_ids] = np.clip(
            action[0], -throttle_limit, throttle_limit
        )
        self.data.ctrl[self._steer_ids] = action[1] * self._steer_limit
        for _ in range(self.settings.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1

        car_position = self.data.xpos[self.car_id, :2].copy()
        box_position = self.data.xpos[self.box_id, :2].copy()
        box_yaw = _yaw_from_quaternion(self.data.xquat[self.box_id])
        car_velocity = self._body_velocity(self.car_id)
        car_speed = float(np.linalg.norm(car_velocity[3:5]))
        car_speed_penalty = (
            self.settings.car_speed_penalty_per_second
            * max(0.0, car_speed - self.settings.car_speed_limit)
            * self.control_dt
        )
        bumper_contact = self._has_front_bumper_contact()
        # One event per real separation: contact had been established and has
        # now been absent for the full grace period.
        if bumper_contact:
            self._contact_established = True
            self._steps_without_contact = 0
            lost_bumper_contact = False
        else:
            self._steps_without_contact += 1
            lost_bumper_contact = bool(
                self._contact_established
                and self._steps_without_contact >= self.lost_contact_grace_steps
            )
            if lost_bumper_contact:
                self._contact_established = False
        # Pushing includes the short bounces between touches: the box keeps
        # sliding while the bumper is momentarily off it.
        recent_bumper_contact = bool(
            bumper_contact
            or (
                self._contact_established
                and self._steps_without_contact < self.lost_contact_grace_steps
            )
        )
        # World axes: horizontal speed stays horizontal even if the box tilts.
        box_velocity = self._body_velocity(self.box_id, local=False)
        box_height = float(self.data.xpos[self.box_id, 2])
        box_horizontal_speed = float(
            np.linalg.norm(box_velocity[3:5])
        )
        physically_controlled = bool(
            box_height <= self.settings.max_box_height
            and box_horizontal_speed <= self.settings.max_box_speed
        )
        car_box_distance = float(np.linalg.norm(box_position - car_position))
        # Leave rule (training only): consecutive steps with the car well
        # clear of the box.
        if (
            self.settings.leave_box_distance > 0
            and car_box_distance - CONTACT_CENTRE_DISTANCE
            > self.settings.leave_box_distance
        ):
            self._steps_away_from_box += 1
        else:
            self._steps_away_from_box = 0
        left_box = self._steps_away_from_box >= self.leave_box_steps
        box_target_distance = float(np.linalg.norm(self.target - box_position))
        box_lateral_offset = float(abs(box_position[1] - self.target[1]))
        box_fits_target_zone = self._box_fits_target_zone(
            box_position, box_yaw
        )
        target_overshoot = self._box_crossed_target_zone(
            self._previous_box_position,
            box_position,
        )
        target_overshoot_penalty = (
            self.settings.target_overshoot_penalty * float(target_overshoot)
        )
        if (
            box_fits_target_zone
            and physically_controlled
            and box_horizontal_speed <= self.settings.success_max_box_speed
        ):
            self.success_steps += 1
        else:
            self.success_steps = 0
        succeeded = bool(
            physically_controlled
            and self.success_steps >= self.settings.success_hold_steps
        )

        if physically_controlled:
            box_target_progress = (
                self._previous_box_target_distance - box_target_distance
            )
            box_target_progress_reward = self.settings.box_progress_reward_scale * (
                box_target_progress
                if recent_bumper_contact
                else min(0.0, box_target_progress)
            )
            shaped_reward = box_target_progress_reward
        else:
            shaped_reward = 0.0
            box_target_progress_reward = 0.0
        # Offset growth is charged always, even with the box out of control,
        # and a shrinking offset is credited only for a controlled push, so
        # knocking the box aside and pushing it back never pays: an episode
        # earns at most the start offset times the scale.
        alignment_progress = self._previous_box_lateral_offset - box_lateral_offset
        alignment_reward = self.settings.alignment_reward_scale * (
            alignment_progress
            if physically_controlled and recent_bumper_contact
            else min(0.0, alignment_progress)
        )
        shaped_reward += alignment_reward
        # With a leave charge the cut is a hard end; a success on the same
        # step wins and is not charged.
        left_box_end = bool(
            left_box and not succeeded and self.settings.leave_box_penalty > 0
        )
        leave_box_penalty = self.settings.leave_box_penalty * float(left_box_end)
        reward = (
            shaped_reward
            - 0.01
            - self.settings.uncontrolled_box_penalty * float(not physically_controlled)
            - car_speed_penalty
            - target_overshoot_penalty
            - leave_box_penalty
            + 10.0 * float(succeeded)
        )
        self._previous_box_target_distance = box_target_distance
        self._previous_box_lateral_offset = box_lateral_offset
        self._previous_box_position = box_position.copy()
        self._previous_bumper_contact = bumper_contact

        terminated = bool(succeeded or left_box_end)
        # Without a leave charge the leave rule ends the episode the way the
        # time limit does (truncated), so the training library bootstraps from
        # the value of the state the car left in.
        truncated = bool(
            not terminated
            and (self.steps >= self.settings.max_steps or left_box)
        )
        if succeeded:
            reason = "success"
        elif left_box:
            reason = "left_box"
        else:
            reason = "timeout" if truncated else None
        info = {
            "success": succeeded,
            "termination_reason": reason,
            "left_box": left_box,
            "leave_box_penalty": leave_box_penalty,
            "car_box_distance": car_box_distance,
            "box_target_distance": box_target_distance,
            "box_target_progress_reward": box_target_progress_reward,
            "alignment_reward": alignment_reward,
            "box_lateral_offset": box_lateral_offset,
            "box_fits_target_zone": box_fits_target_zone,
            "success_steps": self.success_steps,
            "car_speed": car_speed,
            "car_speed_penalty": car_speed_penalty,
            "bumper_contact": bumper_contact,
            "recent_bumper_contact": recent_bumper_contact,
            "lost_bumper_contact": lost_bumper_contact,
            "target_overshoot": target_overshoot,
            "target_overshoot_penalty": target_overshoot_penalty,
            "car_x": float(car_position[0]),
            "car_y": float(car_position[1]),
            "box_x": float(box_position[0]),
            "box_y": float(box_position[1]),
            "box_height": box_height,
            "box_horizontal_speed": box_horizontal_speed,
            "physically_controlled": physically_controlled,
            "time": float(self.data.time),
        }
        return self._observation(), float(reward), terminated, truncated, info


class ActionNoise(gym.ActionWrapper):
    def __init__(self, env, standard_deviation, seed=None):
        super().__init__(env)
        if standard_deviation < 0 or not np.isfinite(standard_deviation):
            raise ValueError("Action noise standard deviation must be finite and >= 0.")
        self.standard_deviation = float(standard_deviation)
        self.rng = _action_noise_rng(seed)

    def action(self, action):
        noisy = np.asarray(action, dtype=np.float32)
        if not np.all(np.isfinite(noisy)):
            raise ValueError("Actions must contain only finite values.")
        if self.standard_deviation:
            noisy = noisy + self.rng.normal(
                0.0, self.standard_deviation, size=noisy.shape
            )
        return np.clip(noisy, self.action_space.low, self.action_space.high)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = _action_noise_rng(seed)
        return self.env.reset(seed=seed, options=options)


class ActionLatency(gym.Wrapper):
    def __init__(self, env, latency_steps):
        super().__init__(env)
        if latency_steps < 0:
            raise ValueError("Action latency must be a non-negative number of steps.")
        self.latency_steps = int(latency_steps)
        self.pending_actions = deque()

    def reset(self, *, seed=None, options=None):
        self.pending_actions.clear()
        self.pending_actions.extend(
            np.zeros(self.action_space.shape, dtype=np.float32)
            for _ in range(self.latency_steps)
        )
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape:
            raise ValueError(
                f"Expected action shape {self.action_space.shape}, got {action.shape}."
            )
        if (
            not np.all(np.isfinite(action))
            or np.any(action < self.action_space.low)
            or np.any(action > self.action_space.high)
        ):
            raise ValueError("Actions must be finite values within the action space.")
        if self.latency_steps == 0:
            return self.env.step(action)
        self.pending_actions.append(action.copy())
        delayed_action = self.pending_actions.popleft()
        return self.env.step(delayed_action)


class ActionHistory(gym.Wrapper):
    """Add the last `history_steps` commands to the state observation.

    Under a control delay the commands sent in the last few steps have not
    reached the wheels yet, and a policy that sees only the car's state cannot
    tell what is already on its way: delay-trained policies could only learn
    a gentler throttle (README, control delay). make_environment puts this
    wrapper outside ActionLatency and ActionNoise, so it records each command
    as the policy sent it: [throttle, steering] one step ago, then two steps
    ago, and so on, all zero after reset (the latency queue also starts with
    zero no-ops). On a real car the controller knows what it sent, so the
    values need no sensor. They go in just before the time-left feature, which
    stays the last value of the state vector (box_push_policy.py relies on
    that). Camera (dict) observations are not supported.
    """

    def __init__(self, env, history_steps):
        super().__init__(env)
        if int(history_steps) != history_steps or history_steps <= 0:
            raise ValueError("Action history must be a positive number of steps.")
        if not isinstance(env.observation_space, gym.spaces.Box):
            raise ValueError("Action history supports vector observations only.")
        self.history_steps = int(history_steps)
        self._history = np.zeros(
            (self.history_steps,) + env.action_space.shape, dtype=np.float32
        )
        base = env.observation_space
        # Index of the time-left feature in the base vector; the history goes
        # in front of it.
        self.insert_at = base.shape[0] - 1
        self.observation_space = gym.spaces.Box(
            low=self._with_history(
                base.low, np.tile(env.action_space.low, self.history_steps)
            ),
            high=self._with_history(
                base.high, np.tile(env.action_space.high, self.history_steps)
            ),
            dtype=np.float32,
        )

    def _with_history(self, state, history):
        return np.concatenate(
            (state[: self.insert_at], history, state[self.insert_at :])
        ).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        self._history[:] = 0.0
        observation, info = self.env.reset(seed=seed, options=options)
        return self._with_history(observation, self._history.reshape(-1)), info

    def step(self, action):
        command = np.array(action, dtype=np.float32)
        observation, reward, terminated, truncated, info = self.env.step(command)
        self._history = np.roll(self._history, 1, axis=0)
        self._history[0] = command
        return (
            self._with_history(observation, self._history.reshape(-1)),
            reward,
            terminated,
            truncated,
            info,
        )


def make_environment(
    settings=BoxPushSettings(),
    latency_steps=0,
    action_noise_std=0.0,
    noise_seed=None,
    action_history_steps=0,
):
    env = BoxPushEnv(settings)
    if action_noise_std:
        env = ActionNoise(env, action_noise_std, seed=noise_seed)
    if latency_steps:
        env = ActionLatency(env, latency_steps)
    if action_history_steps:
        env = ActionHistory(env, action_history_steps)
    return env
