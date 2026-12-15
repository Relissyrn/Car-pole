from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np


XML = Path(__file__).with_name("box_push.xml")
# The real robot: a mecanum chassis kit with four TT gear motors
# (BoxPushSettings.vehicle = "mecanum").
MECANUM_XML = Path(__file__).with_name("box_push_mecanum.xml")
VEHICLES = ("car", "mecanum")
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



@dataclass(frozen=True)
class VehicleGeometry:
    """Outline numbers the environment and the teachers need, per vehicle.

    The bumper's front face is `bumper_front_extent` ahead of the vehicle
    origin and `bumper_half_width` to each side. `body_front_extent` and
    `body_half_width` give the front corners of the rest of the vehicle (the
    car's tyres at full lock, the mecanum robot's plate), which can touch the
    box first when the vehicle is turned. The origin rests `start_height`
    above the floor, and the lidar scans `lidar_height_above_origin` above it.
    """

    bumper_front_extent: float
    bumper_half_width: float
    body_front_extent: float
    body_half_width: float
    start_height: float
    lidar_height_above_origin: float

    @property
    def contact_centre_distance(self):
        """Vehicle-box centre distance with the bumper flat on a box face."""
        return self.bumper_front_extent + BOX_HALF_SIZE


CAR_GEOMETRY = VehicleGeometry(
    bumper_front_extent=BUMPER_FRONT_EXTENT,
    bumper_half_width=BUMPER_HALF_WIDTH,
    body_front_extent=TYRE_FRONT_EXTENT,
    body_half_width=TYRE_HALF_WIDTH,
    start_height=CAR_START_HEIGHT,
    lidar_height_above_origin=LIDAR_HEIGHT_ABOVE_ORIGIN,
)

# Mecanum robot (box_push_mecanum.xml). The listing gives 430 g bare, about
# 203 x 155 x 63 mm and TT motors with 48:1 gears; the other values are
# estimates until the assembled robot is measured. Keep them in step with the
# XML.
MECANUM_GEOMETRY = VehicleGeometry(
    # Flat 150 mm bumper on brackets ahead of the plate.
    bumper_front_extent=0.110,
    bumper_half_width=0.075,
    # The plate's front corners: 101.5 mm ahead, 77.5 mm to each side.
    body_front_extent=0.1015,
    body_half_width=0.0775,
    # Origin at axle height: 60 mm wheels.
    start_height=0.030,
    # Scan plane 84.5 mm above the floor, as on the car.
    lidar_height_above_origin=0.0545,
)
GEOMETRIES = {"car": CAR_GEOMETRY, "mecanum": MECANUM_GEOMETRY}

MECANUM_WHEEL_RADIUS = 0.030
# Wheel centres: 63 mm ahead of and behind the centre, 64.5 mm to each side.
MECANUM_HALF_WHEELBASE = 0.063
MECANUM_HALF_TRACK = 0.0645
MECANUM_TURN_ARM = MECANUM_HALF_WHEELBASE + MECANUM_HALF_TRACK
# Wheel order: front left, front right, rear left, rear right. In the
# standard mecanum layout wheel i turns at
#   (vx + MECANUM_SIDE[i] * vy + MECANUM_TURN[i] * MECANUM_TURN_ARM * wz) / r
# for forward speed vx, leftward speed vy and anticlockwise turn rate wz,
# all in the robot's frame.
MECANUM_SIDE = np.array((-1.0, 1.0, 1.0, -1.0))
MECANUM_TURN = np.array((-1.0, 1.0, -1.0, 1.0))
# TT gear motor (1:48) at a full command, taken as 6 V at the motor: 200 RPM
# with no load and 0.8 kg cm at stall (Adafruit's data for this motor).
# Gearbox and roller friction of 15% of the stall torque is an estimate: a
# wheel whose command is below about 0.15 hardly turns. Near zero wheel
# speed the friction rises linearly (MECANUM_FRICTION_SLOPE, N m s/rad)
# instead of jumping, which keeps the explicit force model stable at the
# 2 ms physics step for any friction level; below the threshold a wheel
# creeps at a few mm/s instead of standing still.
MECANUM_STALL_TORQUE = 0.8 * 9.81 / 100.0
MECANUM_NO_LOAD_SPEED = 200.0 * 2.0 * np.pi / 60.0
MECANUM_FRICTION_TORQUE = 0.15 * MECANUM_STALL_TORQUE
MECANUM_FRICTION_SLOPE = 0.06
# Roller grip on the floor (an estimate) with the 0.70 kg robot's weight
# shared equally. A mecanum wheel can only push along its floor roller's
# axis, at 45 degrees, so it delivers at most grip / sqrt(2) along its
# rolling direction.
MECANUM_ROLLER_GRIP = 0.6
MECANUM_MASS = 0.70
MECANUM_WHEEL_LOAD = MECANUM_MASS * 9.81 / 4.0
# Top speeds with no load at a full command: 0.63 m/s forward or sideways,
# 4.9 rad/s turning on the spot.
MECANUM_TOP_SPEED = MECANUM_NO_LOAD_SPEED * MECANUM_WHEEL_RADIUS
MECANUM_TOP_TURN_RATE = MECANUM_TOP_SPEED / MECANUM_TURN_ARM

# Encoder motors (BoxPushSettings.wheel_control = "speed"). The robot's
# microcontroller holds each wheel at a set speed. The action, through the
# same mixer, asks for up to MECANUM_SPEED_COMMAND_MAX m/s forward or
# sideways, or MECANUM_SPEED_COMMAND_MAX / MECANUM_TURN_ARM rad/s of turn.
# Every 2 ms physics step the controller moves each wheel's set point toward
# the one asked for, by at most MECANUM_SPEED_RAMP m/s^2 at the rim, reads
# each encoder, estimates the wheel's speed from the counts over the last
# MECANUM_SPEED_WINDOW_STEPS steps (20 ms) and sets that motor's command to
#   speed_set / MECANUM_NO_LOAD_SPEED + MECANUM_SPEED_KS * sign(speed_set)
#   + MECANUM_SPEED_KA * change of speed_set per second
#   + MECANUM_SPEED_KP * error + MECANUM_SPEED_KI * integral of error
# (speeds in rad/s at the wheel), clipped to [-1, 1]. The integral stops
# growing while the command is clipped. The ramp keeps the wheels within
# their grip, and the KA term gives the torque that accelerates the robot,
# so the integral does not wind up during a ramp and overshoot after it.
# KA lies between the robot's inertia per wheel over the stall torque when
# driving straight (0.0033) and when turning (0.0019). With these numbers a
# step reaches 90% in 0.04-0.07 s with at most 1.4% overshoot driving
# straight, 11% turning and 6% pushing the box.
# The real controller must run the same loop with the same numbers.
MECANUM_SPEED_COMMAND_MAX = 0.4
MECANUM_SPEED_RAMP = 2.0
MECANUM_SPEED_WINDOW_STEPS = 10
MECANUM_SPEED_KP = 0.05
MECANUM_SPEED_KI = 0.7
MECANUM_SPEED_KS = 0.1
MECANUM_SPEED_KA = 0.0025
# Encoder counts per wheel revolution: a 1:48 TT motor's hall encoder,
# counting every edge of both channels (SparkFun's DG01D-E gives about 3
# pulses per motor turn on each channel).
MECANUM_ENCODER_COUNTS = 576
WHEEL_CONTROLS = ("voltage", "speed")


def mecanum_wheel_commands(action):
    """The robot's mixer: [forward, sideways, turn] -> four wheel commands.

    Each action is in [-1, 1]: forward drives all four wheels, sideways
    (positive = left) and turn (positive = anticlockwise) add +/- to each
    wheel as the mecanum layout needs. A full command on one axis alone
    drives every wheel fully; when the sum would exceed 1 on any wheel, all
    four are scaled down together, so the robot keeps the commanded direction
    at a lower speed. The real robot's controller must use the same mixer,
    with command 1 = full motor voltage.
    """
    forward, sideways, turn = (float(value) for value in action)
    commands = forward + MECANUM_SIDE * sideways + MECANUM_TURN * turn
    largest = float(np.max(np.abs(commands)))
    if largest > 1.0:
        commands = commands / largest
    return commands


# Independent stream id for action noise, so it never shares a sequence with
# the environment's np_random (which drives LiDAR noise and start sampling).
ACTION_NOISE_STREAM = 1
# Independent stream for per-episode hardware draws (motor spread, lidar
# phase), so the starts and lidar noise do not change when they are on.
HARDWARE_STREAM = 2
# Independent stream for noise on the vehicle's own inputs (pose, speeds).
SENSOR_STREAM = 3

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


def car_x_behind_box(box_x, car_yaw, box_yaw, geometry=CAR_GEOMETRY):
    """Vehicle x whose front is START_GAP from the box rear (negative overlaps)."""
    cos_yaw, sin_yaw = np.cos(car_yaw), abs(np.sin(car_yaw))
    car_front = max(
        geometry.bumper_front_extent * cos_yaw
        + geometry.bumper_half_width * sin_yaw,
        geometry.body_front_extent * cos_yaw + geometry.body_half_width * sin_yaw,
    )
    box_rear = BOX_HALF_SIZE * (np.cos(box_yaw) + abs(np.sin(box_yaw)))
    return float(box_x - (car_front + box_rear + START_GAP))


def _action_noise_rng(seed):
    if seed is None:
        return np.random.default_rng()
    return np.random.default_rng([int(seed), ACTION_NOISE_STREAM])


def _hardware_rng(seed):
    if seed is None:
        return np.random.default_rng()
    return np.random.default_rng([int(seed), HARDWARE_STREAM])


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
    # "car": the steered four-wheel car of box_push.xml, actions [throttle,
    # steering]. "mecanum": the real robot, a mecanum chassis with four TT
    # motors (box_push_mecanum.xml), actions [forward, sideways, turn]
    # through mecanum_wheel_commands. The observation is the same 42 values.
    vehicle: str = "car"
    # Mecanum only. Friction between the robot (bumper, plate, wheels) and
    # the box; an estimate until the real bumper is chosen. MuJoCo uses the
    # larger of this and the box's own 0.35.
    bumper_friction: float = 0.5
    # Mecanum only: what the four motors get. motor_voltage_scale multiplies
    # every command (battery level: 0.85 = 15% less voltage at a full
    # command). Each episode draws each wheel's own voltage gain within
    # +/-motor_spread (motors differ: Adafruit gives +/-10% on speed) and its
    # friction within +/-motor_friction_spread of
    # MECANUM_FRICTION_TORQUE * motor_friction_scale.
    motor_voltage_scale: float = 1.0
    motor_spread: float = 0.0
    motor_friction_scale: float = 1.0
    motor_friction_spread: float = 0.0
    # Mecanum only. "voltage": the action sets the motors' voltages, as with
    # the kit's plain TT motors. "speed": encoder motors, whose controller
    # holds each wheel at the speed the action asks for (MECANUM_SPEED_*);
    # encoder_counts_per_rev is the encoders' resolution at the wheel.
    wheel_control: str = "voltage"
    encoder_counts_per_rev: float = MECANUM_ENCODER_COUNTS
    # Lidar timing. 0: every ray is new at every control step. A positive
    # rate models a spinning lidar: each ray is updated only when the head
    # passes it, so a full sweep takes 1 / rate seconds and a ray can be that
    # old (LD06/LD19 spin at about 10 Hz). The head starts at a random angle
    # each episode and turns anticlockwise, or clockwise with
    # lidar_clockwise.
    lidar_scan_rate_hz: float = 0.0
    lidar_clockwise: bool = False
    # Noise on the vehicle's own inputs, drawn fresh every control step (on
    # the real robot they come from a tracking camera and a gyro, not the
    # simulator): position x and y (m), heading (rad, before its sine and
    # cosine), forward and sideways speed (m/s) and turn rate (rad/s).
    pose_noise_std: float = 0.0
    heading_noise_std: float = 0.0
    speed_noise_std: float = 0.0
    turn_rate_noise_std: float = 0.0

    def __post_init__(self):
        if self.stage not in {"easy", "randomized"}:
            raise ValueError("stage must be 'easy' or 'randomized'.")
        if self.vehicle not in VEHICLES:
            raise ValueError(f"vehicle must be one of {VEHICLES}.")
        if self.vehicle == "mecanum" and self.throttle_limit != 1.0:
            raise ValueError("throttle_limit applies to the car only.")
        if self.wheel_control not in WHEEL_CONTROLS:
            raise ValueError(f"wheel_control must be one of {WHEEL_CONTROLS}.")
        if self.wheel_control == "speed" and self.vehicle != "mecanum":
            raise ValueError("wheel_control 'speed' needs the mecanum robot.")
        if (
            not np.isfinite(self.encoder_counts_per_rev)
            or self.encoder_counts_per_rev <= 0
        ):
            raise ValueError("encoder_counts_per_rev must be positive.")
        if (
            not np.isfinite(self.bumper_friction)
            or self.bumper_friction <= 0
            or not np.isfinite(self.motor_voltage_scale)
            or self.motor_voltage_scale <= 0
            or not np.isfinite(self.motor_friction_scale)
            or self.motor_friction_scale < 0
            or not 0 <= self.motor_spread < 1
            or not 0 <= self.motor_friction_spread < 1
        ):
            raise ValueError(
                "bumper_friction and motor_voltage_scale must be positive, "
                "motor_friction_scale >= 0 and the spreads in [0, 1)."
            )
        if not np.isfinite(self.lidar_scan_rate_hz) or self.lidar_scan_rate_hz < 0:
            raise ValueError("lidar_scan_rate_hz must be finite and >= 0.")
        sensor_noise = (
            self.pose_noise_std,
            self.heading_noise_std,
            self.speed_noise_std,
            self.turn_rate_noise_std,
        )
        if not np.all(np.isfinite(sensor_noise)) or min(sensor_noise) < 0:
            raise ValueError("Sensor noise settings must be finite and >= 0.")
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


MECANUM_ROBOT_GEOMS = (
    "plate_middle",
    "plate_front",
    "plate_rear",
    "front_bumper",
    "wheel_front_left",
    "wheel_front_right",
    "wheel_rear_left",
    "wheel_rear_right",
)


def build_model(settings=BoxPushSettings(), xml_path=None):
    if xml_path is None:
        xml_path = MECANUM_XML if settings.vehicle == "mecanum" else XML
    if not xml_path.is_file():
        raise FileNotFoundError(f"MuJoCo box-pushing model not found: {xml_path}")
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    if not np.isclose(model.opt.timestep, 0.002):
        raise ValueError(
            f"Expected a 0.002 s physics timestep, got {model.opt.timestep}."
        )
    if settings.vehicle == "car" and model.nu != 6:
        raise ValueError(f"Expected six car actuators, found {model.nu}.")
    if settings.vehicle == "mecanum" and model.nu != 0:
        raise ValueError(
            "The mecanum model has no actuators: box_push.py applies the wheel "
            f"forces itself; found {model.nu}."
        )

    box_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "box")
    if box_id < 0:
        raise RuntimeError("The MuJoCo model is missing the pushable box.")
    model.body_mass[box_id] *= settings.box_mass_scale
    model.body_inertia[box_id] *= settings.box_mass_scale

    if settings.vehicle == "mecanum":
        # The wheels never touch the floor here (their grip is in the force
        # model, scaled by friction_scale there).
        friction_geoms = ("ground", "push_box")
        for name in MECANUM_ROBOT_GEOMS:
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if geom_id < 0:
                raise RuntimeError(f"The MuJoCo model is missing geom {name!r}.")
            model.geom_friction[geom_id, 0] = settings.bumper_friction
    else:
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

    def __init__(self, settings=BoxPushSettings(), xml_path=None):
        super().__init__()
        self.settings = settings
        self.geometry = GEOMETRIES[settings.vehicle]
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
        if settings.vehicle == "mecanum":
            # [forward, sideways, turn], each in [-1, 1], through the mixer
            # (mecanum_wheel_commands) to the four motors; the chassis moves
            # on x, y and yaw joints driven by the wheel forces (step()).
            def joint_address(name):
                joint_id = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, name
                )
                if joint_id < 0:
                    raise RuntimeError(f"The MuJoCo model is missing joint {name!r}.")
                return (
                    int(self.model.jnt_qposadr[joint_id]),
                    int(self.model.jnt_dofadr[joint_id]),
                )

            addresses = [joint_address(name) for name in ("car_x", "car_y", "car_yaw")]
            self._planar_qpos = np.array([qpos for qpos, _ in addresses])
            self._planar_dofs = np.array([dof for _, dof in addresses])
            self._wheel_commands = np.zeros(4, dtype=np.float64)
            # Encoder motors: the controller's speed set points (rad/s), the
            # wheels' turned angles, the encoder counts of the last
            # MECANUM_SPEED_WINDOW_STEPS + 1 physics steps and the integrals.
            self._speed_control = settings.wheel_control == "speed"
            self._wheel_setpoints = np.zeros(4, dtype=np.float64)
            self._wheel_ramped = np.zeros(4, dtype=np.float64)
            self._wheel_angle = np.zeros(4, dtype=np.float64)
            self._encoder_history = deque(maxlen=MECANUM_SPEED_WINDOW_STEPS + 1)
            self._speed_integral = np.zeros(4, dtype=np.float64)
            self._wheel_gain = np.full(4, settings.motor_voltage_scale)
            self._wheel_friction = np.full(
                4, MECANUM_FRICTION_TORQUE * settings.motor_friction_scale
            )
            self._wheel_grip_limit = (
                MECANUM_ROLLER_GRIP
                * settings.friction_scale
                * MECANUM_WHEEL_LOAD
                / np.sqrt(2.0)
            )
            action_size = 3
        else:
            # Car-style controls: [throttle, steering], each in [-1, 1].
            # Throttle drives all four wheels equally (independent wheel
            # torques let random policies turn the car like a tank); steering
            # spans the full joint limit, so no part of the action range is
            # clipped away.
            def actuator_ids(names):
                ids = [
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
                    for name in names
                ]
                if min(ids) < 0:
                    raise RuntimeError(
                        f"The MuJoCo model is missing actuators {names}."
                    )
                return np.array(ids)

            self._drive_ids = actuator_ids(DRIVE_ACTUATORS)
            self._steer_ids = actuator_ids(STEER_ACTUATORS)
            self._steer_limit = float(
                np.min(np.abs(self.model.actuator_ctrlrange[self._steer_ids]))
            )
            action_size = 2
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(action_size,), dtype=np.float32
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
        # Spinning lidar (lidar_scan_rate_hz > 0): the last reading of each
        # ray and the head's angle, in turns from the first ray (straight
        # behind), counted the way the head spins.
        self._lidar_held = np.full(
            settings.lidar_num_rays, settings.lidar_max_range, dtype=np.float64
        )
        self._lidar_head = 0.0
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
                local_forward >= self.geometry.bumper_front_extent - 0.004
                and abs(local_lateral) <= self.geometry.bumper_half_width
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

    def _lidar_rays_due(self):
        """Indices of the rays to read now.

        Every ray, unless the lidar spins (lidar_scan_rate_hz > 0): then only
        those the head passed during the last control step, so each ray is as
        old as the time since the head last passed it.
        """
        rays = self.settings.lidar_num_rays
        if self.settings.lidar_scan_rate_hz <= 0:
            return np.arange(rays)
        previous = self._lidar_head
        self._lidar_head = previous + (
            self.settings.lidar_scan_rate_hz * self.control_dt
        )
        # Ray k (counted the way the head spins) is passed at head = k / rays
        # (mod 1): the ones with previous < k / rays + whole turns <= now.
        passed = np.arange(
            int(np.floor(previous * rays)) + 1, int(np.floor(self._lidar_head * rays)) + 1
        )
        order = passed % rays
        if self.settings.lidar_clockwise:
            order = (-order) % rays
        return np.unique(order)

    def _lidar_scan(self, car_position, car_yaw, rays_due=None):
        origin = np.array(
            (
                car_position[0],
                car_position[1],
                car_position[2] + self.geometry.lidar_height_above_origin,
            ),
            dtype=np.float64,
        )
        if rays_due is None:
            rays_due = np.arange(self.settings.lidar_num_rays)
        ranges = self._lidar_held.copy()
        ranges[rays_due] = self.settings.lidar_max_range
        geom_id = np.empty(1, dtype=np.int32)
        for index in rays_due:
            angle = self._lidar_angles[index]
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

        # Noise on the rays read now; held rays keep the reading they got.
        # With every ray due this draws exactly as before the spinning
        # option existed, so earlier results replay unchanged.
        due = np.zeros(self.settings.lidar_num_rays, dtype=bool)
        due[rays_due] = True
        hit_mask = due & (ranges < self.settings.lidar_max_range)
        if self.settings.lidar_noise_std and np.any(hit_mask):
            ranges[hit_mask] += self.np_random.normal(
                0.0,
                self.settings.lidar_noise_std,
                size=int(np.count_nonzero(hit_mask)),
            )
        ranges = np.clip(ranges, 0.0, self.settings.lidar_max_range)
        self._lidar_held[due] = ranges[due]
        return ranges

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

    def _observation(self, rays_due=None):
        state = self._state_observation(rays_due)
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

    def _state_observation(self, rays_due=None):
        car_position = self.data.xpos[self.car_id]
        car_yaw = _yaw_from_quaternion(self.data.xquat[self.car_id])
        car_velocity = self._body_velocity(self.car_id)
        lidar_ranges = self._lidar_scan(car_position, car_yaw, rays_due)
        privileged = (
            self._privileged_values(car_position, car_yaw)
            if self.settings.privileged_critic_inputs
            else np.zeros(0, dtype=np.float64)
        )
        own = np.array(
            (
                car_position[0],
                car_position[1],
                car_yaw,
                car_velocity[3],
                car_velocity[4],
                car_velocity[2],
            ),
            dtype=np.float64,
        )
        settings = self.settings
        noise = np.array(
            (
                settings.pose_noise_std,
                settings.pose_noise_std,
                settings.heading_noise_std,
                settings.speed_noise_std,
                settings.speed_noise_std,
                settings.turn_rate_noise_std,
            )
        )
        if np.any(noise > 0):
            own = own + noise * self._sensor_random.standard_normal(6)
        return np.asarray(
            np.concatenate(
                (
                    np.array(
                        (
                            own[0],
                            own[1],
                            np.sin(own[2]),
                            np.cos(own[2]),
                            own[3],
                            own[4],
                            own[5],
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
                "car_x": car_x_behind_box(box_x, 0.0, 0.0, self.geometry),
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
            "car_x": car_x_behind_box(box_x, car_yaw, box_yaw, self.geometry),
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

    def _draw_hardware(self, seed):
        """This episode's hardware: each mecanum motor's voltage gain and
        friction, and the spinning lidar's starting angle.

        They come from their own random stream, seeded like the episode, so
        the starts and the lidar noise do not change when they are switched
        on, and the same unit draws are scaled by whatever spread is set (runs
        with different spreads stay comparable start by start).
        """
        if seed is not None or not hasattr(self, "_hardware_random"):
            self._hardware_random = _hardware_rng(seed)
            self._sensor_random = (
                np.random.default_rng()
                if seed is None
                else np.random.default_rng([int(seed), SENSOR_STREAM])
            )
        gain_draw = self._hardware_random.uniform(-1.0, 1.0, size=4)
        friction_draw = self._hardware_random.uniform(-1.0, 1.0, size=4)
        head_draw = float(self._hardware_random.uniform())
        if self.settings.vehicle == "mecanum":
            self._wheel_gain = self.settings.motor_voltage_scale * (
                1.0 + self.settings.motor_spread * gain_draw
            )
            self._wheel_friction = (
                MECANUM_FRICTION_TORQUE
                * self.settings.motor_friction_scale
                * (1.0 + self.settings.motor_friction_spread * friction_draw)
            )
        self._lidar_held[:] = self.settings.lidar_max_range
        self._lidar_head = head_draw if self.settings.lidar_scan_rate_hz > 0 else 0.0

    def _wheel_speeds(self):
        """Each wheel's speed (rad/s) from the chassis motion, with the cosine
        and sine of the heading (mecanum robot)."""
        x_dof, y_dof, yaw_dof = self._planar_dofs
        yaw = float(self.data.qpos[self._planar_qpos[2]])
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
        world_vx = float(self.data.qvel[x_dof])
        world_vy = float(self.data.qvel[y_dof])
        turn_rate = float(self.data.qvel[yaw_dof])
        forward = cos_yaw * world_vx + sin_yaw * world_vy
        left = -sin_yaw * world_vx + cos_yaw * world_vy
        wheel_speed = (
            forward
            + MECANUM_SIDE * left
            + MECANUM_TURN * MECANUM_TURN_ARM * turn_rate
        ) / MECANUM_WHEEL_RADIUS
        return wheel_speed, cos_yaw, sin_yaw

    def _run_speed_controller(self):
        """One 2 ms update of the encoder motors' controller
        (wheel_control = "speed"): each wheel's set point ramped toward the
        one asked for, its speed from its encoder counts over the last 20 ms,
        then its motor command by feedforward plus PI (see MECANUM_SPEED_*
        above)."""
        timestep = self.model.opt.timestep
        largest_change = MECANUM_SPEED_RAMP / MECANUM_WHEEL_RADIUS * timestep
        change = np.clip(
            self._wheel_setpoints - self._wheel_ramped, -largest_change, largest_change
        )
        self._wheel_ramped = self._wheel_ramped + change
        counts_per_radian = self.settings.encoder_counts_per_rev / (2.0 * np.pi)
        counts = np.floor(self._wheel_angle * counts_per_radian)
        self._encoder_history.append(counts)
        window = len(self._encoder_history) - 1
        estimate = (counts - self._encoder_history[0]) / (
            counts_per_radian * window * timestep
        )
        setpoint = self._wheel_ramped
        error = setpoint - estimate
        feedforward = (
            setpoint / MECANUM_NO_LOAD_SPEED
            + MECANUM_SPEED_KS * np.sign(setpoint)
            + MECANUM_SPEED_KA * change / timestep
        )
        integral = self._speed_integral + error * timestep
        command = feedforward + MECANUM_SPEED_KP * error + MECANUM_SPEED_KI * integral
        winding_up = (np.abs(command) > 1.0) & (np.sign(error) == np.sign(command))
        self._speed_integral = np.where(winding_up, self._speed_integral, integral)
        self._wheel_commands = np.clip(
            feedforward
            + MECANUM_SPEED_KP * error
            + MECANUM_SPEED_KI * self._speed_integral,
            -1.0,
            1.0,
        )

    def _apply_wheel_forces(self):
        """Set the chassis forces from the four TT motors (mecanum robot).

        Each wheel turns at the speed the chassis motion implies, since its
        floor roller cannot slip along its own axis. Its motor gives stall
        torque x (gain x command - wheel speed / no-load speed), a DC motor
        on a voltage with its back-EMF, less the gearbox friction. The wheel
        passes that on as a push of torque / r along its rolling direction,
        with the matching sideways push of its 45 degree roller, capped at
        what the roller's grip allows. Called before every physics step.
        """
        x_dof, y_dof, yaw_dof = self._planar_dofs
        wheel_speed, cos_yaw, sin_yaw = self._wheel_speeds()
        torque = MECANUM_STALL_TORQUE * (
            self._wheel_gain * self._wheel_commands
            - wheel_speed / MECANUM_NO_LOAD_SPEED
        ) - np.clip(
            MECANUM_FRICTION_SLOPE * wheel_speed,
            -self._wheel_friction,
            self._wheel_friction,
        )
        push = np.clip(
            torque / MECANUM_WHEEL_RADIUS,
            -self._wheel_grip_limit,
            self._wheel_grip_limit,
        )
        force_forward = float(push.sum())
        force_left = float(MECANUM_SIDE @ push)
        self.data.qfrc_applied[x_dof] = cos_yaw * force_forward - sin_yaw * force_left
        self.data.qfrc_applied[y_dof] = sin_yaw * force_forward + cos_yaw * force_left
        self.data.qfrc_applied[yaw_dof] = MECANUM_TURN_ARM * float(MECANUM_TURN @ push)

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

        if self.settings.vehicle == "mecanum":
            self.data.qpos[self._planar_qpos] = (
                start["car_x"], start["car_y"], start["car_yaw"]
            )
            self._wheel_commands[:] = 0.0
            self._wheel_setpoints[:] = 0.0
            self._wheel_ramped[:] = 0.0
            self._wheel_angle[:] = 0.0
            self._speed_integral[:] = 0.0
            self._encoder_history.clear()
            self._encoder_history.extend(
                np.zeros(4) for _ in range(MECANUM_SPEED_WINDOW_STEPS + 1)
            )
        else:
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
        self._draw_hardware(seed)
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

        if self.settings.vehicle == "mecanum" and self._speed_control:
            self._wheel_setpoints = mecanum_wheel_commands(action) * (
                MECANUM_SPEED_COMMAND_MAX / MECANUM_WHEEL_RADIUS
            )
            for _ in range(self.settings.frame_skip):
                self._run_speed_controller()
                self._apply_wheel_forces()
                mujoco.mj_step(self.model, self.data)
                self._wheel_angle += self._wheel_speeds()[0] * self.model.opt.timestep
        elif self.settings.vehicle == "mecanum":
            self._wheel_commands = mecanum_wheel_commands(action)
            for _ in range(self.settings.frame_skip):
                self._apply_wheel_forces()
                mujoco.mj_step(self.model, self.data)
        else:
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
            and car_box_distance - self.geometry.contact_centre_distance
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
        if self.settings.vehicle == "mecanum":
            info["wheel_commands"] = self._wheel_commands.copy()
            if self._speed_control:
                info["wheel_setpoints"] = self._wheel_setpoints.copy()
        return (
            self._observation(self._lidar_rays_due()),
            float(reward),
            terminated,
            truncated,
            info,
        )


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
    a gentler throttle (docs/EXPERIMENTS.md, delay). make_environment puts this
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
