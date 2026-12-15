"""Scripted teacher for the mecanum robot: reads the simulator's true state.

The robot (box_push_mecanum.xml, BoxPushSettings(vehicle="mecanum")) can
move sideways and turn on the spot, so this teacher lines up on the box with
a short sideways move instead of the car teacher's reversing loop
(box_push_teacher.py). Like that teacher it has no memory: its command
depends only on the current state, so it can label any state a student
reaches (DAgger, teach_box_push.py). It cheats: it reads the true box pose,
not the lidar. It is a training aid, never a controller for the robot.

Behaviour, in order of priority:
- stop (all commands 0) once the box fits the zone with a margin;
- push while the bumper touches the box squarely near its centre: drive
  forward, turn toward the target (the box turns with the bumper) and slide
  sideways toward the box's centre;
- otherwise line up: move onto the push line (through the box centre, square
  to the face nearest the aim direction) and close in. While the robot is
  more than half of LATERAL_TOLERANCE off that line or half of
  ANGLE_TOLERANCE askew, it holds back from the box, by up to REALIGN_GAP,
  and backs off first if it was touching.

It plans speeds in the robot's frame. With encoder motors
(BoxPushSettings.wheel_control = "speed") the actions are those speeds, which
the robot's controller holds. With plain motors it adds feedback on the
robot's measured speeds, which the student sees too, so the commands reach
the wheels despite motor friction and the box's weight.
"""

import numpy as np

from box_push import (
    BOX_HALF_SIZE,
    MECANUM_GEOMETRY,
    MECANUM_SPEED_COMMAND_MAX,
    MECANUM_TOP_SPEED,
    MECANUM_TOP_TURN_RATE,
    MECANUM_TURN_ARM,
    _yaw_from_quaternion,
)
from box_push_teacher import AIM_LATERAL, KEEP_FACE_ANGLE, _unit, _wrap, bumper_gap

BUMPER_FRONT_EXTENT = MECANUM_GEOMETRY.bumper_front_extent
BUMPER_HALF_WIDTH = MECANUM_GEOMETRY.bumper_half_width
CONTACT_CENTRE_DISTANCE = MECANUM_GEOMETRY.contact_centre_distance
# Push only while the box sits within this distance of the bumper's centre
# and the bumper is within this angle of square to the box face.
LATERAL_TOLERANCE = 0.03
ANGLE_TOLERANCE = 0.25
# How far back to hold while lining up, and what counts as touching.
REALIGN_GAP = 0.03
CONTACT_GAP = 0.01
# Lining up aims this far into the box, so the robot arrives with some speed.
APPROACH_OVERLAP = 0.02
PUSH_SPEED = 0.15
FINAL_PUSH_SPEED = 0.08
# Forward command cap while pushing (the feedback raises it under load).
MAX_PUSH_COMMAND = 0.8
POSITION_GAIN = 3.0
MAX_APPROACH_SPEED = 0.25
MAX_SIDE_SPEED = 0.2
HEADING_GAIN = 2.0
MAX_TURN_RATE = 1.0
CENTRING_GAIN = 2.0
SPEED_FEEDBACK = 3.0


def teacher_state(env):
    """The quantities the teacher decides on, from a BoxPushEnv."""
    env = env.unwrapped
    data = env.data
    car = data.xpos[env.car_id, :2].copy()
    car_yaw = _yaw_from_quaternion(data.xquat[env.car_id])
    box = data.xpos[env.box_id, :2].copy()
    box_yaw = _yaw_from_quaternion(data.xquat[env.box_id])
    velocity = env._body_velocity(env.car_id)
    # Forward and leftward speed, anticlockwise turn rate: the student's
    # inputs 4-6.
    measured = np.array((velocity[3], velocity[4], velocity[2]))
    return car, car_yaw, box, box_yaw, measured, env.target.copy(), env.settings


def speed_commands(forward, left, turn, measured, speed_control=False):
    """[forward, sideways, turn] actions for the wanted speeds: the speeds
    themselves for encoder motors, with feedback on the measured speeds for
    plain motors."""
    wanted = np.array((forward, left, turn))
    if speed_control:
        command = wanted / np.array(
            (
                MECANUM_SPEED_COMMAND_MAX,
                MECANUM_SPEED_COMMAND_MAX,
                MECANUM_SPEED_COMMAND_MAX / MECANUM_TURN_ARM,
            )
        )
    else:
        command = wanted + SPEED_FEEDBACK * (wanted - measured)
        command /= np.array((MECANUM_TOP_SPEED, MECANUM_TOP_SPEED, MECANUM_TOP_TURN_RATE))
    return np.clip(command, -1.0, 1.0)


def teacher_mode_and_action(env):
    """(mode, action) with mode in stop / reverse / approach / push."""
    car, car_yaw, box, box_yaw, measured, target, settings = teacher_state(env)
    speed_control = settings.wheel_control == "speed"
    extent = BOX_HALF_SIZE * (abs(np.cos(box_yaw)) + abs(np.sin(box_yaw)))
    slack = settings.success_radius - extent
    offset = box - target
    if (
        abs(offset[1]) < slack - 0.004
        and offset[0] > -slack + 0.025
        and abs(offset[0]) < slack
    ):
        return "stop", np.zeros(3, dtype=np.float32)

    relative = box - car
    forward_axis = _unit(car_yaw)
    left_axis = _unit(car_yaw + np.pi / 2)
    box_left = float(relative @ left_axis)
    gap = bumper_gap(
        car, car_yaw, box, box_yaw, BUMPER_FRONT_EXTENT, BUMPER_HALF_WIDTH
    )
    goal_direction = np.arctan2(target[1] - box[1], target[0] - box[0])
    aim = np.array(
        (target[0], np.clip(box[1], target[1] - AIM_LATERAL, target[1] + AIM_LATERAL))
    )
    aim_direction = np.arctan2(aim[1] - box[1], aim[0] - box[0])
    # The push line runs through the box centre along a face normal: the
    # face the robot is behind while it points roughly at the aim point,
    # otherwise the face whose normal is nearest the aim direction.
    behind_face = np.round(
        _wrap(np.arctan2(relative[1], relative[0]) - box_yaw) / (np.pi / 2)
    )
    line_angle = _wrap(box_yaw + behind_face * np.pi / 2)
    if abs(_wrap(aim_direction - line_angle)) > KEEP_FACE_ANGLE:
        face = np.round(_wrap(aim_direction - box_yaw) / (np.pi / 2))
        line_angle = _wrap(box_yaw + face * np.pi / 2)
    along = _unit(line_angle)
    across = _unit(line_angle + np.pi / 2)
    car_across = float((car - box) @ across)
    heading_error = _wrap(line_angle - car_yaw)

    if (
        gap < CONTACT_GAP
        and abs(box_left) <= LATERAL_TOLERANCE
        and abs(heading_error) <= ANGLE_TOLERANCE
    ):
        remaining = float((target - box) @ forward_axis)
        speed = PUSH_SPEED if remaining > 0.05 else FINAL_PUSH_SPEED
        action = speed_commands(
            speed,
            np.clip(CENTRING_GAIN * box_left, -MAX_SIDE_SPEED, MAX_SIDE_SPEED),
            np.clip(
                HEADING_GAIN * _wrap(goal_direction - car_yaw),
                -MAX_TURN_RATE,
                MAX_TURN_RATE,
            ),
            measured,
            speed_control,
        )
        action[0] = min(action[0], MAX_PUSH_COMMAND)
        return "push", action.astype(np.float32)

    # Line up: hold back while off the line or askew, then close in.
    misalignment = max(
        abs(car_across) / LATERAL_TOLERANCE, abs(heading_error) / ANGLE_TOLERANCE
    )
    hold = REALIGN_GAP * float(np.clip((misalignment - 0.5) / 0.5, 0.0, 1.0))
    wanted_along = -(CONTACT_CENTRE_DISTANCE + hold) + (
        APPROACH_OVERLAP if hold == 0.0 else 0.0
    )
    error = box + wanted_along * along - car
    forward = np.clip(
        POSITION_GAIN * float(error @ forward_axis),
        -MAX_APPROACH_SPEED,
        MAX_APPROACH_SPEED,
    )
    left = np.clip(
        POSITION_GAIN * float(error @ left_axis), -MAX_SIDE_SPEED, MAX_SIDE_SPEED
    )
    turn = np.clip(HEADING_GAIN * heading_error, -MAX_TURN_RATE, MAX_TURN_RATE)
    mode = "reverse" if forward < -0.02 else "approach"
    return mode, speed_commands(forward, left, turn, measured, speed_control).astype(
        np.float32
    )


def teacher_action(env):
    """The teacher's [forward, sideways, turn] command for the env's state."""
    return teacher_mode_and_action(env)[1]
