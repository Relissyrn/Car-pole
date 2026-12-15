"""Scripted teacher for the box push: reads the simulator's true state.

Reward analysis doc, "Toward 100% with no delay": the trained cars never back
off to re-centre when they meet the box off centre, and a scripted driver that
does so solved every evaluation start. This is that driver without memory: its
command depends only on the current state, so it can label any state a
learning policy reaches (DAgger, teach_box_push.py). Its one "memory", whether
it is in the middle of backing off, is the car's own forward speed, which the
policy observes too.

It cheats: it reads the true box pose, not the LiDAR. It is a training aid,
never a controller for the car.

Behaviour, in order of priority:
- stop (throttle 0) once the box fits the zone with a margin;
- back off along the line through the box centre (the box face normal nearest
  the target direction) when the bumper touches the box more than
  `LATERAL_TOLERANCE` off its centre or `ANGLE_TOLERANCE` askew, and keep
  backing off while reversing until the gap allows a straight approach. The
  gap is capped at `MAX_BACKOFF_GAP`, under the training leave cut (0.2 m);
- drive back onto that line and up to the box (pure pursuit);
- push: steer toward the target and toward the box centre.
"""

import numpy as np

from box_push import (
    BUMPER_FRONT_EXTENT,
    BUMPER_HALF_WIDTH,
    CONTACT_CENTRE_DISTANCE,
    _yaw_from_quaternion,
)

WHEELBASE = 0.105
STEER_LIMIT = 0.55
LATERAL_TOLERANCE = 0.03
ANGLE_TOLERANCE = 0.3
MAX_BACKOFF_GAP = 0.19
CONTACT_GAP = 0.02
LOOKAHEAD = 0.15
PUSH_THROTTLE = 0.24
FINAL_PUSH_THROTTLE = 0.18
APPROACH_THROTTLE = 0.25
REVERSE_THROTTLE = -0.3
HEADING_GAIN = 2.0
CENTRING_GAIN = 12.0
BOX_HALF_SIZE = 0.075
# The box only has to fit the zone, so the teacher aims its centre at the
# nearest point within this distance of the target line, not at the target.
AIM_LATERAL = 0.03
# Keep pushing the face the car is behind while the direction to the aim
# point is within this angle of its normal; beyond it, go to another face.
KEEP_FACE_ANGLE = np.radians(60.0)
_BUMPER_POINTS = np.linspace(-BUMPER_HALF_WIDTH, BUMPER_HALF_WIDTH, 27)


def _wrap(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _unit(angle):
    return np.array((np.cos(angle), np.sin(angle)))


def _steer(delta):
    return float(np.clip(delta / STEER_LIMIT, -1.0, 1.0))


def bumper_gap(car, car_yaw, box, box_yaw,
               front_extent=BUMPER_FRONT_EXTENT, half_width=BUMPER_HALF_WIDTH):
    """Shortest distance (m) from the bumper's front edge to the box; 0 if touching.

    The centre-to-centre distance misjudges contact when the car meets the
    box at an angle (its corner touches first), so the teacher measures the
    gap between the two outlines: points along the bumper's front edge
    against the box square, and the box corners against the bumper edge.
    The defaults are the car's bumper; the mecanum teacher passes its own.
    """
    forward = _unit(car_yaw)
    left = _unit(car_yaw + np.pi / 2)
    points = (
        _BUMPER_POINTS
        if half_width == BUMPER_HALF_WIDTH
        else np.linspace(-half_width, half_width, 27)
    )
    edge = (
        car[None, :]
        + front_extent * forward[None, :]
        + points[:, None] * left[None, :]
    )
    cos_b, sin_b = np.cos(box_yaw), np.sin(box_yaw)
    relative = edge - box[None, :]
    local = np.column_stack(
        (cos_b * relative[:, 0] + sin_b * relative[:, 1],
         -sin_b * relative[:, 0] + cos_b * relative[:, 1])
    )
    outside = np.maximum(np.abs(local) - BOX_HALF_SIZE, 0.0)
    edge_gap = float(np.min(np.hypot(outside[:, 0], outside[:, 1])))
    corners = box[None, :] + BOX_HALF_SIZE * np.array(
        [[cos_b * sx - sin_b * sy, sin_b * sx + cos_b * sy]
         for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
    )
    corner_relative = corners - car[None, :]
    # Along the car: ahead of the bumper's front edge (positive), within its
    # 6 mm depth (0), or behind it.
    ahead = corner_relative @ forward - front_extent
    ahead = np.where(ahead > 0.0, ahead, np.maximum(-(ahead + 0.006), 0.0))
    side = np.maximum(np.abs(corner_relative @ left) - half_width, 0.0)
    corner_gap = float(np.min(np.hypot(ahead, side)))
    return min(edge_gap, corner_gap)


def teacher_state(env):
    """The quantities the teacher decides on, from a BoxPushEnv."""
    env = env.unwrapped
    data = env.data
    car = data.xpos[env.car_id, :2].copy()
    car_yaw = _yaw_from_quaternion(data.xquat[env.car_id])
    box = data.xpos[env.box_id, :2].copy()
    box_yaw = _yaw_from_quaternion(data.xquat[env.box_id])
    forward_speed = float(env._body_velocity(env.car_id)[3])
    return car, car_yaw, box, box_yaw, forward_speed, env.target.copy(), env.settings


def teacher_mode_and_action(env):
    """(mode, action) with mode in stop / reverse / approach / push."""
    car, car_yaw, box, box_yaw, forward_speed, target, settings = teacher_state(env)
    extent = BOX_HALF_SIZE * (abs(np.cos(box_yaw)) + abs(np.sin(box_yaw)))
    slack = settings.success_radius - extent
    offset = box - target
    if (
        abs(offset[1]) < slack - 0.004
        and offset[0] > -slack + 0.025
        and abs(offset[0]) < slack
    ):
        return "stop", np.zeros(2, dtype=np.float32)

    relative = box - car
    box_left = float(relative @ _unit(car_yaw + np.pi / 2))
    gap = bumper_gap(car, car_yaw, box, box_yaw)
    goal_direction = np.arctan2(target[1] - box[1], target[0] - box[0])
    aim = np.array(
        (target[0], np.clip(box[1], target[1] - AIM_LATERAL, target[1] + AIM_LATERAL))
    )
    aim_direction = np.arctan2(aim[1] - box[1], aim[0] - box[0])
    # The push line runs through the box centre along a face normal: the
    # face the car is behind while it points roughly at the aim point,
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
    car_along = float((car - box) @ along)
    car_across = float((car - box) @ across)
    heading_error = _wrap(line_angle - car_yaw)
    misaligned = (
        abs(box_left) > LATERAL_TOLERANCE or abs(heading_error) > ANGLE_TOLERANCE
    )
    needed_gap = float(
        np.clip(
            0.10 + 3.0 * abs(car_across) + 0.3 * abs(heading_error),
            0.12,
            MAX_BACKOFF_GAP,
        )
    )
    if gap < CONTACT_GAP and misaligned:
        mode = "reverse"
    elif forward_speed < -0.02 and gap < needed_gap:
        mode = "reverse"
    elif gap >= CONTACT_GAP:
        mode = "approach"
    else:
        mode = "push"

    if mode == "reverse":
        behind = box + along * (car_along - LOOKAHEAD)
        to_point = behind - car
        alpha = _wrap(np.arctan2(to_point[1], to_point[0]) - (car_yaw + np.pi))
        delta = -np.arctan(
            2.0 * WHEELBASE * np.sin(alpha) / max(np.linalg.norm(to_point), 1e-3)
        )
        return mode, np.array((REVERSE_THROTTLE, _steer(delta)), dtype=np.float32)
    if mode == "approach":
        ahead = box + along * min(car_along + LOOKAHEAD, -CONTACT_CENTRE_DISTANCE + 0.05)
        to_point = ahead - car
        alpha = _wrap(np.arctan2(to_point[1], to_point[0]) - car_yaw)
        delta = np.arctan(
            2.0 * WHEELBASE * np.sin(alpha) / max(np.linalg.norm(to_point), 1e-3)
        )
        throttle = APPROACH_THROTTLE if gap > 0.04 else FINAL_PUSH_THROTTLE
        return mode, np.array((throttle, _steer(delta)), dtype=np.float32)
    steer = HEADING_GAIN * _wrap(goal_direction - car_yaw) + CENTRING_GAIN * box_left
    remaining = float((target - box) @ _unit(car_yaw))
    throttle = PUSH_THROTTLE if remaining > 0.05 else FINAL_PUSH_THROTTLE
    return mode, np.array((throttle, _steer(steer)), dtype=np.float32)


def teacher_action(env):
    """The teacher's command [throttle, steering] for the env's current state."""
    return teacher_mode_and_action(env)[1]
