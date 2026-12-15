import numpy as np
import mujoco

from box_push import (
    ActionHistory,
    ActionLatency,
    ActionNoise,
    BoxPushEnv,
    BoxPushSettings,
    build_model,
    car_x_behind_box,
    make_environment,
)


def check_reward_penalties():
    far_start = {
        "car_x": 0.0,
        "car_y": 0.0,
        "car_yaw": 0.0,
        "box_x": 20.0,
        "box_y": 0.0,
        "box_yaw": 0.0,
    }
    speed_penalty_env = BoxPushEnv(
        BoxPushSettings(
            car_speed_limit=0.01,
            car_speed_penalty_per_second=10.0,
        )
    )
    no_speed_penalty_env = BoxPushEnv(
        BoxPushSettings(
            car_speed_limit=0.01,
            car_speed_penalty_per_second=0.0,
        )
    )
    speed_penalty_env.reset(seed=11, options={"start_pose": far_start})
    no_speed_penalty_env.reset(seed=11, options={"start_pose": far_start})
    throttle = np.array((1, 0), dtype=np.float32)
    penalized_return = 0.0
    unpenalized_return = 0.0
    saw_speed_penalty = False
    for _ in range(25):
        _, penalized_reward, _, _, info = speed_penalty_env.step(throttle)
        _, unpenalized_reward, _, _, _ = no_speed_penalty_env.step(throttle)
        penalized_return += penalized_reward
        unpenalized_return += unpenalized_reward
        saw_speed_penalty |= info["car_speed_penalty"] > 0
    speed_penalty_env.close()
    no_speed_penalty_env.close()
    if not saw_speed_penalty or not penalized_return < unpenalized_return:
        raise RuntimeError("Excessive car speed did not reduce reward.")

    touching_start = {
        "car_x": 0.0,
        "car_y": 0.0,
        "car_yaw": 0.0,
        # Car origin at 0, bumper just touching the box.
        "box_x": -car_x_behind_box(0.0, 0.0, 0.0),
        "box_y": 0.0,
        "box_yaw": 0.0,
    }
    contact_env = BoxPushEnv(BoxPushSettings(stage="easy"))
    _, contact_info = contact_env.reset(
        seed=13, options={"start_pose": touching_start}
    )
    if not contact_info["bumper_contact"]:
        raise RuntimeError("The fixed start did not establish front bumper contact.")
    reverse = np.array((-1, 0), dtype=np.float32)
    lost_contact_seen = False
    # Contact made during the episode, then a real separation: the event is
    # reported (diagnostic only; there is no contact-loss penalty).
    for _ in range(30):
        _, _, _, _, info = contact_env.step(np.array((0.2, 0), dtype=np.float32))
        if info["bumper_contact"]:
            break
    else:
        raise RuntimeError("Gentle pushing did not establish bumper contact.")
    for _ in range(contact_env.lost_contact_grace_steps + 40):
        _, _, _, _, info = contact_env.step(reverse)
        if info["lost_bumper_contact"]:
            lost_contact_seen = True
            break
    contact_env.close()
    if not lost_contact_seen:
        raise RuntimeError("Reversing away did not register loss of bumper contact.")

    coasting_env = BoxPushEnv(BoxPushSettings())
    coasting_start = {
        "car_x": 0.0,
        "car_y": 0.0,
        "car_yaw": 0.0,
        "box_x": 0.5,
        "box_y": 0.0,
        "box_yaw": 0.0,
    }
    coasting_env.reset(seed=15, options={"start_pose": coasting_start})
    coasting_joint_id = mujoco.mj_name2id(
        coasting_env.model, mujoco.mjtObj.mjOBJ_JOINT, "box_root"
    )
    coasting_dof = coasting_env.model.jnt_dofadr[coasting_joint_id]
    coasting_env.data.qvel[coasting_dof] = 0.05
    mujoco.mj_forward(coasting_env.model, coasting_env.data)
    _, _, _, _, info = coasting_env.step(np.zeros(2, dtype=np.float32))
    coasting_env.close()
    if info["bumper_contact"] or info["box_target_progress_reward"] > 0:
        raise RuntimeError("Uncontacted box motion earned positive push reward.")

    target_start = {
        "car_x": 0.0,
        "car_y": 0.0,
        "car_yaw": 0.0,
        # Box centre 1 mm inside the zone's far edge.
        "box_x": BoxPushSettings().target_x + BoxPushSettings().success_radius - 0.001,
        "box_y": 0.0,
        "box_yaw": 0.0,
    }
    overshoot_env = BoxPushEnv(
        BoxPushSettings(target_overshoot_penalty=2.0)
    )
    no_overshoot_penalty_env = BoxPushEnv(
        BoxPushSettings(target_overshoot_penalty=0.0)
    )
    if not overshoot_env._box_crossed_target_zone(
        np.array((0.40, 0.0)), np.array((0.95, 0.0))
    ):
        raise RuntimeError("A box crossing entirely through the target was missed.")
    # The zone is a square: a corner position (outside the inscribed circle) is
    # still inside it, so moving there is not an overshoot.
    if overshoot_env._box_crossed_target_zone(
        np.array((0.76, 0.10)), np.array((0.79, 0.13))
    ):
        raise RuntimeError("Moving within a corner of the square zone was an overshoot.")
    if not overshoot_env._box_crossed_target_zone(
        np.array((0.79, 0.13)), np.array((0.79, 0.17))
    ):
        raise RuntimeError("Leaving the square zone through its side was missed.")
    if overshoot_env._box_crossed_target_zone(
        np.array((0.40, 0.40)), np.array((0.45, 0.40))
    ):
        raise RuntimeError("Motion that never touched the zone was an overshoot.")
    overshoot_env.reset(seed=17, options={"start_pose": target_start})
    no_overshoot_penalty_env.reset(
        seed=17, options={"start_pose": target_start}
    )
    box_joint_id = mujoco.mj_name2id(
        overshoot_env.model, mujoco.mjtObj.mjOBJ_JOINT, "box_root"
    )
    box_dof = overshoot_env.model.jnt_dofadr[box_joint_id]
    overshoot_env.data.qvel[box_dof] = 0.22
    no_overshoot_penalty_env.data.qvel[box_dof] = 0.22
    mujoco.mj_forward(overshoot_env.model, overshoot_env.data)
    mujoco.mj_forward(
        no_overshoot_penalty_env.model, no_overshoot_penalty_env.data
    )
    no_action = np.zeros(2, dtype=np.float32)
    _, penalized_reward, _, _, info = overshoot_env.step(no_action)
    _, unpenalized_reward, _, _, _ = no_overshoot_penalty_env.step(no_action)
    overshoot_env.close()
    no_overshoot_penalty_env.close()
    if not info["target_overshoot"]:
        raise RuntimeError("Leaving the target zone did not register overshoot.")
    if not np.isclose(unpenalized_reward - penalized_reward, 2.0):
        raise RuntimeError("Crossing the target zone had the wrong penalty.")


def check_camera():
    start = {
        "car_x": 0.0,
        "car_y": 0.0,
        "car_yaw": 0.0,
        "box_x": 0.25,
        "box_y": 0.0,
        "box_yaw": 0.0,
    }
    plain = BoxPushEnv(BoxPushSettings())
    camera_env = BoxPushEnv(BoxPushSettings(camera=True))
    plain_observation, _ = plain.reset(seed=1, options={"start_pose": start})
    observation, _ = camera_env.reset(seed=1, options={"start_pose": start})
    if set(observation) != {"state", "image"}:
        raise RuntimeError("Camera observations must contain 'state' and 'image'.")
    if not camera_env.observation_space.contains(observation):
        raise RuntimeError("The camera observation is outside its declared space.")
    if not np.array_equal(observation["state"], plain_observation):
        raise RuntimeError("Enabling the camera changed the state observation.")
    image = observation["image"]
    if image.dtype != np.uint8 or image.shape != (48, 48, 3):
        raise RuntimeError(f"Unexpected camera image {image.dtype} {image.shape}.")
    # The blue box sits right in front of the car, so it must fill much of the view.
    blue = (image[..., 2] > 120) & (image[..., 0] < 80)
    if blue.mean() < 0.1:
        raise RuntimeError("The forward camera does not see the box ahead.")
    far_start = dict(start, box_x=20.0)
    far_image = camera_env.reset(seed=1, options={"start_pose": far_start})[0]["image"]
    far_blue = (far_image[..., 2] > 120) & (far_image[..., 0] < 80)
    if far_blue.mean() >= blue.mean():
        raise RuntimeError("The camera image did not change when the box moved away.")
    camera_env.step(np.zeros(2, dtype=np.float32))
    plain.close()
    camera_env.close()


def check_action_history():
    """ActionHistory records the commands as sent, newest first, in front of
    the time-left feature; the delayed wheels still get the old command."""
    settings = BoxPushSettings(stage="easy")
    plain = make_environment(settings, latency_steps=2)
    history = make_environment(settings, latency_steps=2, action_history_steps=3)
    plain_observation, _ = plain.reset(seed=4)
    observation, _ = history.reset(seed=4)
    size = plain_observation.shape[0]
    if observation.shape != (size + 6,) or history.observation_space.shape != (size + 6,):
        raise RuntimeError(f"Action history gave shape {observation.shape}.")
    if not np.allclose(observation[size - 1 : size + 5], 0.0):
        raise RuntimeError("Action history is not zero after reset.")
    if not (
        np.array_equal(observation[: size - 1], plain_observation[:-1])
        and observation[-1] == plain_observation[-1] == 1.0
    ):
        raise RuntimeError("Action history moved the other observations.")
    commands = [
        np.array(values, dtype=np.float32)
        for values in ((0.1, -0.2), (0.3, 0.4), (-0.5, 0.6), (0.7, -0.8))
    ]
    for command in commands:
        plain_observation, *_ = plain.step(command)
        observation, *_ = history.step(command)
    expected = np.concatenate(commands[:0:-1])
    if not np.allclose(observation[size - 1 : size + 5], expected):
        raise RuntimeError(f"Unexpected action history {observation[size - 1 : size + 5]}.")
    if not np.array_equal(observation[: size - 1], plain_observation[:-1]):
        raise RuntimeError("Action history changed the simulation.")
    if not np.allclose(history.unwrapped.data.ctrl[:4], commands[1][0]):
        raise RuntimeError("Action history changed which command reached the wheels.")
    if not history.observation_space.contains(observation):
        raise RuntimeError("The observation lies outside the action-history space.")
    plain.close()
    history.close()
    for bad_steps in (0, -1, 1.5):
        try:
            ActionHistory(BoxPushEnv(settings), bad_steps)
        except ValueError:
            continue
        raise RuntimeError(f"Action history of {bad_steps} steps was accepted.")


def check_history_widening():
    """A model trained without the history and its zero-weight widened copy
    act and value states identically; training continues from the copy."""
    import tempfile
    from pathlib import Path

    from stable_baselines3 import PPO

    from train_box_push import FIRST_LAYER_KEYS, add_action_history_inputs

    settings = BoxPushSettings(stage="easy")
    with tempfile.TemporaryDirectory() as folder:
        source_path = Path(folder) / "source.zip"
        widened_path = Path(folder) / "widened.zip"
        source = PPO(
            "MlpPolicy",
            make_environment(settings),
            n_steps=64,
            batch_size=32,
            n_epochs=1,
            seed=0,
            device="cpu",
        )
        # One update, so the optimizer has running moments to widen.
        source.learn(64)
        source.save(str(source_path))
        history_env = make_environment(settings, action_history_steps=3)
        difference = add_action_history_inputs(
            source_path, widened_path, history_env.observation_space
        )
        if difference > 1e-6:
            raise RuntimeError(f"The widened model differs by {difference}.")
        widened = PPO.load(str(widened_path), env=history_env, device="cpu")
        state = widened.policy.state_dict()
        names = [name for name, _ in widened.policy.named_parameters()]
        for key in FIRST_LAYER_KEYS:
            weight = state[key]
            if weight.shape[1] != 48 or weight[:, 41:47].abs().max() != 0:
                raise RuntimeError(f"{key} was not widened with zero columns.")
            if not np.array_equal(
                weight[:, 47].numpy(), source.policy.state_dict()[key][:, 41].numpy()
            ):
                raise RuntimeError("The time-left weights moved to the wrong column.")
            moments = widened.policy.optimizer.state_dict()["state"][names.index(key)]
            if moments["exp_avg_sq"].shape != weight.shape:
                raise RuntimeError("The optimizer moments were not widened.")
        if widened.num_timesteps != source.num_timesteps:
            raise RuntimeError("The widened model lost its step count.")
        observation, _ = history_env.reset(seed=1)
        for _ in range(5):
            observation, *_ = history_env.step(
                widened.predict(observation, deterministic=True)[0]
            )
        plain_action = source.predict(
            np.delete(observation, range(41, 47)), deterministic=True
        )[0]
        if not np.allclose(
            widened.predict(observation, deterministic=True)[0], plain_action, atol=1e-6
        ):
            raise RuntimeError("The widened model acts differently on a real observation.")
        widened.learn(64, reset_num_timesteps=False)
        history_env.close()


def check_privileged_inputs():
    """Critic-only values sit between the target and time-left, report the
    true box state, and leave the rest of the observation unchanged."""
    from box_push import PRIVILEGED_INPUTS, _yaw_from_quaternion, privileged_input_slice

    plain_settings = BoxPushSettings(stage="randomized")
    settings = BoxPushSettings(stage="randomized", privileged_critic_inputs=True)
    plain = make_environment(plain_settings)
    env = make_environment(settings)
    plain_observation, _ = plain.reset(seed=11)
    observation, _ = env.reset(seed=11)
    start, end = privileged_input_slice(settings)
    if privileged_input_slice(plain_settings) is not None:
        raise RuntimeError("A plain environment reported critic-only values.")
    if (start, end) != (41, 41 + len(PRIVILEGED_INPUTS)) or observation.shape != (
        plain_observation.shape[0] + len(PRIVILEGED_INPUTS),
    ):
        raise RuntimeError(f"Critic-only values at {start}:{end}, shape {observation.shape}.")
    for _ in range(40):
        plain_observation, *_ = plain.step(np.array((0.4, 0.2), dtype=np.float32))
        observation, *_ = env.step(np.array((0.4, 0.2), dtype=np.float32))
    if not (
        np.array_equal(observation[:start], plain_observation[:start])
        and observation[-1] == plain_observation[-1]
    ):
        raise RuntimeError("Critic-only values changed the car's own observation.")
    base = env.unwrapped
    values = dict(zip(PRIVILEGED_INPUTS, observation[start:end]))
    box = base.data.xpos[base.box_id, :2]
    car = base.data.xpos[base.car_id, :2]
    car_yaw = _yaw_from_quaternion(base.data.xquat[base.car_id])
    forward = np.array((np.cos(car_yaw), np.sin(car_yaw)))
    expected = {
        "box_forward_of_car": (box - car) @ forward,
        "box_left_of_car": (box - car) @ np.array((-forward[1], forward[0])),
        "box_x_from_target": box[0] - base.target[0],
        "box_y_from_target": box[1] - base.target[1],
        "bumper_contact": float(base._previous_bumper_contact),
        "success_hold_fraction": base.success_steps / settings.success_hold_steps,
    }
    for name, value in expected.items():
        if not np.isclose(values[name], value, atol=1e-5):
            raise RuntimeError(f"{name} reads {values[name]}, expected {value}.")
    if not env.observation_space.contains(observation):
        raise RuntimeError("The observation lies outside the critic-input space.")
    history = make_environment(settings, action_history_steps=2)
    history_observation, _ = history.reset(seed=11)
    observation, _ = env.reset(seed=11)
    if not np.array_equal(history_observation[start:end], observation[start:end]):
        raise RuntimeError("Action history moved the critic-only values.")
    for closing in (plain, env, history):
        closing.close()


def check_privileged_critic_policy():
    """The actor ignores the critic-only values and the critic uses them;
    the input scale survives saving; the frozen actor does not train; the
    numpy copy teach_box_push.py drives with acts as the model does."""
    import tempfile
    from pathlib import Path

    import torch
    from stable_baselines3 import PPO

    from box_push import privileged_input_slice
    from box_push_policy import PrivilegedCriticPolicy
    from teach_box_push import student_action, student_weights
    from train_box_push import FreezeActorCallback

    settings = BoxPushSettings(
        stage="randomized", privileged_critic_inputs=True, observe_time_left=False
    )
    start, end = privileged_input_slice(settings)
    env = make_environment(settings)
    model = PPO(
        PrivilegedCriticPolicy,
        env,
        n_steps=64,
        batch_size=32,
        n_epochs=2,
        seed=0,
        device="cpu",
        policy_kwargs={
            "net_arch": {"pi": [32, 32], "vf": [32, 32]},
            "activation_fn": torch.nn.ReLU,
            "privileged_inputs": (start, end),
        },
    )
    size = env.observation_space.shape[0]
    generator = np.random.default_rng(0)
    model.policy.set_input_scaling(
        generator.normal(size=size), generator.uniform(0.5, 2.0, size=size)
    )
    observation, _ = env.reset(seed=3)
    tensor = torch.as_tensor(observation[None])
    changed = tensor.clone()
    changed[0, start:end] += 3.0
    with torch.no_grad():
        actor_change = (
            model.policy.get_distribution(tensor).distribution.mean
            - model.policy.get_distribution(changed).distribution.mean
        ).abs().max()
        critic_change = (
            model.policy.predict_values(tensor) - model.policy.predict_values(changed)
        ).abs().max()
    if actor_change != 0 or critic_change == 0:
        raise RuntimeError(
            f"Critic-only values changed the actor by {actor_change} and the "
            f"critic by {critic_change}."
        )
    student = student_weights(model.policy)
    action = model.predict(observation, deterministic=True)[0]
    if not np.allclose(student_action(student, observation), action, atol=1e-5):
        raise RuntimeError("teach_box_push.student_action differs from model.predict.")
    actor_before = [
        parameter.detach().clone()
        for parameter in model.policy.mlp_extractor.policy_net.parameters()
    ]
    critic_before = [
        parameter.detach().clone()
        for parameter in model.policy.mlp_extractor.value_net.parameters()
    ]
    freeze = FreezeActorCallback(10_000, 1.0)
    model.learn(64, callback=freeze)
    if any(
        not torch.equal(before, after)
        for before, after in zip(
            actor_before, model.policy.mlp_extractor.policy_net.parameters()
        )
    ):
        raise RuntimeError("The frozen actor was trained.")
    if all(
        torch.equal(before, after)
        for before, after in zip(
            critic_before, model.policy.mlp_extractor.value_net.parameters()
        )
    ):
        raise RuntimeError("The critic did not train while the actor was frozen.")
    if model.gae_lambda != 0.95 or not all(
        parameter.requires_grad for parameter in model.policy.parameters()
    ):
        raise RuntimeError("FreezeActorCallback did not restore training at the end.")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "privileged.zip"
        model.save(str(path))
        loaded = PPO.load(str(path), env=env, device="cpu")
        if loaded.policy.pi_features_extractor.hidden != (start, end) or not torch.equal(
            loaded.policy.vf_features_extractor.input_std,
            model.policy.vf_features_extractor.input_std,
        ):
            raise RuntimeError("Saving lost the critic-only range or the input scale.")
        if not np.allclose(
            loaded.predict(observation, deterministic=True)[0],
            model.predict(observation, deterministic=True)[0],
        ):
            raise RuntimeError("The loaded model acts differently.")
    env.close()


def check_teacher():
    """The scripted teacher measures the bumper gap, backs off from an
    off-centre contact, stops with the box in the zone, and solves a start."""
    from box_push_teacher import bumper_gap, teacher_mode_and_action
    from evaluate_box_push import fixed_evaluation_starts

    gap = bumper_gap(np.zeros(2), 0.0, np.array((0.092 + 0.075 + 0.05, 0.0)), 0.0)
    if not np.isclose(gap, 0.05, atol=1e-6):
        raise RuntimeError(f"Bumper gap {gap}, expected 0.05.")
    if bumper_gap(np.zeros(2), 0.0, np.array((0.092 + 0.075 - 0.001, 0.03)), 0.0) != 0:
        raise RuntimeError("Bumper gap is not 0 for an overlapping box.")
    env = make_environment(BoxPushSettings(stage="randomized"))
    box_x = 0.3
    env.reset(
        seed=0,
        options={
            "start_pose": {
                "car_x": car_x_behind_box(box_x, 0.0, 0.0),
                "car_y": 0.05,
                "car_yaw": 0.0,
                "box_x": box_x,
                "box_y": 0.0,
                "box_yaw": 0.0,
            }
        },
    )
    mode, action = teacher_mode_and_action(env)
    if mode != "reverse" or action[0] >= 0:
        raise RuntimeError(f"Off-centre contact gave {mode} {action}.")
    target_x = env.unwrapped.target[0]
    env.reset(
        seed=0,
        options={
            "start_pose": {
                "car_x": car_x_behind_box(target_x, 0.0, 0.0),
                "car_y": 0.0,
                "car_yaw": 0.0,
                "box_x": target_x,
                "box_y": 0.0,
                "box_yaw": 0.0,
            }
        },
    )
    mode, action = teacher_mode_and_action(env)
    if mode != "stop" or np.any(action != 0):
        raise RuntimeError(f"Box in the zone gave {mode} {action}.")
    env.reset(seed=0, options={"start_pose": fixed_evaluation_starts(target_x, 0.0)[0]})
    while True:
        *_, terminated, truncated, info = env.step(teacher_mode_and_action(env)[1])
        if terminated or truncated:
            break
    if not info["success"]:
        raise RuntimeError("The teacher did not solve evaluation start 0.")
    env.close()


def check_mecanum():
    """The mecanum robot: mixer, drive speeds, dead zone, start contact,
    hardware and sensor options, and its teacher."""
    from box_push import (
        MECANUM_GEOMETRY,
        MECANUM_TOP_SPEED,
        MECANUM_TOP_TURN_RATE,
        mecanum_wheel_commands,
    )
    from box_push_mecanum_teacher import teacher_mode_and_action
    from evaluate_box_push import fixed_evaluation_starts

    expected = {
        (1.0, 0.0, 0.0): (1.0, 1.0, 1.0, 1.0),
        (0.0, 1.0, 0.0): (-1.0, 1.0, 1.0, -1.0),
        (0.0, 0.0, 1.0): (-1.0, 1.0, -1.0, 1.0),
        (1.0, 1.0, 0.0): (0.0, 1.0, 1.0, 0.0),
        (0.3, 0.0, 0.1): (0.2, 0.4, 0.2, 0.4),
    }
    for action, wheels in expected.items():
        if not np.allclose(mecanum_wheel_commands(action), wheels):
            raise RuntimeError(
                f"Mixer {action} gave {mecanum_wheel_commands(action)}, expected {wheels}."
            )

    plain = dict(vehicle="mecanum", observe_time_left=False, lidar_noise_std=0.0)
    far = {"car_x": 0.0, "car_y": 0.0, "car_yaw": 0.0, "box_x": 3.0, "box_y": 0.0, "box_yaw": 0.0}

    def drive(action, steps, **settings):
        env = make_environment(BoxPushSettings(**{**plain, **settings}))
        observation, _ = env.reset(seed=4, options={"start_pose": far})
        for _ in range(steps):
            observation, *_ = env.step(np.asarray(action, dtype=np.float32))
        env.close()
        return observation

    env = make_environment(BoxPushSettings(**plain))
    if env.action_space.shape != (3,) or env.observation_space.shape != (42,):
        raise RuntimeError("The mecanum robot needs 3 actions and 42 inputs.")
    if env.unwrapped.model.nv != 9:
        raise RuntimeError("The mecanum chassis should move on x, y and yaw only.")
    env.close()
    # Steady speeds on a free floor: (command - 0.15 friction) x top speed.
    for action, index, scale in (
        ((0.5, 0.0, 0.0), 4, MECANUM_TOP_SPEED),
        ((-0.5, 0.0, 0.0), 4, MECANUM_TOP_SPEED),
        ((0.0, 0.5, 0.0), 5, MECANUM_TOP_SPEED),
        ((0.0, 0.0, 0.3), 6, MECANUM_TOP_TURN_RATE),
    ):
        observation = drive(action, 150)
        value = observation[index]
        wanted = np.sign(sum(action)) * (abs(sum(action)) - 0.15) * scale
        if not np.isclose(value, wanted, rtol=0.03):
            raise RuntimeError(f"Command {action} gave speed {value:.4f}, expected {wanted:.4f}.")
        others = [observation[i] for i in (4, 5, 6) if i != index]
        if max(abs(v) for v in others) > 1e-6:
            raise RuntimeError(f"Command {action} moved the robot on other axes: {others}.")
    if abs(drive((0.1, 0.0, 0.0), 100)[4]) > 0.01:
        raise RuntimeError("A command below the motors' friction should barely move the robot.")
    # Uneven motors make a straight command drift.
    if abs(drive((0.5, 0.0, 0.0), 150, motor_spread=0.15)[6]) < 1e-3:
        raise RuntimeError("Motor spread should make a straight command turn.")

    contact = make_environment(BoxPushSettings(vehicle="mecanum", stage="easy"))
    observation, info = contact.reset(seed=0)
    if not info["bumper_contact"]:
        raise RuntimeError("The mecanum robot should start touching the box.")
    if not np.isclose(observation[7 + 16], MECANUM_GEOMETRY.bumper_front_extent, atol=0.01):
        raise RuntimeError(f"Straight-ahead lidar ray reads {observation[23]:.3f} at contact.")
    contact.close()

    # Hardware and sensor options leave the start and the lidar noise alone.
    base = make_environment(BoxPushSettings(vehicle="mecanum"))
    varied = make_environment(
        BoxPushSettings(vehicle="mecanum", motor_spread=0.15, pose_noise_std=0.003,
                        speed_noise_std=0.03)
    )
    first, base_info = base.reset(seed=11)
    second, varied_info = varied.reset(seed=11)
    if base_info["start_pose"] != varied_info["start_pose"]:
        raise RuntimeError("Hardware options changed the start.")
    if not np.array_equal(first[7:], second[7:]) or np.array_equal(first[:7], second[:7]):
        raise RuntimeError("Pose noise should change only the robot's own inputs.")
    base.close()
    varied.close()
    # A 10 Hz lidar renews 3 or 4 of 32 rays per 10 ms step, every ray once
    # per turn (0.1 s), and a ray not due keeps its reading.
    spinning = make_environment(BoxPushSettings(vehicle="mecanum", lidar_scan_rate_hz=10.0))
    spinning.reset(seed=2)
    inner = spinning.unwrapped
    renewed = np.zeros(32, dtype=int)
    for _ in range(10):
        due = inner._lidar_rays_due()
        if not 3 <= len(due) <= 4:
            raise RuntimeError(f"A 10 Hz lidar renewed {len(due)} rays in one step.")
        renewed[due] += 1
    if not np.all(renewed == 1):
        raise RuntimeError(f"A 10 Hz lidar renewed rays {renewed} times in one turn.")
    previous, _ = spinning.reset(seed=2)
    held = np.ones(32, dtype=bool)
    for _ in range(5):
        before = inner._lidar_head
        observation, *_ = spinning.step(np.ones(3, dtype=np.float32))
        passed = np.arange(int(np.floor(before * 32)) + 1, int(np.floor(inner._lidar_head * 32)) + 1)
        held[passed % 32] = False
        if not np.array_equal(observation[7:39][held], previous[7:39][held]):
            raise RuntimeError("A lidar ray changed before the head passed it.")
    spinning.close()

    # Encoder motors hold the speed asked for, whatever the motors' friction,
    # battery or spread, and move at commands far below the dead zone.
    from box_push import MECANUM_SPEED_COMMAND_MAX, MECANUM_TURN_ARM

    for action, index, wanted, settings in (
        ((0.375, 0.0, 0.0), 4, 0.15, {}),
        ((0.375, 0.0, 0.0), 4, 0.15, {"motor_friction_scale": 2.0}),
        ((0.375, 0.0, 0.0), 4, 0.15, {"motor_voltage_scale": 0.8}),
        ((0.375, 0.0, 0.0), 4, 0.15, {"motor_spread": 0.3, "motor_friction_spread": 0.3}),
        ((0.05, 0.0, 0.0), 4, 0.02, {}),
        ((0.0, -0.375, 0.0), 5, -0.15, {}),
        ((0.0, 0.0, 0.2), 6, 0.2 * MECANUM_SPEED_COMMAND_MAX / MECANUM_TURN_ARM, {}),
    ):
        observation = drive(action, 150, wheel_control="speed", **settings)
        # At 0.02 m/s about one encoder count falls in each 20 ms window, so
        # the speed dithers by a few tenths of a mm/s.
        if not np.isclose(observation[index], wanted, rtol=0.01, atol=0.0005):
            raise RuntimeError(
                f"Encoder motors at {action} with {settings} moved at "
                f"{observation[index]:.4f}, expected {wanted:.4f}."
            )
    try:
        BoxPushSettings(wheel_control="speed")
    except ValueError:
        pass
    else:
        raise RuntimeError("The car accepted encoder speed control.")

    teacher_env = make_environment(BoxPushSettings(vehicle="mecanum", observe_time_left=False))
    target = teacher_env.unwrapped.target
    teacher_env.reset(
        seed=0,
        options={"start_pose": fixed_evaluation_starts(target[0], 0.0, MECANUM_GEOMETRY)[0]},
    )
    while True:
        mode, action = teacher_mode_and_action(teacher_env)
        if action.shape != (3,):
            raise RuntimeError("The mecanum teacher must give three commands.")
        *_, terminated, truncated, info = teacher_env.step(action)
        if terminated or truncated:
            break
    if not info["success"]:
        raise RuntimeError("The mecanum teacher did not solve evaluation start 0.")
    teacher_env.close()
    teacher_env = make_environment(
        BoxPushSettings(vehicle="mecanum", observe_time_left=False, wheel_control="speed")
    )
    teacher_env.reset(
        seed=0,
        options={"start_pose": fixed_evaluation_starts(target[0], 0.0, MECANUM_GEOMETRY)[0]},
    )
    while True:
        *_, terminated, truncated, info = teacher_env.step(
            teacher_mode_and_action(teacher_env)[1]
        )
        if terminated or truncated:
            break
    if not info["success"]:
        raise RuntimeError("The mecanum teacher did not solve start 0 with encoder motors.")
    teacher_env.close()


def main():
    check_reward_penalties()
    check_camera()
    check_action_history()
    check_history_widening()
    check_privileged_inputs()
    check_privileged_critic_policy()
    check_teacher()
    check_mecanum()
    settings = BoxPushSettings(stage="easy")
    model = build_model(settings)
    if model.nu != 6:
        raise RuntimeError(f"Expected six car actuators, found {model.nu}.")
    nominal_model = build_model()
    mismatch_model = build_model(
        BoxPushSettings(box_mass_scale=1.5, friction_scale=0.7)
    )
    box_geom_id = mujoco.mj_name2id(
        nominal_model, mujoco.mjtObj.mjOBJ_GEOM, "push_box"
    )
    mismatch_box_geom_id = mujoco.mj_name2id(
        mismatch_model, mujoco.mjtObj.mjOBJ_GEOM, "push_box"
    )
    tire_geom_id = mujoco.mj_name2id(
        nominal_model, mujoco.mjtObj.mjOBJ_GEOM, "tire_front_left"
    )
    if not np.isclose(nominal_model.geom_friction[box_geom_id, 0], 0.35):
        raise RuntimeError("The carton-box sliding friction was not applied.")
    if nominal_model.geom_friction[tire_geom_id, 0] <= nominal_model.geom_friction[
        box_geom_id, 0
    ]:
        raise RuntimeError("Tire traction must remain higher than box-floor friction.")
    nominal_box = nominal_model.body_mass[
        mujoco.mj_name2id(nominal_model, mujoco.mjtObj.mjOBJ_BODY, "box")
    ]
    mismatch_box = mismatch_model.body_mass[
        mujoco.mj_name2id(mismatch_model, mujoco.mjtObj.mjOBJ_BODY, "box")
    ]
    if not np.isclose(mismatch_box / nominal_box, 1.5):
        raise RuntimeError("The box-mass mismatch setting was not applied.")
    ground_id = mujoco.mj_name2id(
        nominal_model, mujoco.mjtObj.mjOBJ_GEOM, "ground"
    )
    mismatch_ground_id = mujoco.mj_name2id(
        mismatch_model, mujoco.mjtObj.mjOBJ_GEOM, "ground"
    )
    if not np.isclose(
        mismatch_model.geom_friction[mismatch_ground_id, 0]
        / nominal_model.geom_friction[ground_id, 0],
        0.7,
    ):
        raise RuntimeError("The friction mismatch setting was not applied.")
    if not np.isclose(
        mismatch_model.geom_friction[mismatch_box_geom_id, 0]
        / nominal_model.geom_friction[box_geom_id, 0],
        0.7,
    ):
        raise RuntimeError("The mismatch scale did not apply to carton friction.")

    env = BoxPushEnv(settings)
    observation, info = env.reset(seed=7)
    expected_observation_shape = (10 + settings.lidar_num_rays,)
    if (
        observation.shape != expected_observation_shape
        or env.observation_space.shape != expected_observation_shape
    ):
        raise RuntimeError("The LiDAR box-pushing observation has the wrong shape.")
    if info["stage"] != "easy":
        raise RuntimeError("The easy curriculum stage was not reported.")
    if not np.all(np.isfinite(observation)):
        raise RuntimeError("The observation contains non-finite values.")

    far_start = {
        "car_x": 0.0,
        "car_y": 0.0,
        "car_yaw": 0.0,
        "box_x": 20.0,
        "box_y": 0.0,
        "box_yaw": 0.0,
    }
    far_observation, _ = env.reset(
        seed=7, options={"start_pose": far_start}
    )
    if np.any(far_observation[7:-3] < settings.lidar_max_range):
        raise RuntimeError("The LiDAR is detecting the car or an out-of-range box.")

    fixed_start = {
        "car_x": 0.05,
        "car_y": -0.02,
        "car_yaw": 0.05,
        "box_x": 0.25,
        "box_y": 0.0,
        "box_yaw": 0.0,
    }
    observation, info = env.reset(
        seed=7, options={"start_pose": fixed_start}
    )
    if info["start_pose"] != fixed_start:
        raise RuntimeError("The fixed evaluation start pose was not honored.")
    if observation[-1] != 1.0:
        raise RuntimeError("The time-remaining feature must be 1 at reset.")
    lidar_ranges = observation[7:-3]
    if not np.any(lidar_ranges < settings.lidar_max_range):
        raise RuntimeError("The LiDAR failed to return a range for the box.")
    repeated_observation, _ = env.reset(
        seed=7, options={"start_pose": fixed_start}
    )
    if not np.allclose(observation, repeated_observation):
        raise RuntimeError("LiDAR observations are not reproducible from the seed.")

    target_start = {
        "car_x": -0.3,
        "car_y": 0.0,
        "car_yaw": 0.0,
        "box_x": settings.target_x,
        "box_y": settings.target_y,
        "box_yaw": 0.0,
    }
    env.reset(seed=7, options={"start_pose": target_start})
    for step in range(settings.success_hold_steps):
        _, _, terminated, truncated, info = env.step(
            np.zeros(2, dtype=np.float32)
        )
        if terminated != (step + 1 == settings.success_hold_steps) or truncated:
            raise RuntimeError("Target success did not require the configured hold.")

    # A box sliding through the zone faster than success_max_box_speed must not
    # count as success, even while it fits.
    env.reset(seed=7, options={"start_pose": dict(target_start, box_x=settings.target_x - 0.05)})
    slide_joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "box_root")
    env.data.qvel[env.model.jnt_dofadr[slide_joint]] = 0.05
    mujoco.mj_forward(env.model, env.data)
    _, _, _, _, info = env.step(np.zeros(2, dtype=np.float32))
    if info["box_fits_target_zone"] and info["success_steps"] > 0:
        raise RuntimeError("A sliding box started the success hold.")

    partial_target_start = dict(target_start)
    partial_target_start["box_x"] += 0.1
    env.reset(seed=7, options={"start_pose": partial_target_start})
    for _ in range(settings.success_hold_steps):
        _, _, terminated, _, info = env.step(np.zeros(2, dtype=np.float32))
        if terminated or info["box_fits_target_zone"]:
            raise RuntimeError("A partially outside box was accepted in the target.")

    env.reset(seed=7, options={"start_pose": target_start})
    box_joint_id = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, "box_root"
    )
    box_qpos = env.model.jnt_qposadr[box_joint_id]
    box_dof = env.model.jnt_dofadr[box_joint_id]
    env.data.qpos[box_qpos + 2] = 0.15
    env.data.qvel[box_dof + 2] = 0.5
    mujoco.mj_forward(env.model, env.data)
    _, _, terminated, _, info = env.step(np.zeros(2, dtype=np.float32))
    if terminated:
        raise RuntimeError("An airborne box was incorrectly accepted as success.")
    if info["physically_controlled"]:
        raise RuntimeError("Airborne/high-speed motion was not rejected.")

    for _ in range(20):
        observation, reward, terminated, truncated, info = env.step(
            np.zeros(2, dtype=np.float32)
        )
        if not np.isfinite(reward) or not np.all(np.isfinite(observation)):
            raise RuntimeError("The environment emitted non-finite values.")
        if terminated or truncated:
            break
    env.close()

    push_env = BoxPushEnv(BoxPushSettings(stage="easy"))
    push_env.reset(seed=1)
    full_throttle = np.array((1, 0), dtype=np.float32)
    initial_box_x = float(push_env.data.xpos[push_env.box_id, 0])
    for _ in range(35):
        _, _, _, _, info = push_env.step(full_throttle)
    final_box_x = float(push_env.data.xpos[push_env.box_id, 0])
    push_env.close()
    if final_box_x <= initial_box_x + 0.022:
        raise RuntimeError("The car did not move the box under controlled pushing.")
    if info["box_height"] > settings.max_box_height:
        raise RuntimeError("The short push launched the box.")

    noisy_a = ActionNoise(BoxPushEnv(settings), 0.1, seed=3)
    noisy_b = ActionNoise(BoxPushEnv(settings), 0.1, seed=3)
    noisy_a.reset(seed=3)
    noisy_b.reset(seed=3)
    command = np.zeros(2, dtype=np.float32)
    if not np.array_equal(noisy_a.action(command), noisy_b.action(command)):
        raise RuntimeError("Action noise is not reproducible from its seed.")
    noisy_a.close()
    noisy_b.close()

    delayed = ActionLatency(BoxPushEnv(settings), latency_steps=1)
    delayed.reset(seed=0)
    full_throttle = np.array((1, 0), dtype=np.float32)
    delayed.step(full_throttle)
    if not np.allclose(delayed.unwrapped.data.ctrl, 0.0):
        raise RuntimeError("One-step latency did not apply the initial no-op.")
    delayed.step(full_throttle)
    if not np.allclose(delayed.unwrapped.data.ctrl, (1, 1, 1, 1, 0, 0)):
        raise RuntimeError("One-step latency did not apply the delayed action.")
    delayed.close()

    # Car-style controls: throttle drives all four wheels, and full steering
    # reaches the steering joint limit (no clipped part of the action range).
    controls = BoxPushEnv(settings)
    controls.reset(seed=0)
    if controls.action_space.shape != (2,):
        raise RuntimeError("Actions must be [throttle, steering].")
    controls.step(np.array((0.4, 1.0), dtype=np.float32))
    expected = (0.4, 0.4, 0.4, 0.4, 0.55, 0.55)
    if not np.allclose(controls.data.ctrl, expected, atol=1e-6):
        raise RuntimeError(f"Unexpected actuator commands {controls.data.ctrl}.")
    controls.close()
    # The throttle cap clips the drive command only; steering keeps its range.
    capped = BoxPushEnv(BoxPushSettings(stage="easy", throttle_limit=0.25))
    capped.reset(seed=0)
    for action, throttle in (((1.0, 1.0), 0.25), ((-0.6, 1.0), -0.25), ((0.1, 1.0), 0.1)):
        capped.step(np.array(action, dtype=np.float32))
        expected = (throttle,) * 4 + (0.55, 0.55)
        if not np.allclose(capped.data.ctrl, expected, atol=1e-6):
            raise RuntimeError(f"Throttle cap gave actuator commands {capped.data.ctrl}.")
    capped.close()
    for bad_limit in (0.0, 1.5, float("nan")):
        try:
            BoxPushSettings(throttle_limit=bad_limit)
        except ValueError:
            continue
        raise RuntimeError(f"throttle_limit {bad_limit} was accepted.")
    composed = make_environment(
        settings, latency_steps=1, action_noise_std=0.05, noise_seed=5
    )
    composed.reset(seed=5)
    composed.step(np.zeros(2, dtype=np.float32))
    composed.close()
    print(
        "Box-pushing LiDAR, camera, physics, fixed-start, noise, latency and "
        "mecanum robot checks passed."
    )


if __name__ == "__main__":
    main()
