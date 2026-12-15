import argparse
import dataclasses
import json
import math
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    CheckpointCallback,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from box_push import BoxPushSettings, make_environment, privileged_input_slice
from box_push_policy import (
    PrivilegedCriticPolicy,
    TimeHiddenActorMultiInputPolicy,
    TimeHiddenActorPolicy,
)

DEFAULTS = BoxPushSettings()


def make_env(rank, settings, monitor_dir, latency_steps, action_noise_std,
             append_monitor=False, action_history_steps=0):
    def initialize():
        env = make_environment(
            settings,
            latency_steps=latency_steps,
            action_noise_std=action_noise_std,
            action_history_steps=action_history_steps,
        )
        filename = monitor_dir / f"worker_{rank}"
        # A resumed run appends to the episode log it continues: Monitor's
        # default reopens the file in "w" mode and erases the episodes before
        # the checkpoint. The appended rows restart the "t" column at 0.
        append = append_monitor and Path(f"{filename}.{Monitor.EXT}").is_file()
        return Monitor(env, filename=str(filename), override_existing=not append)

    return initialize


def make_vector_env(
    num_envs, settings, monitor_dir, latency_steps, action_noise_std,
    append_monitor=False, action_history_steps=0,
):
    monitor_dir.mkdir(parents=True, exist_ok=True)
    return SubprocVecEnv(
        [
            make_env(
                rank, settings, monitor_dir, latency_steps, action_noise_std,
                append_monitor, action_history_steps,
            )
            for rank in range(num_envs)
        ],
        start_method="spawn",
    )


# First layers of the MlpPolicy actor and critic: the only weights that see
# the observation directly (its features extractor just flattens).
FIRST_LAYER_KEYS = (
    "mlp_extractor.policy_net.0.weight",
    "mlp_extractor.value_net.0.weight",
)


def add_action_history_inputs(source_path, destination_path, observation_space):
    """Save a copy of a model that also takes ActionHistory's inputs.

    The copy's first actor and critic layers get a zero weight for each new
    input, inserted where ActionHistory puts the history (in front of the
    last, time-left, feature), so the copy acts and values states exactly as
    the source does until training changes those weights. The optimizer's
    running moments get zeros in the same places, and everything else (step
    count, other weights, the rest of the optimizer state) is copied
    unchanged, so the copy continues like a plain resume of the source.
    Returns the largest difference between the two models' action means and
    values on random observations, which should be about 1e-7.
    """
    source = PPO.load(str(source_path), device="cpu")
    model = PPO.load(str(source_path), device="cpu")
    old_size = model.observation_space.shape[0]
    added = observation_space.shape[0] - old_size
    if len(observation_space.shape) != 1 or added <= 0:
        raise ValueError(
            f"Cannot widen a {model.observation_space.shape} observation to "
            f"{observation_space.shape}."
        )
    insert_at = old_size - 1
    names = [name for name, _ in model.policy.named_parameters()]
    policy_state = model.policy.state_dict()
    optimizer_state = model.policy.optimizer.state_dict()

    def widen(tensor):
        widened = torch.zeros(
            (tensor.shape[0], tensor.shape[1] + added), dtype=tensor.dtype
        )
        widened[:, :insert_at] = tensor[:, :insert_at]
        widened[:, insert_at + added :] = tensor[:, insert_at:]
        return widened

    for key in FIRST_LAYER_KEYS:
        if key not in policy_state or policy_state[key].shape[1] != old_size:
            raise ValueError(
                f"{source_path} is not an MlpPolicy model with {key} reading "
                f"the {old_size}-value observation."
            )
        policy_state[key] = widen(policy_state[key])
        moments = optimizer_state["state"].get(names.index(key), {})
        for moment in ("exp_avg", "exp_avg_sq"):
            if moment in moments:
                moments[moment] = widen(moments[moment])
    model.observation_space = observation_space
    model._setup_model()
    model.policy.load_state_dict(policy_state)
    model.policy.optimizer.load_state_dict(optimizer_state)

    generator = torch.Generator().manual_seed(0)
    old_observations = torch.randn((256, old_size), generator=generator)
    history = torch.rand((256, added), generator=generator) * 2 - 1
    new_observations = torch.cat(
        (
            old_observations[:, :insert_at],
            history,
            old_observations[:, insert_at:],
        ),
        dim=1,
    )
    with torch.no_grad():
        difference = max(
            float(
                (
                    source.policy.get_distribution(old_observations).distribution.mean
                    - model.policy.get_distribution(new_observations).distribution.mean
                ).abs().max()
            ),
            float(
                (
                    source.policy.predict_values(old_observations)
                    - model.policy.predict_values(new_observations)
                ).abs().max()
            ),
        )
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(destination_path))
    return difference


def load_history(history_path, resume_at):
    """History rows a run continues from: none for a fresh run, even in a
    reused folder, and for a resumed run only rows up to its checkpoint (later
    rows describe weights that were lost)."""
    if resume_at is None or not history_path.is_file():
        return [], []
    rows = json.loads(history_path.read_text(encoding="utf-8"))
    kept = [row for row in rows if row["timesteps"] <= resume_at]
    dropped = [row for row in rows if row["timesteps"] > resume_at]
    return kept, dropped


# Validation starts are reset seeds for the randomized stage, far from the
# small seeds the training environments use. They sample the training
# distribution, so they differ from the fixed evaluation grid in
# evaluate_box_push.py, which must not be used to choose a model.
VALIDATION_SEED_BASE = 1_000_000


def linear_learning_rate(initial, stage_start, stage_end, total):
    """Learning-rate schedule that falls linearly to 0 over the whole run.

    SB3 passes progress p = 1 - steps / end, where steps and end are counted
    from stage_start: the first learn() call (the easy stage) has its own
    0..easy_steps range. A later call that continues the step count (the
    randomized stage, or a resumed run) counts from 0 to --timesteps, so it
    uses stage_start=0. Mapping p back to the global step keeps one straight
    line from `initial` at step 0 to 0 at step `total` across both stages.
    """

    def schedule(progress_remaining):
        step = stage_end - progress_remaining * (stage_end - stage_start)
        return initial * max(0.0, 1.0 - step / total)

    return schedule


class ValidationCallback(BaseCallback):
    """Score the deterministic policy on fixed validation starts and keep the best.

    Runs every `every` environment steps (by the global step count, so a
    resumed run keeps its schedule). The best model is ranked by success rate,
    then mean return, and saved to `best_path`; the history is rewritten to
    `history_path` after every validation, so a stopped run keeps it, and a
    run resumed from step `resume_at` continues from its rows up to that step.
    """

    def __init__(self, every, num_starts, settings, latency_steps,
                 action_noise_std, best_path, history_path, resume_at=None,
                 action_history_steps=0):
        super().__init__()
        self.every = every
        self.num_starts = num_starts
        self.settings = settings
        self.latency_steps = latency_steps
        self.action_noise_std = action_noise_std
        self.action_history_steps = action_history_steps
        self.best_path = best_path
        self.history_path = history_path
        self.history, dropped = load_history(history_path, resume_at)
        if any(row.get("saved_as_best") for row in dropped):
            print(
                f"Warning: {best_path} may hold a model saved after the "
                "checkpoint, which the history no longer lists, until this "
                "run saves a better one.",
                flush=True,
            )
        self.next_validation = None

    @property
    def best(self):
        if not self.history:
            return None
        return max(
            self.history, key=lambda row: (row["success_rate"], row["mean_return"])
        )

    def _on_training_start(self):
        steps = self.num_timesteps
        self.next_validation = (steps // self.every + 1) * self.every
        # A run stopped during a validation resumes from the checkpoint saved
        # just before it, exactly on a multiple of `every`. Score that
        # checkpoint now, or it could never be chosen as best.
        if (
            steps > 0
            and steps % self.every == 0
            and all(row["timesteps"] != steps for row in self.history)
        ):
            self.validate()

    def _on_step(self):
        if self.num_timesteps >= self.next_validation:
            self.validate()
            self.next_validation = (
                self.num_timesteps // self.every + 1
            ) * self.every
        return True

    def validate(self):
        successes, returns = 0, []
        for index in range(self.num_starts):
            seed = VALIDATION_SEED_BASE + index
            env = make_environment(
                self.settings,
                latency_steps=self.latency_steps,
                action_noise_std=self.action_noise_std,
                noise_seed=seed,
                action_history_steps=self.action_history_steps,
            )
            observation, _ = env.reset(seed=seed)
            episode_return, done = 0.0, False
            while not done:
                action, _ = self.model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, _ = env.step(action)
                episode_return += float(reward)
                done = terminated or truncated
            env.close()
            successes += int(terminated)
            returns.append(episode_return)
        previous_best = self.best
        row = {
            "timesteps": int(self.num_timesteps),
            "success_rate": successes / self.num_starts,
            "mean_return": sum(returns) / len(returns),
        }
        self.history.append(row)
        if previous_best is None or (
            row["success_rate"], row["mean_return"]
        ) > (previous_best["success_rate"], previous_best["mean_return"]):
            self.best_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self.best_path))
            row["saved_as_best"] = True
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        self.history_path.write_text(
            json.dumps(self.history, indent=2) + "\n", encoding="utf-8"
        )
        self.logger.record("validation/success_rate", row["success_rate"])
        self.logger.record("validation/mean_return", row["mean_return"])
        print(
            f"Validation at {row['timesteps']} steps: success "
            f"{row['success_rate']:.0%}, mean return {row['mean_return']:.2f}"
            + (" (new best)" if row.get("saved_as_best") else ""),
            flush=True,
        )


class WideningStartsCallback(BaseCallback):
    """Widen the training starts' box distance as the policy succeeds.

    Replaces the fixed easy start and the jump to the full randomized range:
    policies trained on the single easy start learned a fixed-length push
    that did not transfer to farther starts (reward audit, 2026-12-07).
    Training starts sample the box distance from
    [randomized_box_distance_min, current max]. After a rollout the max grows
    by `step` once `min_episodes` episodes have finished since the last
    change and at least `success_threshold` of them succeeded. It also never
    lags a stepwise line from `start_max` at step 0 to `final_max` at
    `full_at` steps, so a seed that stalls still trains on the full range.
    Every change is appended to `history_path`; a run resumed from step
    `resume_at` continues from the last entry up to that step.
    """

    def __init__(self, start_max, final_max, step, success_threshold,
                 min_episodes, full_at, history_path, resume_at=None):
        super().__init__()
        self.start_max = start_max
        self.final_max = final_max
        self.step = step
        self.success_threshold = success_threshold
        self.min_episodes = min_episodes
        self.full_at = full_at
        self.history_path = history_path
        self.history, _ = load_history(history_path, resume_at)
        self.current_max = (
            self.history[-1]["distance_max"] if self.history else start_max
        )
        self.episodes = 0
        self.successes = 0

    def _scheduled_max(self):
        increments = round((self.final_max - self.start_max) / self.step)
        done = math.floor(min(1.0, self.num_timesteps / self.full_at) * increments)
        return min(self.final_max, self.start_max + done * self.step)

    def _apply(self, distance_max, reason, success_rate):
        self.current_max = round(min(self.final_max, distance_max), 6)
        self.training_env.env_method("set_box_distance_max", self.current_max)
        self.history.append(
            {
                "timesteps": int(self.num_timesteps),
                "distance_max": self.current_max,
                "reason": reason,
                "episodes": self.episodes,
                "success_rate": success_rate,
            }
        )
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        self.history_path.write_text(
            json.dumps(self.history, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"Curriculum at {self.num_timesteps} steps: box up to "
            f"{self.current_max:.2f} m before the target ({reason})",
            flush=True,
        )
        self.episodes = 0
        self.successes = 0

    def _on_training_start(self):
        self._apply(
            max(self.current_max, self._scheduled_max()),
            "resume" if self.history else "start",
            None,
        )

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.episodes += 1
                self.successes += int(bool(info.get("success", False)))
        return True

    def _on_rollout_end(self):
        self.logger.record("curriculum/box_distance_max", self.current_max)
        rate = self.successes / self.episodes if self.episodes else None
        if (
            self.current_max < self.final_max
            and self.episodes >= self.min_episodes
            and rate >= self.success_threshold
        ):
            self._apply(self.current_max + self.step, "success", rate)
        scheduled = self._scheduled_max()
        if scheduled > self.current_max + 1e-9:
            self._apply(scheduled, "schedule", rate)


class LeaveCutStartCallback(BaseCallback):
    """Switch the leave cut on once training reaches `from_steps`.

    Started at step 0, the cut values the rest of an episode at a critic
    that still starts near 0, so a seed can learn to back away and trigger
    it before the critic learns that idling is worth about -10 (reward
    analysis doc, Stage 2 seed 1). The training environments start with the
    cut off; between rollouts, once the step count reaches `from_steps`, this
    sets it to `distance`. A run resumed past `from_steps` has it on from
    its first step.
    """

    def __init__(self, distance, from_steps):
        super().__init__()
        self.distance = distance
        self.from_steps = from_steps
        self.switched_on_at = None

    def _switch_on(self, reason):
        self.training_env.env_method("set_leave_box_distance", self.distance)
        self.switched_on_at = int(self.num_timesteps)
        print(
            f"Leave cut on at {self.num_timesteps} steps: {self.distance} m "
            f"({reason})",
            flush=True,
        )

    def _on_training_start(self):
        if self.num_timesteps >= self.from_steps:
            self._switch_on("resume")

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        if self.switched_on_at is None and self.num_timesteps >= self.from_steps:
            self._switch_on("schedule")
        self.logger.record("leave_cut/on", float(self.switched_on_at is not None))


class StopAtStepsCallback(BaseCallback):
    """End training once the step count reaches `stop_at`.

    The learning-rate and curriculum schedules still run to --timesteps, so a
    branch resumed from a checkpoint trains part of the way under the same
    schedules as the run it branches from (reward analysis doc, review after
    run 23).
    """

    def __init__(self, stop_at):
        super().__init__()
        self.stop_at = stop_at

    def _on_step(self):
        return self.num_timesteps < self.stop_at


class ActionNoiseCapCallback(BaseCallback):
    """Hold each action's noise at or below its cap from its start step on.

    PPO's Gaussian policy learns one noise level per action (throttle,
    steering), and the entropy bonus pushes it up. In run 24 one seed's
    throttle noise stopped falling at about 0.5, while the throttle that moves
    the box at its legal speed lies in a band about 0.1 wide (reward analysis
    doc, run 24 result). Training samples noisy actions, but validation,
    evaluation and the real car take the noise-free one, and run 26's models
    drive very differently with and without their noise (reward analysis doc,
    fine-tune test). Before each rollout from an action's start step on, this
    lowers that action's log standard deviation to log(cap) if it is above
    it, and once more when training ends, so the saved model keeps the cap.
    An action whose cap is 0 keeps its learned noise.
    """

    NAMES = ("throttle", "steering")

    def __init__(self, caps, from_steps):
        super().__init__()
        self.caps = tuple(caps)
        self.from_steps = tuple(from_steps)
        self.capped_from = [None] * len(self.caps)

    def _clamp(self):
        steps = int(self.model.num_timesteps)
        for index, (cap, start) in enumerate(zip(self.caps, self.from_steps)):
            if cap <= 0 or steps < start:
                continue
            with torch.no_grad():
                self.model.policy.log_std[index].clamp_(max=math.log(cap))
            if self.capped_from[index] is None:
                self.capped_from[index] = steps
                print(
                    f"{self.NAMES[index].capitalize()} noise capped at {cap} "
                    f"from {steps} steps",
                    flush=True,
                )

    def _on_training_start(self):
        self._clamp()

    def _on_rollout_start(self):
        self._clamp()

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        noise = self.model.policy.log_std.detach().exp()
        for index, name in enumerate(self.NAMES):
            self.logger.record(f"noise/{name}", float(noise[index]))

    def _on_training_end(self):
        self._clamp()


class FreezeActorCallback(BaseCallback):
    """Train only the critic until `steps` training steps.

    A model from teach_box_push.py arrives with an actor taught by imitation
    and an untrained critic. PPO's first updates would follow advantages made
    of that critic's noise and could undo what the actor learned (reward
    analysis doc, "Toward 100% with no delay", pilot). Until `steps`, the
    actor's weights and its noise level get no updates, and the critic's
    targets use `gae_lambda` (1.0: the rewards actually collected to the end
    of each rollout, which teach a new critic faster than its own estimates
    do). From the first rollout that starts at or past `steps`, everything
    trains, with the run's own GAE lambda.
    """

    def __init__(self, steps, gae_lambda):
        super().__init__()
        self.steps = steps
        self.gae_lambda = gae_lambda
        self.frozen = False
        self.released_at = None
        self._run_gae_lambda = None

    def _actor_parameters(self):
        policy = self.model.policy
        parameters = [
            policy.log_std,
            *policy.action_net.parameters(),
            *policy.mlp_extractor.policy_net.parameters(),
        ]
        if not policy.share_features_extractor:
            parameters += list(policy.pi_features_extractor.parameters())
        return parameters

    def _set_frozen(self, frozen):
        for parameter in self._actor_parameters():
            parameter.requires_grad_(not frozen)
        gae_lambda = self.gae_lambda if frozen else self._run_gae_lambda
        self.model.gae_lambda = gae_lambda
        self.model.rollout_buffer.gae_lambda = gae_lambda
        self.frozen = frozen

    def _on_training_start(self):
        self._run_gae_lambda = self.model.gae_lambda
        if self.model.num_timesteps < self.steps:
            self._set_frozen(True)
            print(
                f"Actor frozen until {self.steps} steps; critic targets use "
                f"GAE lambda {self.gae_lambda} until then",
                flush=True,
            )

    def _on_rollout_start(self):
        if self.frozen and self.model.num_timesteps >= self.steps:
            self._set_frozen(False)
            self.released_at = int(self.model.num_timesteps)
            print(f"Actor released at {self.released_at} steps", flush=True)

    def _on_step(self):
        return True

    def _on_training_end(self):
        if self.frozen:
            self._set_frozen(False)


def main():
    parser = argparse.ArgumentParser(
        description="Train PPO on the configurable MuJoCo box-pushing environment."
    )
    parser.add_argument("--timesteps", type=int, default=1_500_000)
    parser.add_argument(
        "--easy-steps",
        type=int,
        help="Steps on the single easy start (default 250000; 0 with --curriculum widening).",
    )
    parser.add_argument(
        "--curriculum",
        choices=("fixed", "widening"),
        default="fixed",
        help=(
            "fixed: --easy-steps on the single easy start, then the full "
            "randomized range. widening: randomized starts from the first "
            "step, with the farthest box distance growing from "
            "--curriculum-start-max to --randomized-box-distance-max "
            "(WideningStartsCallback)."
        ),
    )
    parser.add_argument("--curriculum-start-max", type=float, default=0.15)
    parser.add_argument("--curriculum-step", type=float, default=0.05)
    parser.add_argument(
        "--curriculum-success",
        type=float,
        default=0.5,
        help="Share of finished training episodes that must succeed before the range widens.",
    )
    parser.add_argument("--curriculum-min-episodes", type=int, default=64)
    parser.add_argument(
        "--curriculum-full-at",
        type=int,
        default=1_500_000,
        help="Step by which the range reaches full width even if the success rate does not.",
    )
    parser.add_argument(
        "--leave-box-distance",
        type=float,
        default=0.0,
        help=(
            "Training episodes only: end an episode once the car has stayed "
            "more than this far from the box (m, the gap beyond face-on "
            "contact) for --leave-box-time seconds. It ends like the time "
            "limit, so leaving keeps the value of idling (reward analysis "
            "doc, option 2), unless --leave-box-penalty makes it a hard end. "
            "0 disables it; validation and evaluation never use it."
        ),
    )
    parser.add_argument("--leave-box-time", type=float, default=1.0)
    parser.add_argument(
        "--leave-box-penalty",
        type=float,
        default=0.0,
        help=(
            "With --leave-box-distance: make the leave cut a hard end "
            "charged this much instead of a time-limit-style cut (reward "
            "analysis doc, run 21). 10 matches the value of idling at "
            "gamma 0.999. 0 keeps the time-limit-style cut."
        ),
    )
    parser.add_argument(
        "--leave-box-from-steps",
        type=int,
        default=0,
        help=(
            "With --leave-box-distance: keep the leave cut off until training "
            "reaches this many steps, then switch it on between rollouts. "
            "Started at once, a seed can learn to back away and trigger it "
            "before the critic learns what idling is worth (reward analysis "
            "doc, Stage 2 seed 1). 0 starts it at once."
        ),
    )
    parser.add_argument(
        "--throttle-limit",
        type=float,
        default=DEFAULTS.throttle_limit,
        help=(
            "Clip the throttle command to +/- this value (reward analysis "
            "doc, option 3). At 0.25 a steady push keeps the box under its "
            "speed limit and the car under its own. 1.0 is no cap. "
            "Evaluation and the viewer need the same value."
        ),
    )
    parser.add_argument(
        "--stop-at-steps",
        type=int,
        default=0,
        help=(
            "Stop once training reaches this many steps, while the "
            "learning-rate and curriculum schedules still run to "
            "--timesteps: for branch tests that resume a checkpoint and train "
            "only part of the way. 0 trains to --timesteps."
        ),
    )
    parser.add_argument(
        "--throttle-noise-cap",
        type=float,
        default=0.0,
        help=(
            "From --throttle-noise-cap-from-steps on, hold the throttle's "
            "action noise (the policy's standard deviation) at or below this "
            "value; steering keeps its learned noise unless --steer-noise-cap "
            "is set. Training only: deterministic actions don't use the noise. "
            "0 leaves it as learned (reward analysis doc, run 24 result)."
        ),
    )
    parser.add_argument(
        "--throttle-noise-cap-from-steps",
        type=int,
        default=0,
        help="The training step from which --throttle-noise-cap applies.",
    )
    parser.add_argument(
        "--steer-noise-cap",
        type=float,
        default=0.0,
        help=(
            "From --steer-noise-cap-from-steps on, hold the steering's action "
            "noise at or below this value, as --throttle-noise-cap does for "
            "the throttle. Training only. 0 leaves it as learned (reward "
            "analysis doc, fine-tune test)."
        ),
    )
    parser.add_argument(
        "--steer-noise-cap-from-steps",
        type=int,
        default=0,
        help="The training step from which --steer-noise-cap applies.",
    )
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=100_000,
        help="Save a checkpoint every N total environment steps (0 disables).",
    )
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--hide-time-left",
        action="store_true",
        help=(
            "Hold the time-left feature at 0 for policy and critic alike "
            "(reward analysis doc, option 5). Evaluate and watch the model "
            "with --hide-time-left too."
        ),
    )
    parser.add_argument(
        "--hide-time-from-actor",
        action="store_true",
        help=(
            "Give the time-remaining feature to the critic only "
            "(box_push_policy.py). An actor that sees it uses it as a clock, "
            "but hiding it was worse: one seed at 3M steps scored 0/20 on the "
            "evaluation starts against 11/20 with it visible (2026-12-07)."
        ),
    )
    parser.add_argument(
        "--privileged-critic",
        action="store_true",
        help=(
            "Add values only the simulator knows (true box pose, contact, "
            "success hold count; box_push.PRIVILEGED_INPUTS) to the "
            "observation for the critic, hidden from the actor by "
            "box_push_policy.PrivilegedCriticPolicy (reward analysis doc, "
            "'Toward 100%% with no delay', option C). For models from "
            "teach_box_push.py. Evaluate and watch the model with "
            "--privileged-critic too."
        ),
    )
    parser.add_argument(
        "--freeze-actor-steps",
        type=int,
        default=0,
        help=(
            "Train only the critic until this many steps "
            "(FreezeActorCallback), for a --resume-from model whose actor "
            "was taught by teach_box_push.py and whose critic is untrained. "
            "0 trains both from the start."
        ),
    )
    parser.add_argument(
        "--freeze-actor-gae-lambda",
        type=float,
        default=1.0,
        help="GAE lambda of the critic's targets while the actor is frozen.",
    )
    parser.add_argument(
        "--lr-schedule",
        choices=("linear", "constant"),
        default="linear",
        help=(
            "linear: fall to 0 at --timesteps, so late updates are small and "
            "a nearly learned skill is not overwritten (with a constant rate "
            "the stopping behaviour swung between 0%% and 90%% success from "
            "one checkpoint to the next)."
        ),
    )
    parser.add_argument(
        "--validate-every",
        type=int,
        default=100_000,
        help=(
            "Score the policy on validation starts every N steps in the "
            "randomized stage and keep the best model (0 disables)."
        ),
    )
    parser.add_argument("--validation-starts", type=int, default=20)
    parser.add_argument(
        "--resume-from",
        type=Path,
        help=(
            "Continue training from a saved PPO model or checkpoint (weights, "
            "optimizer state and step count), up to --timesteps in total. The "
            "easy stage is skipped once the checkpoint is past it. Environment "
            "random streams restart from --seed, so the result is not "
            "identical to an uninterrupted run; a different --seed branches "
            "the run."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("ppo_box_push.zip"),
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path(__file__).with_name("runs") / "box_push",
    )
    parser.add_argument("--target-x", type=float, default=DEFAULTS.target_x)
    parser.add_argument("--target-y", type=float, default=DEFAULTS.target_y)
    parser.add_argument("--success-radius", type=float, default=DEFAULTS.success_radius)
    parser.add_argument("--success-hold-steps", type=int, default=DEFAULTS.success_hold_steps)
    parser.add_argument("--max-steps", type=int, default=DEFAULTS.max_steps)
    parser.add_argument("--frame-skip", type=int, default=DEFAULTS.frame_skip)
    parser.add_argument("--latency-steps", type=int, default=0)
    parser.add_argument(
        "--action-history",
        type=int,
        default=0,
        help=(
            "Add the last N commands (throttle, steering), as the policy sent "
            "them, to the observation (box_push.ActionHistory), so that under "
            "a control delay it can see what is still on its way; N x 10 ms "
            "should cover the largest delay. A --resume-from checkpoint "
            "trained without them is widened first: the new inputs start with "
            "zero weight, so training starts from exactly the old policy. "
            "Evaluate and watch the model with the same value. 0 = off."
        ),
    )
    parser.add_argument("--noise-std", type=float, default=0.0)
    parser.add_argument("--box-mass-scale", type=float, default=DEFAULTS.box_mass_scale)
    parser.add_argument("--friction-scale", type=float, default=DEFAULTS.friction_scale)
    parser.add_argument("--box-floor-friction", type=float, default=DEFAULTS.box_floor_friction)
    parser.add_argument("--max-box-speed", type=float, default=DEFAULTS.max_box_speed)
    parser.add_argument("--car-speed-limit", type=float, default=DEFAULTS.car_speed_limit)
    parser.add_argument("--car-speed-penalty-per-second", type=float, default=DEFAULTS.car_speed_penalty_per_second)
    parser.add_argument("--target-overshoot-penalty", type=float, default=DEFAULTS.target_overshoot_penalty)
    parser.add_argument("--uncontrolled-box-penalty", type=float, default=DEFAULTS.uncontrolled_box_penalty)
    parser.add_argument("--success-max-box-speed", type=float, default=DEFAULTS.success_max_box_speed)
    parser.add_argument("--lidar-num-rays", type=int, default=DEFAULTS.lidar_num_rays)
    parser.add_argument("--lidar-max-range", type=float, default=DEFAULTS.lidar_max_range)
    parser.add_argument("--lidar-noise-std", type=float, default=DEFAULTS.lidar_noise_std)
    parser.add_argument("--easy-box-distance", type=float, default=DEFAULTS.easy_box_distance)
    parser.add_argument("--randomized-box-distance-min", type=float, default=DEFAULTS.randomized_box_distance_min)
    parser.add_argument("--randomized-box-distance-max", type=float, default=DEFAULTS.randomized_box_distance_max)
    parser.add_argument("--box-progress-reward-scale", type=float, default=DEFAULTS.box_progress_reward_scale)
    parser.add_argument(
        "--alignment-reward-scale",
        type=float,
        default=DEFAULTS.alignment_reward_scale,
        help=(
            "Training episodes only: reward per metre the box's sideways "
            "offset from the target shrinks, charged per metre it grows "
            "(reward analysis doc, option 6). 0 turns it off."
        ),
    )
    parser.add_argument(
        "--camera",
        action="store_true",
        help="Add the car's forward RGB camera to the observation.",
    )
    parser.add_argument("--camera-width", type=int, default=DEFAULTS.camera_width)
    parser.add_argument("--camera-height", type=int, default=DEFAULTS.camera_height)
    args = parser.parse_args()
    if args.timesteps <= 0 or args.num_envs <= 0:
        parser.error("--timesteps and --num-envs must be positive.")
    if args.checkpoint_every < 0:
        parser.error("--checkpoint-every must be non-negative.")
    if args.validate_every < 0 or args.validation_starts <= 0:
        parser.error(
            "--validate-every must be non-negative and --validation-starts positive."
        )
    if not (math.isfinite(args.learning_rate) and args.learning_rate > 0):
        parser.error("--learning-rate must be positive.")
    if args.easy_steps is None:
        args.easy_steps = 250_000 if args.curriculum == "fixed" else 0
    elif args.curriculum == "widening" and args.easy_steps:
        parser.error("--curriculum widening replaces the easy stage; leave --easy-steps at 0.")
    if args.curriculum == "widening" and not (
        args.randomized_box_distance_min
        <= args.curriculum_start_max
        <= args.randomized_box_distance_max
        and args.curriculum_step > 0
        and 0 < args.curriculum_success <= 1
        and args.curriculum_min_episodes > 0
        and args.curriculum_full_at > 0
    ):
        parser.error(
            "--curriculum-start-max must lie within the randomized box distances, "
            "and the other curriculum settings must be positive (success at most 1)."
        )
    if not 0 <= args.easy_steps < args.timesteps:
        parser.error("--easy-steps must be non-negative and less than --timesteps.")
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("--seed must be between 0 and 2^32 - 1.")
    if args.latency_steps < 0 or args.noise_std < 0:
        parser.error("Latency and noise settings must be non-negative.")
    if args.action_history < 0:
        parser.error("--action-history must be 0 (off) or positive.")
    if args.action_history and args.camera:
        parser.error("--action-history supports vector observations only, not --camera.")
    if not all(
        math.isfinite(value)
        for value in (args.target_x, args.target_y, args.noise_std)
    ):
        parser.error("Target coordinates and noise standard deviation must be finite.")
    try:
        BoxPushSettings(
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
            easy_box_distance=args.easy_box_distance,
            randomized_box_distance_min=args.randomized_box_distance_min,
            randomized_box_distance_max=args.randomized_box_distance_max,
            box_progress_reward_scale=args.box_progress_reward_scale,
            leave_box_distance=args.leave_box_distance,
            observe_time_left=not args.hide_time_left,
            leave_box_time_s=args.leave_box_time,
            leave_box_penalty=args.leave_box_penalty,
            throttle_limit=args.throttle_limit,
            alignment_reward_scale=args.alignment_reward_scale,
        )
    except ValueError as error:
        parser.error(str(error))
    if args.stop_at_steps < 0 or args.stop_at_steps >= args.timesteps:
        parser.error("--stop-at-steps must be 0 or below --timesteps.")
    if args.leave_box_penalty > 0 and args.leave_box_distance <= 0:
        parser.error("--leave-box-penalty needs --leave-box-distance above 0.")
    if args.leave_box_from_steps < 0:
        parser.error("--leave-box-from-steps must be non-negative.")
    if args.leave_box_from_steps > 0 and args.leave_box_distance <= 0:
        parser.error("--leave-box-from-steps needs --leave-box-distance above 0.")
    if args.leave_box_from_steps > 0 and args.easy_steps > 0:
        parser.error(
            "--leave-box-from-steps applies to the randomized stage only; "
            "use it with --easy-steps 0."
        )
    for name in ("throttle", "steer"):
        cap = getattr(args, f"{name}_noise_cap")
        from_steps = getattr(args, f"{name}_noise_cap_from_steps")
        if not (math.isfinite(cap) and cap >= 0):
            parser.error(f"--{name}-noise-cap must be 0 (off) or positive.")
        if from_steps < 0:
            parser.error(f"--{name}-noise-cap-from-steps must be non-negative.")
        if from_steps > 0 and cap == 0:
            parser.error(
                f"--{name}-noise-cap-from-steps needs --{name}-noise-cap."
            )
        if cap > 0 and args.easy_steps > 0:
            parser.error(
                f"--{name}-noise-cap applies to the randomized stage only; "
                "use it with --easy-steps 0."
            )
    if args.resume_from is not None and not args.resume_from.is_file():
        parser.error(f"--resume-from file not found: {args.resume_from}")
    if args.privileged_critic and (
        args.camera or args.action_history or args.hide_time_from_actor
    ):
        parser.error(
            "--privileged-critic supports vector observations without "
            "--action-history or --hide-time-from-actor."
        )
    if args.freeze_actor_steps < 0 or args.freeze_actor_steps >= args.timesteps:
        parser.error("--freeze-actor-steps must be 0 or below --timesteps.")
    if not 0 < args.freeze_actor_gae_lambda <= 1:
        parser.error("--freeze-actor-gae-lambda must be in (0, 1].")

    run_dir = args.log_dir / f"seed_{args.seed}"
    tensorboard_dir = run_dir / "tensorboard"
    seed_settings = {
        "target_x": args.target_x,
        "target_y": args.target_y,
        "success_radius": args.success_radius,
        "success_hold_steps": args.success_hold_steps,
        "max_steps": args.max_steps,
        "frame_skip": args.frame_skip,
        "max_box_speed": args.max_box_speed,
        "box_mass_scale": args.box_mass_scale,
        "friction_scale": args.friction_scale,
        "box_floor_friction": args.box_floor_friction,
        "car_speed_limit": args.car_speed_limit,
        "car_speed_penalty_per_second": args.car_speed_penalty_per_second,
        "target_overshoot_penalty": args.target_overshoot_penalty,
        "uncontrolled_box_penalty": args.uncontrolled_box_penalty,
        "success_max_box_speed": args.success_max_box_speed,
        "lidar_num_rays": args.lidar_num_rays,
        "lidar_max_range": args.lidar_max_range,
        "lidar_noise_std": args.lidar_noise_std,
        "camera": args.camera,
        "camera_width": args.camera_width,
        "camera_height": args.camera_height,
        "easy_box_distance": args.easy_box_distance,
        "randomized_box_distance_min": args.randomized_box_distance_min,
        "randomized_box_distance_max": args.randomized_box_distance_max,
        "box_progress_reward_scale": args.box_progress_reward_scale,
        "observe_time_left": not args.hide_time_left,
        "throttle_limit": args.throttle_limit,
        "privileged_critic_inputs": args.privileged_critic,
    }
    # Settings for the training environments only; validation keeps the
    # randomized settings without them.
    training_only_settings = {
        "leave_box_distance": args.leave_box_distance,
        "leave_box_time_s": args.leave_box_time,
        "leave_box_penalty": args.leave_box_penalty,
        "alignment_reward_scale": args.alignment_reward_scale,
    }
    ppo_kwargs = {
        # Camera observations are a dict (state vector + image), which needs
        # the multi-input policy with its CNN image encoder.
        # --hide-time-from-actor swaps in box_push_policy.py's versions.
        "policy": (
            (
                TimeHiddenActorMultiInputPolicy
                if args.camera
                else TimeHiddenActorPolicy
            )
            if args.hide_time_from_actor
            else ("MultiInputPolicy" if args.camera else "MlpPolicy")
        ),
        "learning_rate": args.learning_rate,
        "n_steps": 1024,
        "batch_size": 256,
        # 100 control steps per second: gamma 0.99 looks ~1 s ahead, which made
        # the success reward (several seconds away) nearly worthless. 0.999
        # looks ~10 s ahead, longer than an episode.
        "gamma": 0.999,
        "gae_lambda": 0.95,
        "n_epochs": 10,
        "clip_range": 0.2,
        # Small entropy bonus keeps the policy exploring; with 0 it committed
        # to reversing away from the box after its first update.
        "ent_coef": 0.005,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "seed": args.seed,
        "verbose": 1,
        "tensorboard_log": str(tensorboard_dir),
    }
    if args.privileged_critic:
        ppo_kwargs["policy"] = PrivilegedCriticPolicy
        ppo_kwargs["policy_kwargs"] = {
            "privileged_inputs": privileged_input_slice(
                BoxPushSettings(**seed_settings)
            )
        }

    # Periodic snapshots, so a run stopped partway (e.g. out of memory) still
    # leaves a policy to evaluate. CheckpointCallback counts calls, and each
    # call advances every vector-env worker by one step.
    checkpoint_callback = None
    if args.checkpoint_every:
        checkpoint_callback = CheckpointCallback(
            save_freq=max(1, args.checkpoint_every // args.num_envs),
            save_path=str(run_dir / "checkpoints"),
            name_prefix=args.output.stem,
        )
    def stage_learning_rate(stage_start, stage_end):
        if args.lr_schedule == "constant":
            return args.learning_rate
        return linear_learning_rate(
            args.learning_rate, stage_start, stage_end, args.timesteps
        )

    best_path = args.output.with_name(f"{args.output.stem}_best.zip")
    validation_callback = None
    curriculum_callback = None
    leave_cut_callback = None
    env = None
    easy_actual_timesteps = 0
    resumed_at_timesteps = None
    widened_start = None
    rollout_size = ppo_kwargs["n_steps"] * args.num_envs
    if args.resume_from is not None:
        # The step count alone tells where the checkpoint is: PPO collects
        # whole rollouts, so the easy stage ended at the first rollout
        # boundary at or past --easy-steps.
        resumed_at_timesteps = PPO.load(str(args.resume_from), device="cpu").num_timesteps
        easy_boundary = math.ceil(args.easy_steps / rollout_size) * rollout_size
        if resumed_at_timesteps < easy_boundary:
            parser.error(
                "--resume-from is supported only for checkpoints past the easy "
                f"stage (>= {easy_boundary} steps); this one is at "
                f"{resumed_at_timesteps}."
            )
        if resumed_at_timesteps >= args.timesteps:
            parser.error(
                f"The checkpoint is already at {resumed_at_timesteps} steps, "
                f"not below --timesteps {args.timesteps}."
            )
        if args.stop_at_steps and args.stop_at_steps <= resumed_at_timesteps:
            parser.error(
                f"--stop-at-steps {args.stop_at_steps} is not past the "
                f"checkpoint's {resumed_at_timesteps} steps."
            )
        easy_actual_timesteps = easy_boundary
    try:
        if args.resume_from is not None:
            model = None
        elif args.easy_steps:
            easy_settings = BoxPushSettings(
                stage="easy", **seed_settings, **training_only_settings
            )
            env = make_vector_env(
                args.num_envs,
                easy_settings,
                run_dir / "easy" / "monitor",
                args.latency_steps,
                args.noise_std,
                action_history_steps=args.action_history,
            )
            model = PPO(
                env=env,
                **dict(
                    ppo_kwargs,
                    learning_rate=stage_learning_rate(0, args.easy_steps),
                ),
            )
            model.learn(
                total_timesteps=args.easy_steps,
                tb_log_name="box_push",
                callback=checkpoint_callback,
            )
            easy_actual_timesteps = model.num_timesteps
            env.close()
            env = None
        else:
            model = None

        randomized_settings = BoxPushSettings(
            stage="randomized", **seed_settings
        )
        # The widening curriculum starts with the box near the target;
        # validation keeps the full range so its scores compare across the run.
        training_settings = dataclasses.replace(
            randomized_settings, **training_only_settings
        )
        if args.curriculum == "widening":
            training_settings = dataclasses.replace(
                training_settings,
                randomized_box_distance_max=args.curriculum_start_max,
            )
        if args.leave_box_from_steps > 0:
            # Off until LeaveCutStartCallback switches it on.
            training_settings = dataclasses.replace(
                training_settings, leave_box_distance=0.0
            )
        env = make_vector_env(
            args.num_envs,
            training_settings,
            run_dir / "randomized" / "monitor",
            args.latency_steps,
            args.noise_std,
            append_monitor=args.resume_from is not None,
            action_history_steps=args.action_history,
        )
        if args.resume_from is not None:
            resume_path = args.resume_from
            source_shape = PPO.load(
                str(args.resume_from), device="cpu"
            ).observation_space.shape
            if args.action_history and source_shape != env.observation_space.shape:
                # A checkpoint trained without the history: resume from a
                # copy whose new inputs start with zero weight.
                history_size = args.action_history * env.action_space.shape[0]
                if source_shape[0] + history_size != env.observation_space.shape[0]:
                    raise ValueError(
                        f"{args.resume_from} reads {source_shape[0]} inputs; "
                        f"with {args.action_history} history steps it would "
                        f"need {env.observation_space.shape[0] - history_size}."
                    )
                widened_start = run_dir / f"{args.output.stem}_widened_start.zip"
                widening_difference = add_action_history_inputs(
                    args.resume_from, widened_start, env.observation_space
                )
                print(
                    f"Widened {args.resume_from} from {source_shape[0]} to "
                    f"{env.observation_space.shape[0]} inputs -> {widened_start} "
                    f"(largest output change {widening_difference:.1e})",
                    flush=True,
                )
                if widening_difference > 1e-5:
                    raise RuntimeError(
                        "The widened model does not reproduce the checkpoint."
                    )
                resume_path = widened_start
            model = PPO.load(
                str(resume_path),
                env=env,
                tensorboard_log=ppo_kwargs["tensorboard_log"],
            )
            if args.privileged_critic and not isinstance(
                model.policy, PrivilegedCriticPolicy
            ):
                # Any other policy would let the actor read the critic-only
                # values.
                raise ValueError(
                    f"{args.resume_from} has a {type(model.policy).__name__}; "
                    "--privileged-critic needs a PrivilegedCriticPolicy model "
                    "(teach_box_push.py)."
                )
            # load() reseeds the environments and action sampling from the
            # seed saved in the checkpoint. Reseed from --seed: the same value
            # for a plain resume, and branches resumed from one checkpoint
            # with different seeds then sample different episodes.
            model.seed = args.seed
            model.set_random_seed(args.seed)
            stage_start = model.num_timesteps
        elif model is None:
            model = PPO(env=env, **ppo_kwargs)
            stage_start = 0
        else:
            model.set_env(env)
            stage_start = model.num_timesteps
        remaining_timesteps = args.timesteps - stage_start
        # This learn() call continues the step count, so SB3's progress is
        # 1 - steps / args.timesteps over the whole run (see
        # linear_learning_rate).
        model.lr_schedule = (
            (lambda _: args.learning_rate)
            if args.lr_schedule == "constant"
            else linear_learning_rate(
                args.learning_rate, 0, args.timesteps, args.timesteps
            )
        )
        callbacks = [checkpoint_callback] if checkpoint_callback else []
        if args.curriculum == "widening":
            curriculum_callback = WideningStartsCallback(
                args.curriculum_start_max,
                args.randomized_box_distance_max,
                args.curriculum_step,
                args.curriculum_success,
                args.curriculum_min_episodes,
                args.curriculum_full_at,
                run_dir / "curriculum.json",
                resume_at=resumed_at_timesteps,
            )
            callbacks.append(curriculum_callback)
        if args.leave_box_from_steps > 0:
            leave_cut_callback = LeaveCutStartCallback(
                args.leave_box_distance, args.leave_box_from_steps
            )
            callbacks.append(leave_cut_callback)
        noise_cap_callback = None
        if args.throttle_noise_cap > 0 or args.steer_noise_cap > 0:
            noise_cap_callback = ActionNoiseCapCallback(
                (args.throttle_noise_cap, args.steer_noise_cap),
                (
                    args.throttle_noise_cap_from_steps,
                    args.steer_noise_cap_from_steps,
                ),
            )
            callbacks.append(noise_cap_callback)
        freeze_actor_callback = None
        if args.freeze_actor_steps:
            freeze_actor_callback = FreezeActorCallback(
                args.freeze_actor_steps, args.freeze_actor_gae_lambda
            )
            callbacks.append(freeze_actor_callback)
        if args.validate_every:
            validation_callback = ValidationCallback(
                args.validate_every,
                args.validation_starts,
                randomized_settings,
                args.latency_steps,
                args.noise_std,
                best_path,
                run_dir / "validation.json",
                resume_at=resumed_at_timesteps,
                action_history_steps=args.action_history,
            )
            callbacks.append(validation_callback)
        if args.stop_at_steps:
            # Last, so the checkpoint and validation due at that step run first.
            callbacks.append(StopAtStepsCallback(args.stop_at_steps))
        model.learn(
            total_timesteps=remaining_timesteps,
            tb_log_name="box_push",
            reset_num_timesteps=(
                args.easy_steps == 0 and args.resume_from is None
            ),
            callback=CallbackList(callbacks) if callbacks else None,
        )
        actual_timesteps = model.num_timesteps
        args.output.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(args.output))

        config_path = args.output.with_name(f"{args.output.stem}_config.json")
        with config_path.open("w", encoding="utf-8") as config_file:
            json.dump(
                {
                    "seed": args.seed,
                    "requested_total_timesteps": args.timesteps,
                    "actual_total_timesteps": actual_timesteps,
                    "requested_easy_steps": args.easy_steps,
                    "actual_easy_steps": easy_actual_timesteps,
                    "actual_randomized_steps": (
                        actual_timesteps - easy_actual_timesteps
                    ),
                    "resumed_from": (
                        None if args.resume_from is None else str(args.resume_from)
                    ),
                    "resumed_at_timesteps": resumed_at_timesteps,
                    # The zero-weight copy training actually started from,
                    # when --action-history widened the checkpoint.
                    "widened_start": (
                        None if widened_start is None else str(widened_start)
                    ),
                    "lr_schedule": args.lr_schedule,
                    "validate_every": args.validate_every,
                    "validation_starts": args.validation_starts,
                    "validation_seed_base": VALIDATION_SEED_BASE,
                    "best_model": (
                        str(best_path)
                        if validation_callback and validation_callback.best
                        else None
                    ),
                    "best_validation": (
                        validation_callback.best if validation_callback else None
                    ),
                    "num_envs": args.num_envs,
                    "checkpoint_every": args.checkpoint_every,
                    "target": [args.target_x, args.target_y],
                    "success_radius": args.success_radius,
                    "success_hold_steps": args.success_hold_steps,
                    "max_steps": args.max_steps,
                    "max_box_speed": args.max_box_speed,
                    "action_latency_steps": args.latency_steps,
                    "action_history_steps": args.action_history,
                    "action_noise_std": args.noise_std,
                    "box_mass_scale": args.box_mass_scale,
                    "friction_scale": args.friction_scale,
                    "box_floor_friction": args.box_floor_friction,
                    "car_speed_limit": args.car_speed_limit,
                    "car_speed_penalty_per_second": (
                        args.car_speed_penalty_per_second
                    ),
                    "lost_bumper_contact_grace_s": (
                        BoxPushSettings().lost_bumper_contact_grace_s
                    ),
                    "target_overshoot_penalty": args.target_overshoot_penalty,
                    "uncontrolled_box_penalty": args.uncontrolled_box_penalty,
                    "success_max_box_speed": args.success_max_box_speed,
                    "lidar_num_rays": args.lidar_num_rays,
                    "lidar_max_range": args.lidar_max_range,
                    "lidar_noise_std": args.lidar_noise_std,
                    "camera": args.camera,
                    "camera_width": args.camera_width,
                    "camera_height": args.camera_height,
                    "easy_box_distance": args.easy_box_distance,
                    "randomized_box_distance_min": args.randomized_box_distance_min,
                    "randomized_box_distance_max": args.randomized_box_distance_max,
                    "box_progress_reward_scale": args.box_progress_reward_scale,
                    "physics_timestep_s": 0.002,
                    "frame_skip": randomized_settings.frame_skip,
                    "ppo_kwargs": dict(
                        ppo_kwargs,
                        policy=(
                            ppo_kwargs["policy"]
                            if isinstance(ppo_kwargs["policy"], str)
                            else ppo_kwargs["policy"].__name__
                        ),
                        learning_rate=args.learning_rate,
                    ),
                    "hide_time_from_actor": args.hide_time_from_actor,
                    "hide_time_left": args.hide_time_left,
                    "curriculum": args.curriculum,
                    "curriculum_settings": (
                        {
                            "start_max": args.curriculum_start_max,
                            "step": args.curriculum_step,
                            "success_threshold": args.curriculum_success,
                            "min_episodes": args.curriculum_min_episodes,
                            "full_at": args.curriculum_full_at,
                        }
                        if args.curriculum == "widening"
                        else None
                    ),
                    "curriculum_history": (
                        curriculum_callback.history if curriculum_callback else None
                    ),
                    # Training environments only (see "settings" below for
                    # validation's).
                    "leave_box_distance": args.leave_box_distance,
                    "leave_box_time_s": args.leave_box_time,
                    "leave_box_penalty": args.leave_box_penalty,
                    "leave_box_from_steps": args.leave_box_from_steps,
                    # The step the cut came on (a resumed run past
                    # leave_box_from_steps records its resume step).
                    "leave_cut_switched_on_at": (
                        leave_cut_callback.switched_on_at
                        if leave_cut_callback
                        else None
                    ),
                    "throttle_limit": args.throttle_limit,
                    "alignment_reward_scale": args.alignment_reward_scale,
                    "throttle_noise_cap": args.throttle_noise_cap,
                    "throttle_noise_cap_from_steps": (
                        args.throttle_noise_cap_from_steps
                    ),
                    # The step each cap first applied (a resumed run past
                    # the start step records its resume step).
                    "throttle_noise_capped_from": (
                        noise_cap_callback.capped_from[0]
                        if noise_cap_callback
                        else None
                    ),
                    "steer_noise_cap": args.steer_noise_cap,
                    "steer_noise_cap_from_steps": (
                        args.steer_noise_cap_from_steps
                    ),
                    "steer_noise_capped_from": (
                        noise_cap_callback.capped_from[1]
                        if noise_cap_callback
                        else None
                    ),
                    # Learned action noise of the saved model, per action
                    # (throttle, steering).
                    "final_action_std": [
                        float(value)
                        for value in model.policy.log_std.detach().exp()
                    ],
                    "stop_at_steps": args.stop_at_steps,
                    "privileged_critic": args.privileged_critic,
                    "freeze_actor_steps": args.freeze_actor_steps,
                    "freeze_actor_gae_lambda": args.freeze_actor_gae_lambda,
                    "actor_released_at": (
                        freeze_actor_callback.released_at
                        if freeze_actor_callback
                        else None
                    ),
                    "tensorboard_run_dir": model.logger.dir,
                    # Every environment setting of the randomized stage,
                    # including any not exposed on the command line.
                    "settings": dataclasses.asdict(randomized_settings),
                },
                config_file,
                indent=2,
            )
            config_file.write("\n")
        print(f"Saved policy -> {args.output}")
        print(f"Saved training config -> {config_path}")
        if validation_callback and validation_callback.best:
            best = validation_callback.best
            print(
                f"Best validation model -> {best_path} ({best['timesteps']} "
                f"steps, success {best['success_rate']:.0%})"
            )
        if actual_timesteps != args.timesteps:
            print(
                f"Note: PPO collected {actual_timesteps} steps for the "
                f"{args.timesteps}-step request (full rollout batches)."
            )
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
