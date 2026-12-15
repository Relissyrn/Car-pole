"""PPO policies that hide some observation features from the actor.

PrivilegedCriticPolicy (below) gives the critic values only the simulator
knows. The time-hidden policies:

The last element of the state observation is the fraction of the episode
remaining. The critic needs it: with gamma 0.999 a state's value depends on
how much step cost is still to come. Given to the actor as well, it was used as
a clock: a trained policy steered progressively left and eased off the
throttle on a timer, whatever the box was doing, and so drifted off line from
some starts. These policies give the critic the full observation and the actor
the same observation with that feature set to zero, so the actor must act on
what it senses.

Saved models refer to these classes, so this module must be importable when a
model is loaded (it is, from the project directory).
"""

import numpy as np
import torch as th
from torch import nn
from stable_baselines3.common.policies import (
    ActorCriticPolicy,
    MultiInputActorCriticPolicy,
)
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

STATE_KEY = "state"


class _HideTimeRemaining(nn.Module):
    """Wraps a features extractor; zeroes the time feature before it runs."""

    def __init__(self, extractor):
        super().__init__()
        self.extractor = extractor
        self.features_dim = extractor.features_dim

    def forward(self, observations):
        if isinstance(observations, dict):
            observations = dict(observations)
            observations[STATE_KEY] = _zero_last(observations[STATE_KEY])
        else:
            observations = _zero_last(observations)
        return self.extractor(observations)


def _zero_last(tensor):
    masked = tensor.clone()
    masked[..., -1] = 0.0
    return masked


def _hide_time_from_actor(policy):
    # Separate actor and critic extractors (forced in __init__): the critic's
    # stays as built; the actor's is wrapped. Its parameters are the same
    # objects, so the optimizer built by the parent class still trains them.
    policy.pi_features_extractor = _HideTimeRemaining(policy.pi_features_extractor)
    policy.features_extractor = policy.pi_features_extractor


class TimeHiddenActorPolicy(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        kwargs["share_features_extractor"] = False
        super().__init__(*args, **kwargs)
        _hide_time_from_actor(self)


class TimeHiddenActorMultiInputPolicy(MultiInputActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        kwargs["share_features_extractor"] = False
        super().__init__(*args, **kwargs)
        _hide_time_from_actor(self)


class ScaledObservation(BaseFeaturesExtractor):
    """Flatten the observation, scale it to about unit size, and optionally
    zero a range of inputs.

    The scale is fixed, not learned: `set_input_scaling` writes the mean and
    standard deviation of observations collected before training (the
    teacher's and student's states in teach_box_push.py). They are buffers,
    so a saved model carries them and evaluation needs no extra file.
    `hidden` (start, end) zeroes those inputs after scaling, which is how the
    actor of PrivilegedCriticPolicy is kept from the critic-only values.
    """

    def __init__(self, observation_space, hidden=None):
        size = int(np.prod(observation_space.shape))
        super().__init__(observation_space, features_dim=size)
        self.register_buffer("input_mean", th.zeros(size))
        self.register_buffer("input_std", th.ones(size))
        self.hidden = None if hidden is None else (int(hidden[0]), int(hidden[1]))

    def forward(self, observations):
        scaled = (th.flatten(observations, start_dim=1) - self.input_mean) / self.input_std
        if self.hidden is not None:
            scaled = scaled.clone()
            scaled[:, self.hidden[0]:self.hidden[1]] = 0.0
        return scaled


class PrivilegedCriticPolicy(ActorCriticPolicy):
    """Critic sees everything; the actor doesn't see the critic-only values.

    Reward analysis doc, "Toward 100% with no delay", option C. With
    BoxPushSettings.privileged_critic_inputs the observation carries values
    only the simulator knows (true box pose, contact, success hold count;
    box_push.PRIVILEGED_INPUTS). Pass their index range as
    `privileged_inputs=(start, end)` (box_push.privileged_input_slice): the
    actor's inputs have them zeroed, so the driving policy acts on what the
    car senses and needs nothing extra on the car (zeros there are fine),
    while the critic judges states with them. Both read the observation
    through ScaledObservation; set its scale with `set_input_scaling`.
    """

    def __init__(self, *args, privileged_inputs=None, **kwargs):
        kwargs["share_features_extractor"] = False
        kwargs["features_extractor_class"] = ScaledObservation
        super().__init__(*args, **kwargs)
        self.privileged_inputs = privileged_inputs
        if privileged_inputs is not None:
            self.pi_features_extractor.hidden = (
                int(privileged_inputs[0]),
                int(privileged_inputs[1]),
            )

    def _get_constructor_parameters(self):
        data = super()._get_constructor_parameters()
        data["privileged_inputs"] = self.privileged_inputs
        return data

    def set_input_scaling(self, mean, std, min_std=0.02):
        """Fix the observation scale (actor and critic) from collected data.

        `min_std` keeps inputs that barely vary (the target, the hidden time
        feature, LiDAR rays that rarely see the box) from being blown up.
        """
        mean = th.as_tensor(np.asarray(mean), dtype=th.float32)
        std = th.as_tensor(np.maximum(np.asarray(std), min_std), dtype=th.float32)
        for extractor in (self.pi_features_extractor, self.vf_features_extractor):
            extractor.input_mean.copy_(mean)
            extractor.input_std.copy_(std)
