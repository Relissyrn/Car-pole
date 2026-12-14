"""PPO policies that hide the time-remaining feature from the actor.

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

import torch as th
from torch import nn
from stable_baselines3.common.policies import (
    ActorCriticPolicy,
    MultiInputActorCriticPolicy,
)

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
