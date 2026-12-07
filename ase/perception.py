"""Perception: assembles the raw observation and projects it into the core.

The projection is fixed and random (an untrained "sensory surface"). Learned
encoders are a Milestone 2 question; fixing it here keeps v0.1 interpretable.
"""

import math

from .linalg import matrix, matvec


class Perception:
    def __init__(self, n_contexts, n_arms, hidden_dim, rng, gain=1.5):
        self.n_contexts, self.n_arms = n_contexts, n_arms
        self.obs_dim = n_contexts + n_arms + 2  # cue | last action | last reward | bias
        self.w_in = matrix(hidden_dim, self.obs_dim, rng, gain / math.sqrt(self.obs_dim))
        # Cue channels get extra weight so the context is a salient (if brief) signal.
        for row in self.w_in:
            for c in range(n_contexts):
                row[c] *= 2.0

    def observation(self, cue, last_action, last_reward):
        act = [0.0] * self.n_arms
        if last_action is not None:
            act[last_action] = 1.0
        return list(cue) + act + [last_reward, 1.0]

    def encode(self, obs):
        return matvec(self.w_in, obs)
