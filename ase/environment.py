"""Non-stationary contextual bandit with a *transient* context cue.

Each hidden context has a different best arm. The context switches every
`block_len` steps (contexts recur), and its cue is visible only for the first
`cue_steps` steps of a block. After that the observation carries no context
information, so any system that still "knows" the context must be holding it
in internal state. That is what makes recurrence and memory functionally
testable rather than decorative.
"""

import random


class ContextualBandit:
    def __init__(self, n_arms=4, n_contexts=3, block_len=40, cue_steps=3,
                 p_good=0.8, p_bad=0.2, seed=0, world_seed=None):
        # world_seed fixes *which arm is best in which context* (the world's structure);
        # seed fixes the trajectory (context order, reward noise). Same world_seed across
        # sessions = the agent returns to the same world it remembers.
        world_rng = random.Random(seed if world_seed is None else world_seed)
        self.rng = random.Random(seed)
        self.n_arms, self.n_contexts = n_arms, n_contexts
        self.block_len, self.cue_steps = block_len, cue_steps
        self.p_good, self.p_bad = p_good, p_bad
        arms = list(range(n_arms))
        world_rng.shuffle(arms)
        self.best_arm = [arms[c % n_arms] for c in range(n_contexts)]
        self.context = self.rng.randrange(n_contexts)
        self.t = 0
        self.t_in_block = 0
        self.just_switched = True

    def cue(self):
        vec = [0.0] * self.n_contexts
        if self.t_in_block < self.cue_steps:
            vec[self.context] = 1.0
        return vec

    def step(self, action):
        p = self.p_good if action == self.best_arm[self.context] else self.p_bad
        reward = 1.0 if self.rng.random() < p else 0.0
        self.t += 1
        self.t_in_block += 1
        self.just_switched = False
        if self.t_in_block >= self.block_len:
            choices = [c for c in range(self.n_contexts) if c != self.context]
            self.context = self.rng.choice(choices)
            self.t_in_block = 0
            self.just_switched = True
        return reward
