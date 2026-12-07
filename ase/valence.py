"""Valence and arousal derived from reward prediction error (RPE).

    expected  <- EMA of reward               (what the agent has come to expect)
    rpe        = reward - expected            (better/worse than expected)
    valence   <- EMA of rpe      in [-1, 1]   (sustained better/worse-than-expected)
    arousal   <- EMA of |rpe|    in [0, 1]    (how surprising the world currently is)

These are *functional* affect variables in the sense of appraisal / RL accounts
of emotion. Their labels are interpretive shorthand, not claims of feeling.
"""


class ValenceSystem:
    def __init__(self, enabled=True, alpha_expect=0.1, alpha_affect=0.1):
        self.enabled = enabled
        self.alpha_expect, self.alpha_affect = alpha_expect, alpha_affect
        self.expected = 0.5
        self.valence = 0.0
        self.arousal = 0.0

    def affect(self):
        if not self.enabled:
            return [0.0, 0.0]
        return [self.valence, self.arousal]

    def update(self, reward):
        rpe = reward - self.expected
        self.expected += self.alpha_expect * rpe
        if self.enabled:
            self.valence += self.alpha_affect * (rpe - self.valence)
            self.arousal += self.alpha_affect * (abs(rpe) - self.arousal)
            self.valence = max(-1.0, min(1.0, self.valence))
        return rpe

    def state_dict(self):
        return {"expected": self.expected, "valence": self.valence, "arousal": self.arousal}

    def load_state_dict(self, d):
        self.expected, self.valence, self.arousal = d["expected"], d["valence"], d["arousal"]


def describe(valence, arousal):
    """Functional label for an affect point. Shorthand for humans, not a feeling claim."""
    if valence > 0.1:
        return "engaged (outcomes better than expected)" if arousal > 0.35 else "content (things going as hoped)"
    if valence < -0.1:
        return "frustration-like (unexpected losses)" if arousal > 0.35 else "disappointment-like (mildly worse than expected)"
    return "unsettled (volatile but balanced)" if arousal > 0.35 else "settled (predictable)"
