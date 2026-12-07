"""Self-model: a learned forecaster of the agent's *own* next internal state.

Input  z_t = [h_t, valence_t, arousal_t, 1]
Target y_{t+1} = [valence_{t+1}, arousal_{t+1}, h_{t+1}]

Trained online with normalised LMS. Its quality is always reported relative to
the trivial "nothing will change" baseline (y_{t+1} = y_t). A self-model that
cannot beat that baseline has learned nothing about its own dynamics.

When disabled, predictions fall back to that baseline (zero skill by definition).
"""

from .linalg import dot


class SelfModel:
    def __init__(self, hidden_dim, enabled=True, lr=0.1):
        self.enabled, self.lr = enabled, lr
        self.n_in = hidden_dim + 3
        self.n_out = hidden_dim + 2
        # Initialise as the persistence baseline: output i copies its own current value.
        self.w = [[0.0] * self.n_in for _ in range(self.n_out)]
        for i in range(2):
            self.w[i][hidden_dim + i] = 1.0
        for i in range(hidden_dim):
            self.w[2 + i][i] = 1.0
        self.hidden_dim = hidden_dim
        self._last_z = None
        self.prediction = None

    def _inputs(self, h, affect):
        return list(h) + list(affect) + [1.0]

    @staticmethod
    def _target(h, affect):
        return list(affect) + list(h)

    def step(self, h, affect):
        """Score last prediction against the actual current state, learn, then forecast next.

        Returns (prediction_for_now, actual_now, baseline_for_now) or None on the first call.
        """
        actual = self._target(h, affect)
        result = None
        if self.prediction is not None:
            baseline = self._target(self._last_z[:self.hidden_dim], self._last_z[self.hidden_dim:self.hidden_dim + 2])
            result = (self.prediction, actual, baseline)
            if self.enabled:
                z = self._last_z
                step = self.lr / (1.0 + dot(z, z))
                for i in range(self.n_out):
                    err = actual[i] - self.prediction[i]
                    row = self.w[i]
                    for j in range(self.n_in):
                        row[j] += step * err * z[j]
        z = self._inputs(h, affect)
        self.prediction = [dot(row, z) for row in self.w] if self.enabled else self._target(h, affect)
        self._last_z = z
        return result

    def state_dict(self):
        return {"w": self.w}

    def load_state_dict(self, d):
        if len(d["w"]) == self.n_out and len(d["w"][0]) == self.n_in:
            self.w = d["w"]
