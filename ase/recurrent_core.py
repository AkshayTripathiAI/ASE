"""Integrated recurrent processing core (leaky echo-state network).

    h_{t+1} = (1 - leak) * h_t + leak * tanh(W_rec h_t + x_t + W_aff a_t)

`a_t` is the affect vector (valence, arousal), so internal evaluative state
feeds back into ongoing processing. With recurrence disabled the core is a
memoryless feed-forward map: h_{t+1} = tanh(x_t + W_aff a_t).
"""

import math

from .linalg import add, matrix, matvec, scale, spectral_radius, tanh_vec


class RecurrentCore:
    def __init__(self, hidden_dim, n_affect, rng, leak=0.3, radius=0.95, enabled=True):
        self.hidden_dim, self.leak, self.enabled = hidden_dim, leak, enabled
        w = matrix(hidden_dim, hidden_dim, rng, 1.0 / math.sqrt(hidden_dim))
        rho = spectral_radius(w, rng)
        self.w_rec = [[v * radius / rho for v in row] for row in w]
        self.w_aff = matrix(hidden_dim, n_affect, rng, 1.0)

    def step(self, h, x, affect):
        drive = add(x, matvec(self.w_aff, affect))
        if not self.enabled:
            return tanh_vec(drive)
        pre = add(matvec(self.w_rec, h), drive)
        return add(scale(h, 1.0 - self.leak), scale(tanh_vec(pre), self.leak))
