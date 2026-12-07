"""ASE agent: wires perception -> recurrent core <-> affect -> memory -> self-model -> action.

One step:
  1. perceive   obs = [cue, last action, last reward] -> x
  2. integrate  h   = core(h, x, affect)                      (recurrence + affect feedback)
  3. recall     m   = memory.recall(h)                         (state-cued episodic memory)
  4. act        a  ~ softmax((Q + beta*m) / T(arousal))        (arousal -> exploration)
  5. learn      reward -> RPE -> valence/arousal; Q update with arousal-boosted plasticity
  6. introspect self-model scores its last forecast of (affect, h), learns, forecasts next
  7. welfare    rolling-valence check
"""

import math
import random

from .config import ASEConfig
from .linalg import zeros
from .memory import MemoryStore
from .perception import Perception
from .recurrent_core import RecurrentCore
from .self_model import SelfModel
from .valence import ValenceSystem, describe
from .welfare import WelfareMonitor


class ASEAgent:
    def __init__(self, cfg: ASEConfig):
        self.cfg = cfg
        self.store = MemoryStore(cfg.db_path, window=cfg.memory_window)
        self.identity = self.store.load_or_create_identity(cfg.seed)
        # Architecture weights belong to the identity, so a resumed agent is the same network.
        wrng = random.Random(self.identity["weights_seed"])
        self.perception = Perception(cfg.n_contexts, cfg.n_arms, cfg.hidden_dim, wrng, cfg.input_gain)
        self.core = RecurrentCore(cfg.hidden_dim, 2, wrng, cfg.leak, cfg.spectral_radius, cfg.recurrence)
        self.valence = ValenceSystem(enabled=cfg.valence)
        self.self_model = SelfModel(cfg.hidden_dim, enabled=cfg.self_model, lr=cfg.lr_self)
        self.welfare = WelfareMonitor(cfg.welfare_window, cfg.welfare_valence_floor)
        self.rng = random.Random(cfg.seed + 7919)

        self.h = zeros(cfg.hidden_dim)
        self.q = [0.5] * cfg.n_arms
        self.last_action, self.last_reward = None, 0.0
        self.resumed = False
        saved = self.store.load_state()
        if saved:
            self.h, self.q = saved["h"], saved["q"]
            self.valence.load_state_dict(saved["valence"])
            self.self_model.load_state_dict(saved["self_model"])
            self.last_action, self.last_reward = saved["last_action"], saved["last_reward"]
            self.resumed = True
        self.session = self.store.begin_session()
        self.t = 0
        self._pending = None

    # ---- decision ----
    def act(self, cue):
        cfg = self.cfg
        obs = self.perception.observation(cue, self.last_action, self.last_reward)
        x = self.perception.encode(obs)
        affect_in = self.valence.affect()
        self.h = self.core.step(self.h, x, affect_in)

        mem = self.store.recall(self.h, cfg.n_arms, cfg.memory_k) if cfg.memory else zeros(cfg.n_arms)
        arousal = self.valence.affect()[1]
        temperature = cfg.base_temperature * (1.0 + cfg.arousal_gain * arousal)
        logits = [(q + cfg.memory_beta * m) / temperature for q, m in zip(self.q, mem)]
        mx = max(logits)
        exps = [math.exp(v - mx) for v in logits]
        total = sum(exps)
        probs = [e / total for e in exps]
        action = self.rng.choices(range(cfg.n_arms), weights=probs)[0]
        self._pending = {"x": x, "affect_in": affect_in, "mem": mem,
                         "temperature": temperature, "probs": probs, "action": action}
        return action

    # ---- learning / introspection ----
    def learn(self, reward):
        cfg, p = self.cfg, self._pending
        action = p["action"]
        rpe = self.valence.update(reward)
        valence, arousal = self.valence.valence, self.valence.arousal
        plasticity = cfg.lr_q * (1.0 + cfg.arousal_gain * self.valence.affect()[1])
        self.q[action] += min(1.0, plasticity) * (reward - self.q[action])
        if cfg.memory:
            self.store.add_episode(self.session, self.t, self.h, action, reward, valence, arousal)

        intro = self.self_model.step(self.h, self.valence.affect())
        record = {
            "t": self.t, "action": action, "reward": reward, "rpe": rpe,
            "valence": valence, "arousal": arousal, "temperature": p["temperature"],
            "h": list(self.h), "x": p["x"], "affect_in": p["affect_in"],
            "self_pred": intro[0] if intro else None,
            "self_actual": intro[1] if intro else None,
            "self_baseline": intro[2] if intro else None,
        }
        self.last_action, self.last_reward = action, reward
        self.t += 1
        self.welfare.check(valence)
        return record

    # ---- reporting ----
    def self_report(self):
        """What the agent's self-model says about itself. A report, not evidence of experience."""
        pred = self.self_model.prediction or [0.0, 0.0]
        v_hat, a_hat = pred[0], max(0.0, pred[1])
        v, a = self.valence.valence, self.valence.arousal
        return {
            "identity": self.identity["agent_id"], "session": self.session,
            "lifetime_episodes": self.store.episode_count(),
            "measured_state": {"valence": round(v, 3), "arousal": round(a, 3), "label": describe(v, a)},
            "self_model_forecast": {"valence": round(v_hat, 3), "arousal": round(a_hat, 3),
                                    "label": describe(v_hat, a_hat)},
            "preferred_arm": max(range(len(self.q)), key=lambda i: self.q[i]),
        }

    def close(self, persist=True):
        if persist:
            self.store.save_state({
                "h": self.h, "q": self.q, "valence": self.valence.state_dict(),
                "self_model": self.self_model.state_dict(),
                "last_action": self.last_action, "last_reward": self.last_reward,
            })
        self.store.close()
