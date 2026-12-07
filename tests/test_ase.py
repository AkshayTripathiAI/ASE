import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ase.config import ASEConfig  # noqa: E402
from ase.environment import ContextualBandit  # noqa: E402
from ase.linalg import lstsq  # noqa: E402
from ase.runner import run  # noqa: E402
from ase.valence import ValenceSystem  # noqa: E402
from ase.welfare import WelfareHalt, WelfareMonitor  # noqa: E402
from evaluation.metrics import integration_proxy, perturbation_horizon, summarize  # noqa: E402


class TestEnvironment(unittest.TestCase):
    def test_cue_is_transient(self):
        env = ContextualBandit(cue_steps=3, block_len=10, seed=1)
        cues = []
        for _ in range(10):
            cues.append(sum(env.cue()))
            env.step(0)
        self.assertEqual(cues, [1, 1, 1] + [0] * 7)

    def test_world_seed_fixes_structure(self):
        a = ContextualBandit(seed=1, world_seed=7)
        b = ContextualBandit(seed=2, world_seed=7)
        self.assertEqual(a.best_arm, b.best_arm)


class TestCore(unittest.TestCase):
    def test_feedforward_has_no_memory(self):
        res = run(ASEConfig(recurrence=False), 120, persist=False)
        self.assertEqual(perturbation_horizon(res["core"], res["trace"])["horizon"], 0.0)

    def test_recurrent_state_persists(self):
        res = run(ASEConfig(recurrence=True), 120, persist=False)
        self.assertGreater(perturbation_horizon(res["core"], res["trace"])["horizon"], 5)

    def test_deterministic(self):
        a = run(ASEConfig(seed=3), 100, persist=False)["trace"]
        b = run(ASEConfig(seed=3), 100, persist=False)["trace"]
        self.assertEqual([r["action"] for r in a], [r["action"] for r in b])


class TestValenceAndWelfare(unittest.TestCase):
    def test_valence_sign(self):
        v = ValenceSystem()
        for _ in range(20):
            v.update(1.0)
        self.assertGreater(v.valence, 0)
        v2 = ValenceSystem()
        for _ in range(20):
            v2.update(0.0)
        self.assertLess(v2.valence, 0)

    def test_disabled_valence_is_silent(self):
        v = ValenceSystem(enabled=False)
        v.update(1.0)
        self.assertEqual(v.affect(), [0.0, 0.0])

    def test_welfare_halts_sustained_negative_state(self):
        m = WelfareMonitor(window=5, floor=-0.5)
        with self.assertRaises(WelfareHalt):
            for _ in range(5):
                m.check(-0.9)

    def test_welfare_ignores_brief_dips(self):
        m = WelfareMonitor(window=5, floor=-0.5)
        for v in (-0.9, 0.1, 0.1, 0.1, 0.1, -0.9):
            m.check(v)
        self.assertFalse(m.halted)


class TestPersistence(unittest.TestCase):
    def test_identity_and_state_survive_sessions(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = ASEConfig(db_path=os.path.join(d, "m.sqlite"))
            r1 = run(cfg, 50)
            r2 = run(cfg, 50, env_seed=99)
            self.assertFalse(r1["resumed"])
            self.assertTrue(r2["resumed"])
            self.assertEqual(r1["report"]["identity"], r2["report"]["identity"])
            self.assertEqual(r2["report"]["session"], 2)
            self.assertEqual(r2["report"]["lifetime_episodes"], 100)

    def test_memory_ablation_stores_nothing(self):
        res = run(ASEConfig(memory=False), 30, persist=False)
        self.assertEqual(res["report"]["lifetime_episodes"], 0)


class TestMetrics(unittest.TestCase):
    def test_lstsq_recovers_linear_map(self):
        xs = [[i, (i * 7) % 5, 1.0] for i in range(30)]
        ys = [[2 * x[0] - x[1] + 3] for x in xs]
        w = lstsq(xs, ys, ridge=1e-9)
        self.assertAlmostEqual(w[0][0], 2.0, places=4)
        self.assertAlmostEqual(w[1][0], -1.0, places=4)

    def test_integration_proxy_zero_for_independent_halves(self):
        import random
        rng = random.Random(0)
        hs, h = [], [0.0] * 4
        for _ in range(300):  # two halves that never exchange information
            h = [0.9 * h[0] + rng.gauss(0, .1), 0.5 * h[1] + rng.gauss(0, .1),
                 0.8 * h[2] + rng.gauss(0, .1), 0.3 * h[3] + rng.gauss(0, .1)]
            hs.append({"h": h})
        self.assertLess(abs(integration_proxy(hs)), 0.02)

    def test_summary_runs(self):
        s = summarize(run(ASEConfig(), 150, persist=False), 3)
        self.assertEqual(s["steps"], 150)
        self.assertIsNone(s["halted"])


if __name__ == "__main__":
    unittest.main()
