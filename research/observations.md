# Observations log

## 2026-12-07 — Milestone 1 (ASE v0.1), exploratory

Command: `python experiments/<name>.py` (10 seeds × 800 steps; memory test 10 × 600).
Raw data: `logs/results/*.json`.

### Results

| Component removed | Mean reward | Post-switch adaptation | Perturbation horizon | Context decodable* |
|---|---|---|---|---|
| none (full) | 0.601 ± 0.041 | 0.466 | 23.6 steps | 0.852 |
| recurrence | 0.546 ± 0.038 | 0.374 | 0.0 | 0.660 |
| memory | 0.517 ± 0.023 | 0.277 | 23.7 | 0.797 |
| valence | **0.629** ± 0.034 | 0.462 | 23.3 | 0.868 |
| self-model | 0.601 ± 0.041 | 0.466 | 23.6 | 0.852 |
| all four | 0.533 ± 0.044 | 0.195 | 0.0 | 0.691 |

*Linear readout of the hidden context from `h`, ≥7 steps after the cue disappeared; chance = 0.333.

### What we learned

1. **Design flaw found and fixed.** In the first memory run, session 2 used a different world
   (new arm mapping), so a resumed agent *looked* worse than an amnesic one: its memories were
   wrong, not useless. World and trajectory seeds are now separate, and "world-changed" became its
   own condition. Lesson: a continuity test needs a world worth remembering.

2. **Recurrence does real work (H1, H2a).** A 0.001 perturbation stays detectable for about 24 steps
   with recurrence and for 0 steps without. The hidden context can still be read out of the state well
   after the cue has gone (85% vs 66%).

3. **Confound: the world stores some of the state.** Even the feed-forward agent decodes context
   at 66% (chance 33%), because its last action and reward, which are inputs, depend on context.
   Part of the "memory" sits in the agent–environment loop rather than in the agent.
   Future context tests should feed actions/rewards in a way that is context-neutral, or account for this.

4. **The integration proxy did not separate architectures (H2b not supported).** The one-step linear
   whole-vs-parts proxy scores about 0.06 for both. This is a fault in the metric, not evidence about integration:
   it is linear and one-step, and with feedback through the environment even a feed-forward core shows
   temporal dependence. Milestone 2 needs a causal/perturbational measure, i.e. perturb one part and measure spread to
   the others, rather than an observational one.

5. **The self-model learns something, but the number depends on the baseline (H4).** Skill over
   "nothing changes" is +0.05 for the recurrent agent and +0.33 for the feed-forward one. That is not
   because the feed-forward agent knows itself better: its states jump around, so the "no change"
   baseline is weak. Introspective accuracy needs several baselines before it means anything.
   The self-model currently has zero effect on behaviour (read-only by design).

6. **Valence as built does not help, and slightly hurts (H5 not supported).** Mean arousal stays
   around 0.45 in *every* context, because Bernoulli rewards with p=0.8 or 0.2 always produce large |RPE|.
   Arousal is therefore measuring **reward noise** (expected uncertainty), not **change**
   (unexpected uncertainty). Raising exploration on noise just wastes choices. This is the
   most useful negative result of the milestone, and it points directly at H5′ (Yu & Dayan 2005).

7. **Episodic memory is the largest single contributor** (+0.16 optimal-choice rate, 10/10 seeds).
   Cross-session continuity helps only as a trend (p=0.055) and needs a confirmatory run on new seeds.

### Not claimed
None of these results says anything about whether ASE experiences anything. They describe how
persistent state, memory, self-prediction and affect-like signals behave and interact.
