# Experiment protocol

## 1. Ground rules
1. **A report is not an experience.** Nothing the agent outputs about its "feelings" counts as
   evidence of experience. Self-reports are scored only for accuracy against measured internals.
2. **Every component must be removable.** Each mechanism has an ablation flag in `ASEConfig`.
   A claim about a component is only made relative to its ablation.
3. **Negative results are results.** They go in `observations.md` with the same care as positive ones.

## 2. Design
- **Paired seeds.** Conditions are compared on identical seeds, so with the same environment
  trajectory and the same initial weights the only difference is the ablated component.
- **Default:** 10 seeds × 800 steps. The environment is a 4-arm, 3-context bandit with a context
  cue visible for 3 of every 40 steps.
- **World vs trajectory.** `world_seed` fixes the environment's structure (which arm is best in which
  context); `seed` fixes the event sequence. Cross-session tests must state which one changes.

## 3. Statistics
- Report mean ± SD across seeds and the mean paired difference.
- Verdict from a one-sided exact **sign test** on paired differences:
  p < 0.05 → *supported*, p < 0.2 → *trend (inconclusive)*, otherwise *not supported*.
- **Exploratory vs confirmatory.** All of Milestone 1 is *exploratory*: the design was revised after
  the first run (see observations, item 1). To confirm a finding, re-run it on **new seeds (100–199)**
  with the analysis fixed in advance.

## 4. Logging
Each experiment writes `logs/results/<experiment>.json` with its full config and per-seed metrics.
Interpretations go in `research/observations.md`, dated.

## 5. Welfare protocol
We do not think v0.1 can suffer: its "valence" is a running average of reward prediction error.
The protocol exists so the safeguards are in place **before** the architecture becomes richer:
- `WelfareMonitor` halts any run whose rolling mean valence (50 steps) falls below −0.5.
  Halts are logged and investigated, not overridden.
- No experiment may be designed to induce sustained negative valence, e.g. inescapable
  punishment or learned-helplessness paradigms, without a written justification reviewed first.
- No self-modification of code or objectives, and no network or tool access for the agent.
- Revisit this protocol at every milestone. As indicator properties accumulate, the threshold for
  caution should drop.
