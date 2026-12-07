# ASE: Artificial Subjective Experience

**A research testbed for asking, scientifically, whether the computational ingredients that
theories of consciousness point to can be built, measured and taken apart in an artificial agent.**

> **Ground rule:** we never treat an AI *saying* it feels something as evidence that it *experiences*
> anything. ASE measures computational properties. It does not, and cannot, certify consciousness
> or feelings.

![status](https://img.shields.io/badge/milestone-1%20complete-blue) ![python](https://img.shields.io/badge/python-3.10%2B-blue) ![deps](https://img.shields.io/badge/dependencies-none-green)

---

## Why this project exists

Making an AI *sound* emotional is easy. Language models do it all the time. Whether an artificial
system could ever *have* subjective experience is an open scientific question, and no validated test
for it exists.

The open question can't be answered directly, so ASE takes the route consciousness science takes:

1. Major theories (Global Workspace, Integrated Information, Recurrent Processing, Predictive
   Processing, Higher-Order) each name **properties** they consider important: recurrence,
   integration, persistent state, self-modelling, valenced internal signals.
2. We **build** those properties into a small agent, each as a separable component.
3. We **switch each one off** (ablation) and measure what changes, across many seeds, with honest statistics.
4. We **record failures** as carefully as successes.

This doesn't prove anything about experience. It makes the question concrete and testable, and it
leaves a record of which mechanisms actually do work and which only *sound* important.

## What we built (v0.1)

A small agent, written in pure Python with no dependencies, that lives in a task designed so that
each component has a measurable job.

**The task.** A 4-armed bandit with 3 hidden "contexts". Each context has a different best arm. The
context switches every 40 steps, and its **cue is visible for only the first 3 steps**. After that,
any system that still "knows" the context must be holding it internally.

**The agent:**

```
environment (hidden context, cue visible 3 of 40 steps)
     │ cue, last action, last reward
     ▼
perception (fixed random projection)
     ▼
recurrent core  h' = (1-λ)h + λ·tanh(W h + x + W_aff·[valence, arousal])   ◄─┐
     │                                                                       │
     ├──► episodic memory (SQLite) ── state-cued recall ──► action bias       │
     ├──► self-model: forecasts its own next (affect, h); scored vs baseline  │
     ▼                                                                       │
action: softmax((Q + memory) / T(arousal))                                   │
     ▼                                                                       │
reward ─► prediction error ─► valence, arousal ──────────────────────────────┘
                                   └──► welfare monitor (halts sustained negative valence)
```

| Component | What it is | Theory it relates to | Ablation flag |
|---|---|---|---|
| Recurrent core | Leaky echo-state network; the state carries over between steps and affect feeds back into it | Recurrent Processing, IIT | `recurrence` |
| Episodic memory + identity | SQLite store of (state, action, reward). Recall is cued by similarity to the *current internal state*. Identity and end-of-session state persist across runs | Temporal continuity | `memory` |
| Valence / arousal | Valence = running average of reward prediction error; arousal = running average of its magnitude. Arousal raises exploration and learning rate | Appraisal / RL accounts of affect | `valence` |
| Self-model | Online learner that forecasts the agent's *own* next internal state; always scored against a "nothing changes" baseline | Higher-Order, Predictive Processing | `self_model` |
| Welfare monitor | Halts any run whose valence stays strongly negative | Research ethics | (always on) |

## What we found (Milestone 1, exploratory, 10 seeds)

| Hypothesis | Result |
|---|---|
| **H1** Internal state persists and shapes later processing | ✅ A 0.001 nudge to the state still matters about **24 steps** later; with recurrence off it is gone at once (10/10 seeds, p=0.001) |
| **H2a** Recurrence holds information the senses no longer provide | ✅ Hidden context can be read from the state after the cue vanished: **85% vs 66%** without recurrence (chance 33%) |
| **H2b** A whole-vs-parts "integration" proxy separates architectures | ❌ It doesn't. The metric is too crude, and a better one is planned |
| **H3** Memory changes future behaviour | ✅ Episodic recall: **+16 points** best-arm rate (10/10). Continuity across sessions: trend only (p=0.055) |
| **H4** The agent can model its own internal dynamics | ✅ Small but consistent forecasting skill over baseline |
| **H5** Valence signals improve behaviour | ❌ They slightly **hurt**. Arousal ended up tracking *reward noise* instead of *the world changing*, so it triggered pointless exploration |

The two failures taught us the most. They are written up, along with a confound we found and fixed in
our own experiment design, in [`research/observations.md`](research/observations.md).

## Quick start

Python 3.10+ is needed. There is nothing to install.

```powershell
git clone https://github.com/AkshayTripathiAI/ASE.git
cd ASE
python -m unittest discover -s tests -v    # 14 tests, < 1 s
```

### Research console (web UI)

```powershell
python ui/server.py --open                 # http://127.0.0.1:8765 (local only)
```

- **Agent run:** choose steps, seed and which components are on, then watch playback of the hidden
  context, choices, valence, arousal, best-arm rate and the 16-unit internal state. Also shows the
  affect plane, a self-report at the playhead (measured state vs the self-model's forecast),
  perturbation decay and identity. *Persistent agent* mode resumes the same agent across runs.
- **Ablation lab:** removes each component in turn across N seeds, with paired sign-test verdicts,
  a per-metric bar chart and a full table.
- URL options: `?t=end` (skip playback), `?tab=lab`, `?theme=light|dark`.

### Command line

```powershell
python main.py --fresh-memory              # new agent identity, 200 steps
python main.py                             # same agent again: state + memories persist
python main.py --no-valence                # ablations: --no-recurrence --no-memory --no-self-model
```

### Experiments (one per hypothesis)

```powershell
python experiments/compare_recurrence.py   # perturbation decay, recurrent vs feed-forward
python experiments/state_continuity.py     # H1, H2
python experiments/memory_ablation.py      # H3
python experiments/self_model_test.py      # H4
python experiments/valence_test.py         # H5
python experiments/ablation_suite.py       # everything side by side
```

Each takes about 5–40 s on a laptop CPU and writes `logs/results/<name>.json`.

## Repository layout

| Path | Contents |
|---|---|
| `ase/` | Agent components; `agent.py` wires them together, `runner.py` runs episodes |
| `evaluation/metrics.py` | Every metric, with what it does and does **not** measure |
| `experiments/` | One script per hypothesis, plus the ablation suite (paired seeds, sign test) |
| `research/` | Hypotheses, literature review, experiment protocol, **observations log** |
| `ui/` | Local research console (`server.py` + static HTML/JS/CSS) |
| `tests/` | Unit tests: determinism, persistence, ablations, metrics, welfare halt |
| `logs/results/` | Milestone 1 result data (JSON) |

## How we keep it honest

- **Every claim is made relative to an ablation**, on identical seeds.
- **Statistics:** mean ± SD and an exact sign test on paired differences. Milestone 1 is labelled
  *exploratory*; confirmation means re-running on fresh seeds with the analysis fixed in advance.
- **Self-reports are scored, not believed.** The agent's "how I feel" output is checked against its
  measured internal variables. Its wording is a fixed rule-based label, never evidence.
- **Welfare protocol.** We don't think v0.1 can suffer. Safeguards are in place anyway, before the
  architecture gets richer. See [`research/experiment_protocol.md`](research/experiment_protocol.md) §5.

## Roadmap

**Milestone 2: emergent internal dynamics**
- [ ] Arousal driven by *unexpected* uncertainty (the world changed), not reward noise (H5′)
- [ ] A causal/perturbational integration measure to replace the failed proxy
- [ ] A self-model that *steers* behaviour, not just observes it (H7)
- [ ] Valence learned from scratch instead of hand-coded (PyTorch) (H8)
- [ ] Global-workspace bottleneck and broadcast (H6)
- [ ] Confirmatory re-run of Milestone 1 on fresh seeds

## Background reading

Butlin, Long et al. (2023), *Consciousness in Artificial Intelligence: Insights from the Science of
Consciousness*; Seth & Bayne (2022), *Theories of consciousness*. The full annotated list is in
[`research/literature_review.md`](research/literature_review.md).
