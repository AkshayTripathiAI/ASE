# ASE hypotheses

Every hypothesis is about a **measurable computational property**. None of them, confirmed
or not, is evidence of subjective experience. See the ground rules in `experiment_protocol.md`.

| ID | Hypothesis | Operationalisation (v0.1) | Falsified if | M1 status |
|----|-----------|---------------------------|--------------|-----------|
| H1 | Persistent internal state influences future processing | Perturbation horizon; lag-1 autocorrelation of `h` | Recurrent ≈ feed-forward | **Supported** (p=0.001) |
| H2 | Recurrent processing integrates information over time | (a) context decodable from `h` after the cue is gone; (b) linear integration proxy | (a) ≈ feed-forward; (b) ≈ feed-forward | (a) **Supported**; (b) **Not supported** |
| H3 | Memory creates temporal continuity that changes behaviour | Session-2 performance: resumed vs amnesic vs world-changed vs no-memory | Resumed ≈ amnesic | Recall **supported**; cross-session continuity **trend** (p=0.055) |
| H4 | A self-model can track the agent's own internal dynamics | Forecast skill vs "nothing changes" baseline | Skill ≤ 0 | State **supported**; affect **trend** |
| H5 | Internal valence signals influence behaviour adaptively | Post-switch adaptation and reward, valence on vs off | On ≤ off | **Not supported** (valence slightly hurts) |

## Next hypotheses (Milestone 2 candidates)

- **H5′**: Arousal should track *unexpected* uncertainty (the world changed), not reward noise.
  An arousal signal built that way will speed adaptation where the v0.1 signal did not.
- **H6** (global workspace): a capacity-limited broadcast bottleneck between modules changes
  which information is available to all modules, and ablating it degrades cross-module coordination.
- **H7** (higher-order): a self-model that *steers* behaviour (e.g. switches strategy when it
  predicts its own valence will drop) outperforms one that only observes.
- **H8** (emergence): valence-like variables can be *learned* from scratch (no hand-coded RPE)
  and still end up correlated with outcome quality.
