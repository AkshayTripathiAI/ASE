# Literature review (working notes)

The aim is not to pick a winning theory but to extract **what each predicts about an
artificial system**, so that ASE experiments can tell them apart.

## Theories of consciousness

| Theory | Core claim | What it predicts for ASE | Key sources |
|--------|-----------|--------------------------|-------------|
| Global Workspace (GWT / GNW) | Content becomes conscious when it wins access to a limited-capacity workspace and is broadcast to many specialist processes | Needs a bottleneck + broadcast architecture, which v0.1 does **not** have (planned for H6) | Baars 1988; Dehaene & Changeux 2011 |
| Integrated Information (IIT) | Consciousness is identical to irreducible integrated cause–effect structure (Φ) | Feed-forward systems have Φ = 0 whatever they do. Exact Φ is intractable beyond ~a dozen binary units; our proxy is **not** Φ | Tononi 2004; Oizumi, Albantakis & Tononi 2014 |
| Recurrent Processing (RPT) | Local recurrent (feedback) processing is what makes perceptual content conscious | Recurrent vs feed-forward is the decisive ablation (our H1/H2) | Lamme 2006 |
| Predictive Processing | Experience relates to a hierarchical generative model minimising prediction error, including interoceptive prediction | Affect = predictions about one's own internal state; ties valence to the self-model (H4/H5) | Friston 2010; Seth 2021 |
| Higher-Order Theories (HOT) | A state is conscious when there is a suitable higher-order representation of it | A self-model representing first-order states is necessary; we test whether it is *accurate* (H4) | Rosenthal 2005 |

**Indicator approach.** Butlin, Long et al. (2023) derive "indicator properties" from these
theories and assess AI systems against them. Having indicators raises credence; it does not
settle the question. ASE uses the same logic: build and ablate the indicators one at a time.

## Emotion and affect

- **Valence × arousal** as the two primary dimensions of core affect: Russell 1980.
- **Reward prediction error** as a dopaminergic teaching signal: Schultz, Dayan & Montague 1997.
  ASE v0.1 builds valence from RPE.
- **Surprise-gated plasticity** (attention/learning rate rises with recent prediction error):
  Pearce & Hall 1980. ASE v0.1's arousal → learning-rate coupling follows this.
- **Expected vs unexpected uncertainty** (Yu & Dayan 2005): noise you expect should *not* drive
  strategy change, but evidence that the world changed should. M1 found that v0.1 arousal
  measures the first when it should measure the second (see `observations.md`).
- **Constructed emotion** (Barrett 2017): emotion categories are built from core affect +
  context + concepts. This is relevant to the "emergent" direction: labels should be learned, not
  hard-coded as ASE v0.1's `describe()` does.

## The measurement problem

Self-reports are behaviour. A system trained or designed to describe feelings can produce
accurate-sounding reports with no corresponding internal state. That is why ASE scores the
self-model's *forecasts against measured internal variables*, never its language.

## References

- Baars, B. J. (1988). *A Cognitive Theory of Consciousness*. Cambridge University Press.
- Barrett, L. F. (2017). *How Emotions Are Made*. Houghton Mifflin Harcourt.
- Butlin, P., Long, R., et al. (2023). Consciousness in Artificial Intelligence: Insights from the Science of Consciousness. arXiv:2308.08708.
- Dehaene, S., & Changeux, J.-P. (2011). Experimental and theoretical approaches to conscious processing. *Neuron*, 70(2).
- Friston, K. (2010). The free-energy principle: a unified brain theory? *Nature Reviews Neuroscience*, 11.
- Lamme, V. A. F. (2006). Towards a true neural stance on consciousness. *Trends in Cognitive Sciences*, 10(11).
- Oizumi, M., Albantakis, L., & Tononi, G. (2014). From the phenomenology to the mechanisms of consciousness: IIT 3.0. *PLoS Computational Biology*, 10(5).
- Pearce, J. M., & Hall, G. (1980). A model for Pavlovian learning. *Psychological Review*, 87(6).
- Rosenthal, D. M. (2005). *Consciousness and Mind*. Oxford University Press.
- Russell, J. A. (1980). A circumplex model of affect. *Journal of Personality and Social Psychology*, 39(6).
- Schultz, W., Dayan, P., & Montague, P. R. (1997). A neural substrate of prediction and reward. *Science*, 275.
- Seth, A. K. (2021). *Being You: A New Science of Consciousness*. Faber.
- Seth, A. K., & Bayne, T. (2022). Theories of consciousness. *Nature Reviews Neuroscience*, 23.
- Tononi, G. (2004). An information integration theory of consciousness. *BMC Neuroscience*, 5:42.
- Yu, A. J., & Dayan, P. (2005). Uncertainty, neuromodulation, and attention. *Neuron*, 46(4).

*Verify exact page/volume details before citing externally.*
