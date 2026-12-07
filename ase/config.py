"""Single source of truth for every tunable parameter and ablation switch."""

from dataclasses import dataclass, asdict


@dataclass
class ASEConfig:
    seed: int = 0

    # Environment
    n_arms: int = 4
    n_contexts: int = 3
    block_len: int = 40        # steps before the hidden context switches
    cue_steps: int = 3         # context cue is visible only this many steps per block

    # Architecture
    hidden_dim: int = 16
    leak: float = 0.3          # h' = (1-leak)*h + leak*tanh(...)
    spectral_radius: float = 0.95
    input_gain: float = 1.5

    # Ablation switches (one per hypothesis)
    recurrence: bool = True    # H1/H2
    memory: bool = True        # H3
    self_model: bool = True    # H4
    valence: bool = True       # H5

    # Learning / behaviour
    lr_q: float = 0.15
    lr_self: float = 0.1
    base_temperature: float = 0.15
    arousal_gain: float = 2.0  # how strongly arousal raises exploration + plasticity
    memory_k: int = 8
    memory_beta: float = 1.0
    memory_window: int = 600   # most recent episodes searched during recall

    # Persistence
    db_path: str = ":memory:"  # ":memory:" = no persistence across runs

    # Welfare protocol (research/experiment_protocol.md §5)
    welfare_window: int = 50
    welfare_valence_floor: float = -0.5

    def to_dict(self):
        return asdict(self)
