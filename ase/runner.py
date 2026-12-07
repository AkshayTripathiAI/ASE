"""Run an agent in the environment and return a full trace for evaluation."""

import os
import sqlite3

from .agent import ASEAgent
from .environment import ContextualBandit
from .welfare import WelfareHalt


def run(cfg, steps, env_seed=None, world_seed=None, persist=True, on_step=None):
    env = ContextualBandit(cfg.n_arms, cfg.n_contexts, cfg.block_len, cfg.cue_steps,
                           seed=cfg.seed if env_seed is None else env_seed,
                           world_seed=cfg.seed if world_seed is None else world_seed)
    agent = ASEAgent(cfg)
    trace, halted = [], None
    try:
        for _ in range(steps):
            switched, context, tib = env.just_switched, env.context, env.t_in_block
            action = agent.act(env.cue())
            reward = env.step(action)
            try:
                rec = agent.learn(reward)
            except WelfareHalt as e:
                halted = str(e)
                break
            rec.update(context=context, switched=switched, best_arm=env.best_arm[context],
                       t_in_block=tib)
            trace.append(rec)
            if on_step:
                on_step(rec, agent)
        report = agent.self_report()
        core = agent.core
    finally:
        agent.close(persist=persist)
    return {"trace": trace, "report": report, "core": core, "halted": halted,
            "resumed": agent.resumed, "config": cfg.to_dict()}


def sessions_so_far(db_path):
    """How many sessions a persisted agent has lived (0 if none). Used to give each
    resumed session a new trajectory in the same world."""
    if db_path == ":memory:" or not os.path.exists(db_path):
        return 0
    try:
        con = sqlite3.connect(db_path)
        try:
            row = con.execute("SELECT sessions FROM identity").fetchone()
        finally:
            con.close()
        return row[0] if row else 0
    except sqlite3.Error:
        return 0
