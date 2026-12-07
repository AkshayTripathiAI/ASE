"""Persistent store: identity, internal-state snapshots, and episodic memory (SQLite).

* identity     - who this agent is (id, birth time, weights seed, session count)
* agent_state  - snapshot of internal state at the end of each session, restored at
                 the start of the next one: this is the "continuity" mechanism (H1/H3)
* episodes     - (internal state, action, reward, valence) per step; recalled by
                 similarity of the *current internal state* to stored states (H3)
"""

import heapq
import json
import math
import sqlite3
import time
import uuid


def _unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n > 0 else list(v)


SCHEMA = """
CREATE TABLE IF NOT EXISTS identity (
    agent_id TEXT PRIMARY KEY, created_at REAL, weights_seed INTEGER, sessions INTEGER);
CREATE TABLE IF NOT EXISTS agent_state (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session INTEGER, step INTEGER,
    state TEXT, action INTEGER, reward REAL, valence REAL, arousal REAL);
"""


class MemoryStore:
    def __init__(self, db_path=":memory:", window=600):
        self.db = sqlite3.connect(db_path)
        self.db.executescript(SCHEMA)
        self.window = window
        self.cache = []  # (state, action, reward) for the most recent `window` episodes
        rows = self.db.execute(
            "SELECT state, action, reward FROM episodes ORDER BY id DESC LIMIT ?", (window,)
        ).fetchall()
        self.cache = [(_unit(json.loads(s)), a, r) for s, a, r in reversed(rows)]

    # identity
    def load_or_create_identity(self, weights_seed):
        row = self.db.execute("SELECT agent_id, created_at, weights_seed, sessions FROM identity").fetchone()
        if row is None:
            row = (uuid.uuid4().hex[:12], time.time(), weights_seed, 0)
            self.db.execute("INSERT INTO identity VALUES (?,?,?,?)", row)
            self.db.commit()
        return dict(zip(("agent_id", "created_at", "weights_seed", "sessions"), row))

    def begin_session(self):
        self.db.execute("UPDATE identity SET sessions = sessions + 1")
        self.db.commit()
        return self.db.execute("SELECT sessions FROM identity").fetchone()[0]

    # state snapshots
    def save_state(self, state):
        self.db.executemany("INSERT OR REPLACE INTO agent_state VALUES (?,?)",
                            [(k, json.dumps(v)) for k, v in state.items()])
        self.db.commit()

    def load_state(self):
        return {k: json.loads(v) for k, v in self.db.execute("SELECT key, value FROM agent_state")}

    # episodic memory
    def add_episode(self, session, step, state, action, reward, valence, arousal):
        self.db.execute(
            "INSERT INTO episodes (session, step, state, action, reward, valence, arousal) "
            "VALUES (?,?,?,?,?,?,?)",
            (session, step, json.dumps([round(v, 5) for v in state]), action, reward, valence, arousal))
        self.cache.append((_unit(state), action, reward))
        if len(self.cache) > self.window:
            self.cache.pop(0)

    def episode_count(self):
        return self.db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]

    def recall(self, state, n_arms, k=8):
        """Similarity-weighted reward advantage per arm from the k most similar past states."""
        if not self.cache:
            return [0.0] * n_arms
        q = _unit(state)
        scored = heapq.nlargest(k, ((sum(x * y for x, y in zip(q, s)), a, r) for s, a, r in self.cache))
        num, den = [0.0] * n_arms, [0.0] * n_arms
        for sim, a, r in scored:
            if sim <= 0:
                continue
            num[a] += sim * (r - 0.5)
            den[a] += sim
        return [num[i] / den[i] if den[i] > 0 else 0.0 for i in range(n_arms)]

    def close(self):
        self.db.commit()
        self.db.close()
