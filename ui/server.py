"""ASE research console - local web UI (standard library only).

    python ui/server.py            # then open http://127.0.0.1:8765
    python ui/server.py --open     # also opens the browser

Binds to 127.0.0.1 only. Runs the real agent; nothing is simulated in the browser.
"""

import argparse
import json
import math
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ase.config import ASEConfig  # noqa: E402
from ase.memory import MemoryStore  # noqa: E402
from ase.runner import run, sessions_so_far  # noqa: E402
from evaluation.metrics import perturbation_horizon, summarize  # noqa: E402
from experiments._common import paired_diff, run_condition, sign_test_p  # noqa: E402

STATIC = os.path.join(ROOT, "ui", "static")
DB = os.path.join(ROOT, "logs", "ase_memory.sqlite")
LOCK = threading.Lock()  # one experiment at a time (shared SQLite file, CPU-bound work)
MAX_STEPS = 3000
COMPONENTS = ("recurrence", "memory", "valence", "self_model")

ABLATIONS = [
    ("full", {}),
    ("no recurrence", {"recurrence": False}),
    ("no memory", {"memory": False}),
    ("no valence", {"valence": False}),
    ("no self-model", {"self_model": False}),
    ("all four off", {"recurrence": False, "memory": False, "valence": False, "self_model": False}),
]
ABLATION_METRICS = ["mean_reward", "optimal_rate", "adaptation", "perturbation_horizon",
                    "context_decodability", "integration_proxy", "self_state_skill", "self_valence_skill"]


def clean(o):
    """JSON-safe: NaN/inf -> None, rounded floats to keep payloads small."""
    if isinstance(o, float):
        return round(o, 5) if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


def agent_info():
    if not os.path.exists(DB):
        return {"exists": False}
    store = MemoryStore(DB)
    try:
        ident = store.load_or_create_identity(0) if store.db.execute(
            "SELECT 1 FROM identity").fetchone() else None
        return {"exists": ident is not None, "identity": ident, "episodes": store.episode_count()}
    finally:
        store.close()


def do_run(p):
    steps = max(20, min(MAX_STEPS, int(p.get("steps", 400))))
    seed = int(p.get("seed", 0))
    flags = {c: bool(p.get(c, True)) for c in COMPONENTS}
    persistent = bool(p.get("persistent", False))
    if persistent:
        os.makedirs(os.path.dirname(DB), exist_ok=True)
        cfg = ASEConfig(seed=seed, db_path=DB, **flags)
        res = run(cfg, steps, env_seed=seed + 1000 * sessions_so_far(DB))
    else:
        cfg = ASEConfig(seed=seed, **flags)
        res = run(cfg, steps, persist=False)
    summary = summarize(res, cfg.n_contexts)
    pert = perturbation_horizon(res["core"], res["trace"])
    keep = ("t", "context", "best_arm", "action", "reward", "rpe", "valence", "arousal",
            "temperature", "switched", "t_in_block", "h", "self_pred", "self_actual")
    trace = []
    for r in res["trace"]:
        row = {k: r[k] for k in keep}
        # self-model: only the affect part is shown in the UI
        row["self_pred"] = r["self_pred"][:2] if r["self_pred"] else None
        row["self_actual"] = r["self_actual"][:2] if r["self_actual"] else None
        trace.append(row)
    return {"config": cfg.to_dict(), "summary": summary, "report": res["report"],
            "resumed": res["resumed"], "halted": res["halted"], "persistent": persistent,
            "perturbation": pert, "trace": trace}


def do_ablation(p):
    seeds = range(max(2, min(20, int(p.get("seeds", 5)))))
    steps = max(200, min(2000, int(p.get("steps", 800))))
    conds = [run_condition(name, seeds, steps, **ov) for name, ov in ABLATIONS]
    full = conds[0]
    out = []
    for c in conds:
        row = {"name": c["name"], "metrics": {}}
        for k in ABLATION_METRICS:
            vals = [r[k] for r in c["runs"] if r[k] is not None and math.isfinite(r[k])]
            mean = sum(vals) / len(vals) if vals else None
            sd = (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 if len(vals) > 1 else 0.0
            entry = {"mean": mean, "sd": sd, "per_seed": [r[k] for r in c["runs"]]}
            if c is not full:
                d, dsd, wins, n = paired_diff(c, full, k)
                lower = n - wins - sum(1 for a, b in zip(c["runs"], full["runs"]) if a[k] == b[k])
                ties = n - wins - lower
                entry.update(diff=d, diff_sd=dsd, higher=wins, lower=lower, ties=ties,
                             p_higher=sign_test_p(wins, n), p_lower=sign_test_p(lower, n))
            row["metrics"][k] = entry
        out.append(row)
    # perturbation decay, recurrent vs feed-forward, on seed 0
    curves = {}
    for name, rec in (("recurrent", True), ("feed-forward", False)):
        r = run(ASEConfig(seed=0, recurrence=rec), steps, persist=False)
        curves[name] = perturbation_horizon(r["core"], r["trace"])["curve"]
    return {"seeds": len(seeds), "steps": steps, "conditions": out, "curves": curves}


def do_reset(_p):
    if os.path.exists(DB):
        os.remove(DB)
    return {"ok": True}


ROUTES = {"/api/run": do_run, "/api/ablation": do_ablation, "/api/reset": do_reset}
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write("  %s\n" % (fmt % args))

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(clean(body)).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/agent":
            with LOCK:
                return self._send(200, agent_info())
        name = "index.html" if path == "/" else path.lstrip("/")
        full = os.path.realpath(os.path.join(STATIC, name))
        if not full.startswith(os.path.realpath(STATIC)) or not os.path.isfile(full):
            return self._send(404, {"error": "not found"})
        with open(full, "rb") as f:
            self._send(200, f.read(), TYPES.get(os.path.splitext(full)[1], "application/octet-stream"))

    def do_POST(self):
        fn = ROUTES.get(self.path)
        if fn is None:
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(n) or b"{}")
            with LOCK:
                self._send(200, fn(payload))
        except Exception as e:  # surface errors to the UI instead of a dropped connection
            self._send(500, {"error": f"{type(e).__name__}: {e}"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="open the browser")
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}"
    print(f"ASE research console -> {url}   (Ctrl+C to stop)")
    if a.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
