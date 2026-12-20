"""Checks togetherness against made-up dancers whose timing is known.
Run from backend/:  python tests/test_team_sync.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import team_sync as T

FPS = 30000 / 1001


def team(delays_ms, seconds=12, seed=0, same=True):
    """Detections for dancers doing one routine, each delayed by delays_ms."""
    rng = np.random.default_rng(seed)
    n = round(seconds * FPS)
    t = np.arange(n) / FPS
    base = np.array([[0, -90], [0, -95], [0, -95], [0, -93], [0, -93], [18, -70], [-18, -70], [30, -40], [-30, -40],
                     [35, -10], [-35, -10], [12, 0], [-12, 0], [15, 45], [-15, 45], [15, 90], [-15, 90]], float)
    out = {"frame": [], "box": [], "conf": [], "kp": []}

    def routine(r):
        f, p, a = r.uniform(.4, 2.2, (17, 2, 5)), r.uniform(0, 6.3, (17, 2, 5)), r.uniform(1, 5, (17, 2, 5))
        a[11:13] = 0
        return lambda x: (a[None] * np.sin(6.283 * f[None] * x[:, None, None, None] + p[None])).sum(-1)

    shared = routine(rng)
    for d, ms in enumerate(delays_ms):
        move = shared if same else routine(np.random.default_rng(100 + d))
        xy = base + move(t - ms / 1000) + [200 + 200 * d, 500] + rng.normal(0, .8, (n, 17, 2))
        out["frame"] += list(range(n))
        out["box"] += [[*p.min(0), *p.max(0)] for p in xy]
        out["conf"] += [.9] * n
        out["kp"] += list(np.dstack([xy, np.full((n, 17), .9)]))
    return {k: np.array(v) for k, v in out.items()} | {"frames": n, "fps": FPS, "start": 0.0}


def check(name, ok, detail):
    print(("ok   " if ok else "FAIL ") + name, detail)
    return ok


if __name__ == "__main__":
    results = []
    for delays in ([0] * 8, [-60, -30, -10, 0, 10, 20, 40, 70], [-150, -80, -20, 0, 30, 60, 110, 160]):
        want = T.spread(np.array(delays, float))
        got = [w["spread_ms"] for w in T.analyze(team(delays)) if "spread_ms" in w]
        results.append(check(f"known spread {want:.0f} ms", len(got) == 5 and abs(np.median(got) - want) < 6, got))
    got = [w for w in T.analyze(team([0] * 8, same=False)) if "spread_ms" in w]
    results.append(check("different routines aren't timed", not got, f"{len(got)} windows"))
    sys.exit(not all(results))
