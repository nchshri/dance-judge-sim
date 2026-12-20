"""Togetherness: how far apart in time dancers hit the same move.

Works on short windows, so a dancer only has to be followed for a few seconds
and not through formation changes. In each window:

1. Follow each dancer and turn them into movement signals: how fast each body
   part moves relative to their own hips, in body heights per second.
2. Compare every pair of dancers at small time shifts. The shift that fits best
   is how far one is behind the other. Pairs whose movement doesn't match at any
   shift are doing different choreography and are left out.
3. Solve for one timing offset per dancer from all the pairs, and report how
   spread out those offsets are, in milliseconds.

Usage (from backend/):  python src/team_sync.py DETECTIONS.npz [OUT.json]
"""
import json
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter

WINDOW_S = 4.0           # about 8 counts at the tempos hip-hop uses
HOP_S = 2.0
MAX_SHIFT_S = 0.4        # further apart than this reads as a different move
# How well two dancers must match to count as doing the same move. Dancers taken
# from unrelated moments reach 0.32 only once in 200 pairs.
MIN_MATCH = 0.35
MIN_COVERAGE = 0.8       # share of the window a dancer must be seen in
MIN_JOINT_CONF = 0.4
MIN_GROUP = 4            # dancers needed for a window to count
SMOOTH_FRAMES = 11       # ~0.37 s: keeps hits, drops detector jitter
MIN_MOVEMENT = 0.15      # body heights per second; below this there's nothing to time

# Elbows, wrists, knees, ankles, and shoulders, measured from the hips.
PARTS = [5, 6, 7, 8, 9, 10, 13, 14, 15, 16]
HIPS = [11, 12]


def link(det, max_gap=8):
    """Joins detections into tracks, frame by frame. Returns a list of
    {frame: detection index}. A track ends rather than guess in a crossing."""
    order = np.argsort(det["frame"], kind="stable")
    frames = det["frame"][order]
    box = det["box"].astype(float)
    centre = (box[:, :2] + box[:, 2:]) / 2
    tall = box[:, 3] - box[:, 1]
    live, done = [], []
    for f in range(int(det["frames"])):
        idx = order[np.searchsorted(frames, f):np.searchsorted(frames, f + 1)]
        idx = idx[det["conf"][idx] > 0.25]
        # The detector sometimes reports one dancer twice.
        keep = []
        idx = idx[np.argsort(-det["conf"][idx])]
        same = _pose_gaps(det["kp"][idx], det["kp"][idx]) / tall[idx][:, None] <= 0.06
        for a in range(len(idx)):
            if not any(same[a, b] for b in range(a) if idx[b] in keep):
                keep.append(idx[a])
        idx = np.array(keep, int)
        done += [t for t in live if f - t["last"] > max_gap]
        live = [t for t in live if f - t["last"] <= max_gap]
        if live and len(idx):
            last = np.array([t["at"][t["last"]] for t in live])
            gap = np.array([f - t["last"] for t in live])
            move = np.array([t["v"] for t in live]) * gap[:, None]
            d = np.linalg.norm(centre[idx][None] - (centre[last] + move)[:, None], axis=2) / tall[last][:, None]
            p = _pose_gaps(det["kp"][last], det["kp"][idx], move) / tall[last][:, None]
            p[np.isinf(p)] = 1.0
            size = np.abs(np.log(tall[idx][None] / tall[last][:, None]))
            ok = (d < 0.25 + 0.03 * gap[:, None]) & (size < 0.5)
            cost = np.where(ok, d + p + 0.3 * size, 9.0)
            rows, cols = linear_sum_assignment(cost)
            taken = set()
            for a, b in zip(rows, cols):
                if cost[a, b] >= 9:
                    continue
                # Two dancers fit almost equally well: stop instead of swapping.
                others = np.delete(cost[a], b)
                if len(others) and others.min() - cost[a, b] < 0.03:
                    continue
                t, i = live[a], idx[b]
                t["v"] = 0.7 * t["v"] + 0.3 * (centre[i] - centre[last[a]]) / gap[a]
                t["at"][f] = int(i)
                t["last"] = f
                taken.add(b)
            idx = np.array([i for b, i in enumerate(idx) if b not in taken], int)
        for i in idx:
            if det["conf"][i] > 0.4:
                live.append({"at": {f: int(i)}, "last": f, "v": np.zeros(2)})
    return [t["at"] for t in done + live]


def _pose_gaps(a, b, move=None):
    """Typical distance in pixels between the same joints, for every pose in a
    against every pose in b. Infinite where too few joints are seen in both."""
    from_ = a[:, None, :, :2] + (0 if move is None else move[:, None, None, :])
    gaps = np.linalg.norm(b[None, :, :, :2] - from_, axis=3)
    gaps[~((a[:, None, :, 2] > 0.3) & (b[None, :, :, 2] > 0.3))] = np.inf
    gaps.sort(axis=2)
    n = np.isfinite(gaps).sum(2)
    lo = np.take_along_axis(gaps, np.maximum(n - 1, 0)[..., None] // 2, 2)[..., 0]
    hi = np.take_along_axis(gaps, np.minimum(n // 2, 16)[..., None], 2)[..., 0]
    out = np.full(n.shape, np.inf)
    out[n >= 4] = (lo[n >= 4] + hi[n >= 4]) / 2
    return out


def movement(det, track, start, length, fps):
    """Movement signals for one dancer in one window, one per row: each part's
    sideways and up-down velocity, then its speed. None if the dancer wasn't seen
    well enough; parts that were mostly hidden are NaN."""
    pose = np.full((length, 17, 2), np.nan)
    heights = []
    for k in range(length):
        i = track.get(start + k)
        if i is not None:
            kp = det["kp"][i]
            good = kp[:, 2] >= MIN_JOINT_CONF
            pose[k, good] = kp[good, :2]
            heights.append(det["box"][i][3] - det["box"][i][1])
    if len(heights) < MIN_COVERAGE * length:
        return None
    hips = pose[:, HIPS].mean(1)
    # Height of the box shrinks in a crouch, so use a tall moment of the window.
    rel = (pose[:, PARTS] - hips[:, None]) / np.percentile(heights, 90)
    t = np.arange(length)
    out = np.full((len(PARTS) * 2, length), np.nan)
    for p in range(len(PARTS)):
        seen = ~np.isnan(rel[:, p, 0])
        if seen.mean() < MIN_COVERAGE:
            continue
        for axis in (0, 1):
            x = np.interp(t, t[seen], rel[seen, p, axis])
            out[2 * p + axis] = savgol_filter(x, SMOOTH_FRAMES, 2, deriv=1) * fps
    if np.isnan(out).mean() > 0.4 or np.sqrt(np.nanmean(out ** 2)) < MIN_MOVEMENT:
        return None
    speed = np.repeat(np.hypot(out[0::2], out[1::2]), 2, axis=0)
    return np.vstack([out, speed])


def best_shift(a, b, max_shift):
    """(shift, match): how many frames b is behind a, and how well they agree."""
    both = ~np.isnan(a[:, 0]) & ~np.isnan(b[:, 0])
    if both.sum() < 8:
        return 0.0, 0.0
    a, b = a[both], b[both]
    n = a.shape[1]
    scores = []
    for s in range(-max_shift, max_shift + 1):
        x = a[:, max(0, -s):n - max(0, s)]
        y = b[:, max(0, s):n - max(0, -s)]
        x = x - x.mean(1, keepdims=True)
        y = y - y.mean(1, keepdims=True)
        scores.append((x * y).sum() / (np.sqrt((x ** 2).sum() * (y ** 2).sum()) + 1e-9))
    scores = np.array(scores)
    k = int(scores.argmax())
    if k in (0, len(scores) - 1):
        return 0.0, 0.0        # still improving at the edge: not a real match
    l, m, r = scores[k - 1:k + 2]
    return k - max_shift + 0.5 * (l - r) / (l - 2 * m + r - 1e-12), float(m)


def solve_offsets(signals, max_shift, min_match=MIN_MATCH):
    """One timing offset per dancer (frames, 0 = the group's middle) for the
    largest group doing the same move. Returns (indices, offsets, mean match)."""
    n = len(signals)
    shift, match = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            s, m = best_shift(signals[i], signals[j], max_shift)
            shift[i, j], shift[j, i], match[i, j], match[j, i] = s, -s, m, m
    linked = match >= min_match
    groups, left = [], set(range(n))
    while left:
        group, edge = set(), {left.pop()}
        while edge:
            i = edge.pop()
            group.add(i)
            new = {j for j in left if linked[i, j]}
            left -= new
            edge |= new
        groups.append(sorted(group))
    group = max(groups, key=len)
    # Someone tied to the group by a single pair isn't reliable.
    group = [i for i in group if linked[i, group].sum() >= min(2, len(group) - 1)]
    if len(group) < 2:
        return [], np.array([]), 0.0
    rows, rhs, weight = [], [], []
    for a, i in enumerate(group):
        for b in range(a + 1, len(group)):
            j = group[b]
            if linked[i, j]:
                row = np.zeros(len(group))
                row[a], row[b] = -1, 1
                rows.append(row), rhs.append(shift[i, j]), weight.append(match[i, j])
    rows, rhs, weight = np.array(rows), np.array(rhs), np.array(weight)
    w = weight.copy()
    for _ in range(10):        # lower the say of pairs that disagree with the rest
        x = np.linalg.lstsq(rows * w[:, None], rhs * w, rcond=None)[0]
        w = weight / np.maximum(1, np.abs(rows @ x - rhs) / 1.0)
    return group, x - np.median(x), float(weight.mean())


def spread(offsets):
    """Standard deviation of the offsets, estimated from the typical gap between
    two dancers so that one bad reading, or a small group, doesn't skew it."""
    gaps = np.abs(offsets[:, None] - offsets)[np.triu_indices(len(offsets), 1)]
    return float(np.median(gaps) / 0.954)


def analyze(det, tracks=None):
    fps = float(det["fps"])
    tracks = link(det) if tracks is None else tracks
    length, hop = round(WINDOW_S * fps), round(HOP_S * fps)
    max_shift = round(MAX_SHIFT_S * fps)
    windows = []
    for start in range(0, int(det["frames"]) - length + 1, hop):
        found = [(k, m) for k, t in enumerate(tracks)
                 if (m := movement(det, t, start, length, fps)) is not None]
        row = {"start_s": round(float(det["start"]) + start / fps, 2), "followed": len(found), "matched": 0}
        if len(found) >= MIN_GROUP:
            group, x, match = solve_offsets([m for _, m in found], max_shift)
            row["matched"] = len(group)
            if len(group) >= MIN_GROUP:
                row |= {"spread_ms": round(spread(x) / fps * 1000, 1), "match": round(match, 3),
                        "offsets_ms": {str(found[g][0]): round(o / fps * 1000) for g, o in zip(group, x)}}
        windows.append(row)
    return windows


if __name__ == "__main__":
    with np.load(sys.argv[1]) as z:
        result = analyze({k: z[k] for k in z.files})
    good = [w["spread_ms"] for w in result if "spread_ms" in w]
    print(f"{len(good)} of {len(result)} windows measured")
    if good:
        print(f"togetherness: dancers are typically {np.median(good):.0f} ms off the group")
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w") as f:
            json.dump(result, f, indent=1)
