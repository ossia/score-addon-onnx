"""Run paired dropouts through the production C++ filters. See PREDICTION.md."""

import argparse, csv, itertools, json, struct, subprocess
from pathlib import Path
import numpy as np
from split_score import MARKS, score
from follow_score import metrics

NAMES = "Hold Subject Velocity Damped AlphaBeta Regression Kalman Articulated Angular IMM RTS Polynomial Linear Hermite".split()
GAPS = (1, 2, 3, 5, 10, 15)
marks = json.loads(Path(__file__).with_name("follow_marks.json").read_text())


def run(batch):
    binary = bytearray()
    for x, target, edge, hz, scale, threshold, horizon, lag, recovery in batch:
        world = len(scale) == 3
        aspect = 1 if world else scale[0] / scale[1]
        binary.extend(
            struct.pack(
                "=5i5d",
                len(x),
                x.shape[1],
                len(edge),
                target,
                world,
                aspect,
                threshold,
                horizon,
                lag,
                recovery,
            )
        )
        binary.extend(np.asarray(edge, dtype="i4").tobytes())
        binary.extend((np.arange(len(x), dtype="f8") / hz).tobytes())
        binary.extend(x.astype("f4").tobytes())
    raw = subprocess.run(
        [args.runner, "stream"], input=binary, stdout=subprocess.PIPE, check=True
    ).stdout
    out = np.frombuffer(raw, dtype="f4")
    assert np.isfinite(out).all()
    pos = 0
    for x, *_ in batch:
        size = 14 * len(x) * 4
        yield out[pos : pos + size].reshape(14, len(x), 4)
        pos += size
    assert pos == out.size


# Mask one target while leaving adjacent observed joints intact. Fixed warmup,
# post-roll and uniform timing in each trial. Never borrow across identities.
def trials(
    name,
    source,
    truth,
    hz,
    scale,
    edges,
    targets,
    cutoff,
    stride,
    horizon=0.5,
    recovery=0.035,
):
    size = len(scale)
    lag = min(3, int(0.05 * hz + 1e-7)) / hz
    for gap in GAPS:
        batch = []
        refs = []
        start = 12
        end = start + gap
        for k, parent in targets:
            for a in range(0, len(source) - end - 4, stride):
                x = source[a : a + end + 5].copy()
                if not (x[start - 3 : end + 1, k, 3] >= max(0.4, cutoff)).all():
                    continue
                if not (x[:, 0, 3] >= 0).all():
                    continue
                x[start:end, k, 3] = min(0.01, cutoff * .5)
                x[start:end, k, :3] = 0.93  # plausible but far: no leakage of XYZ
                batch.append((x, k, edges, hz, scale, cutoff, horizon, lag, recovery))
                refs.append(
                    (
                        truth[a : a + len(x), k, :size],
                        truth[a : a + len(x), parent, :size] if parent >= 0 else None,
                    )
                )
        if not batch:
            continue
        y = np.stack(list(run(batch)))
        sl = slice(start, end)
        pred = y[:, :, :, :size] * scale
        actual = np.stack([r[0] for r in refs])[:, None] * scale
        error = pred - actual
        valid = y[:, :, :, 3] > 0
        dist = lambda v: np.linalg.norm(v, axis=-1)
        err = dist(error[:, :, sl])
        mask = valid[:, :, sl]
        common = mask.all(axis=1)
        bone = np.full_like(err, np.nan)
        if refs[0][1] is not None:
            p = np.stack([r[1] for r in refs])[:, None, sl] * scale
            bone = np.abs(dist(pred[:, :, sl] - p) - dist(actual[:, :, sl] - p))
        for i, m in enumerate(NAMES):
            ok = mask[:, i]
            v = err[:, i][ok]

            def mean(x):
                return float(np.mean(x)) if x.size else ""

            def q(x):
                return float(np.quantile(x, 0.95)) if x.size else ""

            back = valid[:, i, end] & valid[:, i, end - 1]
            entry = valid[:, i, start] & valid[:, i, start - 1]
            b = bone[:, i][ok]
            writer.writerow(
                [
                    name,
                    hz,
                    round(lag * 1000, 3) if i >= 10 else 0,
                    gap,
                    m,
                    len(refs),
                    ok.size,
                    len(v),
                    mean(v),
                    q(v),
                    int(common.sum()),
                    mean(err[:, i][common]),
                    int(entry.sum()),
                    int(back.sum()),
                    mean(b[np.isfinite(b)]),
                    mean(
                        dist(error[entry, i, start] - error[entry, i, start - 1]) * hz
                    ),
                    mean(dist(error[back, i, end] - error[back, i, end - 1])),
                    mean(dist(error[back, i, end])),
                    mean(dist(pred[back, i, end] - pred[back, i, end - 1])),
                ]
            )


def synthetic():
    rng = np.random.default_rng(38)
    for hz in [30, 60, 120]:
        for kind in ["rest", "linear", "turn", "stop", "rotation"]:
            t = np.arange(hz * 8) / hz
            xyz = np.zeros((len(t), 3, 4))
            xyz[:, :, :2] = 0.38
            xyz[:, :, 3] = 0.9
            if kind == "linear":
                xyz[:, :, 0] += (t * 0.07)[:, None]
            if kind == "stop":
                xyz[:, 2, 0] += 0.18 * np.clip(np.minimum(t % 2, 1.6 - t % 2), 0, 0.35)
            if kind == "turn":
                xyz[:, 2, 0] += 0.14 * np.arcsin(np.sin(t * 7))
            if kind == "rotation":
                xyz[:, :, 1] += 0.06 * np.sin(t * 6)[:, None]
                xyz[:, 2, 0] += 0.1 * np.cos(t * 8)
                xyz[:, 2, 1] += 0.1 * 16 / 9 * np.sin(t * 8)
            else:
                xyz[:, 2, 1] += 0.1
            noisy = xyz.copy()
            noisy[:, :, :2] += rng.normal(0, 0.002, (len(t), 3, 2))
            trials(kind, noisy, xyz, hz, [1920, 1080], [(1, 2)], [(2, 1)], 0.3, 5)


# Replays must be collected with zero horizon and recovery, using a tiny
# positive threshold: only actual native observations survive, never holds.
def replay(path):
    model, clip, _ = path.name.rsplit(".", 2)
    hz = {"a": 25, "b": 30000 / 1001, "camera": 20, "hand": 30, "face": 30}[clip]
    scale = [960, 576] if clip in ("hand", "face") else [1920, 1080]
    doc = json.loads(path.read_text())
    frames = doc["prediction"]
    name = path.stem
    cutoff = float(
        np.float32(
            next(
                next(iter(v.values()))
                for i, v in json.loads((args.presets / (model + ".scp")).read_text())[
                    "Preset"
                ]
                if i == 4
            )
        )
    )
    body = clip in ("a", "b")
    primary = {
        r["image_id"]: r["track_id"]
        for r in doc["results"]
        if r.get("primary", True) and r["score"] > 0
    }
    tracks = {}
    for i, row in enumerate(frames):
        assert row["frame"] == i
        g = row["geometry"]
        pos = 0
        while pos < len(g):
            ident, n, w = g[pos : pos + 3]
            pos += 3
            for metric, count in enumerate([n, w]):
                if not count:
                    continue
                p = np.array(g[pos : pos + 4 * count]).reshape(-1, 4)
                pos += 4 * count
                if body and primary.get(i) != ident:
                    continue
                key = (ident, count, metric)
                if key not in tracks:
                    tracks[key] = {}
                tracks[key][i] = p
        assert pos == len(g)
    if body:
        key = "aerial" if clip == "b" else "stage"
        baseline = metrics(doc, marks[key], 4 if clip == "b" else 10, cutoff)
        split = score(doc, cutoff) if clip == "b" else {}
        legacy.writerow(
            [
                name,
                baseline["scored_matches"],
                baseline["changes"],
                baseline["jumps"],
                baseline["half"],
                split.get("wrist"),
                split.get("ankles"),
                split.get("retained"),
            ]
        )
    for metric in [0, 1]:
        seq = []
        pairs = []
        for (ident, n, world), rows in tracks.items():
            if world != metric:
                continue
            for _, group in itertools.groupby(enumerate(rows), lambda r: r[1] - r[0]):
                ids = [i for _, i in group]
                points = np.stack([rows[i] for i in ids])
                seq.append(points)
                if body and not metric:
                    pairs.append((ids, points))
        if not seq:
            continue
        n = seq[0].shape[1]
        if body:
            targets = (
                [(15, 13), (16, 14), (27, 25), (28, 26)]
                if n == 33
                else [(9, 7), (10, 8), (15, 13), (16, 14)]
            )
        elif n == 21:
            targets = [(j, j - 1) for j in (4, 8, 12, 16, 20)]
        else:
            targets = [
                (j, -1)
                for j in ([33, 61, 152, 263, 291] if n == 478 else [0, 16, 54, 76, 82])
            ]
        edges = [(p, j) for j, p in targets if p >= 0]
        if pairs:
            natural(name, pairs, targets, edges, cutoff, hz, clip)
        # Separate tracks by an invalid sentinel. Full pose displacement still
        # comes from all observed joints, not just a selected wrist or ankle.
        arr = np.concatenate([np.concatenate([p, np.full((1, n, 4), -1)]) for p in seq])
        trials(
            name + (".mm" if metric else ""),
            arr,
            arr,
            hz,
            [1000] * 3 if metric else scale,
            edges,
            targets,
            cutoff,
            17 if body else 4,
        )


def natural(name, pairs, targets, edges, cutoff, hz, clip):
    # Primary subject only. Evaluate all annotations, including unavailable
    # frames, using the existing permutation-invariant 60 px tolerance.
    positions = {}
    batch = []
    for ids, x in pairs:
        for k, _ in targets:
            batch.append((x, k, edges, hz, [1920, 1080], cutoff, 0.1, 1 / hz, 0.035))
    it = run(batch)
    for ids, x in pairs:
        y = np.stack([next(it) for _ in targets], axis=2)
        for j, i in enumerate(ids):
            positions[i] = y[:, j]
    labels = (
        [("stage", marks["stage"], 2)]
        if clip == "a"
        else [
            ("aerial", marks["aerial"], 0),
            ("split-wrist", {str(i): [v[0]] for i, v in MARKS.items()}, 0),
            ("split-ankles", {str(i): v[1:3] for i, v in MARKS.items()}, 2),
        ]
    )
    for kind, gt, k in labels:
        for m, method in enumerate(NAMES):
            hits = observed = usable = total = 0
            for frame, pts in gt.items():
                total += len(pts)
                if int(frame) not in positions:
                    continue
                xy = positions[int(frame)][m, k : k + 2]
                d = np.linalg.norm(
                    xy[None, :, :2] * [1920, 1080] - np.array(pts)[:, None], axis=-1
                )

                def best(valid):
                    return max(
                        sum(valid[j] and d[i, j] <= 60 for i, j in enumerate(p))
                        for p in itertools.permutations(range(2), len(pts))
                    )

                hits += best(xy[:, 3] > 0)
                observed += best(xy[:, 3] == 1)
                usable += min(len(pts), sum(xy[:, 3] > 0))
            labels_out.writerow([name, kind, method, total, usable, observed, hits])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runner", type=Path)
    ap.add_argument("presets", type=Path)
    ap.add_argument("traces", type=Path, nargs="*")
    args = ap.parse_args()
    with (
        open("gaps.csv", "w") as f,
        open("labels.csv", "w") as l,
        open("legacy.csv", "w") as g,
    ):
        writer = csv.writer(f)
        labels_out = csv.writer(l)
        legacy = csv.writer(g)
        writer.writerow(
            "source,hz,lag_ms,gap,method,trials,targets,covered,mean,p95,common_count,common_mean,entry_count,return_count,bone_error,entry_velocity_error,return_step_error,return_position_error,return_step".split(
                ","
            )
        )
        labels_out.writerow(
            "source,labels,method,total,usable,observed_hits,all_hits".split(",")
        )
        legacy.writerow(
            "source,scored_hits,changes,jumps,half,split_wrist,split_ankles,split_retained".split(
                ","
            )
        )
        synthetic()
        for path in args.traces:
            print(path, flush=True)
            replay(path)
