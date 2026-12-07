"""Historical face/hand accuracy definitions. Input: COCO-WholeBody subset JSON
and the native hand-21 or dlib-68 preset replay JSON. For identity evaluation,
pass the synthetic sequence's gt.json (frame -> [ID,x,y,w,h] boxes) instead.
Dependencies: numpy; for tracking also motmetrics, pandas and scipy.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def identity(pred, truth):
    import motmetrics as mm
    acc = mm.MOTAccumulator(auto_id=False)
    for key in sorted(truth, key=int):
        boxes, det = truth[key], pred[int(key)]
        dist = np.full((len(boxes), len(det)), np.nan)
        for i, (_, x, y, w, h) in enumerate(boxes):
            for j, p in enumerate(det):
                px, py, pw, ph = p['bbox']
                dx, dy = px + pw / 2 - x, py + ph / 2 - y
                if 0 <= dx <= w and 0 <= dy <= h:
                    dist[i, j] = np.hypot(dx - w / 2, dy - h / 2) / max(w, h)
        acc.update([b[0] for b in boxes], [p['track_id'] for p in det], dist, frameid=int(key))
    return mm.metrics.create().compute(acc, metrics=['idf1', 'mota', 'num_switches',
        'num_fragmentations', 'num_misses', 'num_false_positives']).to_string(index=False)


def accuracy(pred, truth, face):
    gt = defaultdict(list)
    for a in truth['annotations']:
        for part in (('face',) if face else ('lefthand', 'righthand')):
            box = a[part + '_box']
            kp = np.array(a[part + '_kpts']).reshape(-1, 3)
            valid = kp[:, 2] > 0
            if min(box[2:]) >= (40 if face else 32) and sum(valid) >= (60 if face else 15):
                gt[a['image_id']].append((box, kp, valid))
    errs, pck, total, fp = [], [], 0, 0
    for frame, labels in gt.items():
        total += len(labels)
        ps = [np.array(r['keypoints']).reshape(-1, 3) for r in pred[frame]]
        used = set()
        for (x, y, w, h), k, valid in labels:
            scale = max(1e-3, np.linalg.norm(k[36, :2] - k[45, :2])) if face else np.sqrt(w*h)
            best = None
            for j, p in enumerate(ps):
                if j in used or len(p) != len(k):
                    continue
                cx, cy = p[:, :2].mean(axis=0)
                d = np.linalg.norm(p[valid, :2] - k[valid, :2], axis=1) / scale
                match = x <= cx <= x+w and y <= cy <= y+h if face else d.mean() < .5
                if match and (best is None or d.mean() < best[0]):
                    best = d.mean(), j, (d < .2).mean()
            if best is not None:
                err, j, hit = best
                used.add(j); errs.append(err); pck.append(hit)
        fp += len(ps) - len(used)
    if not total:
        raise ValueError('no eligible labels')
    report = dict(labels=total, recall=len(errs)/total, false_positives=fp)
    if errs:
        report['median_normalized_error'] = np.median(errs)
        if face:
            report['mean_capped_NME'] = np.minimum(errs, 1).mean()
            report['failure_at_10pct'] = (np.array(errs) > .1).mean()
        else:
            report['PCK_at_0.2'] = np.mean(pck)
    return report


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('kind', choices=['face', 'hand', 'identity'])
    ap.add_argument('truth', type=Path); ap.add_argument('replay', type=Path)
    args = ap.parse_args()
    pred = defaultdict(list)
    for row in json.loads(args.replay.read_text())['results']:
        pred[row['image_id']].append(row)
    truth = json.loads(args.truth.read_text())
    print(identity(pred, truth) if args.kind == 'identity' else accuracy(pred, truth, args.kind == 'face'))
