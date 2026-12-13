#!/usr/bin/env python3
"""Compare score's published person boxes with MOT-format tracks. Not official MOT metrics."""
import argparse
import collections
import configparser
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def overlap(tracks, boxes):
    # Both inputs are XYWH in the original, unclipped image coordinates.
    a = np.asarray(tracks, dtype=float).reshape(-1, 1, 4)
    b = np.asarray(boxes, dtype=float).reshape(1, -1, 4)
    low = np.maximum(a[..., :2], b[..., :2])
    high = np.minimum(a[..., :2] + a[..., 2:], b[..., :2] + b[..., 2:])
    area = np.maximum(0., high - low).prod(axis=-1)
    return area / np.maximum(1e-8, a[..., 2:].prod(axis=-1) + b[..., 2:].prod(axis=-1) - area)


def matches(iou, floor):
    # One to one: maximize number above threshold first, then sum of overlaps.
    weights = np.where(iou >= floor, min(iou.shape) + 1 + iou, 0.)
    ii, jj = linear_sum_assignment(weights, maximize=True)
    return [(i, j) for i, j in zip(ii, jj) if weights[i, j] > 0.]


def identity_metrics(observations, nref, npred):
    """Global ID assignment at .50 and HOTA on these person-only observations.

    Unlike official MOT evaluation we do not preprocess distractors/ignore regions.
    Association uses the whole scored clip, including gaps, not adjacent IDs.
    """
    refs, preds = {}, {}
    indexed = []
    for ref, pred, iou in observations:
        a = np.array([refs.setdefault(r[0], len(refs)) for r in ref], dtype=int)
        b = np.array([preds.setdefault(p[0], len(preds)) for p in pred], dtype=int)
        if len(set(b)) != len(b) or len(set(a)) != len(a):
            raise ValueError('Repeated identity within frame; use tracked outputs')
        indexed.append((a, b, iou))
    counts = np.zeros((len(refs), len(preds)), dtype=int)
    potential = np.zeros_like(counts, dtype=float)
    nr, np_ = np.zeros((len(refs), 1)), np.zeros((1, len(preds)))
    for a, b, iou in indexed:
        nr[a] += 1
        np_[:, b] += 1
        pair = np.ix_(a, b)
        counts[pair] += iou >= .5
        union = iou.sum(axis=0) + iou.sum(axis=1)[:, None] - iou
        potential[pair] += iou / np.maximum(1e-12, union)
    idtp = int(counts[linear_sum_assignment(counts, maximize=True)].sum())
    alignment = potential / np.maximum(1e-12, nr + np_ - potential)
    # HOTA first assigns using global alignment times localization, then applies
    # the 19 overlap cuts to that same assignment (not the recall assignment).
    thresholds = np.arange(1, 20) * .05
    hits = np.zeros((len(thresholds), *counts.shape), dtype=int)
    for a, b, iou in indexed:
        ii, jj = linear_sum_assignment(alignment[np.ix_(a, b)] * iou, maximize=True)
        hits[:, a[ii], b[jj]] += iou[ii, jj] >= thresholds[:, None] - np.finfo(float).eps
    tp = hits.sum(axis=(1, 2))
    det = tp / (nref + npred - tp)
    assoc = (hits * hits / (nr + np_ - hits)).sum(axis=(1, 2)) / np.maximum(1, tp)
    return dict(idtp50=idtp, idf1_50=round(2 * idtp / (nref + npred), 4),
                hota=round(float(np.sqrt(det * assoc).mean()), 4))


def evaluate(trace, sequence, width, height, warm):
    config = configparser.ConfigParser()
    config.read(sequence / 'seqinfo.ini')
    sx, sy = width / config.getint('Sequence', 'imWidth'), height / config.getint('Sequence', 'imHeight')
    data = json.loads(trace.read_text())
    times = data['frame_ms'][warm:]
    frames = range(warm + 1, len(data['frame_ms']) + 1)  # lists must start at 1
    gt, seen = collections.defaultdict(list), collections.defaultdict(list)
    with (sequence / 'gt/gt.txt').open() as f:
        for line in csv.reader(f):
            frame, ident, x, y, w, h, valid, cls, vis = map(float, line[:9])
            if frame in frames and valid and cls == 1:
                gt[int(frame)].append((int(ident), [(x-1)*sx, (y-1)*sy, w*sx, h*sy], vis))
    for row in data['results']:
        if row['score'] > 0:
            seen[row['image_id']].append((row['track_id'], row['bbox']))
    nref = npred = visible = vhit = hit = strict = swaps = links = complete = 0
    last, history, observations = {}, {}, []
    fragments = redundant = duplicate_frames = 0
    for frame in frames:
        ref, pred = gt[frame], seen[frame]
        nref += len(ref)
        npred += len(pred)
        visible += sum(r[2] >= .5 for r in ref)
        iou = overlap([r[1] for r in ref], [p[1] for p in pred])
        observations.append((ref, pred, iou))
        strict += len(matches(iou, .5))
        pairs = matches(iou, .3)
        # An extra output overlapping a labelled person already matched at .30
        # is a possible duplicate. This is a proxy, not a second annotation.
        extra = int((iou >= .3).any(axis=0).sum()) - len(pairs)
        redundant += extra
        duplicate_frames += extra > 0
        hit += len(pairs)
        complete += bool(ref) and len(pairs) == len(ref)
        current = {}
        for i, j in pairs:
            person, _, vis = ref[i]
            ident = pred[j][0]
            vhit += vis >= .5
            if person in last:
                links += 1
                swaps += ident != last[person]
            if person in history and history[person] < frame - 1:
                fragments += 1
            history[person] = frame
            current[person] = ident
        last = current
    if not nref or not times:
        raise ValueError(f'No reference boxes or frames for {trace}')
    return dict(clip=sequence.name, variant=trace.parent.name, frames=len(times), gt=nref,
                outputs=npred, matched30=hit, matched50=strict, visible=visible, visible_hits=vhit,
                recall30=round(hit/nref, 4), recall50=round(strict/nref, 4),
                complete=complete, adjacent_pairs=links, changed_id=swaps,
                duplicate_outputs=redundant, duplicate_frames=duplicate_frames,
                fragments=fragments, **identity_metrics(observations, nref, npred),
                fps=round(1000*len(times)/sum(times), 1),
                p95_ms=round(sorted(times)[math.ceil(.95*len(times))-1], 2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sequence', type=Path, help='Directory containing seqinfo.ini and gt/gt.txt')
    parser.add_argument('width', type=int, help='Decoded video width')
    parser.add_argument('height', type=int)
    parser.add_argument('traces', type=Path, nargs='+')
    parser.add_argument('--warm', type=int, default=16)
    args = parser.parse_args()
    import sys
    writer = None
    for trace in args.traces:
        row = evaluate(trace, args.sequence, args.width, args.height, args.warm)
        if not writer:
            writer = csv.DictWriter(sys.stdout, row.keys())
            writer.writeheader()
        writer.writerow(row)
