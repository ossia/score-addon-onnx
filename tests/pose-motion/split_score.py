"""Regression fixture for frames 171..196 of 8396794 (zero-based, 1920x1080).
Replay from frame zero, using the same frame IDs and 30000/1001 timestamps.
The hand on the bar and two ankles are marked in image pixels. No assumption
about the artist's anatomical left/right: assignments are tested separately.
"""
import argparse
import itertools
import json
import math
from pathlib import Path

# Support wrist, screen-left ankle, screen-right ankle, approximate pelvis.
MARKS = {
    171: ((1098, 337), (1011, 735), (1076, 715), (1069, 555)),
    173: ((1110, 341), (978, 702), (1152, 713), (1081, 558)),
    175: ((1125, 345), (955, 671), (1213, 690), (1085, 561)),
    177: ((1137, 349), (937, 642), (1244, 666), (1090, 566)),
    179: ((1148, 354), (943, 633), (1260, 644), (1092, 571)),
    181: ((1158, 358), (947, 632), (1264, 651), (1098, 574)),
    183: ((1165, 364), (959, 641), (1247, 673), (1101, 578)),
    185: ((1165, 371), (970, 654), (1232, 702), (1104, 581)),
    187: ((1162, 377), (981, 677), (1215, 724), (1104, 583)),
    189: ((1155, 381), (993, 691), (1194, 743), (1104, 585)),
    191: ((1149, 384), (1004, 710), (1162, 748), (1105, 587)),
    193: ((1143, 387), (1021, 729), (1119, 761), (1102, 589)),
    195: ((1136, 391), (1047, 744), (1067, 765), (1095, 588)),
    196: ((1132, 393), (1040, 763), (1068, 747), (1090, 588)),
}


def score(trace, cutoff):
    rows = {r['image_id']: r for r in trace['results'] if r.get('primary', True)}
    if len(trace['frame_ms']) < 197:
        raise ValueError('Replay frames 0..196 or more')
    prev = None
    total = dict(output=0, observed=0, retained=0, wrong=0, longest_wrong=0,
                 area_jumps=0, leg_reversals=0, bone_checks=0, bone_jumps=0,
                 pelvis=0, wrist=0, ankles=0, scored_wrist=0, scored_ankles=0)
    run = 0
    for i in range(171, 197):
        row = rows.get(i)
        if row is None:
            prev, run = None, 0
            continue
        data = row['keypoints']
        ids = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28] if len(data) == 99 else range(5, 17)
        joints = [data[3*j:3*j+2] for j in ids]
        seen = [row['score'] > 0 and data[3*j+2] >= cutoff for j in ids]
        area = math.prod(row['bbox'][2:])
        total['output'] += 1
        total['observed'] += row['score'] > 0
        total['retained'] += row['track_id'] >= 0 and row['track_id'] == rows.get(171, {}).get('track_id')
        # Near-linear path over 0.83 s; a proxy for wrong-target duration,
        # not a ground-truth identity label. Blank frames are separate.
        hips = [(a+b)/2 for a,b in zip(joints[6], joints[7])]
        target = MARKS[i][3] if i in MARKS else [(a+b)/2 for a,b in zip(MARKS[i-1][3], MARKS[i+1][3])]
        wrong = math.dist(hips, target) > 120
        run = run+1 if wrong else 0
        total['wrong'] += wrong
        total['longest_wrong'] = max(total['longest_wrong'], run)
        if prev:
            old, old_area = prev
            total['area_jumps'] += max(area, old_area) > 2.5 * min(area, old_area)
            # Simultaneous knee and ankle reassignment, not just crossed feet.
            direct = sum(math.dist(old[j], joints[j]) for j in range(8, 12))
            swapped = sum(math.dist(old[j], joints[j ^ 1]) for j in range(8, 12))
            total['leg_reversals'] += direct > 240 and swapped < .35 * direct
            for a,b in [(0,2),(1,3),(2,4),(3,5),(6,8),(7,9),(8,10),(9,11)]:
                before, now = math.dist(old[a], old[b]), math.dist(joints[a], joints[b])
                total['bone_checks'] += 1
                total['bone_jumps'] += abs(now-before) > 60 and max(now,before) > 2.5*min(now,before)
        prev = joints, area
        if i not in MARKS:
            continue
        support, left, right, center = MARKS[i]
        total['pelvis'] += math.dist(hips, center) <= 60
        for prefix in ('', 'scored_'):
            def hit(j, point):
                return math.dist(joints[j], point) <= 60 and (not prefix or seen[j])
            total[prefix+'wrist'] += any(hit(j, support) for j in (4,5))
            total[prefix+'ankles'] += max(hit(a,left)+hit(b,right)
                                          for a,b in itertools.permutations((10,11)))
    return total


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--threshold', type=float, required=True)
    parser.add_argument('--guard-rtmw-x', action='store_true')
    args = parser.parse_args()
    result = score(json.loads(args.trace.read_text()), args.threshold)
    print(json.dumps(result, indent=2))
    if args.guard_rtmw_x and not (
        min(result[k] for k in ('retained', 'observed')) == 26
        and not any(result[k] for k in ('wrong', 'leg_reversals', 'area_jumps'))
        and result['pelvis'] >= 13 and result['wrist'] >= 13 and result['ankles'] >= 25
        and result['scored_wrist'] >= 10 and result['scored_ankles'] >= 20
    ):
        raise SystemExit('RTMW-X split regression')
