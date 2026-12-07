"""Compare two native BlazePose sequence replays (BENCH_WORLD=1, same preset).

Screen points, pose presence, identities and confidence must not change for a
world-only fix. Report metric steps separately for visible and weak joints.
"""
import argparse
import json
import math
from pathlib import Path


def read(path):
    data = json.loads(path.read_text())
    rows = {}
    steps = [0, 0, 0]  # weak at destination, visible both, newly visible
    for row in data['results']:
        frame, track = row['image_id'], row['track_id']
        key = (frame, track)
        assert key not in rows, key
        w = row['world']
        assert len(w) == 33 * 4 and all(map(math.isfinite, w)), key
        prev = rows.get((frame - 1, track))
        if prev:
            p = prev['world']
            for j in range(0, len(w), 4):
                cls = 0 if w[j+3] < .5 else (1 if p[j+3] >= .5 else 2)
                steps[cls] += math.dist(w[j:j+3], p[j:j+3]) > .10
        rows[key] = row
    return len(data['frame_ms']), rows, steps


def compare(before, after, raw=False):
    n, a, sa = read(before)
    m, b, sb = read(after)
    assert n == m and a.keys() == b.keys(), 'pose coverage or IDs changed'
    assert b, 'clip produced no poses'
    for key in a:
        for field in ('score', 'keypoints', 'bbox'):
            assert a[key][field] == b[key][field], (key, field)
        assert a[key]['world'][3::4] == b[key]['world'][3::4], (key, 'confidence')
        if raw:
            assert a[key]['world'] == b[key]['world'], (key, 'raw metric coordinates')
    assert sum(sb) <= sum(sa), 'total large-step count increased'
    print(f'{after.name}: {len(b)} poses / {n} frames; steps >10 cm: '
          f'{sa} -> {sb} (weak, visible, newly visible); totals {sum(sa)} -> {sum(sb)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    parser.add_argument('--raw', action='store_true', help='require identical world coordinates too')
    args = parser.parse_args()
    compare(args.before, args.after, args.raw)
