import json, math, collections, sys, itertools
from pathlib import Path


def metrics(trace, marks, start, threshold=0.):
    n = len(trace['frame_ms'])
    rows = collections.defaultdict(list)
    for p in trace['results']:
        if p.get('primary', True):
            rows[p['image_id']].append(p)
    changes = jumps = same = hits = total = 0
    observed_hits = extreme = extreme_same = visible_extreme = primary_observed = 0
    last = None
    for frame in range(n):
        row = max(rows[frame], key=lambda r: r['score'], default=None)
        gt = marks.get(str(frame), [])
        total += len(gt)
        if row is None:
            last = None
            continue
        k = row['keypoints']
        assert len(k) in (17 * 3, 133 * 3, 33 * 3)
        ids = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28] if len(k) == 99 else range(5, 17)
        xy = [(k[3*i], k[3*i+1]) for i in ids]
        visible = [row['score'] > 0 and k[3*i+2] > 0 and k[3*i+2] >= threshold for i in ids]
        primary_observed += row['score'] > 0
        if gt:
            def count(require_score):
                return max(sum(math.dist(a, xy[j]) <= 60 and (not require_score or visible[j])
                               for a, j in zip(gt, perm))
                           for perm in itertools.permutations((start, start+1)))
            hits += count(False)
            observed_hits += count(True)
        ident = row['track_id']
        if last is not None:
            steps = sum(math.dist(a, b) > 100 for a, b in zip(last[1], xy))
            for i, (a, b) in enumerate(zip(last[1], xy)):
                if abs(a[0] - b[0]) > 960 or abs(a[1] - b[1]) > 540:
                    extreme += 1
                    extreme_same += ident == last[0]
                    visible_extreme += visible[i] and last[2][i]
            jumps += steps
            changes += ident != last[0]
            if ident == last[0]:
                same += steps
        last = ident, xy, visible
    return dict(frames=n, primary=sum(map(bool, rows.values())), matches=hits,
                marked=total, changes=changes, jumps=jumps, same_id_jumps=same,
                scored_frames=primary_observed, scored_matches=observed_hits,
                half=extreme, half_same=extreme_same, half_scored=visible_extreme)


if __name__ == '__main__':
    marks = json.loads(Path(__file__).with_name('follow_marks.json').read_text())
    clip = sys.argv[1]  # stage or aerial, zero-based frames at 1920x1080
    # Without a threshold, scored_* requires positive confidence only.
    threshold = 0.
    if sys.argv[2] == '--threshold':
        threshold = float(sys.argv[3])
        del sys.argv[2:4]
    for path in sys.argv[2:]:
        trace = json.loads(Path(path).read_text())
        print(path, metrics(trace, marks[clip], 10 if clip == 'stage' else 4, threshold))
