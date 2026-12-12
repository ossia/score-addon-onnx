import json, math, collections, sys, itertools
from pathlib import Path


def metrics(trace, marks, start):
    n = len(trace['frame_ms'])
    rows = collections.defaultdict(list)
    for p in trace['results']:
        if p.get('primary', True):
            rows[p['image_id']].append(p)
    changes = jumps = same = hits = total = 0
    last = None
    for frame in range(n):
        row = max(rows[frame], key=lambda r: r['score'], default=None)
        gt = marks.get(str(frame), [])
        total += len(gt)
        if row is None:
            last = None
            continue
        k = row['keypoints']
        assert len(k) in (17 * 3, 133 * 3)
        xy = list(zip(k[0::3], k[1::3]))[5:17]
        if gt:
            hits += max(sum(math.dist(a, b) <= 60 for a, b in zip(gt, perm))
                        for perm in itertools.permutations(xy[start:start+2]))
        ident = row['track_id']
        if last is not None:
            steps = sum(math.dist(a, b) > 100 for a, b in zip(last[1], xy))
            jumps += steps
            changes += ident != last[0]
            if ident == last[0]:
                same += steps
        last = ident, xy
    return dict(frames=n, primary=sum(map(bool, rows.values())), matches=hits,
                marked=total, changes=changes, jumps=jumps, same_id_jumps=same)


if __name__ == '__main__':
    marks = json.loads(Path(__file__).with_name('follow_marks.json').read_text())
    clip = sys.argv[1]  # stage or aerial, zero-based frames at 1920x1080
    for path in sys.argv[2:]:
        trace = json.loads(Path(path).read_text())
        print(path, metrics(trace, marks[clip], 10 if clip == 'stage' else 4))
