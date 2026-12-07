"""Report motion proxies from test_pose_bench's SEQUENCE JSON (not pose accuracy)."""
import argparse
import json
from math import hypot
from pathlib import Path
from statistics import median


def summarize(path, threshold):
    doc = json.loads(path.read_text())
    last = {}
    frames = set()
    jumps = pairs = visible_jumps = visible_pairs = 0
    for row in doc['results']:
        track, frame, points = row['track_id'], row['image_id'], row['keypoints']
        frames.add(frame)
        old_frame, old = last.get(track, (None, []))
        last[track] = (frame, points)
        if old_frame != frame - 1 or len(old) != len(points):
            continue
        for j in range(0, len(points), 3):
            jump = hypot(points[j] - old[j], points[j+1] - old[j+1]) > threshold
            pairs += 1
            jumps += jump
            if min(points[j+2], old[j+2]) >= 0.4:
                visible_pairs += 1
                visible_jumps += jump
    timings = doc['frame_ms']
    print(f'{path.name}: {len(frames)}/{len(timings)} frames with output, '
          f'{len(last)} IDs; steps >{threshold:g}px: {jumps}/{pairs}, '
          f'both scores >=0.4: {visible_jumps}/{visible_pairs}; '
          f'median frame {median(timings):.1f} ms')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('replays', type=Path, nargs='+')
    ap.add_argument('--pixels', type=float, default=100.)
    args = ap.parse_args()
    for replay in args.replays:
        summarize(replay, args.pixels)
