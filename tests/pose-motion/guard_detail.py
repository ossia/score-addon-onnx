"""Guard a deterministic face/hand preset replay against a known-good binary.

Compare only on the same decoded images, settings, model files and provider.
Run one of the single-stream, tracked-stream or labeled-stills experiments in
FACE_HAND.md first. A changed record can alter recall, NME, PCK or identity,
even if a video still has the same number of frames with output.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median


def check(reference, candidate):
    with reference.open() as f:
        old = json.load(f)
    with candidate.open() as f:
        new = json.load(f)
    frames = len(old['frame_ms'])
    if not frames or frames != len(new['frame_ms']):
        raise ValueError(f'{candidate}: different or empty input frame set')
    a, b = old['results'], new['results']
    if len(a) != len(b):
        raise ValueError(f'{candidate}: pose count changed: {len(a)} -> {len(b)}')
    for x, y in zip(a, b):
        if x != y:
            fields = [k for k in x.keys() | y.keys() if x.get(k) != y.get(k)]
            raise ValueError(f"{candidate}: frame {x['image_id']} track {x['track_id']}: {fields}")
    by_frame = Counter(p['image_id'] for p in b)
    life = Counter(p['track_id'] for p in b)
    print(f'{candidate.name}: identical; {len(b)} poses, {len(by_frame)} frame IDs with output, '
          f'{len(life)} track IDs, exactly two: {sum(n == 2 for n in by_frame.values())}, '
          f'excess (>2): {sum(n > 2 for n in by_frame.values())}, '
          f'median ms {median(old["frame_ms"]):.2f} -> {median(new["frame_ms"]):.2f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    if args.reference.is_dir() and args.candidate.is_dir():
        files = sorted(p.name for p in args.reference.glob('*.json'))
        if not files or set(files) != {p.name for p in args.candidate.glob('*.json')}:
            parser.error('missing, unexpected or empty replay set')
        for name in files:
            check(args.reference / name, args.candidate / name)
    else:
        check(args.reference, args.candidate)
