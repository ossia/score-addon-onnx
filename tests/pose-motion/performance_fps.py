#!/usr/bin/env python3
"""Serial PoseDetector throughput replay; see PERFORMANCE.md for input lists."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics as stats
import subprocess
import tempfile

from performance_presets import typed


def workload(path):
    category = json.loads(path.read_text())['Category'].lower()
    return next((k for k in ('hand', 'face', 'animal') if k in category or k in path.stem), 'body')


def run(args, preset, clip, schedule, dest, passes=None):
    print(preset.stem, clip, schedule, flush=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith('ONNX_TEST_POSE_BENCH_')}
    env.setdefault('QT_QPA_PLATFORM', 'offscreen')
    options = dict(PRESET=preset, ROOT=args.root, LIST=args.inputs / (clip + '.list'),
                   PTS=args.inputs / (schedule + '.pts'), AS_IS=1, SEQUENCE=1, TIMING=1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / 'timings.json'
        options['OUT'] = out
        if passes:
            sweep = Path(tmp) / 'sweep.json'
            sweep.write_text(json.dumps([[[i, typed(v)] for i, v in controls.items()]
                                         for _, controls in passes]))
            options['SWEEP'] = sweep
        env.update({'ONNX_TEST_POSE_BENCH_' + k: str(v) for k, v in options.items()})
        with dest.with_suffix('.log').open('w') as log:
            subprocess.run([args.binary, 'Pose Detector preset replay*'], env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        data = json.loads(out.read_text())
        count = len(options['LIST'].read_text().splitlines())
        assert len(data['frame_ms']) == len(data['activity']) == count * (len(passes) if passes else 1)
        data.update(clip=clip, schedule=schedule, preset=preset.stem,
                    passes=[key for key, _ in passes] if passes else ['as saved'])
        out.write_text(json.dumps(data))
        out.replace(dest)


def variants(model):
    # Use a complete base preset so that every varied control resets on each pass.
    if model == 'perform-body-live-balanced':
        follow = {40: 'Follow', 61: False, 62: 0.}
        unprotected = {**follow, 52: False, 53: False, 45: False, 21: 0}
        return {
            'every frame': {**unprotected, 8: False},
            'ROI': unprotected,
            'ROI + gates': {**follow, 52: False},
            'Priority': follow,
            'Lock no local': {61: False},
            'Lock': {},
            'Lock + Angular': {54: 'Angular'},
            'Lock + Angular + preview': {54: 'Angular', 60: True},
        }
    loss = 'Subject' if 'face' in model else 'Angular'
    return {
        'no filtering': {9: False, 38: 'Off', 54: 'Off', 45: False, 53: False},
        'One Euro': {38: 'Off', 54: 'Off', 45: False, 53: False},
        'gated': {38: 'Off', 54: 'Off'},
        'stable': {38: 'Off', 54: 'Off', 10: 3.},
        loss: {38: 'Off'},
        loss + ' + RTS': {},
    }


def metrics(data, warm):
    labels = data.get('passes', ['as saved'])
    n, remainder = divmod(len(data['frame_ms']), len(labels))
    if remainder or n <= warm or warm < 0:
        raise ValueError('Invalid pass size or warmup')
    for label in dict.fromkeys(labels):
        chunks = [slice(i*n + warm, (i+1)*n) for i, name in enumerate(labels) if name == label]
        times = [v for s in chunks for v in data['frame_ms'][s]]
        activity = [a for s in chunks for a in data['activity'][s]]
        rate = [1000 / stats.mean(data['frame_ms'][s]) for s in chunks]
        assert all(math.isfinite(t) and t > 0 for t in times)
        yield dict(mode=label, frames=len(times), fps=round(1000/stats.mean(times), 2),
                   mean_ms=round(stats.mean(times), 3), median_ms=round(stats.median(times), 3),
                   p95_ms=round(sorted(times)[math.ceil(.95*len(times))-1], 3),
                   within_120=sum(t <= 1000/120 for t in times),
                   scored=sum(a[0] > 0 for a in activity),
                   mean_tracks=round(stats.mean(a[1] for a in activity), 2),
                   geometry=sum(a[2] > 0 for a in activity), predicted_out=sum(a[3] > 0 for a in activity),
                   temporal_out=sum(a[4] > 0 for a in activity), age_ms=round(stats.median(a[5] for a in activity), 3),
                   local=sum(a[6] for a in activity) if len(activity[0]) > 6 else '',
                   regions=sum(a[7] for a in activity) if len(activity[0]) > 7 else '',
                   crops=sum(a[8] for a in activity) if len(activity[0]) > 8 else '',
                   batch_slots=sum(a[9] for a in activity) if len(activity[0]) > 9 else '',
                   min_run_fps=round(min(rate), 2), max_run_fps=round(max(rate), 2))


def report(paths, presets, warm, dest):
    rows = []
    for path in paths:
        d = json.loads(path.read_text())
        preset = presets / (d.get('preset', path.stem) + '.scp')
        meta = json.loads(preset.read_text())
        clip = d.get('clip', workload(preset))
        for row in metrics(d, warm):
            rows.append(dict(preset=preset.stem, category=meta['Category'], name=meta['Name'],
                             clip=clip, schedule=d.get('schedule', clip), **row))
    with dest.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('binary', 'root', 'presets', 'inputs', 'dest'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--mode', choices=('catalog', 'webcam', '120hz', 'sweep', 'focus'), default='catalog')
    parser.add_argument('--warm', type=int, default=16)
    parser.add_argument('--prefix', default='')
    args = parser.parse_args()
    paths = []
    for p in sorted(args.presets.glob('*.scp')):
        if not p.stem.startswith(args.prefix):
            continue
        clip = schedule = workload(p)
        passes = None
        if args.mode == 'focus':
            if not p.stem.startswith('lock-'):
                continue
            ordered = [('normal', {64: False, 65: False}), ('focus', {64: False, 65: True})]
            passes = ordered + ordered[::-1]
        if args.mode == 'webcam':
            clip = schedule = 'camera'
        if args.mode in ('120hz', 'sweep'):
            if p.stem == 'perform-body-live-balanced' and args.mode == 'sweep':
                pass
            elif '-high-fps-' in p.stem:
                schedule = '120'
                if args.mode == 'sweep' and not p.stem.endswith('accurate'):
                    continue
            else:
                continue
            if args.mode == 'sweep':
                ordered = list(variants(p.stem).items())
                passes = ordered + ordered[::-1] + ordered[len(ordered)//2:] + ordered[:len(ordered)//2]
        dest = args.dest / args.mode / (p.stem + '.json')
        run(args, p, clip, schedule, dest, passes)
        paths.append(dest)
    if not paths:
        parser.error('No matching presets')
    report(paths, args.presets, args.warm, args.dest / (args.mode + '.csv'))


if __name__ == '__main__':
    main()
