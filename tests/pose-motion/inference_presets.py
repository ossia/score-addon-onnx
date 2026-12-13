#!/usr/bin/env python3
"""Stage additional single-target, retry and detector compatibility presets."""
import argparse
import json
from pathlib import Path

from performance_presets import DEFAULTS, check_host, typed


def profiles():
    # Focus only. Changing detector phase during acrobatics can lose the target.
    for key, label in [('multiperson-rtmw-x', 'RTMW-X'), ('lm-rtmw3d-yolox-3d', 'RTMW3D')]:
        yield key, 'lock-' + key, 'Body', label + ' — Focus Lock', {65: True}
    yield 'facemesh', 'perform-face-live-accurate', 'Face', 'FaceMesh v2 — Crop Recovery', {64: True}
    yield 'blazepose', 'perform-body-high-fps-low-latency', 'Body', 'BlazePose 224 — Crop Recovery', {64: True}
    yield 'box-person', 'box-coco-person', 'Detection (boxes)', 'COCO Person — Legacy RGB', {66: True}
    yield 'rtmpose', 'lm-rtmpose-coco', 'Body', 'RTMPose COCO — Legacy RGB', {4: .3, 8: True, 66: True}


def reset_legacy(source, dest):
    """Stage copies, changing only the three new controls when absent."""
    if source.resolve() == dest.resolve():
        raise ValueError('Stage outside the installed package')
    dest.mkdir(exist_ok=True, parents=True)
    for path in sorted(source.glob('*.scp')):
        data = json.loads(path.read_text())
        existing = {i for i, *_ in data['Preset']}
        missing = [i for i in (64, 65, 66) if i not in existing]
        if missing:
            data['Preset'].extend([i, typed(False)] for i in missing)
            (dest / path.name).write_text(json.dumps(data, ensure_ascii=False) + '\n')


def generate(source, dest):
    if source.resolve() == dest.resolve():
        raise ValueError('Stage outside the installed package')
    dest.mkdir(exist_ok=True, parents=True)
    paths = []
    for key, base, family, label, settings in profiles():
        data = json.loads((source / (base + '.scp')).read_text())
        fields = {i: typed(v) for i, v in DEFAULTS.items()}
        fields.update((i, v) for i, v, *_ in data['Preset'])
        overrides = {30: 0, 64: False, 65: False, 66: False, **settings}
        fields.update((i, typed(v)) for i, v in overrides.items())
        if sorted(fields) != list(range(1, 67)):
            raise ValueError(f'Unexpected control layout: {base}')
        data.update(Name=label, Category=family + '/Performance', Preset=sorted(fields.items()))
        path = dest / ('inference-' + key + '.scp')
        path.write_text(json.dumps(data, ensure_ascii=False) + '\n')
        paths.append(path)
    return paths


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--score', type=Path)
    parser.add_argument('--legacy', type=Path, help='Also stage reset-safe copies of older presets here')
    args = parser.parse_args()
    if args.legacy:
        reset_legacy(args.source, args.legacy)
    paths = generate(args.source, args.dest)
    if args.score:
        check_host(args.score, paths)
