#!/usr/bin/env python3
"""Stage independently addressable group profiles. No model downloads or installs."""
import argparse
import json
from pathlib import Path

from performance_presets import DEFAULTS, check_host, typed

# slug, UI label, installed model preset, overrides. Flattened carries track ID
# even for box-only detection. No single-person selection bias, hold or prediction.
PROFILES = [
    ('flow', 'Visitor Flow — YOLOX 16', 'box-person-track', {}),
    ('gallery', 'Gallery Flow — YOLOX 64', 'box-person-track', {12: 64}),
    ('audience', 'Audience Motion — YOLOX 64', 'box-person-track', {12: 64, 4: .20}),
    ('distant', 'Distant Visitors — YOLOX Tiles 16', 'box-person-track', {35: 2}),
    ('ensemble', 'Ensemble — RTMO 16', 'perform-body-multi-person', {}),
    ('yolo', 'Group — YOLO26-s 16', 'multiperson-yolo26s', {}),
]


def generate(source, dest):
    if source.resolve() == dest.resolve():
        raise ValueError('Stage outside the installed package')
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for key, name, base, overrides in PROFILES:
        data = json.loads((source / (base + '.scp')).read_text())
        fields = {i: typed(value) for i, value in DEFAULTS.items()}
        fields.update((i, v) for i, v, *_ in data['Preset'])
        settings = {6: 'Flattened', 11: True, 12: 16, 30: 0, 35: 1, 40: 'Confidence',
                    42: False, 54: 'Off', 61: False, 64: False, 65: False, 66: False, **overrides}
        fields.update((i, typed(v)) for i, v in settings.items())
        if sorted(fields) != list(range(1, 67)):
            raise ValueError(f'Unexpected port layout: {base}')
        data.update(Name=name, Category='Body/Crowd', Preset=sorted(fields.items()))
        path = dest / ('crowd-' + key + '.scp')
        path.write_text(json.dumps(data, ensure_ascii=False) + '\n')
        paths.append(path)
    return paths


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--score', type=Path, help='Round-trip all ports in the score host')
    args = parser.parse_args()
    profiles = generate(args.source, args.dest)
    if args.score:
        check_host(args.score, profiles)
