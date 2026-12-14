#!/usr/bin/env python3
"""Stage opt-in foreground performer locks from the eight Priority body presets."""
import argparse
import json
from pathlib import Path

from preset_inputs import complete


MODELS = ('multiperson-rtmw-x', 'lm-rtmw3d-yolox-3d', 'multiperson-vitpose',
          'multiperson-cigpose-x', 'multiperson-cigpose-l-body', 'multiperson-cigpose-m',
          'multiperson-rtmpose', 'lm-vitpose-wholebody-full')


def generate(source, dest):
    dest.mkdir(exist_ok=True, parents=True)
    for model in MODELS:
        preset = json.loads((source / f'priority-{model}.scp').read_text())
        fields = dict(preset['Preset'])
        fields.update({27: {'Int': 90}, 40: {'String': 'Lock'}, 49: {'Int': 180},
                       61: {'Bool': True}, 62: {'Float': 0.25},
                       63: {'Int': 550 if model == 'lm-rtmw3d-yolox-3d' else 0},
                       64: {'Bool': False}, 65: {'Bool': False}})
        if model in ('multiperson-cigpose-m', 'multiperson-rtmpose'):
            fields[13] = {'Int': 3}
        if model == 'multiperson-rtmpose':
            fields[4] = {'Float': 0.1}
        preset['Name'] = preset['Name'].split(' —')[0] + ' — Target Lock'
        preset['Preset'] = complete(fields)
        (dest / f'lock-{model}.scp').write_text(json.dumps(preset, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    generate(args.source, args.dest)
