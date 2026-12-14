#!/usr/bin/env python3
"""Make separate, loadable follow variants; never edit the source presets."""
import argparse
import json
from pathlib import Path

from preset_inputs import complete


def variant(src, out, body):
    preset = json.loads(src.read_text())
    ports = dict(preset['Preset'])
    ports.update({6: {'String': 'XYConfidence'}, 8: {'Bool': True},
                  40: {'String': 'Follow'}, 41: {'Int': 1},
                  42: {'Bool': True}, 43: {'Bool': False}, 44: {'String': 'Auto'}})
    if body:
        ports.update({10: {'Float': 0.72}, 25: {'Int': 1}})  # COCO-17
    preset['Name'] += ' — Follow'
    preset['Preset'] = complete(ports)
    (out / ('follow-' + src.name)).write_text(json.dumps(preset, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='installed presets/PoseDetector folder')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for name in ('multiperson-vitpose', 'multiperson-rtmw-x', 'multiperson-cigpose-x',
                 'multiface-peppapig', 'multihand-rtmpose-palm', 'lm-hand-rtmpose-palm'):
        variant(args.source / (name + '.scp'), args.output, name.startswith('multiperson-'))
