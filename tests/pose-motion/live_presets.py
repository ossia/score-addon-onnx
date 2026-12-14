#!/usr/bin/env python3
"""Build the live presets into a staging folder. No weights are copied."""
import argparse
import json
from pathlib import Path

from preset_inputs import complete


def generate(source, dest, priority=False):
    def read(name):
        return json.loads((source / (name + '.scp')).read_text())

    def write(name, data, fields):
        data['Preset'] = complete(fields)
        (dest / (name + '.scp')).write_text(json.dumps(data, ensure_ascii=False) + '\n')

    dest.mkdir(parents=True, exist_ok=True)
    subjects = {
        'lm-rtmw3d-yolox-3d': 'RTMW3D',
        'multiperson-rtmpose': 'RTMPose WholeBody',
        'multiperson-rtmw-x': 'RTMW-X',
        'multiperson-cigpose-x': 'CIGPose-X',
        'multiperson-cigpose-l-body': 'CIGPose-L',
        'multiperson-cigpose-m': 'CIGPose-M',
        'multiperson-vitpose': 'ViTPose',
        'lm-vitpose-wholebody-full': 'ViTPose WholeBody',
        'multiface-peppapig': 'Peppa-Pig',
        'multihand-rtmpose-palm': 'RTMPose Palm',
    }
    for name, label in subjects.items():
        data = read(name)
        fields = dict(data['Preset'])
        detail = name.startswith(('multiface', 'multihand'))
        simcc = name in ('lm-rtmw3d-yolox-3d', 'multiperson-rtmpose', 'multiperson-rtmw-x')
        data['Name'] = label + ' — Follow'
        data['Category'] = ('Hand' if name.startswith('multihand') else
                            'Face' if detail else 'Body') + '/Live'
        fields.update({6: {'String': 'XYZConfidence' if label == 'RTMW3D' else 'XYConfidence'},
                       8: {'Bool': True}, 11: {'Bool': True}, 21: {'Int': 1},
                       22: {'Float': 2.0}, 40: {'String': 'Follow'}, 41: {'Int': 1},
                       42: {'Bool': True}, 43: {'Bool': simcc}, 44: {'String': 'Auto'},
                       45: {'Bool': True}, 46: {'Float': 6.0 if detail else 9.0}, 47: {'Bool': False},
                       48: {'String': 'Blank' if detail else 'Predict'},
                       49: {'Int': 120 if detail else 200}, 50: {'Bool': simcc},
                       51: {'Float': 3.25 if label == 'RTMW-X' else 1.0}})
        if not detail:
            fields[25] = {'Int': 1}  # COCO-17
            fields[4] = {'Float': 0.15 if label == 'RTMPose WholeBody' else 0.25 if simcc else 0.4}
        # Follow grace, not an independent coast on the multi-subject outlet,
        # owns missing detections. Do not pass stale hands/face to mappings.
        fields[30] = {'Int': 0}
        if priority:
            data['Name'] = label + ' — Landmark Priority'
            if label == 'CIGPose-X':
                fields[13] = {'Int': 5}
            fields[52] = {'Bool': True}
            fields[53] = {'Bool': True}
        write(('priority-' if priority else 'live-') + name, data, fields)

    data = read('BlazePose Good')
    fields = dict(data['Preset'])
    data['Name'] = 'BlazePose Good — 224 tracked'
    fields.update({6: {'String': 'XYConfidence'}, 8: {'Bool': True}, 45: {'Bool': True},
                   7: dict(read('lm-blazepose-full-224')['Preset'])[7]})
    if priority:
        data['Name'] = 'BlazePose Good — Bilateral Correction'
        data['Category'] = 'Body/Live'
        fields[52] = {'Bool': True}
        fields[53] = {'Bool': True}
        write('priority-blazepose-good', data, fields)
        return
    write('BlazePose Good', data, fields)
    for name, label in [('wholeframe-rtmpose-wholebody', 'RTMPose WholeBody'),
                        ('wholeframe-rtmw3d-wholeframe', 'RTMW3D'),
                        ('wholeframe-vitpose-wholebody', 'ViTPose WholeBody')]:
        data = read(name)
        data['Category'] = 'Body/Single person close-up only'
        data['Name'] = label + ' — whole frame (one tightly framed person only)'
        write(name, data, dict(data['Preset']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--priority', action='store_true',
                        help='Only write additional opt-in Landmark Priority variants')
    args = parser.parse_args()
    if args.source.resolve() == args.destination.resolve():
        parser.error('Stage outside the package and review before installing.')
    generate(args.source, args.destination, args.priority)
