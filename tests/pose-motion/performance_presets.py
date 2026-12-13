#!/usr/bin/env python3
"""Stage use-case presets from the installed landmark, Priority and Lock presets."""
import argparse
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

# A partial .scp can leave settings from the previous preset active. Always
# write the full control set, including empty file ports and disabled modes.
DEFAULTS = {
    30: 0, 31: '', 32: False, 33: 'OpenGL', 34: False, 35: 1, 36: 0., 37: 1.,
    38: 'Off', 39: 0., 40: 'Confidence', 41: 1, 42: False, 43: False, 44: 'Auto',
    45: False, 46: 6., 47: False, 48: 'Blank', 49: 0, 50: False, 51: 1.,
    52: False, 53: False, 54: 'Off', 55: 0., 56: 100., 57: 100., 58: 80.,
    59: 35., 60: False, 61: False, 62: 0., 63: 550, 64: False, 65: False, 66: False,
}


def typed(value):
    tag = {bool: 'Bool', str: 'String', int: 'Int', float: 'Float'}[type(value)]
    return {tag: value}


# Each tuple is a source, a visible model label and any model-specific controls.
BLAZE = ('priority-blazepose-good', 'BlazePose 224', {46: 9.})
VIT = ('lock-multiperson-vitpose', 'ViTPose Lock', {})
RTMW = ('lock-multiperson-rtmw-x', 'RTMW-X Lock', {})
FACE = ('multiface-facemeshv2', 'FaceMesh v2', {8: True, 11: False, 4: .3, 35: 1, 36: 0.})
EXPRESSION = ('priority-multiface-peppapig', 'Peppa-Pig', {35: 1})
PALM = ('priority-multihand-rtmpose-palm', 'RTMPose Palm', {})
HAND = ('lm-hand-mediapipe-full', 'MediaPipe Full', {8: True})
LIGHT = ('lm-hand-mediapipe', 'MediaPipe', {8: True})
MULTI = {6: 'Flattened', 11: True, 21: 1, 40: 'Confidence', 42: False, 48: 'Blank', 49: 0}
WORLD = {6: 'WorldXYZConfidence'}


def profiles():
    # Prefer independent native motion outputs for gap filling. Do not imply
    # prediction changes the normal Geometry or the tracker.
    for family, fast, balanced, accurate, motion, high_rate, loss in [
        ('Body', ('lm-blazepose-full-224', 'BlazePose Full 224', {46: 9., 53: True}), VIT, RTMW, RTMW, BLAZE, 'Angular'),
        ('Face', ('lm-facemesh-bf256', 'FaceMesh', {8: True}), EXPRESSION, FACE,
         EXPRESSION, FACE, 'Subject'),
        ('Hand', LIGHT, HAND, PALM, PALM, LIGHT, 'Angular'),
    ]:
        prediction = {54: loss, 56: 100. if family == 'Body' else 80., 59: 20.}
        yield family, 'Live Fast', fast, {10: .25, 20: False}
        yield family, 'Live Balanced', balanced, {10: .55}
        yield family, 'Live Accurate', accurate, {10: .65}
        yield family, 'Fast Motion', motion, {**prediction, 10: .2, 46: 11., 60: True}
        yield family, 'Stable Control', balanced, {10: 3.}
        yield family, 'High FPS Low Latency', high_rate, {9: False, 20: False, 46: 10.}
        yield family, 'High FPS Accurate', high_rate, {
            **prediction, 10: .5, 38: 'KalmanRTS', 39: 25., 20: False}

    yield 'Body', 'Multi Person', ('multiperson-rtmo', 'RTMO', {}), {
        **MULTI, 12: 8, 53: True, 46: 9.}
    yield 'Face', 'Multi Face', EXPRESSION, {**MULTI, 12: 4}
    yield 'Hand', 'Two Hands', PALM, {**MULTI, 12: 2}
    yield 'Body', 'World 3D', BLAZE, {**WORLD, 10: 1.25}
    yield 'Hand', 'World 3D', HAND, {**WORLD, 10: 1.}


def generate(source, dest):
    if source.resolve() == dest.resolve():
        raise ValueError('Stage outside the installed package')
    dest.mkdir(exist_ok=True, parents=True)
    staged = []
    for family, task, (base, model, settings), overrides in profiles():
        data = json.loads((source / (base + '.scp')).read_text())
        fields = {i: typed(v) for i, v in DEFAULTS.items()}
        fields.update((i, v) for i, v, *_ in data['Preset'])
        controls = {6: 'XYConfidence', 9: True, 30: 0, 45: True, 47: False,
                    **settings, **overrides}
        fields.update((i, typed(v)) for i, v in controls.items())
        if sorted(fields) != list(range(1, 67)):
            raise ValueError(f'Unexpected control layout: {base}')
        data.update(Name=f'{task} — {model}', Category=f'{family}/Performance',
                    Preset=sorted(fields.items()))
        name = f'perform-{family}-{task}'.lower().replace(' ', '-')
        path = dest / (name + '.scp')
        path.write_text(json.dumps(data, ensure_ascii=False) + '\n')
        staged.append(path)
    return staged


def check_host(binary, paths):
    presets = [json.loads(p.read_text()) for p in paths]
    with tempfile.TemporaryDirectory() as folder:
        source, output = Path(folder) / 'profiles.json', Path(folder) / 'saved.json'
        source.write_text(json.dumps(presets))
        env = dict(os.environ, POSE_PROFILES=str(source), POSE_READBACK=str(output),
                   QT_QPA_PLATFORM='offscreen')
        script = Path(__file__).resolve().with_name('check_performance.js')
        subprocess.run([binary, '--no-gui', '--no-restore', '--wait', '0', '--script', script],
                       check=True, env=env, timeout=60)
        saved = json.loads(output.read_text())
    for p, original, readback in zip(paths, presets, saved, strict=True):
        actual = {i: v for i, v, *_ in readback['Preset']}
        for i, value in original['Preset']:
            if actual.get(i) == value:
                continue
            if 'Float' in value and math.isclose(value['Float'], actual[i]['Float'], abs_tol=1e-6):
                continue
            raise ValueError(f'{p.name}: inlet {i}: expected {value}, got {actual.get(i)}')
    print(f'Checked {len(saved)} presets in score')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--score', type=Path, help='Also verify all settings in ossia-score')
    args = parser.parse_args()
    paths = generate(args.source, args.dest)
    if args.score:
        check_host(args.score, paths)
