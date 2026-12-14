#!/usr/bin/env python3
"""Stage complete presets for the bundled Pose Detector model pack, not arbitrary models."""
import argparse
import json
from enum import IntEnum
from pathlib import Path


# Mirrors OnnxModels::PixelInput. These are export-specific package recipes,
# not filename guesses in the runtime. Never apply them to a third-party file.
class Input(IntEnum):
    AUTO = 0
    RGB_UNIT = 1
    RGB_RAW = 2
    RGB_SIGNED = 3
    RGB_IMAGENET = 4
    BGR_UNIT = 5
    BGR_RAW = 6
    BGR_IMAGENET = 8
    RGB_CUSTOM = 9
    BGR_CUSTOM = 10


IDENTITY = '0 0 0 1 1 1'
# Original HMR/MobileFaceNet uses float32(.224f * 255.f), one ULP above 57.12f.
TORCH_IMAGENET = '123.675 116.28 103.53 58.395 57.120003 57.375'
FACE_BGR = '104 117 123 1 1 1'
MODELS = {
    Input.RGB_SIGNED: '''det-body-blazepose-128 det-body-blazepose-224
        det-face-blazeface-128 det-face-blazeface-256 det-hand-palm-128''',
    Input.RGB_UNIT: '''det-hand-palm-192 lm-body-blazepose-195 lm-body-blazepose-full-195
        lm-body-blazepose-heavy-195 lm-face-2dfan4-68 lm-face-facemesh-468
        lm-face-facemeshv2-478 lm-face-peppapig lm-hand-mediapipe-63 lm-hand-mediapipe-full-63
        ss-hand-wilor-m ss-hand-wilor-m2 ss-hand-wilor-s ss-hand-yolo26s-pose
        ss-yolo26n-pose ss-yolo26s-pose ss-yolov8n-pose ss-yolov8s-pose''',
    Input.RGB_RAW: 'ss-movenet-lightning ss-movenet-thunder',
    Input.RGB_IMAGENET: '''det-wholebody49-deimv2-s-640 det-wholebody49-deimv2-x-640
        lm-animal-rtmpose-17 lm-animal-vitpose-17 lm-body-cigpose-l-coco17-384
        lm-body-cigpose-m-wb133-256 lm-body-cigpose-x-wb133-384 lm-body-rtmpose-wb133
        lm-body-rtmw3d-133 lm-body-rtmw-x-wb133-384 lm-body-vitpose-coco17
        lm-body-vitpose-wb133 lm-hand-rtmpose-21 lm-hand-rtmpose-post-21''',
    Input.RGB_CUSTOM: 'lm-body-instanthmr-70 lm-face-mobilefacenet-68',
    Input.BGR_RAW: 'det-body-yolox-416 det-body-yolox-bhh-320 ss-rtmo-s',
    Input.BGR_IMAGENET: 'det-hand-rtmdet-320',
    Input.BGR_CUSTOM: 'det-face-faceboxes det-face-faceboxes-pinto det-face-retinaface-mobile',
}
BY_FILE = {stem + '.onnx': mode for mode, names in MODELS.items() for stem in names.split()}

# Fresh score controls after the original 29. In particular a preset with no
# Detection Hold setting has six frames of hold, unlike the zero-hold Live series.
DEFAULTS = {
    30: 6, 31: '', 32: False, 33: 'OpenGL', 34: False, 35: 1, 36: 0., 37: 1.,
    38: 'Off', 39: 0., 40: 'Confidence', 41: 1, 42: False, 43: False, 44: 'Auto',
    45: False, 46: 6., 47: False, 48: 'Blank', 49: 0, 50: False, 51: 1.,
    52: False, 53: False, 54: 'Off', 55: 0., 56: 100., 57: 100., 58: 80.,
    59: 35., 60: False, 61: False, 62: 0., 63: 550, 64: False, 65: False,
    66: 0, 67: 0, 68: IDENTITY, 69: IDENTITY,
}


def typed(value):
    return {{bool: 'Bool', str: 'String', int: 'Int', float: 'Float'}[type(value)]: value}


def model_name(fields, port):
    path = fields[port]['String']
    if not path:
        return ''
    if not path.startswith('<LIBRARY>:packages/pose-detector/'):
        raise ValueError(f'Not a bundled model: {path}')
    return Path(path).name


def complete(fields):
    """Return all 69 controls; do not carry a previous model's transform over."""
    result = {i: typed(v) for i, v in DEFAULTS.items()} | fields
    if sorted(result) != list(range(1, 70)):
        raise ValueError('Missing base controls or unsupported Pose Detector layout')
    for port, mode_port, stats in [(7, 66, 68), (1, 67, 69)]:
        name = model_name(result, port)
        if name == 'det-coco-yolox-416.onnx':
            # Same untagged grid. The person-only recipes benefit from RGB
            # ImageNet + pad 114. Preserve the tested dog and all-class inputs.
            mode = Input.RGB_IMAGENET if result[19]['Int'] == 0 else Input.BGR_UNIT
        else:
            mode = BY_FILE[name] if name else Input.AUTO
        result[mode_port] = typed(int(mode))
        result[stats] = typed({Input.BGR_CUSTOM: FACE_BGR,
                               Input.RGB_CUSTOM: TORCH_IMAGENET}.get(mode, IDENTITY))
    reid = model_name(result, 14)
    if reid == 'reid-body-market1501-resnet50.onnx':
        result[17] = typed('ImageNetRGB')
    elif reid:
        raise ValueError(f'Unrecognized Re-ID model: {reid}')
    return sorted(result.items())


def stage(source, dest):
    if source.resolve() == dest.resolve():
        raise ValueError('Stage outside the installed package')
    paths = []
    for src in sorted(source.glob('*.scp')):
        data = json.loads(src.read_text())
        if data['Key']['Uuid'] != 'f8e7d6c5-b4a3-4291-8c0d-1e2f3a4b5c6d':
            raise ValueError(f'Not a Pose Detector preset: {src}')
        fields = {i: v for i, v, *_ in data['Preset']}
        if len(fields) != len(data['Preset']):
            raise ValueError(f'Duplicate preset port: {src}')
        data['Preset'] = complete(fields)
        paths.append((dest / src.name, json.dumps(data, ensure_ascii=False) + '\n'))
    if not paths:
        raise ValueError(f'No presets found: {source}')
    dest.mkdir(exist_ok=True, parents=True)
    for path, text in paths:
        path.write_text(text)
    return [path for path, _ in paths]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Bundled presets/PoseDetector folder')
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    print('Staged', len(stage(args.source, args.dest)), 'complete presets')
