"""Compare weak-axis peaks and sigmoid scores on crops and blank input.

Pass the package's landmarks folder, then a folder containing subdirectories
body, hand, animal with single-subject crops. Independent Python ORT check;
not a test of detector recall and not a probability calibration.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def probe(path, crops):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    net = ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])
    if [o.name for o in net.get_outputs()][:2] != ['simcc_x', 'simcc_y']:
        print(path.name, 'no raw X/Y distributions')
        return
    inp, = net.get_inputs()
    h, w = inp.shape[-2:]
    blank = np.zeros((h, w, 3), np.uint8)

    def run(image):
        rgb = cv2.resize(image, (w, h))[:, :, ::-1].astype(np.float32)
        rgb -= np.float32([123.675, 116.28, 103.53])
        rgb /= np.float32([58.395, 57.12, 57.375])
        x, y = net.run(['simcc_x', 'simcc_y'], {inp.name: rgb.transpose(2, 0, 1)[None]})
        assert x.shape[1] == y.shape[1] and x.shape[-1] == 2*w and y.shape[-1] == 2*h
        # Compare common COCO joints, not a median dominated by facial points.
        count = 17 if x.shape[1] == 133 else x.shape[1]
        peaks = np.stack([b[0, :count].max(axis=-1) for b in (x, y)])
        assert np.isfinite(peaks).all()
        return np.stack([peaks.min(axis=0), np.sqrt((1 / (1 + np.exp(-peaks))).prod(axis=0))])

    samples = [run(cv2.imread(str(p))) for p in sorted(crops.iterdir()) if p.is_file()]
    print(path.name, len(samples), 'crops raw/sigmoid median',
          np.median(np.hstack(samples), axis=1).round(3),
          'blank', np.median(run(blank), axis=1).round(3), flush=True)


if __name__ == '__main__':
    for model in sorted(Path(sys.argv[1]).glob('lm-*.onnx')):
        if any(f in model.name for f in ('-rtm', '-cigpose')):
            probe(model, Path(sys.argv[2]) / model.name.split('-')[1])
