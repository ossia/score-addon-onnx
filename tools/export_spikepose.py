"""Export the Confirm140 SpikePose MAM-v2 one-performer step, not a clip network.

PYTHONPATH=<SpikePose archive>/scripts/thesis_experiment/src python \
  tools/export_spikepose.py --checkpoint best.pt --output spikepose.onnx

--smoke is a deterministic architecture/parity test, NOT a trained detector.
"""
import argparse
from pathlib import Path
import json
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import torch
from spikepose_thesis.core.config import load_experiment
from spikepose_thesis.models import build_model
from spikepose_thesis.data.mpii.core.geometry import heatmaps_to_keypoints


class Step(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image, memory, motion):
        current = self.model.forward_spatial_per_step(image[:, None])[0]
        cell = self.model.mam
        xy, q = cell._soft_coordinates_and_confidence(current)
        coarse, features = cell._motion_features(xy, motion[..., :2], q, motion[..., 2:])
        offset = coarse + cell.config.max_residual_offset_px * cell.offset_head(features).tanh()
        aligned = cell._warp(memory, offset)
        decay = cell._decay(features, current)
        # q is a softmax maximum, strictly positive for a real previous frame.
        state = torch.where(motion[..., 2:, None] > 0,
                            (1 - decay) * current + decay * aligned, current)
        heatmap = current + cell.gamma_parameter.clamp(0, 1) * (state - current)
        score, idx = heatmap.flatten(2).max(dim=2)
        points = torch.stack(((idx % 64) * 4, (idx // 64) * 4, score), dim=-1)
        return points, state, torch.cat((xy, q), dim=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--checkpoint', type=Path)
    source.add_argument('--smoke', action='store_true')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--preset', type=Path, help='also write a score .scp for the trained export')
    parser.add_argument('--fixture-dir', type=Path, help='four consecutive 256x256 crops: 1.png ... 4.png; write reference.json for the node test')
    args = parser.parse_args()
    if args.preset and args.smoke:
        parser.error('a smoke graph is not a trained detector; no preset will be created')
    torch.manual_seed(917)
    torch.set_num_threads(2)
    model = build_model(load_experiment('confirm140_ntu_mamv2')).eval()
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
        model.load_state_dict(ckpt['model_state_dict'], strict=True)
    else:
        # Initialization is spatial-only (gamma=0). Exercise actual feedback.
        with torch.no_grad():
            model.mam.gamma_parameter.fill_(0.7)
    step = Step(model).eval()
    clip = torch.randn(1, 4, 3, 256, 256)
    if args.fixture_dir:
        from PIL import Image
        frames = [np.asarray(Image.open(args.fixture_dir / f'{i}.png').convert('RGB'))
                  for i in range(1, 5)]
        if any(img.shape != (256, 256, 3) for img in frames):
            parser.error('fixture frames must be 256x256 RGB crops')
        rgb = torch.from_numpy(np.stack(frames)).float() / 255
        clip = ((rgb - torch.tensor([.485, .456, .406])) /
                torch.tensor([.229, .224, .225])).permute(0, 3, 1, 2)[None].contiguous()
    memory = torch.zeros(1, 16, 64, 64)
    motion = torch.zeros(1, 16, 3)
    # Publish only after parity passes. Do not overwrite a working export
    # with a failed conversion. Keep the temporary graph on the same volume.
    with TemporaryDirectory(dir=args.output.parent) as tmp, torch.inference_mode():
        target = Path(tmp) / 'model.onnx'
        torch.onnx.export(step, (clip[:, 0], memory, motion), str(target),
                          input_names=['image', 'memory', 'motion'],
                          output_names=['points', 'next_memory', 'next_motion'],
                          opset_version=17, dynamo=False)
        graph = onnx.load(target)
        onnx.helper.set_model_props(graph, {'score.pose.stream': 'spikepose.mam-v2.1',
                                             'weights': 'untrained-smoke' if args.smoke else 'checkpoint'})
        onnx.checker.check_model(graph)
        onnx.save(graph, target)
        # Independent oracle: upstream's unmodified sequence recurrence and
        # NumPy argmax decoder, not this wrapper run twice.
        spatial = model.forward_spatial_per_step(clip)
        ref = model.mam.forward_sequence(spatial)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        sess = ort.InferenceSession(str(target), opts, providers=['CPUExecutionProvider'])
        mem, mot = memory.numpy(), motion.numpy()
        err = 0.
        expected = []
        for i in range(clip.shape[1]):
            pts, mem, mot = sess.run(None, {'image': clip[:, i].numpy(), 'memory': mem, 'motion': mot})
            xy, conf = heatmaps_to_keypoints(ref.heatmap[i, 0].numpy(), image_size=256)
            np.testing.assert_allclose(pts[0, :, :2], xy, atol=0, rtol=0)
            np.testing.assert_allclose(pts[0, :, 2], conf, atol=3e-4, rtol=1e-4)
            # One rounding boundary in the integer spiking encoder can change
            # individual bins across CPU convolution implementations. Check
            # scores and exact peak locations above, and both bulk and worst
            # error on memory (not just the argmax).
            diff = np.abs(mem - ref.state[i].numpy())
            assert diff.mean() < 1e-5 and diff.max() < 5e-3, (diff.mean(), diff.max())
            expected.append(np.column_stack([xy, conf]).tolist())
            err = max(err, np.abs(mem - ref.state[i].numpy()).max())
        if args.fixture_dir:
            (args.fixture_dir / 'reference.json').write_text(json.dumps(expected))
        target.replace(args.output)
        if args.preset:
            args.preset.write_text(json.dumps({
                'Key': {'Uuid': 'f8e7d6c5-b4a3-4291-8c0d-1e2f3a4b5c6d', 'Effect': ''},
                'Name': 'SpikePose MAM-v2 (framed performer)',
                'Preset': [[1, {'String': str(args.output.resolve())}], [2, {'Int': 0}],
                           [7, {'String': ''}], [9, {'Bool': False}], [11, {'Bool': False}],
                           [25, {'Int': 0}]]}, indent=2))
        print(f'4 steps: exact joint pixels; maximum absolute state error {err:g}')


if __name__ == '__main__':
    main()
