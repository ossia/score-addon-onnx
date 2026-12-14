# Detector scheduling, one-performer inference and crop recovery

Adaptive Refresh (64) and Focus Inference (65) default to Off. Detector Input
(66), Landmark Input (67) and their custom mean/std fields (68–69) follow them.
No ports present at the 3.9.0 release were moved.

- **Adaptive Refresh (64, Tracking)**: with Track ROI, supported multi-instance Priority windows or fully occupied hand tracking can stretch the requested period by up to 2× (30 frames maximum). Requires at least eight stable updates, bounded elapsed time since the last global pass, and no forced refresh. A weak or moving Priority crop stops deferral. Hand crops must all have high confidence. Cadence 1 is never extended. Do not defer in Lock: even changing the phase of the detector on a quiet part of a clip can break the next inversion. Single-instance FaceMesh and BlazePose can instead retry the last successful network crop on alternate lost frames for up to 500 ms. A new inference must pass, otherwise normal redetection still runs on the same frame. No confidence boost, additional image copy, model or output delay. More attempted crops can cost time during occlusion.
- **Focus Inference (65, Tracking)**: two-stage Track IDs + Track ROI + Lock. After acquisition, skip unlikely crops before top-K and landmark inference, retaining ambiguous neighbors. Exclusion is relative to the predicted primary center in pixels and is disabled after 350 ms without confirmation. The Lock selector still validates every accepted instance. On dynamic GPU batches sustained underuse (at most half capacity for 12 batches) lets padding shrink; buffers retain capacity. This changes the evidence available to the tracker and the secondary outputs, including Poses, even when Preview Primary Only was already on. Not a guarantee of one output. Do not enable for independent mappings of multiple performers.
- **Detector Input → RGB_ImageNet** (66) on raw YOLOX grids: Use the legacy RGB ImageNet mean/std and pad 114 in the existing fused sampler instead of the automatic BGR unit/raw range probe. That probe can see a confident wrong class. The bundled 416 COCO grid benefited for people; the dog fixture failed at the animal preset's original threshold. Do not enable indiscriminately. No change to the body-specific end-to-end YOLOX detector.

## Reproduce

Use the developer plugin, model package and clip lists described in [PERFORMANCE.md](PERFORMANCE.md). The 26 Performance and eight Lock presets must be available in the source directory. From the repository root:

```sh
B="$HOME/ossia/score/build-developer"
ROOT="$HOME/Documents/ossia/score"
P="$ROOT/packages/pose-detector/presets/PoseDetector"
W=$(mktemp -d)
python tests/pose-motion/inference_presets.py "$P" "$W/new" --score "$B/ossia-score"
# Prepare body.list and body.pts in $W. Compare each Lock with focus off/on:
python tests/pose-motion/performance_fps.py "$B/score_addon_onnx_node_tests" "$ROOT" "$P" "$W" "$W/runs" --mode focus
```

`regions` counts detector regions, not graph forwards (an undecided auto range can probe multiple times). `crops` counts sampled landmark crops including retries and refinement. `batch_slots` includes padding. Use `target_score.py` and `split_score.py` on full non-timing replays from frame zero; short-clip FPS alone is not a tracking metric.

## Measurements

Serial warm Debug/CUDA node throughput, 1080p aerial 880–959 (16 warmup frames before each pass, two passes per setting, reversed order). A separate experimental deferral setting was interleaved but discarded. Video decoding, host and camera are excluded. Timings are rounded. GPU replay can vary with batch shape.

| Lock | Normal → Focus FPS | p95 ms | Landmark crops | Batch slots |
|---|---:|---:|---:|---:|
| RTMW-X | 66.5 → 98.9 | 24.46 → 18.82 | 302 → 160 | 376 → 160 |
| RTMW3D | 66.3 → 87.1 | 23.37 → 18.37 | 302 → 188 | 376 → 210 |
| ViTPose | 120.5 → 185.0 | 20.06 → 13.77 | 304 → 160 | 304 → 160 |
| ViTPose WB | 95.2 → 136.8 | 21.19 → 17.46 | 304 → 193 | 304 → 193 |
| CiGPose-X | 78.9 → 98.1 | 21.89 → 19.93 | 294 → 180 | 294 → 202 |
| CiGPose-L | 81.4 → 109.5 | 22.51 → 18.20 | 384 → 186 | 384 → 208 |
| CiGPose-M | 107.7 → 130.9 | 18.68 → 18.08 | 316 → 168 | 388 → 190 |
| RTMPose WB | 106.5 → 133.8 | 17.15 → 16.41 | 292 → 186 | 292 → 186 |

Compared with saved full Lock traces, both RTMW Focus variants kept 252/252 positive boxes covering the marked/interpolated performer, 14/14 wrists and 28/28 ankles (unthresholded) on the early split, and zero visible half-frame jumps. Stage coverage and scored ankle hits held. But visible >100 px steps on the full aerial rose 49→54 and 62→72 respectively. RTMW3D also had 2→5 adjacent primary ID changes and 27→25 confidence-qualified split ankle hits. These are optional speed profiles, not replacements. ViTPose lost stage ankle hits, ViTPose WB lost 7/160 scored frames on the short replay, and CiGPose-M lost target containment. No Focus preset for these models.

On the complete 321-frame webcam replay with hold disabled, FaceMesh v2 recovered 252→277 frames and BlazePose 224 288→294; RTMPose COCO with RGB, 0.3 threshold and Track ROI improved 49→308. Two Hands retained identical 403 pose records (164 two-hand frames). These are coverage, not anatomical ground truth. On the short 1080p excerpt, RGB alone took COCO Person from 3→80 and RTMPose COCO from 0→80 positive frames. Whole-frame FaceMesh gave 0/80 on wide webcam footage but 80/80 on a repeated 480×480 crop of one face. This is a crop-only model. The old 128 BlazePose preset uses 0.688 and no ROI: just 4/80 fresh poses, vs 34 with 0.3 and 54 with 0.3 plus ROI recovery. Prefer the 224 profile.

## Interpretation and preset switching

On the 80-frame aerial excerpt, the new BlazePose retry variant increased positive frames 53→77, detector regions 38→4, torso hits 40→73 and throughput 226→279 FPS. A torso hit is within 120 px of the interpolated annotations in `target_score.py`, not ground truth. Simulated 120 Hz coverage stayed 80/80; the earlier experiment bypassing the joint gate in the crop loop failed this test and was discarded. The two Legacy RGB presets are for **single-person webcam input**, not stage tracking. COCO boxes became positive on 54/80 frames but only two contained the target; RTMPose COCO reported 66/80 but tracked a spectator (zero torso hits). Use Lock for the foreground performer. FaceMesh on the webcam excerpt went from 51 to 61 fresh frames, but 52 to 73 crop evaluations and 286→248 FPS. Hands overlap the face during the gap; lowering the threshold, disabling ROI and trying alternate face detectors did not resolve the whole occlusion.

In a repeated-frame scheduling check (simulated 120 Hz, 2×80 timed frames), ViTPose Follow and Peppa-Pig each evaluated 20 instead of 40 detector regions, with all 160 frames scored. Measured throughput was 215→241 and 342→357 FPS respectively. The hand fixture did not reduce detector work. These are favorable stable inputs, not representative of dancing.

To regenerate the whole bundled preset pack, run
`python3 tests/pose-motion/preset_inputs.py "$P" "$W/complete"` using a separate
output directory. `inference_presets.py --legacy` also calls this migration.
It fills all missing controls from a fresh node (including six frames of hold),
preserves explicit non-preprocessing controls and writes a per-file input recipe
for each loaded network. The recipe table is for this package, not the runtime:
unknown model files fail staging rather than silently acquiring a guessed mode.
COCO person-only presets use RGB ImageNet, animal and all-class use BGR unit.
These are measured task choices, not a claim about a universal YOLOX contract.
Back up existing files before installation.


## Model signatures and input overrides (workstation package, 50 ONNX files)

Classified the graph-declared inputs and outputs via `Onnx::classify`, using
`classifyReid` only for the appearance input. No filenames were passed to the
classifier. 14/15 detectors, 23/23 landmarks, 11/11 single-stage and 1/1
appearance models had recognizable signatures. Only the dynamic FaceBoxes
export lacked discriminating output dimensions. ORT 1.27.1 CPU with full
optimization resolved the shapes of all 50 at session creation. With graph
optimizations disabled, a zero-image probe resolved FaceBoxes. This last
configuration is not a full-package compatibility test (it also rejected an
InstantHMR precision cast). Counts assume the intended model ports; Re-ID
validation alone also matches some unrelated networks.

32 files have no metadata. The other 18 comprise 8 Ultralytics pose exports
(`kpt_shape`), 5 MediaPipe conversions (`input`), 3 CiGPose (`cigpose_meta`)
and 2 DEIMv2 (`normalize`). Only the latter three groups carry explicit range,
mean/std or normalization clues. This inventory measures available information,
not universal parsing of free-form metadata. No file requires score tags.
Matching a decoder does not establish semantic domain (animal ViTPose vs
human 17-point heads), number of joints for dynamic SimCC outputs, or the
correct normalization of an untagged grid.

See [the preset guide](../../docs/PoseDetector-presets.md#importing-a-model-with-different-pixel-preprocessing)
for inlets 66–69. Run `[pixels]` in the node test binary to check affine and
letterbox tensor contents, invalid input and allocation behavior. In paired
8-frame CPU replays on DanceTrack 0004, explicit RGB_ImageNet reproduced the
old COCO detector (7 records); custom ImageNet values reproduced RTMW-X (14)
and raw custom BGR reproduced RTMO (18). Deliberately changing the ranges
changed the recorded poses. The aerial and crowd CUDA
fixture comparisons used the original presets, not the overrides.
