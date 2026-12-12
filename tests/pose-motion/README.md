# Live camera pose

## What the take shows

`webcam.mkv` is progressive H.264, 1920×1080. There are **321** decoded images
in 19.267 s, not 578 equally spaced 30 Hz samples. Of 320 PTS intervals, 104
are 33–34 ms, 196 are 66–67 ms, 18 are 100 ms, one is 134 ms and the first
is 800 ms. The camera frames a seated upper body. Forearms cross the face;
hips, knees and feet are often or always outside the picture. A mirror and a
bright lamp are behind the performer. There is no annotated ground truth.

The installed `multiperson-vitpose` and `multiperson-cigpose-x` both use the
416 px YOLOX person detector, Track IDs on, Track ROI off, smoothing on at
0.5, Min Confidence 0.4. For these body models detection runs **every input
image**; Detector Cadence = 4 does not skip three out of four frames.

| Preset / implementation | Frames emitting a pose | Distinct IDs | Same-ID joint steps >100 px / adjacent joint pairs | Both endpoints score ≥0.4: steps >100 px / pairs |
|---|---:|---:|---:|---:|
| ViTPose, `89adbd7` | 306/321 | 1 | 402/5,185 | 15/3,038 |
| ViTPose, changed | 306/321 | 1 | 38/5,185 | 15/3,038 |
| CIGPose-X, `89adbd7` | 306/321 | 2 | 1,926/41,496 | 1,004/39,531 |
| CIGPose-X, confidence-aware smoother only | 306/321 | 2 | 1,170/41,496 | 1,001/39,531 |
| CIGPose-X, smoother + reference crop and score | 306/321 | 1 | 181/40,565 | 144/32,430 |

These are **displacements**, measured at 960×540, not errors. A moving wrist
can legitimately exceed the threshold. The visible-pair denominator changes
when scores change. Holding a low-confidence value improves numerical
stability, not observability: do not use a held knee as a measured knee.
Unchanged visible ViTPose steps are a useful qualification: the improvement
there is mostly to downstream data, not to the thresholded preview.

### What happens in the node

* `PoseDetector.cpp/.hpp`: model loads on the worker; inference on changed
  input textures. Auto classifies the graph, routes to box-only, single-stage,
  whole-frame or detector + landmark. No source PTS reaches the filters here.
* `_detect` builds the detector input, filters/NMSes boxes and determines the
  affine crop. `_landmark` samples directly to a reusable model tensor, runs
  once or batches several crops, decodes in model coordinates and maps back to
  image coordinates. ViTPose's dynamic-batch export can fail its first
  batch-of-two reshaping test; the existing fallback runs per crop thereafter.
  This logged ORT warning is not repeated keypoint teleportation.
* `_tracking` / `PoseTracker.hpp`: ROI feedback, hold/coast on misses,
  multi-instance association and per-ID smoothing. Association uses boxes,
  raw keypoints and optional appearance, **not** the confidence-filtered
  output. `_draw` remaps, publishes geometry/data and renders. The preview
  hides weak joints; formats such as XYArray still carry coordinates without
  a validity channel. `_mesh` is downstream of the 3D/body-parameter models,
  not part of either of these two 2D presets.
* With an incomplete body, a weak heatmap argmax can alternate between crop
  edges. One-Euro interprets a large innovation as speed and opens its cutoff.
  Previously the single path blended confidence **after** updating that
  state, and the multi-person path did not weight joint reliability at all.
  Now the weak measurement is discounted before velocity is computed; a
  confident joint still gets the ordinary filter. The per-joint score is
  preserved. No second previous-skeleton copy is needed.
* For `cigpose_meta` exports, the Python ONNX runner uses
  `min(max(simcc_x), max(simcc_y))`, **not** the geometric mean of two
  sigmoids. In the old path two flat zero responses gave 0.5, enough to draw a
  nonexistent joint at threshold 0.4. Its reference also clips the 1.25×
  aspect-corrected box to the image **before** resizing, instead of letting the
  joints peak in a large padded area outside the frame. The change is scoped
  to these exports; other SimCC presets keep their score calibration.
  [Reference](https://github.com/namas191297/cigpose-onnx/blob/1911ac25d19d5ddf9275329f925f83bed13dc205/run_onnx.py).

### Why previous fixes did not settle the joints

`aaea39a`, `d8d48ab` and `7e78bc1` contain the smoothing/tracking work:
One-Euro tuning, confidence hold, soft boxes, ROI deadbands and plausibility,
detection hold, and reset/reacquire logic. Frame-dependent bbox scaling was
removed: filtering in changing units could collapse the pose toward the
origin. The ROI checks reject a bad **crop**; they cannot reject one wrist
inside an otherwise good crop. Hold/coast handles a missing **instance**, not
a bad measurement on a detected instance. `6bc89f2` matched multiple model
pre/postprocessing paths; `5876571`/`427cc85` addressed hand ROI drift and
fast-hand re-detection. Those hand feedback loops aren't active in either
body preset here.

`ba24db2` added buffered IoU, last-observation recovery, track-aware births
and score-scaled Kalman noise. `afff096` stitched recently lost tracks by
position; its experiment log also records rejected velocity decay, adaptive
box expansion, alternate assignment and handedness proposals. The reported
metrics were about **ID continuity**. ViTPose already had exactly one ID in
this take. On another branch `23eda06` explored real-time Kalman steps and a
raw-input One-Euro derivative; it is not in this checkout's `main`.

### Practical next steps

For whole-body control, move the camera back to include the feet. For this
framing, drive from upper-body joints and a **score-bearing** output; do not
animate a rig from all XY pairs. For detailed fingers use a hand crop/model
instead of trusting distant whole-body hand peaks. Improve illumination and
shorten exposure if motion blur is a problem; measure camera PTS/dropped
frames before buying a larger network. Do not increase Track Memory to solve
limb swaps. For remaining confident mistakes, label a short crossing segment
and score visible joint error and lag alongside dropout and acceleration. A
future timestamp-aware motion gate should use *source PTS*, reset on seeks,
and compare innovations relative to person size and body translation; a hard
per-frame speed cap will reject real gestures across these frame gaps.

## Reproduce with score

The JS plug-in evaluates `--script` once a document exists. `Score` is the
`EditContext.hpp` API; `Util` is `JsUtils` in `Utils.hpp`. `loadPreset` takes
**JSON text**, not a path. `scene.js` creates a Video process and a Pose Detector,
assigns the file, loads the controls, cables texture ports, assigns the
preview to Window, optionally saves the document and exits. It tests actual
host registration and preset loading, not keypoint accuracy.

```bash
B=../../../build-developer
LIB="$HOME/Documents/ossia/score"
# The original webcam recording is not distributed. Supply a local video.
export POSE_TAKE="/absolute/path/to/your-take.mkv"
export POSE_PRESET="$LIB/packages/pose-detector/presets/PoseDetector/multiperson-vitpose.scp"
POSE_SCENE=/tmp/pose.score QT_QPA_PLATFORM=offscreen "$B/ossia-score" \
  --no-gui --no-restore --wait 0 --script "$PWD/tests/pose-motion/scene.js"
# Open /tmp/pose.score to play the graph. Set POSE_SECONDS for another take.
```

For numeric measurements use the existing C++ preset replay. It runs the node
once per decoded image; the host scene and node timings are different tests.
Run each revision on the same images; don't use `fps=30`, which duplicates
frames and silently changes the input to the filters.

```bash
D=$(mktemp -d); mkdir "$D/frames"
ffmpeg -v error -i "$POSE_TAKE" -vf scale=960:540 -fps_mode passthrough -q:v 2 "$D/frames/%05d.jpg"
ls "$D"/frames/*.jpg | awk '{print NR, $0}' > "$D/list"
ONNX_TEST_POSE_BENCH_ROOT="$LIB" ONNX_TEST_POSE_BENCH_PRESET="$POSE_PRESET" \
 ONNX_TEST_POSE_BENCH_LIST="$D/list" ONNX_TEST_POSE_BENCH_OUT="$D/out.json" \
 ONNX_TEST_POSE_BENCH_SEQUENCE=1 ONNX_TEST_POSE_BENCH_AS_IS=1 \
 "$B/score_addon_onnx_node_tests" '[.bench][pose]'
python tests/pose-motion/measure.py "$D/out.json"
```

## New model status and parity

**SpikePose** ([paper](https://arxiv.org/abs/2611.06594), [reference code](https://github.com/OanaHuang/MSc-Project-Experiment-Archive/tree/c97186eff13af2902ccf5c21c056d7f7e87f508e/scripts/thesis_experiment)). Use `confirm140_ntu_mamv2`: RGB, MPII-16,
one encoder update per frame, causal motion-aligned heatmap memory. The raw
spiking encoder resets per image; the memory **does not**. We export exactly
one step. The graph emits upstream argmax `(x,y,peak)` in 256 px crop space;
the node maps back to frame space. Two fixed-shape feedback tensors (16×64×64
memory and 16×3 motion features) ping-pong by swapping `Ort::Value`s. The
input, output and state tensors are allocated on model load, not per frame.

Use **Auto**, **Native** skeleton, **Track IDs off** and **Smoothing off** for
reference output. With no person detector the input frame is the crop: frame
one performer, ideally square. With a person detector the node expands and
clips one person box; if there isn't exactly one it clears output and starts
fresh on reacquisition. This is not a multi-person implementation. Moving
live detector boxes approximate, but are not identical to, the fixed person
tube used in the NTU evaluation. Geometry change, model/workflow change or an
implausible crop change resets memory. A seek with unchanged geometry is not
detectable from a raw texture; start a new execution for a new take.

Use the upstream environment (`torch`, `numpy`, `opencv-python`, `PyYAML`)
plus `onnx`, `onnxruntime` and Pillow for the optional camera fixture. The
exporter does **not** download or train a model. I did not find the trained
paper checkpoint in the archive, its releases, the installed package or the
local model vault. Supply a compatible trained `model_state_dict` to create
a usable preset; a random network is not an accuracy reference.

```bash
export PYTHONPATH=/path/to/MSc-Project-Experiment-Archive/scripts/thesis_experiment/src
python tools/export_spikepose.py --checkpoint best.pt --output spikepose.onnx --preset SpikePose.scp
```

To reproduce the **architecture** test without weights, build a four-frame
fixture from the take. `--smoke` uses seeded weights and a nonzero memory
fusion coefficient, not dummy outputs. It never creates a product preset.

```bash
mkdir -p "$D/parity"
ffmpeg -v error -ss 3 -i "$POSE_TAKE" -vf 'crop=ih:ih,scale=256:256' \
  -frames:v 4 -fps_mode passthrough "$D/parity/%d.png"
python tools/export_spikepose.py --smoke --output "$D/smoke.onnx" --fixture-dir "$D/parity"
for ep in cpu cuda; do
  SCORE_ONNX_FORCE_PROVIDER=$ep ONNX_TEST_SPIKEPOSE="$D/smoke.onnx" \
    ONNX_TEST_SPIKEPOSE_FIXTURE="$D/parity" "$B/score_addon_onnx_node_tests" '[spikepose]'
done
```

Oracle: upstream batched spatial encoder, unmodified `mam.forward_sequence`
and NumPy `heatmaps_to_keypoints`, not the step wrapper predicting its own
expected output. On the four camera crops, 64/64 joint pixels matched;
Python ORT vs upstream max absolute state error `2.8e-8`. The actual C++
node passed 273 assertions on **both CPU and CUDA** (coordinates exact,
score tolerance `3e-4`). The GPU choice matters: on this RTX 5090 the
EXHAUSTIVE/HEURISTIC cuDNN algorithms did not reproduce the reference even
with TF32 off. The SpikePose loader alone requests FP32 and DEFAULT cuDNN
convolution upon identifying the tagged graph. Other presets keep their
existing provider tuning. Warm single-performer node latency on all 321
960×540 replay frames with the smoke graph, no detector, CUDA, first three
frames excluded: median **7.9 ms**, p95 **10.2 ms**. This is neither trained
pose accuracy nor camera-to-display latency.

**NCSTR** ([paper](https://arxiv.org/abs/2603.20323), [CVPR 2026 Findings](https://doi.org/10.1109/CVPRF71909.2026.00803)) qualifies: it uses only `t−2,t−1,t`. I found the paper but no verifiable released inference implementation or trained checkpoint in the paper links, GitHub/Hugging Face searches, or local models. No graph signature was guessed, no preset registered and no Python parity claimed. Integration needs the authors' inference code/checkpoint or an exported graph **and** representative Python inputs/outputs, including crop coordinates, temporal order, warm-up and visibility semantics. Preserve history per person; three unrelated crops are not a sequence.

**PoseMamba and GVHMR** were excluded per the live-camera-only scope. The former is a bidirectional 2D-to-3D joint-sequence lifter; the latter's released reference recovers 3D motion from video with tracking, features and camera/body-model inputs. Neither is a direct online RGB landmark head for these presets.

## BlazePose World 3D: multi-video regression replay

Comparison baseline: the build **with** the crop-angle projection fix and
`WorldXYZConfidence`, but **without** visibility weighting in the metric
One-Euro filter. Both runs use `lm-blazepose-world3d.scp` as installed (Blaze
128 detector, full-body 195 landmark head, smoothing on, Track ROI and Track
IDs off). The benchmark selects the fixed-slot geometry outlet for validation;
it does not change the detector, crop, or skeleton. Each take starts a fresh
node. JPEG extraction uses width 960, preserved aspect, every decoded frame
(`-vf scale=960:-2 -fps_mode passthrough -q:v 2`), without forcing a rate.

| Source | Pose frames / decoded frames (both) | Joint steps >10 cm, before → after | Of these, ending below .5 visibility |
|---|---:|---:|---:|
| `Takes/webcam.mkv` | 294 / 321 | 1439 → 942 | 618 → 128 |
| GVHMR `docs/example_video/tennis.mp4` | 312 / 312 | 743 → 719 | 83 → 48 |
| score library `packages/skinner/media/waacking.mp4` | 837 / 837 | 6252 → 5624 | 1077 → 481 |
| OpenCV `vtest.avi` (pedestrians) | 243 / 795 | 647 → 581 | 113 → 40 |

`compare_blaze.py` checks identical pose-frame/ID keys, per-joint screen
coordinates and confidences, boxes, pose scores and world confidences, and
finite 33×4 world records. Distances are Euclidean in hip-relative metres;
only immediately consecutive frames of the same reported ID are paired.
For the single-person preset the ID is always -1: it is not proof the
detector selected the same human. These clips have no measured joint truth.
Discounting a weak joint reduces wandering, but increases some catch-up
steps when it reappears (tennis: 24 → 34 above 10 cm at the .5 crossing;
pedestrians: 76 → 83). Consumers should use the confidence slot; a held
position is not an observation. The 2D overlay is deliberately unchanged.

Additional controls:

- The live webcam scene (YOLOX-416 person detector): 301/321 output frames,
  823 → 405 large world steps. Multi-Person BlazePose Heavy on tennis:
  identical 2,306 pose records, 2,449 → 1,728 steps, including coasted poses.
- Dance with smoothing **off**: every screen and metric coordinate identical.
- Tennis frames 1–20, 25 black frames, then frames 21–40 (hold disabled):
  no pose during blackout, reacquisition on first returning frame in both runs.
- Native fixed slots, COCO remapping, legacy outputs, crop rotation (without
  pixel scale/translation), and tracked/coasted world payloads are also
  covered in `test_pose_detector.cpp`.

To reproduce, use the sequence command above with `ONNX_TEST_POSE_BENCH_WORLD=1`
for both binaries. Use `ONNX_TEST_POSE_BENCH_SET='9=0'` **on both** for the raw
control. Compare matching JSON dumps:

```bash
python tests/pose-motion/compare_blaze.py baseline.json candidate.json
python tests/pose-motion/compare_blaze.py --raw baseline-raw.json candidate-raw.json
```

Face and hand validation, including low-resolution webcam inputs, the historical accuracy/identity gates, and runnable scorers: [FACE_HAND.md](FACE_HAND.md).

See [timestamped lookahead](TEMPORAL.md) for the optional native temporal outlet, accuracy/latency comparisons and reproduction steps.

See also [detector-anchored ROI, subject selection and follow preset comparisons](FOLLOW.md).
