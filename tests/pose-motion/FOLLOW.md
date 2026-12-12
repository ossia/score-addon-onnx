# Detector-anchored crops and primary outputs

Track ROI is optional. MediaPipe and MoveNet already have model-specific
tracking rules; the multi-hand path also already follows RTMPose hands and
merges rolling detector scans. Replacing that path would change which hands
are found. Instead, the other detector + landmark pairings now use a shared
bounded feedback path for single and batched inference. This includes SimCC,
heatmap, XY-score, MobileFaceNet and InstantHMR. Single-stage YOLO / RTMO,
box-only and whole-frame-only models have no separate detector crop to reuse.

* The fresh detector controls scale, padding and initial alignment. The raw
  native landmarks supply displacement from their original centroid, not
  another expanded bounding box. For COCO bodies the anchor is the two hips
  and shoulders. Display smoothing, remapping and coasting are not measurements.
* Detector Cadence bounds the number of frames between detector checks (1 =
  every frame). Invalid, weak, displaced or flat crops force reacquisition.
  This is not a general absence classifier: a textured background can look
  plausible. Detection Hold may still publish a previous pose.
* Crop Orientation Auto can flip a clearly inverted COCO torso. This is a
  half-turn, **not** a general roll estimator. Detector preserves detector
  alignment; Inverted adds a half-turn. These controls are only for the new
  path; InstantHMR stays upright. Existing MediaPipe alignment is unchanged.
* With Track IDs, Primary Subject drives Detection and Geometry. Confidence is
  the legacy maximum; Largest selects by area; Follow keeps the same ID until
  missing or a challenger exceeds twice its area. TrackID pins Subject ID and
  blanks the primary outlets when it isn't published. Preview Primary Only
  never filters Poses or Poses Geometry. These are presentation choices, not
  changes to the association algorithm. A visible spectator can still win.
* Data Format XYConfidence gives `(x,y,confidence)` for **every** joint. Apply
  your own validity threshold. XYArray still compacts points for old graphs.
  Positions within a pose are stable; multi-instance order is not an ID.
* SimCC Peak Scores opts into clamped `min(max(x), max(y))` instead of sigmoid
  scores. This is not universally interchangeable: on RTMPose the same 0.4
  threshold with peak scores retained only 649/878 aerial frames. Leave off
  without model-specific calibration. CIGPose already uses peak scores.
* New input IDs 40–44 are appended. Existing presets and format IDs stay put.

## Replay

`follow_presets.py` makes independent .scp files for comparison. It does not
install them or copy model files. Body variants combine ROI cadence 4, Follow,
COCO-17, smoothing 0.72 and primary-only preview; hand and face variants keep
their own smoothing and native layouts. The single-hand preset does not use
ID selection. The following uses the repository test binary, with an image
list as in [the replay guide](README.md). Use zero-based image IDs, original
1920x1080 frames in order and no frame interpolation. Machine, decoding,
provider and GPU algorithm differences can affect results.

```bash
export ONNX_TEST_POSE_BENCH_ROOT="$HOME/Documents/ossia/score"
P="$ONNX_TEST_POSE_BENCH_ROOT/packages/pose-detector/presets/PoseDetector"
python3 tests/pose-motion/follow_presets.py "$P" /tmp/follow
export ONNX_TEST_POSE_BENCH_LIST=/tmp/aerial.list
export ONNX_TEST_POSE_BENCH_AS_IS=1 ONNX_TEST_POSE_BENCH_SEQUENCE=1
for preset in "$P/multiperson-rtmw-x.scp" /tmp/follow/follow-multiperson-rtmw-x.scp; do
  export ONNX_TEST_POSE_BENCH_PRESET="$preset"
  export ONNX_TEST_POSE_BENCH_OUT="/tmp/$(basename "$preset").json"
  ../../../build-developer/score_addon_onnx_node_tests 'Pose Detector preset replay*'
  python3 tests/pose-motion/follow_score.py aerial "$ONNX_TEST_POSE_BENCH_OUT"
done
```

`follow_marks.json` contains only sparse manual ankle (`stage`, Pexels
5124243) and wrist (`aerial`, 8396794) annotations. Count one-to-one matches
within 60 px, either side, without confidence filtering; misses count against
the denominator. This **does not** test anatomical left/right correctness.
Jumps count >100 px steps among 12 common limb joints between consecutive
primary outputs; primary changes are not ground-truth ID switches.

### Stock → Follow, using the two local files

| Clip / preset | Pose frames | Marked joints | Primary changes | Jumps | Same-ID jumps |
|---|---:|---:|---:|---:|---:|
| Stage / ViTPose | 844→825 | 9→23 /26 | 0→0 | 627→470 | 627→470 |
| Stage / RTMW-X | 844→844 | 23→20 /26 | 0→0 | 341→239 | 341→239 |
| Stage / CIGPose-X | 775→842 | 7→14 /26 | 0→0 | 626→698 | 626→698 |
| Aerial / ViTPose | 836→832 | 13→15 /19 | 37→24 | 881→652 | 437→390 |
| Aerial / RTMW-X | 846→861 | 17→17 /19 | 45→14 | 913→575 | 403→409 |
| Aerial / CIGPose-X | 812→818 | 13→14 /19 | 32→7 | 843→470 | 459→409 |

The local aerial file stops at 878 frames; stage has 846. These compare
**combined settings**, not just ROI. In particular the stage results do not
support replacing every stock preset. RTMW-X loses three ankle matches and
CIGPose-X has more jumps despite fewer immediate spikes (92→60).

### Complete aerial copy and detail checks

On the complete 2,074-frame aerial clip the generated RTMW-X Follow preset
loaded through the repository bench produced 2,030 primary frames (stock
2,010), 53/65 wrist matches (51), 48 primary changes (167) and 1,344 jumps
(2,553). Same-ID jumps **increased** to 832 from 717. The overall improvement
is largely due to following the right subject, not proof that pose inference
itself has become uniformly steadier. There were 20 different IDs versus 19.
Raising only Smoothing Amount to 1 kept 53 wrist matches and 48 primary
changes but gave 838 same-ID jumps; the example remains at 0.72.

On a 321-frame webcam replay, 2D-FAN, Peppa-Pig and MobileFaceNet emitted
240 frames each vs 231, single-hand RTMPose Palm 258 vs 255. These measure
coverage, **not** labeled accuracy. Multi-hand RTMPose Palm (529 records),
RTMPose DEIMv2-S (462) and MediaPipe Full (455) matched the baseline in all
coordinates, IDs, scores and boxes; their existing rolling search is unchanged.
On 120-frame translated face/hand image sequences, with smoothing and hold
disabled, none of the six bounded variants output a pose during the 14-frame
blackout. Tracking trades some localization precision for reduced detector
work: for example, RTMPose Palm's p95 deviation after undoing translation
increased from 4.58 to 5.26 pixels. Use cadence 1 to refresh every frame.
