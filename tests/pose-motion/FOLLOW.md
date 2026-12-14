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

## Motion gates and live preset validation

Open Pose Detector → Tracking, turn on Track IDs, and choose Primary Subject →
Follow. This selects the primary Detection and Geometry, not the order of Poses.
Preview Primary Only affects the drawing. Follow may still prefer a subject
more than twice as large while both are present. TrackID pins an ID instead.

* Follow Grace (ms) > 0 reserves a missing ID before another may replace it.
  Target Loss selects Blank, Hold or Predict. Prediction translates the last
  screen pose by its box-center velocity, capped at 100 ms and 15% per axis.
  It does not extrapolate depth or drive inference, association, preview or
  the temporal estimator. Synthetic primary samples have zero confidence;
  use fixed XYConfidence or XYZConfidence, not confidence-compacted arrays.
  XYZConfidence is normalized screen x/y, model z (root-relative metres for
  RTMW3D), confidence. It is not calibrated camera XYZ. With the joint gate,
  legacy Detection Hold also marks retained coordinates as zero confidence.
* Motion Gate governs **association**, including low-score recovery, OCR and
  stitching. Max Speed is displacement from last observed center in normalized
  box sizes per 1/30 s, scaled by measured elapsed time, not predicted error.
  Mahalanobis uses the track's predicted covariance. Re-ID Overrides Gate
  permits an explicit appearance exception to live association; gallery lookup
  for already retired IDs is separate. Existing presets with a motion gate
  enabled now enforce it on recovery; the default remains None.
* Joint Gate is independent of Track IDs and smoothing. It estimates screen
  motion with component medians, uses previous subject scale, bounded joint
  velocity and available native bone neighbours, then rejects unsupported
  innovations before live and temporal smoothing. For 133 landmarks the first
  17 define the body. Joint Speed is in approximate subject sizes/second.
  It is not a hard cap on coherent motion. Rejection holds depth and paired
  world values and zeros confidence; it cannot validate a depth-only error.
  A sustained displacement may reacquire after 120 ms. Gaps over 250 ms reset
  history. Per-track vectors reuse capacity; the warm 478-point gate test
  counts allocations independently of model inference.
* SimCC Peak Scores uses the weaker horizontal/vertical maximum, divided by
  SimCC Peak Scale **before** clipping. Validate SimCC also penalizes separated
  competing modes, zeroes endpoint/padded image observations, and separates
  detector-crop evidence from joint scores. Detection scores can be carried
  by a tracked crop between detector passes; they are not per-joint certainty.
  These are heuristics, not probabilities. The seven new inlets occupy 45–51,
  with Joint Gate and Validate SimCC off, grace zero and scale 1 by default.

To stage the 10 additional `live-*.scp` variants, repaired BlazePose Good,
and the 3 close-up-only whole-frame labels (no weights are copied):

```sh
P="$HOME/Documents/ossia/score/packages/pose-detector/presets/PoseDetector"
python tests/pose-motion/live_presets.py "$P" /tmp/pose-live
```

Back up the four existing names before copying the staged files. Body Follow
uses MaxSpeed, a joint budget of 9, Predict for 200 ms of grace and zero
Detection Hold. Hand and face use Blank, 120 ms, and a joint budget of 6.
The standalone BlazePose Good uses its original landmark model, a 224 detector,
tracked crops and the single-person joint gate. These are alternatives, not
silent rewrites of saved scores.

### Results on the two performances

Same source lists and arrival traces as above (one timestamp in seconds per
line, **no index**). Use `follow_score.py aerial --threshold 0.25 trace.json`
with the preset's actual Min Confidence; `stage` scores ankles. `matches`
counts coordinates including holds/predictions; `scored_matches` also requires
positive instance and joint scores and the joint cutoff. Prior builds did not
zero confidence during coast. Sparse marks are matched within 60 px without
requiring anatomical left/right. Half-frame steps exceed 960 px horizontally
or 540 px vertically between adjacent primary outputs, summed over 12 limb
joints, including low-confidence coordinates. Blank pairs are not counted.
The rows compare entire configurations, not an isolated effect of the gate.

Aerial, 2,074 frames. Baselines are whole-frame for the first two rows,
stock multi-person for the next three and the original Good for the last.

| model | half steps before → after | primary frames after (positive score) | wrists /65 before → after | above cutoff before → after | primary ID changes before → after |
|---|---:|---:|---:|---:|---:|
| RTMW3D | 367 → 5 | 2013 (1755) | 9 → 50 | 9 → 41 | single → 29 |
| RTMPose WholeBody | 581 → 7 | 2007 (1712) | 3 → 27 | 3 → 16 | single → 35 |
| CIGPose-X | 457 → 12 | 1981 (1743) | 38 → 49 | 36 → 36 | 153 → 27 |
| RTMW-X | 308 → 1 | 1988 (1777) | 51 → 55 | 51 → 45 | 167 → 24 |
| ViTPose | 324 → 12 | 1999 (1757) | 42 → 46 | 39 → 39 | 158 → 35 |
| BlazePose Good | 1 → 0 | 1939 (1764) | 5 → 50 | 5 → 46 | single |

Compared with the stronger stock **YOLOX** RTMW3D baseline (144 extreme steps,
45 matches, 43 above threshold), the new variant loses two thresholded matches.
Stock multi-person RTMPose had 22 above threshold. CIGPose-X within-ID extreme
steps went from 2 to 7 even while the total fell. The same performer is not
necessarily retained after a timeout. Do not infer IDF1 or 3D accuracy from these
counts. Timing is excluded because inference runs shared the GPU.

Stage, 846 frames. Same baselines. RTMPose remains poor on inverted bodies.

| model | >100 px joint steps before → after | ankles /26 before → after | above cutoff after |
|---|---:|---:|---:|
| RTMW3D | 727 → 163 | 12 → 23 | 19 |
| RTMPose WholeBody | 556 → 35 | 0 → 1 | 1 |
| CIGPose-X | 626 → 411 | 7 → 14 | 14 |
| RTMW-X | 341 → 77 | 23 → 25 | 22 |
| ViTPose | 627 → 259 | 9 → 25 | 21 |
| BlazePose Good | 70 → 84 | 0 → 11 | 11 |

On the translated face and hand fixtures, Peppa-Pig and RTMPose Palm Follow
both emitted 104/106 nonblank frames and 0/14 black frames. Their translation-
corrected p95 deviations were 5.61 and 7.38 px. The 321-frame webcam yielded
256 and 242 primary frames. CIGPose-L/M and ViTPose WholeBody variants were
smoke-tested on 60 frames each, not scored over the entire clips.

### Export scale probe

`python tests/pose-motion/simcc_probe.py PACKAGE/landmarks CROPS` uses Python
ONNX Runtime CPU, NumPy and OpenCV. Supply `body/`, `hand/`, `animal/` under
CROPS. On 15 centered aerial crops (400×534), 4 gesture images and one
[dog image](https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg),
median weaker X/Y peaks on real versus black crops were RTMPose WholeBody
0.296/0.113, RTMW3D 0.559/0.254, RTMW-X 3.248/0.622, CIGPose L 0.560/0.195,
M 0.485/0.150, X 0.626/0.202, RTMPose hand 0.707/0.068 and animal 0.981/0.162.
All legacy sigmoid medians on black were >0.5. The hand postprocessed export
has no raw peaks. Only RTMW-X gets scale 3.25 in the generated set; in the
unscaled Follow trial it had 5 extreme aerial steps and 47 scored wrist
matches. This is an empirical operating point for these weights, not a
universal conversion or a reason to change existing face/hand calibration.

## Landmark Priority and the aerial split

Inlet 52 **Landmark Priority** (Tracking / ROI) changes the Track ROI refresh
policy for detector-anchored top-down models. Supported windows are processed
independently, including on discovery frames. Detector corrections are tested
against raw pre-padding width, height, area, displacement and crop overlap.
Consistent corrections adjust position and scale by 25%; a sudden expansion
covering the previous subject does not get to start a competing track. There
is no absolute aspect cutoff. A horizontal pose is valid. Native landmarks
update the next center. A strong partial pose can retain the last crop without
steering it from half a torso. A window must have detector confirmation within
850 ms (1850 ms with at least 65% supported landmarks); these are caps on
**crop reuse**, not permission to publish a frozen skeleton. A high-confidence
regression on textured background can still be wrong. Follow requires 100 ms
of sustained evidence for a larger challenger while the incumbent is present.
Follow Grace remains the separate missing-target policy. Specialized hand and
MediaPipe ROI loops retain their own rules.

Inlet 53 **Bilateral Correction** (Tracking / Gates) uses Joint Gate's existing
per-ID history before temporal and live smoothing. It compares confidence-
weighted predicted displacement plus changes of segment lengths, not screen
left vs right. Require three of four observed points and a decisive improvement
for a swap. Ambiguous crossings are left alone. A collapsed duplicate can be
invalidated without exchanging labels. Native COCO and WholeBody limbs,
BlazePose limbs, AP-10K limb pairs and dlib-68 / WFLW-98 eyes have explicit
layouts. Attached feet, hands, eyelids and corresponding world slots move
with their chains. Unknown layouts and independent hand fingers aren't
assumed symmetric. This is continuity, not proof of anatomical handedness:
an initial mislabel can persist. Both inputs default off.

Generate only the additional variants; keep the older Follow presets:

```sh
python tests/pose-motion/live_presets.py "$P" /tmp/pose-priority --priority
```

Use the replay procedure above starting at frame 0, the exact 1920x1080
clip 8396794 and a single timestamp in seconds per line (`frame*1001/30000`).
For the short fixture only the first 197 frames are required. Do not reset
tracking at the start of the split. No source images or weights are included.

```sh
python tests/pose-motion/split_score.py priority-multiperson-rtmw-x.b.json --threshold .25 --guard-rtmw-x
```

The 26-frame guard measures primary output, positive-score frames, original
ID retention, wrong-target duration (pelvis >120 px from the marked trajectory),
box area discontinuities (>2.5x), simultaneous knee/ankle reversals and large
projected bone length changes. These last three are indicators, not ground
truth. 14 manual marks cover the supporting wrist, both ankles and pelvis;
60 px tolerance, one-to-one matching for ankles. Scored matches also require
positive pose score and the preset joint threshold. Use `--threshold .4` for
ViTPose/CIGPose, `.15` for RTMPose, `.25` for RTMW-X and RTMW3D. The clip was
used during development, not held out. No frame numbers or annotations are
used by the C++ code.

| Split frames 171–196 | Supporting wrist /14 before → after | Ankles /28 before → after | Scored wrist, ankles after | Fresh frames after |
|---|---:|---:|---:|---:|
| RTMW-X | 5 → 14 | 11 → 28 | 11, 26 | 26 |
| RTMW3D | 5 → 14 | 7 → 28 | 12, 24 | 26 |
| ViTPose | 8 → 12 | 18 → 27 | 9, 24 | 26 |
| CIGPose-X | 5 → 8 | 10 → 25 | 4, 20 | 26 |
| RTMPose | 0 → 4 | 3 → 23 | 4, 17 | 26 |
| BlazePose Good | 7 → 9 | 25 → 26 | 9, 23 | 26 |

All five multi-person rows kept the frame-171 ID throughout. RTMW-X went from
12 to zero far-pelvis frames, three to zero area jumps and eight to one bone
jumps. No simultaneous knee/ankle reversals were flagged in its corrected
output. Full replays of the generated RTMW-X and RTMW3D files exactly matched
the records from the corresponding harness overrides.

| Full aerial (2074 frames) | Primary ID changes | >100 px steps | Half-frame steps | Scored wrists /65 |
|---|---:|---:|---:|---:|
| RTMW-X | 24 → 7 | 628 → 329 | 1 → 1 | 45 → 55 |
| RTMW3D | 29 → 6 | 742 → 405 | 5 → 1 | 41 → 51 |
| ViTPose | 35 → 9 | 1198 → 532 | 12 → 0 | 39 → 48 |
| CIGPose-X | 27 → 9 | 1078 → 606 | 12 → 0 | 36 → 48 |
| RTMPose | 35 → 10 | 951 → 520 | 7 → 17 | 16 → 23 |
| BlazePose Good | single | 501 → 450 | 0 → 0 | 46 → 48 |

All 17 residual RTMPose extremes coincide with ID changes; 14 pass both
thresholds. Extending grace to 850 ms reduced these to 13 but lost 77
positive-score frames for no additional wrist matches, so retain 200 ms.
CIGPose-X uses cadence 5 instead of 4: 48 vs 38 scored wrists, 9 vs 8 primary
changes. Distinct IDs are not labeled identity ground truth.

| Blue stage (846 frames) | >100 px steps | Ankles /26 | Scored ankles /26 |
|---|---:|---:|---:|
| RTMW-X | 77 → 16 | 25 → 26 | 22 → 24 |
| RTMW3D | 163 → 111 | 23 → 25 | 19 → 18 |
| ViTPose | 259 → 278 | 25 → 21 | 21 → 18 |
| CIGPose-X | 411 → 494 | 14 → 15 | 14 → 14 |
| RTMPose | 35 → 44 | 1 → 1 | 1 → 1 |
| BlazePose Good | 84 → 59 | 11 → 13 | 11 → 13 |

Prefer the previous ViTPose for this stage clip. CIGPose-L/M and ViTPose
WholeBody were exercised on the first 225 aerial frames only. With no
Detection Hold, Peppa-Pig and multi-hand RTMPose Palm each produced 104/106
nonblack outputs, no primary outputs on 14 black frames, and p95 translation-
corrected deviations of 5.45 and 7.38 px. Single-hand Palm with Track ROI
produced 106/106, 0/14 and 11.13 px. These are synthetic translation checks,
not facial or finger accuracy on the aerial clip. The animal layout has
synthetic tests only. Timings from concurrent GPU runs are not comparable.
