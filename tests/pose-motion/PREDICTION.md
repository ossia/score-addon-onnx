# Landmark prediction and gap reconstruction

**Prediction → Joint Loss** defaults to Off. Connect **Prediction Geometry** for the live result, **Prediction Status** for evidence, and optionally enable **Preview Prediction** (amber dashed estimates, dotted holds, fade with age). This overlay uses native joints even when the regular skeleton is remapped. Prediction does not change Detection, Geometry, Poses, One Euro, crop feedback, association, or Follow. It cannot fix ID switches or loss of the entire subject. Only fresh subjects are emitted. Use Track IDs for multiple performers. In single mode ID −1 assumes one continuous performer.

Appended inlets 54–60: mode, threshold (0 inherits Min Confidence), horizon (100 ms), velocity half-life (100 ms), regression history (80 ms, at most 32 observations), recovery (35 ms), preview. 0 ms recovery passes returning measurements through immediately. A positive setting blends out a bounded position correction after a gap, without training on synthetic positions. The horizon is elapsed arrival time, not a frame count. At 29.97 fps three frames take 100.1 ms; use 101 ms or more for three frames. Non-increasing time, >250 ms frame discontinuities, layout/model changes and track replacement invalidate state. No input PTS required.

* Prediction Geometry: repeated `[id, screen_count, world_count, ...]` with native screen then world `[x,y,z,post_gate_confidence]`. Unavailable coordinates are zero. Confidence is **not** promoted for estimates. Screen Z has model-specific units, world XYZ is metric. A filled slot may still have zero measurement confidence.
* Prediction Status: same headers with `[status, support]` per point. Support is an age-based control weight, not a calibrated probability. 0 missing, 1 observed (possibly recovering), 2 predicted, 3 reconstructed, 4 held. Never interpret an expired zero as a position.
* With Joint Loss enabled, **Smoothing → Temporal Estimator** and **Lookahead (ms)** also allow **Temporal Geometry** to fill a missing target with evidence on both sides. **Temporal Status** repeats the headers with one status per point. Requires a bracket in the nine-frame history, within horizon on either side. No extrapolation on this delayed outlet. Linear and bounded Hermite pass observed targets through; KalmanRTS and RobustPolynomial smooth them. Off preserves the old missing-target contract. See [TEMPORAL.md](TEMPORAL.md) for clock and lag details.

Live methods: Hold; Subject (median common displacement); Velocity (last two accepted observations); Damped (integrated exponential decay); AlphaBeta; Regression (time/confidence-weighted line with a Huber pass); Kalman (constant-velocity estimate with damped extrapolation); Articulated (neighbour-relative Kalman); Angular (soft axis-angle rotation around the supported neighbour); IMM (interacting stationary, velocity, damped and acceleration-input models). Unknown topology uses subject-relative motion in the articulated modes. Angular is not rigid inverse kinematics. No extra inference. The predictor sees post-gate, pre-smoothing observations. Joint Gate remains responsible for rejecting confident outliers. The prediction threshold does not retune that gate.

## Paired comparison

Nine Priority body presets × stage 5124243 (846 frames, 25 Hz) and aerial 8396794 (2074 frames, 30000/1001 Hz), MediaPipe hands and FaceMesh v2 on the 321-frame webcam take at 20 Hz, and translated Peppa-Pig / RTMPose hand fixtures (120 frames each at 30 Hz). Synthetic 30/60/120 Hz: seeded rest, translation, turns, stops and rotation with noise. No 120 Hz real-camera accuracy claim.

29,112 overlapping trials (not independent replicates), 157,808 hidden samples per method. One wrist, ankle, fingertip or facial feature at a time. Require the three preceding observations, masked interval and first return to meet max(0.4, preset threshold). Replace XYZ and score, retain surrounding measurements. No crossing identity or pose breaks. Use 12 warmup and five post-gap frames. Gaps 1/2/3/5/10/15 frames. Stress horizon 500 ms, recovery 35 ms; report actual coverage, not zeros for missing output. The real-video reference here is the original detector trajectory, **not anatomical truth**. Report Euclidean error in pixels (world rows `.mm` in mm). Entry velocity error is the error of the first velocity vector; return step error compares the reacquisition displacement vector against reference. Bone error uses reference neighbour positions. Delayed results are aligned to target time; up to three future samples within 50 ms. On the 25/29.97 Hz clips this is one frame, so only the final missing sample can be bracketed. `common_mean` uses the intersection of all fourteen masks. Weight means by covered or common_count, not rows.

Mean errors for gaps 1–3. Body: 13,129 available to live methods; common: 6,709. Synthetic 120 Hz: 5,670 samples, 25 ms delayed budget. Timing: standalone p95 in µs for one 133-point screen stream, 100 warmup + 500 measured frames, not inference, UI or end-to-end latency.

|Method|Body|Body common|120 Hz synthetic|p95 µs|
|---|---:|---:|---:|---:|
|Hold|19.70|22.75|12.06|0.95|
|Subject|18.82|21.31|14.92|2.81|
|Velocity|19.83|23.50|12.62|0.90|
|Damped|17.86|20.81|12.15|0.90|
|AlphaBeta|18.22|21.31|6.44|0.92|
|Regression|17.90|21.13|6.09|7.76|
|Kalman|16.66|19.38|6.14|2.40|
|Articulated|14.95|16.76|8.70|4.01|
|Angular|13.45|15.01|9.42|3.96|
|IMM|16.43|19.24|5.90|18.59|
|KalmanRTS|—|7.95|2.43|10.01|
|RobustPolynomial|—|7.98|2.88|24.88|
|Linear|—|7.86|3.07|2.57|
|Hermite|—|7.84|4.87|2.78|

Webcam fingertips: Angular 4.20 vs Hold 32.05 px (2,745 targets), world 6.57 vs 11.18 mm. Webcam face: Subject 3.56 vs Hold 8.72 px (875 targets). BlazePose world: Angular 63.35 vs Hold 112.15 mm. These tests leave a neighbouring joint visible when possible; real occlusions can hide whole chains.

**Natural losses**: separate primary-only test at 100 ms horizon on contiguous fresh segments. Existing manual labels, 60 px tolerance, best left/right permutation. Across nine presets, 409 observed aerial wrist hits out of 585; including estimates, Subject 436, Hold 435, Angular 429. Stage ankles: 125 observed out of 234, Hold and Angular both 140 including estimates. On the split, RTMW-X Angular had 13/14 wrist and 26/28 ankle hits, versus 13/14 and 28/28 for Hold. The legacy smoothed output retained 14/14 and 28/28 on both RTMW-X and RTMW3D, ID unchanged for 26 frames. Do not replace existing mappings indiscriminately. ViTPose GPU replays varied even with prediction off; matched CPU runs through frame 196 gave identical legacy records on and off for both ViTPose variants.

## Reproduction

From the addon root, with score's developer build and the same input frame lists as [FOLLOW.md](FOLLOW.md):

```sh
B=../../../build-developer
ninja -C "$B" score_addon_onnx_node_tests score_addon_onnx_models
QT_QPA_PLATFORM=offscreen "$B/score_addon_onnx_node_tests" '[pose][prediction]'
c++ -std=c++23 -O3 -I. tests/pose-motion/prediction_bench.cpp -o /tmp/prediction_bench
/tmp/prediction_bench > speed.csv
# Each trace: set model to the preset stem and clip to a (stage), b (aerial),
# camera, hand or face. List is zero-based id and path; pts is seconds per line.
export ONNX_TEST_POSE_BENCH_ROOT="$HOME/Documents/ossia/score"
P="$ONNX_TEST_POSE_BENCH_ROOT/packages/pose-detector/presets/PoseDetector"
mkdir -p traces
QT_QPA_PLATFORM=offscreen ONNX_TEST_POSE_BENCH_SEQUENCE=1 ONNX_TEST_POSE_BENCH_AS_IS=1 \
 ONNX_TEST_POSE_BENCH_SET='54=1;55=0.000001;56=0;59=0' \
 ONNX_TEST_POSE_BENCH_PRESET="$P/$model.scp" ONNX_TEST_POSE_BENCH_LIST="$clip.list" \
 ONNX_TEST_POSE_BENCH_PTS="$clip.pts" ONNX_TEST_POSE_BENCH_OUT="traces/$model.$clip.json" \
 "$B/score_addon_onnx_node_tests" 'Pose Detector preset replay*'
# Python + NumPy. Omit trace arguments for synthetic only.
python tests/pose-motion/prediction_matrix.py /tmp/prediction_bench "$P" traces/*.json
```

The zero-horizon export provides raw observations for all methods, not prefilled data. `gaps.csv` includes coverage, matched errors, p95, entry and return metrics; `labels.csv` separates observed and total hits; `legacy.csv` uses the original smoothed output, not the predictor. Replays use a simulated uniform clock at source rate; score timestamps live input arrivals before inference.
