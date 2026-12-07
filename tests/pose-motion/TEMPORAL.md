# Short-lookahead landmark output

`Smoothing` was already One Euro. Its 0–1 response and default 0.5 are unchanged. Under **Smoothing → Temporal Estimator** select `RobustPolynomial` or `KalmanRTS`, set **Lookahead (ms)**, and connect **Temporal Geometry**. Default: `Off`, nothing buffered. The new outlet is independent of the legacy smoothing toggle; Smoothing Amount tunes both. Start at **8.4 ms / 0.5** with 120 distinct inputs/s, or use the live outlet for tap triggering. A 17 ms setting is useful for continuous controllers where jitter matters more than gesture timing. Not a universal accuracy improvement.

**Extra smoothing (Amount 1–5).** The live screen joints get a presentation-only low-pass after the original One Euro, with 25 ms extra half-life per unit above 1 (50 ms at 3; 100 ms at 5). Uses measured arrival intervals. Crop feedback and association never use the extra-filtered landmarks. The metric 3D One Euro reduces both cutoff and velocity gain above 1; the short-history estimators separately regularize their motion estimates, without changing the lookahead budget. Use 3–5 for steady continuous controls, not timing-sensitive taps. On the 120 fps Beauty face replay, live p95 second difference fell from 0.316 at 1 to 0.061 at 3 and 0.037 px/frame² at 5 (same 112,808 joint triplets); this measures smoothness, not accuracy. The Silent signing replay retained identical frames, IDs, boxes and scores across 1, 3 and 5.

**Time contract.** Treat every changed, non-null camera texture as a fresh frame; timestamp its arrival at the node with a monotonic clock before inference. There is no timestamp inlet, camera metadata requirement or assumed frame rate. Unchanged textures do not advance the history. This measures processing arrivals, not sensor exposure times. **Frame Interval (ms)** is the measured processed-input interval; **Temporal Time (s)** identifies the target in the same timebase; **Temporal Age (ms)** is input time minus target time, **not** camera-to-display latency. Only active estimators report timing. Lookahead is a maximum: use the oldest real frame inside the budget, bounded by nine observations. At exactly 120 Hz, 8.3 ms is *less* than one interval; use 8.4 ms or allow margin for jitter. On a 50 ms input cadence a 17 ms budget gives zero future observations. Startup and stalls do not block; target times may repeat or skip. Reset on a gap over 250 ms, non-increasing arrival time, or mode/size/workflow/model change.

**Wire format.** Per target frame concatenate `[track_id, Nscreen, Nworld, screen joint records…, world joint records…]` for each freshly observed person/face/hand. Each joint is `[x,y,z,confidence]`, ordered in the **native** model skeleton. Screen XY are normalized, screen Z model-specific, world XYZ in the model's pelvis-relative metres. Headers and all records are floats; fixed joint slots within each record. Invalid target measurement → `[0,0,0,0]`. No fresh poses → empty vector. No box, remap, mesh, fabricated joint confidence or coasted detection is mixed into this stream. Single-instance `-1` means one assumed performer; use Track IDs for multiple subjects. Do not overlay delayed landmarks on a current image without buffering the image to the matching timestamp.

**Algorithms.** Raw joints are copied after association and before tracking or single-person smoothing overwrites their coordinates. ID continuity, matching joint layout and consecutive pose observations delimit each fit. RTS runs a finite-window constant-velocity forward Kalman pass with continuous acceleration noise and a backward mean pass to the target. Polynomial fits position against **actual sample time**, up to quadratic (linear below five samples); temporal and confidence weights, then one Huber reweighting pass. Scores are heuristic weights, not calibrated variances. Buffers retain high-water capacities; unit tests check zero warm allocations for both methods on a 478-landmark face. At 33 joints, 120 Hz and a 17 ms budget the standalone benchmark measured single-digit to low double-digit **microseconds** p95 for the estimator, not the model.

## Comparisons (Smoothing Amount 0.5)

1. **Exact synthetic ground truth.** Seeded 40-second motion: static, wrist reversals, 60 ms-wide triangular taps, Gaussian measurement noise and periodic weak spikes, arrival jitter and dropped frames. Error in thousandths of normalized frame width, lower is better. Each column compares the same emitted target times. One Euro uses the node's frame-unit update and body confidence handling. The benchmark also reports a seconds-based One Euro anchored at 30 Hz, and error against the *live* gesture. No SmoothNet or extra inference.

   | Nominal 120 Hz, budget | Raw | Legacy 1€ | Timed 1€ | Mean3 | Median3 | RTS | Polynomial |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | 0 ms | 13.05 | **6.79** | 8.76 | 10.98 | 10.07 | 9.61 | 7.34 |
   | 8.4 ms | 13.22 | 6.84 | 8.84 | 9.57 | 8.54 | 8.02 | **6.29** |
   | 17 ms | 12.25 | 6.83 | 8.78 | 7.86 | 6.49 | 6.14 | **5.59** |
   | 25 ms | 12.11 | 6.83 | 8.79 | 7.75 | 6.51 | 6.89 | **5.52** |

   At 17 ms, RTS had lower *rest* RMSE than polynomial (3.59 vs 3.89), but larger median tap peak error (29.90 vs 25.10; legacy 8.60). Do not mistake lower aggregate error for more faithful trigger peaks. Budget changes can select different targets. The executable also runs at 30/60 Hz and accepts a measured camera interval trace.

2. **Trained ViTPose + labeled image motion.** Translated COCO annotation 478453 (image 257624), JPEG and sensor noise, 360 rendered frames with jitter/drop timing at nominal 120 Hz. Does not measure articulation or motion blur of a real 120 fps performer. RMSE on visible labeled joints, pixels at 640×360. Comparisons only include observed target records, not interpolated misses.

   | Budget | Matched joint observations | Legacy @target | RTS @target | Poly @target | Poly vs current position |
   |---|---:|---:|---:|---:|---:|
   | 0 | 5,012 | 4.50 | 4.41 | 4.24 | 4.24 |
   | 8.4 ms | 4,998 | 4.51 | 4.32 | 4.24 | 4.81 |
   | 17 ms | 4,984 | 4.51 | 4.27 | 4.24 | 6.93 |
   | 25 ms | 4,970 | 4.51 | 4.29 | 4.26 | 9.08 |

3. **Real 120 fps footage.** First 240 frames each of [UVG Beauty and Jockey, Sony F65](https://ultravideo.fi/dataset.html), decoded in order at 960×540, no interpolation. Raw HEVC elementary streams have no per-image capture timestamps: use the publisher's 120 Hz timeline here, **not** the demuxer's guessed rate. At 17 ms the median target age was 16.67 ms. P95 magnitude of consecutive three-frame second differences at matched target times, confidence ≥0.4 in both series (px/frame²):

   | Clip / preset | Matched triplets | Legacy | RTS | Poly |
   |---|---:|---:|---:|---:|
   | Beauty / FaceMesh v2 | 112,808 | 1.25 | 0.39 | 0.35 |
   | Jockey / ViTPose | 3,724 | 3.28 | 0.94 | 0.71 |

   A motion smoothness proxy, **not** anatomical accuracy. UVG media not redistributed (authors' CC BY-NC terms).

4. **Real clock and non-regression.** Captured only 120 packet timestamps, not images, from the local integrated camera at a requested 640×480 MJPEG 30 Hz: delivered **19.97 fps**, median interval **51.80 ms**, p95 **52.06 ms**. On the existing webcam take, BlazePose's legacy 2D/world records matched the saved baseline exactly; ViTPose retained 306/321 pose frames, one ID, 38 >100 px steps (15 above confidence threshold). Across CUDA ViTPose runs the largest coordinate difference was ~1.04 px; paired first-60-frame CPU runs with estimator disabled/enabled were bit-identical. FaceMesh Foreman and DEIMv2-S Silent legacy records also matched the saved reference exactly (including 71 two-hand frames, three excess-hand frames).

## Reproduction

```sh
B=../../../build-developer
ninja -C "$B" score_addon_onnx_node_tests score_addon_onnx_models
"$B/score_addon_onnx_node_tests" '[pose]~[model]~[.bench]'
c++ -I. -O3 -std=c++23 tests/pose-motion/temporal_bench.cpp -o /tmp/temporal_bench
/tmp/temporal_bench > /tmp/temporal.csv
# Optionally pass a local camera packet timestamp trace:
ffprobe -v error -f v4l2 -input_format mjpeg -framerate 30 -video_size 640x480 \
  -read_intervals '%+#120' -show_entries packet=pts_time -of csv=p=0 /dev/video0 > /tmp/camera.pts
/tmp/temporal_bench /tmp/camera.pts

# Generate rendered frames and reference joints (Pillow + NumPy).
D=/tmp/coco-motion
python tests/pose-motion/temporal_coco.py make "$D" "$COCO_ANNOTATIONS" "$COCO_IMAGE_257624" 478453
export ONNX_TEST_POSE_BENCH_ROOT="$HOME/Documents/ossia/score"
export ONNX_TEST_POSE_BENCH_PRESET="$ONNX_TEST_POSE_BENCH_ROOT/packages/pose-detector/presets/PoseDetector/multiperson-vitpose.scp"
export ONNX_TEST_POSE_BENCH_AS_IS=1 ONNX_TEST_POSE_BENCH_SEQUENCE=1
export ONNX_TEST_POSE_BENCH_LIST="$D/list.txt" ONNX_TEST_POSE_BENCH_PTS="$D/pts"
for m in 1 2; do for lag in 0 8.4 17 25; do
  ONNX_TEST_POSE_BENCH_SET="38=$m;39=$lag" ONNX_TEST_POSE_BENCH_OUT="$D/k$m-$lag.json" \
    "$B/score_addon_onnx_node_tests" '[.bench][pose]'
done; done
python tests/pose-motion/temporal_coco.py score "$D" "$D"/k*.json
```

For UVG download the 8-bit HEVC version, `ffmpeg -i input.hevc -vf scale=960:540 -fps_mode passthrough -frames:v 240 -q:v 2 %05d.jpg`, prepare a zero-based `index path` list and one timestamp `index / 120` per line. Replay with the same environment and the preset above (Beauty: `lm-facemeshv2`), then `python tests/pose-motion/temporal_motion.py replay.json 960 540 120`. Only the offline test harness simulates arrivals from a trace; it is not a node input. For deterministic offline tests on ordinary containerized video use individual decoded `best_effort_timestamp_time` values from ffprobe instead.
