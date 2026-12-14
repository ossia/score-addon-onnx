# Pose Detector performance profiles

These are additional `.scp` files, not a change to the node or the old presets. They require the Lock and landmark prediction builds, plus the installed weights. Stage them **outside** the package. All 69 input values (63 at the original benchmark, plus the six [inference and preprocessing controls](INFERENCE.md)) are explicit so switching profiles on an existing node also clears stale models, output modes, prediction and lock settings. The generator can load them successively into one real score process, save each preset back to JSON and verify each control.

## Which outlet?

| Profile | Purpose and controls | Use |
|---|---|---|
| Live Fast | Lighter landmark model, amount 0.25, no dots. | Geometry |
| Live Balanced | Ordinary camera control, amount 0.55. Body uses ViTPose Lock, face uses tracked Peppa-Pig, hand uses MediaPipe Full. | Geometry |
| Live Accurate | Detail-oriented alternatives, amount 0.65. Body uses RTMW-X Lock, face uses FaceMesh v2, hand uses RTMPose Palm. | Geometry |
| Fast Motion | Amount 0.2, joint speed 11, short live gap filling, prediction preview. Angular for body and hands, Subject for face. | **Prediction Geometry + Prediction Status** for gap filling; Geometry for live filtered measurements |
| Stable Control | Balanced model with amount 3; an additional 50 ms screen-space half-life, not a fixed delay. | Geometry |
| High FPS Low Latency | No One Euro, no lookahead, no dots, no detection hold. Prefer for timing-sensitive triggers. | Geometry |
| High FPS Accurate | Same model as Low Latency, KalmanRTS, up to 25 ms lookahead and bracketed reconstruction. | **Temporal Geometry + Temporal Status**; inspect Temporal Age |
| Multi Person / Multi Face / Two Hands | Up to 8 / 4 / 2 subjects respectively, all visible, no primary lock. | **Poses Geometry**, `Flattened` records `[ID, class, box x,y,w,h, (x,y,z,confidence) × K]` |
| World 3D | BlazePose 33 or MediaPipe Full 21. No metric face equivalent. | Geometry: **WorldXYZConfidence**, four values per joint in model-relative metres plus confidence, no fallback to pixels |

Ordinary Geometry is fixed XY + confidence per joint on these 2D profiles. Prediction and Temporal use the **native** layout, possibly more joints than the displayed remap, and may include more than the selected track. Match track IDs and use the corresponding status, not zero coordinates, to determine availability. See [prediction](PREDICTION.md) and [time budget](TEMPORAL.md). No preset changes camera FPS. The high-rate profiles prioritize a short compute budget for **one** subject, not the foreground identity guarantees of [Target Lock](TARGET_LOCK.md). At 30 Hz the 25 ms budget contains no future frame. At exactly 120 Hz it can contain three. Live timing uses measured monotonic arrivals, not source PTS. The names describe tasks, **not** a ranking on all footage. Retune the 0.25 minimum span on the body Lock profiles for distant performers.

## Reproduction

```sh
B="$HOME/ossia/score/build-developer"
ROOT="$HOME/Documents/ossia/score"
P="$ROOT/packages/pose-detector/presets/PoseDetector"
W=$(mktemp -d)
ninja -C "$B" score_addon_onnx_node_tests score_addon_onnx_models
python tests/pose-motion/performance_presets.py "$P" "$W/new" --score "$B/ossia-score"
# Inspect and copy just the new files if desired, without overwriting old presets:
cp -n "$W/new"/*.scp "$P/"
# Prepare the input lists below in $W first. Run each experiment serially.
fps() { python tests/pose-motion/performance_fps.py "$B/score_addon_onnx_node_tests" "$ROOT" "$1" "$W" "$W/results" --mode "$2"; }
fps "$P" catalog
fps "$W/new" webcam
fps "$W/new" 120hz
fps "$W/new" sweep
```

`body.list`, `face.list`, `hand.list`, `animal.list` and `camera.list` contain `id /absolute/image.jpg` per line (paths without whitespace). Matching `.pts` files contain **simulated replay arrival seconds**, one per image. `120.pts` contains `i/120` for the same number of frames. Short runs only: RGBA cache capped at 2 GiB. Use changed images rather than repeating stills to exercise tracking; the animal workload here is static and only a smoke benchmark. The scripts are Python 3.10+, standard library only. `catalog` walks every `.scp` supplied; `--prefix` limits it. Both `sweep` and `120hz` select the generated performance profiles only.

The timing mode uses score's developer test target, inline model worker, actual C++ node, normal output generation and preview drawing. Cache the decoded RGBA frames before timing. Count all `onFreshFrame()` time including detector, landmark inference, optional Re-ID, tracking, geometry and rendering. Exclude decoding, input upload by the host, scheduling, window presentation, JSON recording and first 16 frames per pass (cold starts are still in raw `frame_ms`). **This is serial warm node throughput, not camera FPS, UI frame rate, motion-to-sound latency or release performance.** FPS = 1000 / arithmetic mean milliseconds. p95 = nearest rank. `within_120` counts frames taking ≤8.333 ms, not sustained 120 Hz. `scored` counts positive primary scores, not necessarily fresh observations or the right identity. `predicted_out` and `temporal_out` count nonempty outlets, not inferred missing joints. An absent target can make a pipeline artificially fast. Compare within a workload and examine coverage and track count.

The feature sweep resets the tracker for every pass and reuses the same loaded model and images. Discard 16 samples from **each** pass. Run forward, reverse and half-rotated order. `min_run_fps` and `max_run_fps` expose run variation; small deltas can be noise. ViTPose measures changes in tracking strategy on the aerial segment. Motion gates, ROI, selection and redetection can change the number and type of actual inferences. The three high-rate model sweeps use the same temporal schedule and compare filtering, gates, prediction and reconstruction without changing the model. These are feature toggles in the current build, not a historical binary comparison.

## Measured feature costs (developer Debug node, RTX 5090 Laptop, Core Ultra 9 275HX)

Short test windows, not whole-film scores. Aerial 8396794 full source, 1920×1080 frames 864–959, scoring 880–959. Face and hand: 960×576 translated fixtures 0–95. Animal: dog.jpg, 1546×1213, repeated. Catalog clock = 30000/1001 Hz. Webcam: Takes/webcam.mkv 1080p frames 100–195, scoring 116–195 at 20 Hz. 120 Hz results use the same catalog images at **simulated** 120 Hz, not 120 fps physical footage. All run on the same current node, not historic binaries. Coverage is positive primary scores; held and tracked data may contribute, and performer identity is not checked by these counters. The ViTPose graph logs a failed batch-shape probe before its single-crop fallback. This is not a failed replay.

### ViTPose, 3 × 80 timed frames per mode

| Control combination | mean ms | p95 ms | FPS | positive /240 | mean tracks |
|---|---:|---:|---:|---:|---:|
| Detect each frame | 8.294 | 9.931 | 120.6 | 168 | 1.10 |
| ROI | 4.664 | 9.655 | 214.4 | 213 | 1.32 |
| ROI + motion and joint gates + bilateral | 4.576 | 9.416 | 218.5 | 213 | 1.32 |
| Add Landmark Priority | 4.963 | 9.743 | 201.5 | 225 | 1.43 |
| Lock without local recovery | 5.441 | 9.943 | 183.8 | 218 | 1.63 |
| Lock with local recovery | 6.590 | 16.023 | 151.7 | 240 | 1.73 |
| Lock + Angular | 6.461 | 15.460 | 154.8 | 240 | 1.73 |
| Lock + Angular + preview | 6.466 | 15.514 | 154.7 | 240 | 1.73 |

ROI saved 3.63 ms on average. Lock with local recovery attempted 39 extra local passes over the 240 measured frames, and cost 1.15 ms/frame more than Lock without local recovery (including the extra subjects processed). The Angular runs had 38 local passes; their small negative time difference is not evidence that prediction speeds up inference. High mean throughput can hide detector-refresh spikes.

### High-rate feature sweeps, mean ms, 3 × 80 timed frames per mode

| Model | gates + One Euro | stable (amount 3) | add predictor to gated | predictor + RTS |
|---|---:|---:|---:|---:|
| BlazePose 224, Angular | 2.861 | 2.819 | 2.894 | 2.935 |
| FaceMesh v2, Subject | 2.060 | 2.150 | 2.093 | 2.430 |
| MediaPipe hand, Angular | 1.658 | 1.690 | 1.677 | 1.676 |

These columns share positive-score counts within each row: 240, 198 and 198 respectively. The face has 478 joints and the largest measured extra cost. Live prediction differences alone are small versus run variation. The delayed path also has **25 ms of intentional sample age** in these 120 Hz tests, not included in its processing time. Unfiltered controls may produce different ROI histories: e.g. BlazePose with smoothing and gates both off scored only 174/240. Toggling everything off is not a pure measurement of the filter code.


### Profile selection and caveats

On the 80-frame aerial excerpt, Live Fast switched from YOLO26-n (41 positive frames) to BlazePose Full 224 (76), and Multi Person from YOLO26-s (70) to RTMO (80). On webcam, Live Fast dropped from 78 to 70 while RTMO improved from 72 to 77. Use Balanced or Accurate for identity continuity. Disabling smoothing in body High FPS Low Latency scored 53/80 at the catalog cadence, 75/80 on webcam and 80/80 at simulated 120 Hz. Amount 0.1 scored 78/79/74 respectively, so keep the unsmoothed profile for its intended high rate. Dense FaceMesh v2 scored 51/80 on webcam, even with an alternate tracked setup, versus 80/80 for Peppa-Pig. These counts alone are not landmark accuracy. No existing profile was overwritten. The original RTMPose COCO and Whole-frame FaceMesh presets had **no positive primary score on either excerpt**; do not use their timings as successful pose FPS.
