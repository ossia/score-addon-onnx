# Crowd and ensemble trials

For patching, see [Choosing a Pose Detector preset](../../docs/PoseDetector-presets.md). These are local diagnostic tests of tracking published by the node, not a leaderboard submission. No third-party video, annotations or network weights are vendored.

## Clips and sources

Use the unannotated videos as input. The annotation overlay is only for comparison. Each example has the first 136 frames decoded; 1–16 warm up the tracker and **17–136 inclusive** are scored. Full clips are available for manual testing. These are different subjects and settings from the aerial and webcam tuning videos.

| Sequence | Input | Why try it |
|---|---|---|
| [DanceTrack 0004](https://huggingface.co/datasets/Voxel51/DanceTrack/resolve/main/data/dancetrack0004.mp4) | 1920×1080, 25 Hz | About four dancers. Pause on frame 80: one subject can generate overlapping tracks, hence duplicate voices. |
| [DanceTrack 0008](https://huggingface.co/datasets/Voxel51/DanceTrack/resolve/main/data/dancetrack0008.mp4) | 1920×1080, 25 Hz | Six to eight labelled dancers. Compare continuous coverage against ID stability. |
| [DanceTrack 0012](https://huggingface.co/datasets/Voxel51/DanceTrack/resolve/main/data/dancetrack0012.mp4) | 1920×1080, 25 Hz | Ten to twelve dancers. Tests saturation of eight slots. |
| [MOT17-02](https://motchallenge.net/sequenceVideos/MOT17-02-FRCNN-raw.webm) | 960×540, 30 Hz | People walking around a square; small distant subjects. |
| [MOT17-04](https://motchallenge.net/sequenceVideos/MOT17-04-FRCNN-raw.webm) | 960×540, 30 Hz | Elevated street at night. More people than slots. |
| [MOT17-05](https://motchallenge.net/sequenceVideos/MOT17-05-FRCNN-raw.webm) | 640×480, 14 Hz | Low resolution, moving platform, partial subjects at borders. |
| [MOT17-09](https://motchallenge.net/sequenceVideos/MOT17-09-FRCNN-raw.webm) | 960×540, 30 Hz | Low-angle pedestrian street; modest occupancy. |
| [MOT17-11](https://motchallenge.net/sequenceVideos/MOT17-11-FRCNN-raw.webm) | 960×540, 30 Hz | Shopping mall, forward camera motion. Camera motion also moves the crowd centroid. |
| [MOT20-01](https://motchallenge.net/sequenceVideos/MOT20-01-raw.webm) and [MOT20-02](https://motchallenge.net/sequenceVideos/MOT20-02-raw.webm) | 960×540, 25 Hz | Dense railway station; compare saturation and missed visitors. |

MOTChallenge: [MOT17](https://motchallenge.net/data/MOT17/), [MOT20](https://motchallenge.net/data/MOT20/), [MOT17 labels](https://motchallenge.net/data/MOT17Labels.zip), [MOT20 labels](https://motchallenge.net/data/MOT20Labels.zip). See the sequence credits on the dataset pages. **CC BY-NC-SA 3.0**, non-commercial use only; [license](https://creativecommons.org/licenses/by-nc-sa/3.0/). `FRCNN` selects a sequence variant, not an input detector. These are their raw WebM previews, generally downscaled, not the original training JPEGs. Frame counts matched `seqinfo.ini`.

DanceTrack: Peize Sun et al., [DanceTrack: Multi-Object Tracking in Uniform Appearance and Diverse Motion](https://github.com/DanceTrack/DanceTrack), CVPR 2022, via [Voxel51/DanceTrack](https://huggingface.co/datasets/Voxel51/DanceTrack) (dataset card: CC BY 4.0). `samples.json` associates sample IDs with video names; `frames.json` provides one-based frame numbers, detection indices and normalized XYWH boxes. Check underlying footage rights separately before public use. Neither set is being offered as show content.

## Method and limitations

- `score_addon_onnx_node_tests` from `build-developer`, CUDA default, one model run at a time. Measured `onFreshFrame` after 16 warmup frames including tracking and preview, excluding decode, host scheduling, display and JSON. One short pass per pair: throughput is approximate and **not** a sustained camera rate. Recorded arrivals were simulated at the stated clip rate, not slept or supplied via a node PTS inlet.
- Person rows only (`mark=1`, class 1); include partially hidden people. Convert MOT's one-based top-left to zero-based pixels and scale to the actually decoded video. No subtraction of ignore regions or distractor overlaps. `visible` and `visible_hits` restrict to ≥50% visibility after matching. The dance labels in these excerpts use visibility 1.
- Use all positive-score published instances, not just the primary. Match each frame independently by one-to-one assignment maximizing number of overlaps above the threshold, breaking ties by total IoU. `recall30` and `recall50` divide those matches by all reference person-frames. We report both because historical RTMO and many top-down outputs have boxes derived from landmarks; YOLO and box-only paths can report detector extents. Box overlap is **not** wrist accuracy. `complete` counts frames where every reference person was matched at 0.30; extra outputs are possible. Compare `outputs` with `matched30` to spot excess tracks.
- `changed_id` counts a different score track ID for the same reference matched in adjacent frames at IoU ≥0.30. Read with `adjacent_pairs`: missing a subject removes comparisons, and ambiguous overlapping boxes can look like switches. Not IDF1, HOTA or an official identity metric. No claim of long-occlusion recovery.
- `rtmo8`: `perform-body-multi-person`; `rtmo16`: same with port 12 set to 16. `yolo16`: `multiperson-yolo26s`. `box8`: `box-person-track`; `box16`: raise port 12 to 16; `tiles`: also set 35 to 2. `vit`: `multiperson-vitpose`; `rtmpose`: `multiperson-rtmpose`. Detection Hold (30) disabled. The packaged Crowd variants set the numeric data format to Flattened for routing and explicitly reset unused controls; the matrix uses the original formats. `strict45` and `strict55` test Ensemble at thresholds .45 and .55 on DanceTrack only.

## Historical results before RTMO duplicate rejection

Recall at .30 / .50 IoU, percentages rounded. Not all boxes are produced the same way. For instance the previous RTMO implementation derived the published multi-person box from confident joints, not the detector extent, which can penalize loose poses at .50. For routing decisions see [practical comparisons](../../docs/PoseDetector-presets.md#what-happened-on-actual-crowds).

| Clip | RTMO 8 | RTMO 16 | YOLO26-s 16 | ViTPose | RTMPose | Box 8 | Box 16 | Tiles 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MOT17-02 | 13/11 | 13/11 | 13/13 | 26/21 | 27/24 | 24/22 | 27/24 | 44/37 |
| MOT17-04 | 12/7 | 16/10 | 18/18 | 33/28 | 35/31 | 19/17 | 36/33 | 39/37 |
| MOT17-05 | 40/26 | 40/27 | 34/34 | 46/40 | 50/45 | 43/43 | 43/43 | 48/39 |
| MOT17-09 | 68/53 | 68/53 | 56/54 | 69/62 | 71/68 | 71/68 | 71/68 | 82/75 |
| MOT17-11 | 34/30 | 33/30 | 32/32 | 44/43 | 45/43 | 45/43 | 45/43 | 61/46 |
| MOT20-01 | 20/11 | 26/13 | 15/15 | 34/21 | 35/30 | 20/20 | 35/33 | 38/36 |
| MOT20-02 | 15/8 | 20/10 | 8/8 | 34/21 | 35/27 | 18/17 | 36/33 | 35/32 |
| dancetrack0004 | 75/44 | 76/41 | 67/65 | 62/43 | 66/54 | 62/55 | 62/55 | 76/64 |
| dancetrack0008 | 95/77 | 95/78 | 91/89 | 87/80 | 86/85 | 85/69 | 85/69 | 83/69 |
| dancetrack0012 | 71/54 | 82/57 | 72/71 | 73/67 | 73/69 | 69/67 | 72/69 | 69/50 |

## Reproduce a slice

Use Python 3 with NumPy and SciPy for scoring. The profile generator uses the standard library. From the repository root, with `ROOT` pointing to the score user library and `B` to the developer build:

```sh
P="$ROOT/packages/pose-detector/presets/PoseDetector"
W=$(mktemp -d)
python tests/pose-motion/crowd_presets.py "$P" "$W/profiles" --score "$B/ossia-score"
# Example: downloaded MOT17-09-FRCNN-raw.webm and extracted MOT17Labels.zip under $W
ffmpeg -i "$W/MOT17-09-FRCNN-raw.webm" -frames:v 136 "$W/%04d.png"
for i in $(seq 1 136); do printf '%d %s/%04d.png\n' "$i" "$W" "$i"; done > "$W/frames.list"
awk 'BEGIN { for(i=0;i<136;i++) printf "%.9f\n",i/30 }' > "$W/arrivals.pts"
mkdir "$W/flow"
export ONNX_TEST_POSE_BENCH_ROOT="$ROOT" ONNX_TEST_POSE_BENCH_AS_IS=1 ONNX_TEST_POSE_BENCH_SEQUENCE=1
export ONNX_TEST_POSE_BENCH_LIST="$W/frames.list" ONNX_TEST_POSE_BENCH_PTS="$W/arrivals.pts"
export ONNX_TEST_POSE_BENCH_PRESET="$W/profiles/crowd-flow.scp" ONNX_TEST_POSE_BENCH_OUT="$W/flow/results.json"
QT_QPA_PLATFORM=offscreen "$B/score_addon_onnx_node_tests" 'Pose Detector preset replay*'
python tests/pose-motion/crowd_score.py "$W/train/MOT17-09-FRCNN" 960 540 "$W/flow/results.json"
```

For DanceTrack, convert each normalized detection to `frame,index,1+x*W,1+y*H,w*W,h*H,1,1,visibility` and write `gt/gt.txt` with `[Sequence]` / `imWidth` / `imHeight` in `seqinfo.ini`. The scorer expects **one-based contiguous** input IDs. Preserve the frame rate when preparing the replay schedule.

## Update: RTMO joint consensus and box-only crowds

The **historical** table above should not be used to predict current RTMO output. `runRTMO` now maps valid detector XYXY boxes through the same inverse letterbox as the joints in the tracked path. Invalid extents still use the keypoint fallback. Sort by score (row index breaks ties), discard duplicate hypotheses **before** limiting to K slots. COCO-17 requires overlapping boxes (>40% of the smaller area), ≥5 close homologous joints, ≥3 outside the face and ≥60% agreement among jointly confident points. Compare in model pixels; tolerance is 10% of the geometric mean side of the smaller box. No extra inference. This does not change single-subject RTMO, YOLO pose decoding, or the shared association weights.

### Full DanceTrack replays — Ensemble 16 before → after

Each replay starts at frame 1. Excluding the first 16 frames of each video leaves 2,680 scored frames and 19,686 reference person-frames. These include the earlier tuning excerpts; not held-out videos. Both generations use identical decoded PNGs, preset and arrival schedule. CUDA default developer build. Not anatomical accuracy or official challenge scores.

| Clip (input frames) | Recall .30 | Recall .50 | Extra overlaps | Adjacent ID changes | IDF1 .50 | HOTA |
|---|---:|---:|---:|---:|---:|---:|
| 0004 (1203) | 91.13 → 91.13% | 74.06 → 82.13% | 1375 → 66 | 516 → 58 | .193 → .513 | .178 → .454 |
| 0008 (322) | 92.95 → 92.51% | 77.45 → 91.34% | 77 → 14 | 103 → 52 | .513 → .729 | .344 → .546 |
| 0012 (1203) | 83.21 → 83.87% | 60.98 → 81.37% | 443 → 206 | 561 → 319 | .217 → .322 | .184 → .291 |

**Trade-offs:** complete-at-.30 frames declined 925→916 and 180→175 on the first two clips, improved 152→153 on the third. On the seven MOT excerpts RTMO strict recall increased on every sequence (pooled 14.95→23.53%); loose recall on the moving 14 Hz MOT17-05 slipped 40.4→39.6%. Use boxes for distant audiences. Remaining track changes are significant, particularly on 0012.

**Ablations** on frames 17–136: native boxes alone on 0004 increased extra overlaps 218→252 despite better localization. Joint consensus reduced this to 19 and frame 80 from eight tracks to four distinct matches. Allowing scores down to .20 for RTMO recovery raised 0012 loose recall 84→88% but increased changes 45→94. Tighter association buffers/weights and 114 padding also increased changes on two dance excerpts. None of these last three experiments shipped. In the local `trials.csv`, v1 = native only, v2 = native + joint consensus, v3 = also low-score recovery, trial4 = altered association, trial5 = 114 padding. `slicefinal` matches v2 for all three dance clips.

**Scoring**: `duplicate_outputs` is the number of extra predictions that could match a reference at .30 but lost one-to-one assignment. It is a proxy for duplicated tracks, not verified duplicated voices. `fragments` counts resumption after one or more missing frames, including possible reference absences. IDF1 uses a single global identity assignment maximizing .50 matches; HOTA uses global potential alignment, per-frame assignment and the mean over .05:.05:.95 thresholds. Neither subtracts distractors or ignored regions. `test_crowd_score.py` includes known-answer tests. Run `RTMO_DANCE_0004=/path/to/ensemble.json python tests/pose-motion/test_crowd_score.py` with the 1920×1080 trace from frame 1 for the four-match regression.

### Box Detection profiles — seven MOT excerpts

| Profile | Requested slots | Confidence | Matched .30 /21201 | Matched .50 | Adjacent changes / pairs | IDF1 .50 |
|---|---:|---:|---:|---:|---:|---:|
| Visitor Flow | 16 | .30 | 7800 | 7312 | 37 / 7329 | .430 |
| Gallery Flow | 64 | .30 | 8317 | 7765 | 22 / 7849 | .447 |
| Audience Motion | 64 | .20 | 9655 | 8860 | 65 / 9155 | .487 |

Audience Motion improves recall at both thresholds across all seven compared with Visitor Flow, but 46 extra overlaps vs 16 and more adjacent changes. The peak was 29 published tracks in these clips, not 64. Gallery Flow is more conservative, not universally better (e.g. MOT20-01 IDF1 .410→.409). Explicit Box Detection with more than 16 slots allows the end-to-end detector floor to drop to .20. The slot budget for landmark inference and meshes stays at 16. No new control ports; **Crowd** is appended after Temporal Status. See the [guide](../../docs/PoseDetector-presets.md#collective-control-without-parsing-individual-poses) for the 18 values.

**Regression scope:** 16 paired CPU profiles × 96 inputs, 2,015 identical emitted records (boxes, 2D coordinates, confidence and IDs) across eight body Lock variants, YOLO26-s, Visitor Flow 16, single RTMO, BlazePose, FaceMesh v2, Peppa-Pig, Two Hands and animal RTMPose. Not a replay of all installed presets, not a world-coordinate or latency guarantee. Two serial timing runs in opposite orders are separate from accuracy replays (which can overlap CPU workloads). Use `speed.csv` for timing, not `scores.csv` or `trials.csv`.

### Timing checks

Developer Debug, CUDA, cached input, no decode/host/display. Two serial passes in opposite order, each using frames 17–136: RTMO 0004 117.7→140.8 FPS, 0012 118.9→114.0; Visitor Flow MOT17-04 128.7→114.0 and MOT20-02 118.4→114.8. Gallery Flow and Audience Motion ran at 103.2/93.8 FPS on MOT17-04 and 115.2/106.0 on MOT20-02. Large run-to-run variation, including 128.8 vs 102.2 FPS on the same new RTMO 0012 build.

Follow-up for the two most variable workloads: `ONNX_TEST_POSE_BENCH_TIMING=1`, `ONNX_TEST_POSE_BENCH_SWEEP` pointing to `[[],[],[],[],[]]` JSON, process affinity CPUs 4–7, same warmup discarded on each of five replays, 600 measurements per build and clip. RTMO 0012 127.8→129.0 FPS (p95 8.88→9.52 ms); Visitor Flow MOT17-04 121.7→121.1 FPS (p95 10.13→10.61 ms). See `fixed.csv` and `fixed.log`. Do not infer a universal speedup or guaranteed camera deadline.
