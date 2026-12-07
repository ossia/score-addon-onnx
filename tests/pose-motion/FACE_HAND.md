# Face and hand regression ledger

**Comparison:** committed `89adbd7` PoseDetector and replay sources built separately
with the developer build's compiler, libraries and provider, versus the final
node. Identical installed models, `.scp` controls and decoded input in both
runs. Compare actual `results` (image IDs, track IDs, xy, confidence, boxes,
pose scores); not byte equality of files containing timings. No live presets or
thresholds were retuned. These are not human-labeled videos except where noted.

## The regression the comparison caught

On `silent_qcif`, the intermediate body-oriented smoothing code reduced
RTMPose + DEIMv2-S's exactly-two frames **71 → 59**, and increased >2 frames
**3 → 5**. On `Takes/webcam.mkv` RTMPose + palm's exactly-two frames fell
**198 → 174**. The smoothed hand landmarks feed the next ROI; fewer moving
points or fewer track IDs alone does not imply better tracking. On the
corrected build those figures and *all* replay records return to HEAD. Use
the model domain, not its drawing workflow: hand SimCC and WiLoR are drawn
through nominally body workflows. Single-face/hand keeps the historical
post-filter blend; a new detail track doesn't warm its filter from its birth
crop. The separate BlazePose world-space filter is untouched.

## Additional motion inputs

No footage or model weights are vendored. Source frames were decoded in order,
without an `fps` filter. Public source clips are linked below.

|Source / clip|Frames|Preset coverage|
|---|---:|---|
|[Xiph Derf](https://media.xiph.org/video/derf/y4m/) `silent_qcif.y4m` (176×144 signing)|451|WiLoR-M, RTMPose/DEIMv2-S, MediaPipe Full, multi-face Peppa-Pig|
|Xiph `foreman_qcif.y4m`, `carphone_qcif.y4m` (176×144 face close-ups)|300, 382|FaceMesh v2; 2D-FAN + BlazeFace|
|[FFmpeg FATE](https://fate-suite.ffmpeg.org/vp9-test-vectors/) `vp90-2-2pass-akiyo.webm`|50|MobileFaceNet|
|[Jester webcam gestures](https://huggingface.co/datasets/AnnaCute/20BN_jester_V1_videos) original JPG sequences `1/`, `10/`, `100/` (100 px high)|37, 35, 37|WiLoR-M and RTMPose/DEIMv2-S on each|
|[ASL Citizen SEED videos](https://huggingface.co/datasets/SudheendraP/ASL-Citizen-SEED-Videos/tree/main/SEED_Videos) `0026781326594427224-seedEMAIL.mp4`, `0035566609806829685-seedOLDEST.mp4`|152, 119|RTMPose/palm; WiLoR-M|
|`Takes/webcam.mkv`, original 960×540 replay JPEGs|321|MediaPipe Full single and multi, RTMPose/palm, WiLoR-M, multi-face FaceMesh v2|
|Same take downscaled to 256×144 and H.264 CRF 38, **derived**, not another subject|321|WiLoR-M, RTMPose/DEIMv2-S, FaceMesh v2|

23 video/preset pairs over 11 inputs: **all reported records identical**.
This is non-regression, not evidence that all these inputs work well: neither
hand model produced a confirmed track on Jester 1. On Jester 10 WiLoR-M
produced a hand on 33/35 frames versus 22/35 for RTMPose/DEIMv2-S; on Jester
100 the counts were 14/37 and 16/37. FaceMesh v2 reported a face on only
189/300 Foreman frames; 2D-FAN reported one on 382/382 Carphone frames.
Detection counts include tracker coast/hold, not necessarily new observations.

## Historical gates

- `6bc89f2`, `5876571`, `427cc85`: remaps, crop/ROI and tile recovery and
  cost. Real-model tests: 210 assertions / 9 cases (four official MediaPipe
  gesture photos; astronaut portrait for the face tests).
- `27ac328`, `c8044b9`: COCO-WholeBody hand recall, normalized error, PCK@.2,
  unmatched predictions; interocular NME, failures over .1, recall and
  unmatched predictions for dlib-68 faces. Both builds had identical records
  for each of these historical 300-image subsets (not 300 instances).

|Preset|Eligible labels|Recall|Median normalized error|PCK@.2 / face failure@.1|Unmatched|
|---|---:|---:|---:|---:|---:|
|WiLoR-M v2|503 hands|.899|.0713|.909 PCK|183|
|RTMPose + DEIMv2-S|503 hands|.742|.0639|.900 PCK|159|
|2D-FAN|403 faces|.489|.0559|.183 failure|7|
|Peppa-Pig|403 faces|.486|.0513|.194 failure|8|
|FaceMesh v2|403 faces|.395|.0545|.126 failure|1|

  The older **.815** DEIMv2-S recall was recorded with an experimental preset
  (204 unmatched); a later installed-preset measurement was **.748** (156
  unmatched). Do not silently substitute .815 as today's installed baseline.
- `ba24db2`, `afff096`: four 300-frame hand sequences (crossing, fast/blur,
  exit/re-entry, mirrored crossing) × the same four presets (WiLoR-M,
  RTMPose/DEIMv2-S, MediaPipe Full, RTMPose/RTMDet). Add the original
  three-person crossing with RTMO, YOLO26s, RTMPose. **All 19 individual
  scores unchanged vs HEAD**. Both totals: mean IDF1 .627, mean MOTA .658,
  153 switches, 401 fragmentations, 2,761 misses, 1,173 false positives.
  The historical commit reported .620 / 148 switches; regenerated inputs and
  current installed models are not archived original predictions. The old
  742-frame `/tmp/main.mp4` is unavailable: no claim its 6/16/9/25 ID counts
  were rerun. On today's webcam for WiLoR-M: 3 IDs, 232 exactly-two frames,
  no >2 frames; RTMPose/palm: 8 IDs, 198 exactly-two and 19 >2.
- Body controls on `Takes/webcam.mkv`: ViTPose and CIGPose-X retain 38 and
  181 >100 px steps, 306 pose frames each; stock BlazePose retains identical
  screen *and world* records to the previous visibility-weighted replay.
- Timing (RTX 5090, alternating order, two runs per binary, first 10 frames
  excluded): FaceMesh v2 medians 3.31/3.31 ms (HEAD), 3.28/3.30 ms (new).
  DEIMv2-S medians 3.97/4.11 vs 7.24/4.16 ms; p95 15.86/18.56 vs
  25.25/16.81 ms. Variable hand timings are **not** a demonstrated speedup or
  strict latency parity. The rolling scan still beats all tiles every frame
  in the trained-model test. No extra per-frame allocation for the restored
  blend: the previous vector is retained and reused at fixed topology.

## Reproduction

Use the C++ bench command in [README](README.md#reproduce-with-score). Set
`ONNX_TEST_POSE_BENCH_SEQUENCE=1` and `ONNX_TEST_POSE_BENCH_AS_IS=1` for
video. Save one JSON per pair per build. Use `guard_detail.py old.json new.json`
or give it matching directories of *face/hand* results. The exact guard is
appropriate with the same provider/model files; don't turn it into a rounding
or timing comparison. With MOT ground truth use the metric scorer instead.

For WholeBody use the [training annotation](https://huggingface.co/hngan/cocowholebody/blob/main/coco_wholebody_train_v1.0.json).
In its original dict iteration order, select images with a valid hand of
minimum side 32 or valid face of minimum side 40. Shuffle separately using
`random.Random(3)` for hands, `random.Random(2)` for faces; sort the first
300 IDs after selection. Include all their person annotations. Use original
COCO train2017 JPEGs, frame ID = COCO image ID. No SEQUENCE/AS_IS: use 3
repeats for tracked native hand-21, 1 for single-face dlib-68 (skeleton 7).
Evaluate with `python detail_accuracy.py hand|face subset.json replay.json`.

For the hand ID controls: put MediaPipe `thumb_up.jpg` and `victory.jpg` in
`$D/fix/hands`, and COCO val2017 `000000002006.jpg` in `$D/coco/val`.
`python detail_sequences.py "$D"` creates the four deterministic image
sequences, lists and truth. Add `bodies` to also generate the three-person
control: supply `$D/coco/body_sub.json` (sorted val2017 IDs with annotated
keypoints, shuffle seed 0, first 400; set `dir` to `val` on the selected image
records) and its three tallest eligible person images. Run each preset on
`$D/trk/seq/NAME/list.txt`, then `python detail_accuracy.py identity gt.json replay.json`.
The gate matches prediction-box centres inside truth boxes; unannotated real
video counts are not IDF1. Use numpy 1.26, Pillow, pandas 2.2, scipy, motmetrics.
