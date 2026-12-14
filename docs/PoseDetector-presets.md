# Choosing a Pose Detector preset in ossia score

**Start with the signal you want, not the model name.** One dancer controlling a filter, four dancers controlling four voices and a roomful of people controlling one texture need different tracking strategies. The most expensive model is not necessarily the best controller.

This guide covers the camera presets in the `pose-detector` package and the additional **Live**, **Performance** and **Crowd** profiles for this development build. The model files are separate from the add-on. If a name is missing, check the installed package and restart score after updating the plug-in. For experiment details see [measurements](../tests/pose-motion/PERFORMANCE.md), [inference controls](../tests/pose-motion/INFERENCE.md) and the [crowd trials](../tests/pose-motion/CROWDS.md).

## Where to adjust a preset

Expand the node in score's graph. These six tabs change presentation only: inlet
indices, saved values and data outlets have not moved. A dimmed group needs a
related setting first. For example, choose **Track IDs → Primary Subject: Lock**
and enable **Track ROI** to use **Local Redetection**.

| Tab | What to set |
|---|---|
| Models | Choose landmark and detector files. Leave Workflow on Auto unless you need a specific interpretation. Object detection holds the class filter, class names and tiling. Leave Decoder overrides at the preset values. |
| Tracking | Set confidence and size thresholds, Max Instances, persistent IDs, primary selection and whole-subject loss behavior. Hold and memory are in frames, grace is in milliseconds. |
| Crops | Reuse a region of interest, set the detection cadence, or recover a locked subject. Focus Inference can omit bystanders from the data. |
| Motion | Reject improbable track or joint movement. Configure an optional appearance model (Re-ID) here. |
| Timing | Smooth live Geometry, bridge gaps on Prediction Geometry, or allow lookahead on Temporal Geometry. Half-life applies to damped estimators; Fit window belongs to Regression. |
| Output | Select the data layout, skeleton, preview drawing, and optional mesh model and space. Preview Primary Only affects drawing, not inference. |

**What the model can tell us.** Auto reads input and output structure and specific
export metadata. For instance, `cigpose_meta` already selects CIGPose cropping
and peak scoring. A raw YOLOX grid does not specify color order or pixel scaling,
and a pair of SimCC heads does not by itself specify how confidence was trained.
For exporters, the optional score-specific ONNX string properties below take
priority over the corresponding saved toggle. They are read once when loading
the model, not while processing video. Unknown or absent values preserve the old
behavior. The bundled presets do not need to be rewritten.

| Raw model family | Custom metadata key | Supported values |
|---|---|---|
| YOLOX grid only | `score.pose.yolox.input` | `bgr-unit` (0–1), `bgr-raw` (0–255), `rgb-imagenet` (ImageNet normalization, pad 114) |
| SimCC | `score.pose.simcc.score` | `peak` or `logit`; CIGPose always uses peaks. SimCC Peak Scale remains a separate calibration. |

**Downloaded models do not require score tags.** The node first recognizes
supported formats from the graph (tensor names, shapes, layouts and element
types). ONNX `metadata_props` are optional key/value strings that the model
exporter or packager can add. For example, Ultralytics `kpt_shape` helps decode
multi-class poses. The two `score.pose.*` keys above are score conventions,
not ONNX standards. No change to a downloaded file is required to use the
manual controls. Recognition of a format does not imply support for arbitrary
output encodings.

### Importing a model with different pixel preprocessing

In **Models**, each model file has its own selector. **Detector Input** affects
Detection Model, including local searches and tiles. **Landmark Input** affects
Landmark Model, including standalone detectors, single-stage RTMO, YOLO Pose,
MoveNet and batched crops. Re-ID has its own preprocessing control.

1. Start with **Auto**. It uses the existing family defaults, recognized metadata
   and probes. A manual selection takes precedence over these. No special ONNX
   tags or conversion are required. The selected model still needs a supported
   input layout, element type and output decoder.
2. Match the exporter's channel order (RGB or BGR) and range. `0_1` divides
   by 255, `0_255` passes raw byte values as floats, `Minus1_1` divides by
   127.5 and subtracts 1. Use raw values if the graph itself normalizes bytes.
   `ImageNet` applies the usual per-color mean and standard deviation. For
   raw-grid YOLOX, `RGB_ImageNet` also selects the legacy pad value of 114.
3. For any other per-channel mean/std, choose `RGB_Custom` or `BGR_Custom`.
   **Mean / Std** takes six space-separated numbers in **tensor channel order**:
   three means then three positive divisors. The formula is `(byte - mean) / std`.
   For example `104 117 123 1 1 1` in BGR subtracts 104 from blue, 117 from green
   and 123 from red. For reference code using `(image / 255 - mean) / std`,
   multiply **both** triples by 255. Incomplete or invalid entries fall back to
   Auto. Changing these values does not change the model's crop or decoder.

The pack explicitly sets all 69 controls, including **Detector Input** (66),
**Landmark Input** (67), and the two **Mean / Std** fields (68–69). When
replacing either file with a downloaded model, first reset the corresponding
selector to **Auto** so it does not inherit the previous model’s transform.
The word “Legacy” in older COCO profile names describes the YOLOX export;
there is no separate legacy checkbox.

The node still shows the overrides for untagged files. They are not universal
quality switches. Neither the intended performer nor the acceptable prediction
horizon, lookahead or smoothing can be inferred from weights.

## Pick a starting point

Names are relative to the category shown. **Geometry** means the selected subject, not everyone in view.

| What you want to do | Category → preset | Connect | Why this one / when to switch |
|---|---|---|---|
| Map a standing performer's wrist or shoulder from an ordinary webcam | Body/Performance → **Live Balanced — ViTPose Lock** | Geometry | Good starting point for one prominent person. If several people should participate, use a group preset. |
| Keep one aerialist or soloist despite people in the background | Body/Live → **RTMW-X — Target Lock** | Geometry | Strongest starting point for difficult inversions and interruptions. Prefer the ordinary Lock version when continuity matters more than throughput. |
| Same task with less GPU headroom | Body/Performance → **RTMW-X — Focus Lock** | Geometry | Skips unlikely bystanders. Do not use for independent mappings of other people. |
| Track an isolated performer cheaply through short detector losses | Body/Performance → **BlazePose 224 — Crop Recovery** | Geometry | Retries the last successful crop with a fresh inference. No identity lock. |
| Trigger notes with little added lag | Body/Performance or Hand/Performance → **High FPS Low Latency** | Geometry | No presentation smoothing or lookahead. Add trigger hysteresis rather than smoothing the strike away. |
| Smooth a sustained sound, light or camera parameter | Relevant Performance category → **Stable Control** | Geometry | Stronger smoothing, deliberately slower response. Not for percussion. |
| Bridge a disappearing wrist or fingertip live | Relevant Performance category → **Fast Motion** | Prediction Geometry **and** Prediction Status | Gap filling is on its own outlet. Check status before turning an estimate into an event. |
| Recover brief gaps when about 25 ms delay is acceptable | Relevant Performance category → **High FPS Accurate** | Temporal Geometry **and** Temporal Status | Particularly useful at 120 Hz. Read Temporal Age; do not assume three future frames arrived. |
| Track a dance group, not a soloist | Body/Performance → **Multi Person — RTMO** | Poses Geometry + Count | Up to eight. Use the [crowd recipes](#groups-and-crowds) for larger groups, crossings or boxes only. |
| Drive density or position from visitors rather than their limbs | Detection (boxes) → **Box Person Track** | Poses + Count | Start here for zones and flow. It tracks boxes without paying for landmarks per visitor. |
| Track general face motion or expressions | Face/Performance → **Live Balanced — Peppa-Pig** | Geometry | Better webcam availability in our hand-over-face example. For dense surfaces use FaceMesh v2. |
| Track individual fingers | Hand/Performance → **Live Balanced — MediaPipe Full** | Geometry | Lightweight one-hand controller. Switch to Two Hands for independent hands. |
| Measure a gesture relative to the body or hand in metres | Body/Performance or Hand/Performance → **World 3D** | Geometry | Relative 3D, not a person's absolute position on stage. |

## Set up a mapping that survives the rehearsal

1. Feed a live camera or a representative recording into **Pose Detector**. Start with a fresh process when comparing old presets. The host can keep controls omitted by an older preset, including **Adaptive Refresh**, **Focus Inference** and preprocessing. Reset the two switches and use Auto unless the profile requires different values. Check both model file fields if changing between one- and two-stage pipelines.
2. Start with the intended performer clearly visible. Show boxes and IDs. For a group, disable **Preview Primary Only** and **Focus Inference**. Walk out, return, cross another person and try the fastest movement you expect. If the *box* moves to someone else, fix selection or framing before adjusting joint smoothing.
3. Choose an outlet and data format **before** saving mappings. Confirm the skeleton on the output, not just the model name. A WholeBody model may publish a remapped 17-joint body. If you need the full native layout, check Skeleton and the native output headers.
4. Gate by presence and landmark confidence. On disappearance, choose what the patch should do: release a note, fade toward neutral, or briefly retain a continuous value. Never interpret an empty outlet or a zero-padded slot as a hand at the upper left.
5. Check **Frame Interval (ms)** and, for delayed output, **Temporal Age (ms)** while the entire scene is running. Frame arrival is measured, not taken from a camera PTS. A 60 Hz camera gives 16.7 ms per frame; 120 Hz gives 8.3 ms. Check slow frames too. A high mean inference FPS is not a capture or motion-to-sound latency guarantee.

**Example: a wrist controls a filter.** On a COCO-17 skeleton with `XYConfidence`, the anatomical right wrist is joint 10: zero-based values 30, 31 and 32 are X, Y and confidence. Use `1 − Y` for height, and update only while confidence is acceptable. For example, open the gate above 0.55 and close it below 0.35, then tune for your model. Test the anatomical side with a raised hand before mirroring the preview. On BlazePose-33 the equivalent joint is 16, not 10. A detector or instance score is not a per-finger accuracy estimate.

## One performer: choose how identity should behave

| Situation | Choose | What happens on loss |
|---|---|---|
| Whoever is most confidently detected should control the patch | **Confidence** | Can change every frame. Good for testing, poor for binding a musician. |
| Nearest or most prominent visitor should take over | **Largest** | Selects by image area, not true depth; an outstretched limb can change the winner. |
| A succession of visitors may take turns | Body/Live, Face/Live or Hand/Live → **Follow** | Prefers the incumbent but permits a challenger or a replacement after Follow Grace. A switch can be intentional. |
| Detector boxes wobble or shrink but landmarks remain reliable | **Landmark Priority** variant | Protects the crop between detector corrections. Check Primary Subject separately; Priority is not an identity lock. |
| One particular performer must remain in control | **Target Lock** | Acquires a large eligible subject and tests position/scale on reacquisition. After the configured loss behavior expires it can go blank rather than hand off. Not proof of identity. Switch modes to release, then reacquire. |
| Bind to a known numeric track | **TrackID** + **Subject ID** | No primary output when that exact ID is absent. IDs are session-local; a returning person may get a new ID. |

**Target Lock vs Focus Lock.** Focus is an inference optimization, not stronger identity protection. Use it only for a solo mapping with Track IDs, Track ROI and Lock. It can omit other subjects from Poses and the native streams. Preview Primary Only merely changes the picture. On the aerial excerpt RTMW-X rose from 66.5 to 98.9 FPS and RTMW3D from 66.3 to 87.1 FPS with Focus. Both retained the marked target on 252/252 difficult frames, but both had more visible >100 px joint steps over the full clip. Use the normal Lock profiles if that tradeoff hurts the mapping.

**Distant dancer never acquired?** Check **Min Lock Span**. The foreground profiles use 0.25, meaning the longer box side must reach a quarter of image height (270 px on 1080p). Lower it for a distant stage, cautiously: that can make spectators eligible. **Track Memory** retains association state, **Follow Grace** governs a primary interruption, **Detection Hold** repeats an old result, and **Prediction Horizon** bounds a missing joint estimate. They do not fix one another.

### Body model alternatives

- **Live Accurate — RTMW-X Lock** is a fine alternative to the model-centric RTMW-X Target Lock for ordinary movement. **Fast Motion — RTMW-X Lock** adds Angular gap estimates with less presentation smoothing. A wrist planted on a bar can be better held than extrapolated from a moving elbow. Prefer ordinary Lock for that contact.
- **ViTPose**, **ViTPose WholeBody**, **CIGPose-M/L/X** and **RTMPose WholeBody** in Body/Live are alternatives for the same selection policies. Compare the specific gesture at the actual camera distance. Try CIGPose-M before L/X on a constrained machine; larger does not guarantee more stable IDs. WholeBody needs enough pixels on the hands and face. For finger articulation, use a close hand camera instead.
- **Live Fast — BlazePose Full 224** is a low-cost, smoothed single-person option. For intermittent loss try Crop Recovery. Prefer either over the old **BlazePose Full** with the 128 detector, high confidence threshold and ROI off. Do not expect the single-person profiles to arbitrate between overlapping dancers.
- **MoveNet Lightning / Thunder**, **YOLOv8**, **YOLO26** and **RTMO** in Body/Single-stage are useful model baselines. Lightning prioritizes cost; try Thunder for detail. There is no separate detector refresh to schedule for YOLO or RTMO. Choose the multi-person variants for ensemble outputs.
- **RTMPose COCO — Legacy RGB** and **COCO Person — Legacy RGB** fix a preprocessing mismatch for a bundled grid detector on a single-person webcam. They frequently selected a spectator in the aerial clip. This is not a general quality switch for other YOLOX models or animals.
- **Single person close-up only** and **Whole-frame FaceMesh** assume you already isolated the subject. Frame *one complete target* at the scale expected by the landmark network. A whole-frame body model can mix people; the face preset can produce nothing on a wide shot. Use detector + landmark presets for uncropped camera images.

## Groups and crowds

Decide whether the patch needs **individual gestures**, **positions of multiple people**, or **a collective value**. A crowd is not just a solo preset with a higher instance limit.

| Situation | Preset | Use / tradeoff |
|---|---|---|
| Small ensemble, prioritize coverage | Body/Performance → **Multi Person — RTMO** | Starts at 8 slots. One whole-image pose pass, no per-person landmark crop. Start with this for smaller groups. |
| More than eight performers, or people entering frame | Body/Crowd → **Ensemble — RTMO 16** | Same pose controls, 16 slots. More people can participate; ambiguous matches and CPU tracking work can increase. |
| Separate voices, prefer fewer ambiguous matches | Body/Crowd → **Group — YOLO26-s 16** | Compare when RTMO loses IDs in crossings. On some distant crowds it finds fewer people. A low ID-change count alone is not a win. |
| Individual poses are near the camera, and you have GPU budget | Body/Multi-person → **Multi-Person ViTPose** or **Multi-Person RTMPose** | Detector plus per-subject crops. Try ViTPose for bodies, RTMPose for the richer native layout. Set Data Format to Flattened, Detection Hold to 0 and check frame times at the *maximum* expected occupancy. |
| Visitors trigger floor zones; want a moving center or left/right balance | Body/Crowd → **Visitor Flow — YOLOX 16** | Boxes and IDs only, no wrists. No need to run a skeleton network for panning or occupancy. |
| Consistently hitting 16 people; want fewer competing IDs | Body/Crowd → **Gallery Flow — YOLOX 64** | Same 0.30 confidence as Visitor Flow, more slots. Start here when the same people should keep their voices. |
| Crowd energy, occupancy or spatial balance in a busy room | Body/Crowd → **Audience Motion — YOLOX 64** | 0.20 confidence, one global pass. More distant/occluded people participate, but weak tracks can flicker. Use the Crowd outlet, not one note per ID. |
| Small, distant people in a wide fixed shot | Body/Crowd → **Distant Visitors — YOLOX Tiles 16** | Same box tracker, Detector Tiles 2. More pixels per visitor but multiple detector passes. Try only when ordinary boxes miss people and low update rate is acceptable. |
| One soloist surrounded by nonparticipants | Body/Live → **RTMW-X — Target Lock** | Different task: use Geometry. Keep spectators out of the mapping, not necessarily out of the tracker. |
| A full audience, dense station or festival | **No exact headcount preset** | Box Detection allows up to 128 simultaneous slots; pose/mesh workflows cap at 16. Even a 64-slot preset can miss most people at a distance. Use these as a sample of motion, or choose a dedicated density estimator for headcount. Never label Count as total attendance. |

### What happened on actual crowds?

We compared eight configurations on ten short clips. Each excerpt used 16 warmup frames and 120 scored frames. Recall here is the fraction of reference person-boxes matched one-to-one at an overlap (IoU) of at least 0.30. “Changes” means different IDs on the same labelled person in **successive matched frames**. A dropout can hide a switch. These are not anatomical landmark scores. See [clip downloads, stricter overlap scores and protocol](../tests/pose-motion/CROWDS.md).

- **Overlapping dancers, DanceTrack 0004:** use Ensemble. Frame 80 now produces four tracks matching the four dancers, down from eight. On the excerpt, strict recall (IoU ≥ 0.50) improved from 41% to 68%, and adjacent ID changes fell from 76 to 17. Some duplicate skeletons remain. Use a short dwell before assigning notes.
- **Eight dancers, 0008:** Ensemble matched 94% at 0.50 with two adjacent ID changes at 0.30. Group YOLO26-s matched 89% with four changes. Try Ensemble first; always test actual crossings and occlusions.
- **Eleven dancers, 0012:** Ensemble matched 82% at 0.50 vs YOLO26-s's 71%, but had 45 adjacent ID changes vs 18. For independent voices, try Group as well. A low change count does not account for missed dancers.
- **Night street, MOT17-04:** Visitor Flow, Gallery Flow and Audience Motion matched 36%, 42% and 51% at 0.30, with 5, 2 and 7 adjacent changes. In **station MOT20-02** they matched 36%, 39% and 46%, with 7, 1 and 20 changes. Choose based on whether missing people or changing IDs is more disruptive.
- **Shopping mall, MOT17-11:** tiling raised box recall from 45% to 61%, but cost about 145 → 20 node FPS at preview resolution. Audience Motion reached 48% without tiling. Above 16 slots the explicit Box Detection workflow can lower the end-to-end detector floor to 0.20; simply changing Min Confidence on the old 16-slot profile will not reproduce this.

### Collective control without parsing individual poses

**Crowd** is an additional numeric outlet for tracked groups. Use a fixed camera and a person-only preset for audience work. A face, hand or object tracker counts those instances, not people. These are screen-space statistics of fresh, confirmed tracks with centers inside the image. Held poses and predictions do not count. There are 18 values, indexed from zero:

| Indices | Mapping |
|---|---|
| 0 | Number contributing. At zero, fade or hold the control instead of panning hard left. |
| 1–2 | Mean box center X, Y. 0 is left/top and 1 right/bottom. Map X to stereo position. |
| 3–4 | Population standard deviations X, Y. Use horizontal spread for stereo width. |
| 5 | Number of IDs available for motion across the last two frames. Check this before using speed. |
| 6–7 | Mean horizontal and vertical velocity in image widths and heights per second. Negative Y is upward. |
| 8 | Mean of individual speeds. Two opposite motions can cancel at 6–7 but still drive this value. |
| 9–17 | Unnormalized counts by box center in a 3×3 grid, left to right, top to bottom. Divide by index 0 for relative occupancy. |

Motion uses measured arrivals, ignores gaps outside 1–250 ms and does not bridge absent IDs. Rapid ID swaps or camera movement can still create spikes. These are not physical speeds or floor coordinates. The vector is zeroed on empty tracking frames and empty with tracking off.

### Wiring a group

All six Body/Crowd profiles have **Track IDs on, Detection Hold 0, Focus Inference off, Data Format Flattened**. A slot is not a person. Its position can change when detections are reranked, even if its track ID is unchanged.

- **Poses** gives the structured results, including track IDs. **Poses Geometry** gives padded numeric slots. **Count** is the number of live instances, not the number of floats or all visitors ever seen. For an empty frame handle Count = 0 and an empty buffer.
- For a nonempty buffer the stride is `length(Poses Geometry) / effective slots` (Max Instances capped at 128 for boxes, 16 otherwise). Read the first `Count` slots. A Flattened slot starts `[track_id, class_id, x, y, width, height]`, then `[x, y, z, confidence]` for every landmark. Box-only stride is **6**; a 17-point body stride is **74**. The box origin is the top left. Image positions are normalized, with Y downward. Crops and extrapolated positions can extend beyond the image.
- Use **track_id** as the key for voice allocation, not the slot number. Assign new IDs to free voices, release missing ones after a short debounce and reset state on a camera cut. A track ID is not a persistent identity. Similar outfits or people crossing can still swap tracks. **Tracking & Re-ID → ReID ViTPose OSNet** is a heavier alternative to audition for re-entry. It starts at five slots, not 16; appearances are not proof of identity.
- For **panning by group center**, average `x + width / 2` over current boxes, not zero-padded slots. Decide whether to fade to center or freeze when Count is zero. For **floor zones**, use bottom center `(x + width / 2, y + height)` and add a small deadband around zone edges. Occluded feet and cropped bodies make floor contact approximate.
- For **movement energy**, take the median speed of centers matched by ID across consecutive frames, divided by measured elapsed seconds. Ignore births, reappearances and discontinuities. A moving camera creates apparent group motion; use a fixed shot for installation control. Above saturation, changing which people are selected can move the group center even when nobody moved far.
- For **hands above heads**, a COCO-17 body's wrists are 9 and 10 and shoulders 5 and 6. Count a person once when a reliable wrist is above the matching shoulder; use hysteresis and a short dwell. Do not infer arms from a box-only preset.

## Face, hands and close-ups

| Task | Preset | Practical limits |
|---|---|---|
| Head position, mouth or brow control | Face/Performance → **Live Balanced — Peppa-Pig** | Start here on a webcam. **Stable Control** is better for slow continuous controls. **Fast Motion** uses the Subject predictor for common facial motion, not expression reconstruction. |
| Dense face geometry, eyes, close foreground face | Face/Performance → **Live Accurate — FaceMesh v2** or **FaceMesh v2 — Crop Recovery** | 478 points. Use Recovery when hands interrupt the detector. Our full webcam replay rose from 252 to 277 positive frames out of 321, not 321/321. A successful face may still have occluded features. |
| Lower-cost face tracking or fewer points | Face/Performance → **Live Fast — FaceMesh**; Face/Landmarks → **RetinaFace 5-kpt**, **MobileFaceNet Full** or **2DFAN4 BlazeFace** | Use five points for coarse alignment, a sparse landmark model for contours, a mesh for detailed deformation. Their indices are not interchangeable. For just a rectangle, use Face/Detection. |
| Several faces at conversation distance | Face/Performance → **Multi Face — Peppa-Pig** | Four slots with IDs. Face/Multi-face → **Multi-Face FaceMesh-v2** offers dense geometry for up to six; budget per face. Distant heads in a crowd are a different problem: try Detection (boxes) → **Box BHH Head**. That is a head detector, not an expression tracker. |
| One hand, general playing | Hand/Performance → **Live Balanced — MediaPipe Full** | Good initial choice for finger spread, wrist motion and pinch. **Live Fast — MediaPipe** is lighter. Frame the whole hand including the wrist. |
| One hand, small finger articulation | Hand/Performance → **Live Accurate — RTMPose Palm** | Compare against Balanced on your gesture. “Accurate” describes the intended task, not a universal ranking. For rapid motion use **Fast Motion — RTMPose Palm** and the prediction outlet. |
| Two hands controlling separate instruments | Hand/Performance → **Two Hands — RTMPose Palm** | Two Flattened records of 90 floats each for 21 landmarks. Bind by ID, not array order. Verify crossings and hands entering/leaving. An ID is not anatomical handedness. |
| Several players' hands | Hand → **Multi-Hand MediaPipe Full**, **Multi-Hand RTMPose Palm** or **Multi-Hand WiLoR-M (one-shot)** | Up to six by default. Try the one-shot family when separate hand crops cost too much. Compare **RTMPose + DEIMv2-S/X** if the palm detector misses hands. These are alternatives to test, not ranked by the pedestrian benchmark. |
| Fingertip taps, note onset or blinks | Hand/Performance or Face/Performance → **High FPS Low Latency** | Avoid triggering on recovery or prediction alone. For a smooth recorded trajectory, use **High FPS Accurate** instead and allow for lookahead. |

**Example: pinch.** On a 21-point hand, measure thumb-tip (4) to index-tip (8) distance and divide by a reliable palm width, e.g. index MCP (5) to little-finger MCP (17). In screen space multiply X differences by `image width / height` before measuring distance. Reject small denominators and missing joints. Use separate close/open thresholds to avoid repeated notes.

## Depth, rigs, objects and animals

| You need | Choose | Avoid this interpretation |
|---|---|---|
| Body-relative posture in metres | **Body/Performance → World 3D — BlazePose 224** | `WorldXYZConfidence`, 33 × 4 values, relative to the hip center. Walking across the stage will not translate this skeleton in stage coordinates. |
| Hand-relative articulation in metres | **Hand/Performance → World 3D — MediaPipe Full** | 21 × 4 values relative to the hand. Not a global hand position. |
| Image-aligned pose with model depth | **Body/Live → RTMW3D — Target Lock** or **Body/Performance → RTMW3D — Focus Lock** | `XYZConfidence`: X/Y are screen coordinates. Do not treat mixed screen X/Y and model Z as a metric XYZ vector. |
| Camera-relative skeleton, rig or mesh | **Body/3D Mesh → InstantHMR Skeleton 3D**, **Body Params**, **Mesh Light / Mesh / Mesh HD**, **Mesh Multi** | Select the required Body Model for mesh generation. Try Light first. MeshTriangles are triangle vertices, not joint indices. Camera estimates are not a calibrated stage coordinate system. |
| Rectangles, not poses | **Detection (boxes) → Box Person Track**, **Box BHH**, **Box COCO All** | Class and box outputs are not skeletons. Use Box COCO All for object classes; select the desired class before counting. For persistent multi-person positions use Visitor Flow. |
| Animals | **Animal → RTMPose Animal** or **ViTPose Animal** | For COCO variants use **Detector Input → BGR_0_1**. RGB ImageNet lost the dog fixture at the original threshold. Check supported species and joint order on your own footage. |

## Output and timing reference

- **Detection / Geometry**: one selected result. Prefer `XYConfidence` (`x,y,confidence`) or `XYZConfidence` (`x,y,z,confidence`) for stable indexing. Legacy `XYArray` and `XYZArray` drop weak landmarks, so the same index can change meaning. `WorldXYZConfidence` gives metric joints or no payload, not a screen-space fallback.
- **Prediction Geometry**: a separate, live, native-layout stream. Each subject starts with `[id, screen_count, world_count]`, followed by screen then world `[x,y,z,confidence]`. **Prediction Status** repeats the header and supplies `[state,support]` per joint. An estimate is not a new measurement. For a continuous synth parameter use support to fade a prediction; for attacks require an observation.
- **Temporal Geometry**: delayed native records with the same geometry header. **Temporal Status** has one state per joint after its header. State codes: 0 missing, 1 observed, 2 predicted, 3 reconstructed, 4 held. Check the ID; these streams can include multiple performers. At 120 Hz, 25 ms can buy three future intervals; at 30 Hz it buys none. Camera, inference and host delays are additional. See [prediction](../tests/pose-motion/PREDICTION.md) and [timing](../tests/pose-motion/TEMPORAL.md).
- **Stable Control** profiles use smoothing amount 3 (extra screen-space half-life approximately 50 ms). Increase toward 5 for slower controls, not to hide switches between people. Filtering is not identity validation.

## If it looks wrong

| Symptom | Check first |
|---|---|
| One huge skeleton joins two people | Replace a whole-frame preset with a detector-backed or multi-person preset. Inspect crops and IDs before smoothing. |
| Another performer takes over when the soloist vanishes | Use Lock rather than Follow. Check span, framing and loss behavior; release and reacquire after a cut. |
| All voices follow one person | Connect **Poses Geometry**, not Geometry. Enable Track IDs; disable Focus Inference. |
| A mapped wrist suddenly becomes an ankle | Check confidence-filtered arrays, remapping, zero-based indices and slot order. If the ID changed, repair the voice assignment. |
| Output freezes or trails fast gestures | Check hold, smoothing, lookahead and whether the source is producing new frames. Compare Low Latency with the same camera. |
| Prediction appears in preview but not in the patch | Use the prediction outlet and read status. Regular Geometry intentionally retains its existing behavior. |
| Drops frames only with an audience | Compare tiles 1 vs 2, single-stage vs per-person crops, Re-ID off vs on, and cap instances to the actual number of voices. Use boxes when limb data is unnecessary. |
