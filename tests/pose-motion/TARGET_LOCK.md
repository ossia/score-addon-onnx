# Target Lock: foreground performer continuity

The old Priority presets use Follow. After 200 ms without the selected ID they can choose an unrelated surviving track. At 29.97 Hz this happened six frames after the last observation for RTMPose WB (905), ViTPose WB (920), CIGPose-L (953), RTMW-X and RTMW3D (1143), and ViTPose (1146). CIGPose-M (899) and CIGPose-X (1135) instead followed a small bystander **with the original ID**. In the latter case box height fell from 807 to 302 pixels in one frame.

## Operation

Enable Track IDs and select **Primary Subject → Lock**. The first eligible largest subject becomes the target; switch away and back to acquire afresh. Follow and TrackID keep their previous semantics. Lock uses the tracker's existing 3:1 raw area gate across association passes. Re-ID Overrides Gate can bypass this; the supplied presets disable that override. The primary selector checks class, position relative to a short projected trajectory, and area relative to recent accepted boxes, even for the incumbent. A new ID requires compatible geometry and landmark support (except box-only), within two seconds. Spatial tolerance increases during loss. Partial subjects returning at an edge can be smaller. This is geometry-based, **not** proof of identity. After a long absence or a scene cut you may need to release the lock manually.

Follow Grace only controls synthetic primary output in Lock. Predict projects for at most 100 ms then holds that offset for the rest of grace. Synthetic outputs have zero evidence, never update the target, and are not appended to Poses. An expired grace blanks the primary without authorizing a switch. Track Memory is a separate frame count. Local recovery uses measured arrivals, not camera PTS.

New controls are appended after Preview Prediction:

- **61 Local Redetection** (off): two-stage Lock with Track ROI. If global detection lacks a compatible target and an existing crop isn't protected by Search Delay, try one square strided view around the projected target. Search expands during loss. At most one extra local pass per 60 ms; a missing primary requests a global refresh next frame for up to two seconds. This can increase inference cost. Reuses the existing tile transform including detector keypoints. The selector adds no per-candidate heap storage. Detector result vectors still have their usual costs.
- **62 Min Lock Span** (0): longer box side in units of image height. Does not remove smaller people from Poses. The additional foreground presets use 0.25 (270 px at 1080p); lower this for distant performers, faces or hands.
- **63 Search Delay (ms)** (550): when Landmark Priority still supports the crop, defer local checks until this long after confirmation. The presets use 0 except for RTMW3D. Local search still requires a global miss or incompatible proposal.

## Replay and interpretation

Generate with `python tests/pose-motion/lock_presets.py <Priority preset folder> <staging folder>`. Use the sequence replay in PREDICTION.md with the saved arrival schedule, AS_IS=1, full 1920×1080 inputs and default prediction off. Use **the full 2074-frame aerial source**, not just the 878-frame prefix. Run `python tests/pose-motion/target_score.py <Priority and Lock aerial JSON files...> > Targets.csv`. See also `follow_score.py` and `split_score.py`. These are tuning clips; not held-out evidence. GPU inference can vary between runs.

Eight Lock replays compared with the saved 3b9666c Priority traces, zero-based windows 880–1020 and 1090–1200 (2,016 model-frames):

| Metric | Priority | Lock |
|---|---:|---:|
| Positive-score box containing torso | 1,730 | 1,998 |
| Positive-score estimated torso within 120 px | 1,614 | 1,911 |
| Predicted / blank | 56 / 6 | 17 / 1 |
| Adjacent ID changes | 23 | 1 |
| Box center steps >200 px | 22 | 1 |
| Area changes >2.5× | 26 | 1 |
| Same-ID area collapses >2.5× | 2 | 0 |

Torso targets are sparse visual clicks with linear interpolation. The small-box count is a diagnostic, not independent proof of identity given the preset span floor. Positive-score includes landmark feedback; it does not imply a fresh global detector pass. All eight reported events had positive-score target boxes without ID change. Remaining exceptions: RTMPose WB blank at 1092 and center step at 1122; CIGPose-M changed ID at 991 after two predicted frames. Box continuity cannot guarantee correct limbs.

Full aerial: adjacent primary changes 67→19; visible >100 px joint steps 880→610, visible half-frame steps 34→0, all half-frame steps 57→6. Scored wrist hits 354→369. Positive-score frames **fell** 16,088→15,926; blanking an incompatible subject can reduce coverage. Split 171–196: RTMW-X and RTMW3D each retain 26/26 frames, 14/14 wrists and 28/28 ankles (including weak joints). Full stage: 6,750 positive outputs both ways; zero ID changes; scored ankles 110→110, all ankle hits 129→127. Not all families improved on every landmark metric. RTMPose WB and CIGPose-M remain weak on stage. Keep the original presets available.
