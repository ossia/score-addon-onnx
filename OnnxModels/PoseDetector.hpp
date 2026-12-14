#pragma once
#include <Onnx/helpers/Detection.hpp>
#include <Onnx/helpers/MeshOps.hpp>
#include <Onnx/helpers/MhrModel.hpp>
#include <Onnx/helpers/ModelRole.hpp>
#include <Onnx/helpers/OneEuro.hpp>
#include <Onnx/helpers/OnnxBase.hpp>
#include <Onnx/helpers/PoseTracker.hpp>
#include <Onnx/helpers/ROI.hpp>
#include <Onnx/helpers/SkeletonFormats.hpp>
#include <Onnx/helpers/LandmarkPrediction.hpp>
#include <OnnxModels/ModelLoader.hpp>
#include <OnnxModels/PosePreprocess.hpp>
#include <OnnxModels/Utils.hpp>
#include <cmath>
#include <halp/controls.hpp>
#include <halp/file_port.hpp>
#include <halp/geometry.hpp>
#include <halp/layout.hpp>
#include <halp/meta.hpp>
#include <halp/texture.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace Onnx
{
struct OnnxRunContext;
}

namespace OnnxModels
{
struct Overlay; // ctx-backed software overlay renderer (CtxOverlay.hpp)

// Unified keypoint structure for all pose models
struct PoseKeypoint
{
  float x, y, z;       // z is 0 for 2D-only models
  float confidence;

  halp_field_names(x, y, z, confidence);
};

// Axis-aligned bounding box, normalized [0,1], top-left form.
struct BoundingBox
{
  float x{}, y{}, w{}, h{};
  halp_field_names(x, y, w, h);
};

struct DetectedPose
{
  std::vector<PoseKeypoint> keypoints; // empty for box-only detections
  // World-space 3D keypoints (meters, hip-origin) for models that emit them
  // (BlazePose full-body landmark's [1,117] world output; InstantHMR's
  // joints_3d re-centred on the pelvis = mid-hips, X right, Y down, Z
  // forward). Same joint order and confidences as `keypoints` (remapped with
  // them by the Skeleton control); empty when the model has no world output.
  // Crop-independent: never affine-mapped. One-Euro smoothed in metres when
  // Smoothing is on.
  std::vector<PoseKeypoint> world;
  float mean_confidence;
  int track_id = -1; // persistent ID across frames (-1 = untracked)
  BoundingBox box;   // always filled: detector box, or the keypoint bbox
  int class_id = -1; // detector class (-1 = n/a, e.g. landmark-only output)
  // --- 3D payload of human-mesh-recovery models (appended: field order of the
  //     reflected struct above is unchanged). Empty for every other model. ---
  // Camera-space position of the pose's world origin (metres, 3 floats: x
  // right, y down, z forward), so world[k] + translation is joint k in camera
  // space. Empty if the model has none.
  std::vector<float> translation;
  // Parametric body model parameters (e.g. MHR: 204 pose + 45 shape), in the
  // model's own order. Empty otherwise.
  std::vector<float> body_params;
  // Where the world origin (the pelvis) sits in the parametric body model's
  // own rig frame (metres, 3 floats, same axes as world). The body model's
  // rig origin is at translation - rig_offset in camera space (InstantHMR:
  // exactly its raw cam_trans), so a mesh evaluated from body_params, which
  // is rig-local, lands in camera space at mesh + translation - rig_offset.
  // Carried and smoothed as its own signal, so the mesh and the 3D keypoints
  // share the same smoothed translation and stay together under motion.
  // Empty when translation or body_params is.
  std::vector<float> rig_offset;

  halp_field_names(
      keypoints, world, mean_confidence, track_id, box, class_id, translation,
      body_params, rig_offset);
};

// Available pose estimation workflows
enum class PoseWorkflow
{
  Auto, // Automatic detection from model structure

  // Body pose
  BlazePose,     // MediaPipe BlazePose (33 keypoints, NHWC, direct landmarks)
  RTMPose_COCO,  // RTMPose COCO format (17 keypoints, NCHW, SimCC)
  RTMPose_Whole, // RTMPose WholeBody (133 keypoints, NCHW, SimCC)
  ViTPose,       // ViTPose (17 keypoints, NCHW, heatmaps)
  YOLOPose,      // YOLO Pose (17 keypoints, NCHW, direct output)
  AnimalPose,    // AP10K/APT36K quadruped (17 keypoints, RTMPose/ViTPose)

  // Hand
  MediaPipeHands, // MediaPipe Hands (21 keypoints, NHWC, direct landmarks)

  // Face
  FaceMesh,      // MediaPipe FaceMesh (468 keypoints, NHWC, direct landmarks)
  BlazeFace,     // BlazeFace detection (6 keypoints, NHWC, anchor-based)
  MobileFaceNet, // MobileFaceNet (68 dlib landmarks, NCHW)
  RTMPoseFace,   // RTMPose-Face (106 LaPa landmarks, NCHW square, SimCC)

  // Detection-only
  BoxDetection,  // Bounding boxes from the Detection Model (no landmark stage)

  // --- Appended: the combobox index is the preset value, keep it stable. ---
  // Human mesh recovery: InstantHMR (MHR70, 70 keypoints, top-down on a person
  // box) with a metric 3D payload: pelvis-relative world joints, the camera
  // translation and the MHR body parameters (204 pose + 45 shape).
  InstantHMR,
};

// ReID input preprocessing (the part not inferable from the ONNX graph).
// Auto picks by input size: 112->ArcFace, 128->RawBGR, else ImageNet-RGB.
enum class ReidPreprocess : uint8_t
{
  Auto,
  ImageNetRGB,  // (x/255 - mean)/std, RGB  (OSNet, FastReID)
  RawBGR,       // x in [0,255], BGR        (OpenVINO person/face-reid)
  RawRGB,       // x in [0,255], RGB
  ZeroOneRGB,   // x/255, RGB
  ArcFaceRGB,   // (x-127.5)/128, RGB       (ArcFace)
};

// Output visualization mode. Uniquely named (not "OutputMode") so it can't
// clash with the image/video nodes' OutputMode in the OnnxModels namespace.
enum class PoseRenderMode
{
  SkeletonOnImage, // Draw skeleton on top of input image
  SkeletonOnly,    // Draw skeleton on black background
};

// The single-pose outlets can follow a subject without modifying association.
enum class TargetLoss { Blank, Hold, Predict };
enum class PrimarySelection { Confidence, Largest, Follow, TrackID, Lock };
enum class CropOrientation { Auto, Detector, Inverted };

// Keypoint data output format
enum class KeypointOutputFormat
{
  Raw,       // Raw structured output (x, y, z, confidence per keypoint)
  XYArray,   // Flat xyxy array
  XYZArray,  // Flat xyzxyz array
  LineArray, // Flat xyz pairs for e.g. GL_LINES (x1,y1,z1,x2,y2,z2,...)
  WorldXYZArray, // Flat world-space xyz (meters, hip-origin) from models with a
                 // world-3D output (BlazePose family); falls back to the screen
                 // xyz when the model has none.
  // Bounding-box formats: normalized [0,1] image coordinates, 4 floats per
  // detection — the primary one on Geometry, every live one on Poses Geometry,
  // exactly like the keypoint formats. Note that a keypoint-less detection (Box
  // Detection workflow) falls back to the XYWH box in the keypoint formats too —
  // the box is then the only geometry the instance has.
  BoxXYWH,     // x, y, w, h    (top-left corner + size)
  BoxX1Y1X2Y2, // x1, y1, x2, y2 (top-left + bottom-right corners)
  // Full per-instance record: [track_id, class_id, box_x, box_y, box_w, box_h,
  // (x, y, z, confidence) * K]. Metadata included, no confidence filtering, and
  // the 6-float header alone for a keypoint-less (box-only) detection. This is
  // the layout Poses Geometry always had before the outlet became Data
  // Format-driven, so selecting it there reproduces that buffer exactly.
  Flattened,
  // --- Appended after Flattened: preset enum values stay stable. ---
  // Flat camera-space xyz (metres): world + translation per joint, so several
  // people land at their true relative placement. Filtered by Min Confidence
  // exactly like WorldXYZArray, and falls back to WorldXYZArray (world, else
  // screen xyz) when the model has no camera translation.
  CameraXYZArray,
  // Parametric body record per instance: the body model's rig origin in
  // camera space (3 floats, metres: translation - rig_offset, i.e. InstantHMR's
  // cam_trans; the translation itself when there is no rig_offset, zero if
  // absent) then the body model parameters (e.g. MHR 204 pose + 45 shape). A
  // rig-local mesh evaluated from those parameters lands at mesh + origin,
  // where the node's own mesh formats put it. Unfiltered and fixed-length per
  // model; nothing at all for a model without body params.
  BodyParams,
  // --- Appended after BodyParams: the body mesh (needs a Body Model file and
  //     a model with body parameters, i.e. InstantHMR; nothing otherwise).
  //     Metres, in the Mesh Space control's axes, camera-space placement (so
  //     several people keep their true relative positions), faces
  //     counter-clockwise seen from outside in either space. Unfiltered and
  //     fixed-length per Body Model file (its LOD). ---
  // Unindexed triangle soup, 9 floats per face: the xyz of its 3 corners.
  // Directly renderable as a plain vertex array (3 vertices per triangle).
  MeshTriangles,
  // The unique vertices, 3 floats each (the topology is fixed per LOD: the
  // faces index them in the Body Model file's order).
  MeshVertices,
  WorldXYZConfidence, // Fixed (metric x, y, z, confidence) for every world joint.
  XYConfidence, // Fixed x,y,confidence for every joint, including weak ones.
  XYZConfidence, // Fixed screen x,y, model z and confidence (including RTMW3D).
  // No triangles + smooth normals format: score's mesh objects recompute
  // normals from the soup.
};

// True for the formats whose Geometry payload is a bounding box, not keypoints.
inline constexpr bool isBoxFormat(KeypointOutputFormat f) noexcept
{
  return f == KeypointOutputFormat::BoxXYWH
         || f == KeypointOutputFormat::BoxX1Y1X2Y2;
}

// True for the body-mesh formats (their payload is a mesh, not keypoints).
inline constexpr bool isMeshFormat(KeypointOutputFormat f) noexcept
{
  return f == KeypointOutputFormat::MeshTriangles
         || f == KeypointOutputFormat::MeshVertices;
}

// Axes of the mesh Data Formats. Both are metres in camera space (camera at
// the origin); OpenGL is the Camera frame rotated 180 deg about X, so the
// winding stays counter-clockwise from outside.
enum class MeshSpace
{
  OpenGL, // X right, Y up, Z backward (toward the viewer): score's 3D objects
  Camera, // OpenCV / InstantHMR: X right, Y down, Z forward (into the scene)
};

// The model of one of the ONNX ports, built on the worker.
struct SpikePoseStream;
struct PoseModel
{
  std::shared_ptr<Onnx::OnnxRunContext> ctx;
  std::shared_ptr<SpikePoseStream> spike; // optional per-node recurrent tensors
  Onnx::ModelRole role; // Landmark and Detection models
  Onnx::ReidSpec reid;  // Re-identification model
};

// The worker's jobs: a load or a free per model port.
struct PoseJob
{
  ModelJob<const PoseModel> landmark, detector, reid;
  ModelJob<const Onnx::Mhr::Model> body;
};

// A short-lived, detector-anchored window. Never infer absolute scale from a
// model which may simply regress the extent of the crop it was given.
struct LandmarkWindow
{
  Onnx::ROI::Rect rect;
  Onnx::Vec2 offset{};
  float score{};
  double confirmed{-1.};
  Onnx::Vec2 anchorSize{}; // raw detector extent before aspect-ratio padding
  float quality{};
};

// Box tracking has no landmark batch, ROI array or mesh slots to budget.
inline constexpr int maxTrackedBoxes = 128;
inline constexpr int instanceBudget(PoseWorkflow workflow, int requested)
{
  return std::clamp(requested, 1, workflow == PoseWorkflow::BoxDetection ? maxTrackedBoxes : 16);
}

// One previous sample per published identity. Only adjacent observations may
// contribute motion; never infer speed from a birth, a hold or a reappearance.
struct CrowdSummary
{
  struct Sample
  {
    int id;
    float x, y;
  };
  std::array<Sample, maxTrackedBoxes> previous;
  int size{};
  double time{};
  void update(std::span<const DetectedPose> poses, double now, std::vector<float>& out);
};

struct PoseDetector : OnnxObject
{
public:
  halp_meta(name, "Pose Detector");
  halp_meta(c_name, "pose_detector");
  halp_meta(category, "AI/Computer Vision");
  halp_meta(author, "MediaPipe, MMPose, InstantHMR (MHR), ONNX Runtime");
  halp_meta(
      description,
      "Unified keypoint detection for body pose, hands, and face landmarks, "
      "plus bounding-box object detection and multi-object tracking. "
      "InstantHMR adds 3D human mesh recovery: MHR70 keypoints, metric "
      "pelvis-relative joints, their camera-space placement (perspective "
      "camera, principal point at the frame centre, focal = the frame "
      "diagonal in pixels) and the MHR body parameters");
  halp_meta(uuid, "f8e7d6c5-b4a3-4291-8c0d-1e2f3a4b5c6d");
  halp_meta(manual_url, "https://ossia.io/score-docs/processes/ai-recognition.html")

  struct ins
  {
    halp::texture_input<"In"> image;
    ModelPort<"Landmark Model"> model;

    struct : halp::combobox_t<"Workflow", PoseWorkflow>
    {
      halp_meta(description, "Auto detects the model structure. Choose a workflow to disambiguate models or select box-only output.");

    } workflow;

    // Shown as "Preview Mode": it only affects the "Out" preview image. Presets
    // address ports by index, so the rename keeps them working.
    struct : halp::enum_t<PoseRenderMode, "Preview Mode">
    {
      halp_meta(
          description,
          "Background of the preview image: the input frame, or black (Skeleton "
          "Only, e.g. for an OpenPose ControlNet).");
    } output_mode;

    struct : halp::hslider_f32<"Min Confidence", halp::range{0., 1., 0.3}>
    {
      halp_meta(
          description,
          "Detection / keypoint acceptance threshold: instances and joints below "
          "this score are dropped. Also gates which instances get tracked.");
    } min_confidence;

    struct : halp::toggle<"Draw Skeleton">
    {
      halp_meta(
          description, "Draw the skeleton bone lines connecting the keypoints.");
      bool value = true;
    } draw_skeleton;

    struct : halp::enum_t<KeypointOutputFormat, "Data Format">
    {
      halp_meta(
          description,
          "Layout of the Geometry outlets, for GPU rendering: flat keypoint "
          "arrays (XYConfidence retains every joint), bone lines, the detection "
          "bounding box (XYWH / X1Y1X2Y2, "
          "normalized [0,1]), Flattened — the full per-instance record "
          "(ids + box + keypoints) — or, for 3D models, World XYZ (metres, "
          "hip-origin), World XYZ Confidence (one xyzw per joint; w is confidence, "
          "no filtering or screen fallback), Camera XYZ (metres, camera space: world + the model's "
          "camera translation) and Body Params (the body model's rig origin in "
          "camera space, then the parametric body parameters: a mesh evaluated "
          "from them lands at mesh + origin), and with a Body Model file the body mesh (triangle "
          "soup or unique vertices, metres in the Mesh Space axes). Geometry carries the primary detection, Poses Geometry "
          "one slot per tracked instance.");
    } data_format;


    ModelPort<"Detection Model"> det_model;

    struct : halp::toggle<"Track ROI">
    {
      halp_meta(
          description,
          "Follow landmarks between detections for two-stage models and MoveNet. "
          "Not applicable to end-to-end detectors (YOLO, RTMO).");
      bool value = false;
    } track_roi;

    struct : halp::toggle<"Smoothing">
    {
      halp_meta(description, "Temporal One-Euro smoothing of keypoints");
      bool value = true;
    } smoothing;

    struct : halp::hslider_f32<"Smoothing Amount", halp::range{0., 5., 0.5}>
    {
      halp_meta(description, "0–1: original response. 1–5: progressively steadier joints with more motion lag.");
    } smoothing_amount;

    struct : halp::toggle<"Track IDs">
    {
      halp_meta(
          description,
          "Track every person/hand/face across frames and emit them all with a "
          "persistent ID and per-ID color. Single-stage models such as RTMO do not "
          "require a separate Detection Model.");
      bool value = false;
    } track_ids;

    struct : halp::spinbox_i32<"Max Instances", halp::range{1, maxTrackedBoxes, 5}>
    {
      halp_meta(
          description,
          "Max simultaneous outputs by score. Up to 128 for Box Detection; pose and mesh workflows cap at 16.");
    } max_instances;

    struct : halp::spinbox_i32<"Detector Cadence", halp::range{1, 30, 4}>
    {
      halp_meta(
          description,
          "Track ROI: re-run the detector every N frames; reuse per-track ROIs "
          "in between (1 = detect every frame). Also applies to single top-down "
          "models; MediaPipe single-subject models re-detect on loss.");
    } detector_cadence;

    ModelPort<"Re-ID Model"> reid_model;

    struct : halp::toggle<"Re-ID">
    {
      halp_meta(
          description,
          "Blend an appearance embedding (any ReID model in the Re-ID Model "
          "port) into tracking so IDs survive long occlusion / re-entry. "
          "Track IDs only.");
      bool value = false;
    } reid;

    struct : halp::hslider_f32<"Re-ID Weight", halp::range{0., 1., 0.25}>
    {
      halp_meta(description, "How strongly appearance influences association.");
    } reid_weight;

    struct : halp::enum_t<ReidPreprocess, "Re-ID Preprocess">
    {
      halp_meta(
          description,
          "Input normalization for the Re-ID model (not inferable from the "
          "graph). Auto guesses from input size.");
    } reid_preprocess;

    // Appended after reid_preprocess to keep existing presets' port indices
    // (1..17) stable; these two are 18 and 19.
    struct : halp::toggle<"Draw Boxes">
    {
      halp_meta(
          description,
          "Draw each instance's bounding box (always on in Box Detection).");
      bool value = false;
    } draw_boxes;

    struct : halp::spinbox_i32<"Detection Class", halp::range{-1, 90, -1}>
    {
      halp_meta(
          description,
          "Keep only this class id of a multi-class detector; ignored by "
          "single-class detectors. Box Detection: -1 = all classes. Two-stage: "
          "the class to crop for the landmark model; -1 = by its domain "
          "(body 0, then hand 2 / face 3 on body-head-hand(-face) detectors).");
    } detection_class;

    struct : halp::toggle<"Draw Landmarks">
    {
      halp_meta(
          description,
          "Draw the keypoint dots (independent of the skeleton lines).");
      bool value = true;
    } draw_landmarks;

    // --- Tracking plausibility gates (anti-jitter; Track IDs only) ---
    struct : halp::combobox_t<"Motion Gate", Onnx::Track::MotionGate>
    {
      halp_meta(
          description,
          "Reject an id->detection match that is an implausible jump: None, "
          "MaxSpeed (observed center speed), or Mahalanobis "
          "(Kalman gating distance, gap-aware). Use Joint Gate for individual landmarks.");
    } motion_gate;

    struct : halp::hslider_f32<"Max Speed", halp::range{0.25, 6., 2.}>
    {
      halp_meta(
          description,
          "Maximum center displacement in box sizes per 1/30 second, "
          "scaled by measured time since last observation. Lower = stricter.");
    } max_speed;

    struct : halp::toggle<"Birth Gate">
    {
      halp_meta(
          description,
          "Suppress spurious new ids whose box sits mostly inside an existing "
          "tracked person (e.g. a raised arm read as a second person).");
      bool value = true;
    } birth_gate;

    struct : halp::toggle<"Strict Confirmation">
    {
      halp_meta(
          description,
          "Delete a tentative id the first frame it fails to re-appear "
          "(DeepSORT n_init), so a one-frame detection never persists.");
      bool value = false;
    } strict_confirm;

    struct : halp::combobox_t<"Skeleton", Onnx::Skel::TargetSkeleton>
    {
      halp_meta(
          description,
          "Remap output keypoints (overlay + ports) to a standard skeleton "
          "layout. Native = the model's own layout; unsupported (e.g. animal "
          "-> human) falls back to Native.");
    } skeleton_type;

    // Appended last to keep existing presets' port indices stable.
    struct : halp::file_port<"Class Names File">
    {
      halp_meta(
          description,
          "Box Detection: a text file with one class name per line, used to "
          "label boxes instead of the numeric id. Empty = built-in COCO-80.");
    } class_file;

    struct : halp::spinbox_i32<"Track Memory", halp::range{1, 300, 30}>
    {
      halp_meta(
          description,
          "Track IDs: how many frames a lost track is kept alive (Kalman-coasted) "
          "before it is dropped (~ frames-per-second = ~1s at 30). Higher = an id "
          "survives longer occlusions but may stick to a stale position.");
    } track_memory;

    struct : halp::spinbox_i32<"Re-ID Memory", halp::range{0, 18000, 1800}>
    {
      halp_meta(
          description,
          "Re-ID: how many frames a DEPARTED person's appearance is remembered "
          "so they re-acquire their id when they return to frame (~30-60s at 30 "
          "fps). 0 = no long-term gallery. Needs Re-ID on.");
    } reid_memory;

    struct : halp::hslider_f32<"Re-ID Margin", halp::range{0., 0.5, 0.1}>
    {
      halp_meta(
          description,
          "Re-ID ambiguity guard: the best remembered identity must beat the "
          "second-best by at least this appearance margin before a returning "
          "person re-acquires its id. Higher = stricter, avoids swapping "
          "near-identical people (same uniform); 0 = off.");
    } reid_margin;

    // Appended last to keep existing presets' port indices stable (id 30).
    struct : halp::spinbox_i32<"Detection Hold", halp::range{0, 60, 6}>
    {
      halp_meta(
          description,
          "Keep showing the last detection for up to this many frames after it "
          "is momentarily lost (a detector miss or a low-confidence frame) "
          "instead of blanking immediately. Bridges 1-2 frame dropouts so "
          "poses/boxes stop blinking. Applies to single detections and (as the "
          "coast window) to tracked instances. 0 = blank immediately.");
    } hold_frames;

    // --- Body mesh (appended last to keep existing presets' port indices
    //     stable). Only models with body parameters use them (InstantHMR). ---
    // Binary (mmap view): a text view would mangle it, and the fine LODs are large.
    struct : halp::file_port<"Body Model", halp::mmap_file_view>
    {
      halp_meta(extensions, "*.mhrbin");
      halp_meta(
          description,
          "An MHR body model (.mhrbin, made from Meta's MHR assets with "
          "tools/mhr_export.py; the LOD is the file's). Turns InstantHMR's "
          "body parameters into each person's mesh, for the Mesh Data Formats, "
          "Draw Mesh and Mesh Keypoints. Empty = no mesh.");
    } body_model;

    struct : halp::toggle<"Mesh Keypoints">
    {
      halp_meta(
          description,
          "With a Body Model: replace the 3D keypoints (and the 2D ones, by "
          "projecting through the model's camera) with the MHR70 keypoints of "
          "the mesh, so they sit exactly on it. Off = the model's own "
          "keypoint heads (a few cm apart from the mesh).");
      bool value = false;
    } mesh_keypoints;

    struct : halp::enum_t<MeshSpace, "Mesh Space">
    {
      halp_meta(
          description,
          "Axes of the mesh Data Formats: OpenGL (Y up, Z toward the viewer, "
          "like score's 3D scenes) or Camera (OpenCV: Y down, Z forward, like "
          "Camera XYZ). Metres, camera at the origin, in both.");
    } mesh_space;

    struct : halp::toggle<"Draw Mesh">
    {
      halp_meta(
          description,
          "With a Body Model: draw each person's mesh (shaded, in its track "
          "colour) on the output image, under the skeleton.");
      bool value = false;
    } draw_mesh;

    // Appended last to keep existing presets' port indices stable (id 35).
    struct : halp::spinbox_i32<"Detector Tiles", halp::range{1, 4, 1}>
    {
      halp_meta(
          description,
          "Also run the Detection Model on overlapping square tiles of the "
          "frame, this many rows of them, to find small subjects (hands, faces "
          "far from the camera) the whole-frame pass misses. 1 = whole frame "
          "only. Each tile is one more detector run: pair with Track ROI and "
          "a Detector Cadence above 1 to amortize it.");
    } detector_tiles;

    // Appended last to keep existing presets' port indices stable (id 36).
    struct : halp::hslider_f32<"Min Size", halp::range{0., 0.2, 0.}>
    {
      halp_meta(
          description,
          "Drop instances smaller than this, the square root of their keypoints' "
          "box area as a fraction of the frame height: tiny false detections "
          "far in the background, and collapsed keypoints. 0 = off.");
    } min_size;

    // Appended last to keep existing presets' port indices stable (id 37).
    struct : halp::hslider_f32<"Line Width", halp::range{0.25, 8., 1.}>
    {
      halp_meta(
          description,
          "Thickness of the preview's skeleton lines, boxes and keypoint dots, "
          "as a multiple of their default size.");
    } line_width;

    // Appended: do not move the preset indices of the existing controls.
    struct : halp::enum_t<Onnx::Temporal::Method, "Temporal Estimator">
    {
      halp_meta(
          description,
          "Optional native joint outlet only. Preview, Geometry, One Euro and "
          "tracking stay live.");
    } temporal_method;
    struct : halp::hslider_f32<"Lookahead (ms)", halp::range{0., 50., 0.}>
    {
      halp_meta(
          description,
          "Maximum future evidence for the temporal outlet, not a delay added "
          "to inference.");
    } lookahead;

    struct : halp::enum_t<PrimarySelection, "Primary Subject">
    {
      halp_meta(description, "Track IDs: select Detection and Geometry by confidence, "
          "largest box, follow the largest with size hysteresis, or require a specific ID. "
          "Lock acquires the largest subject and requires compatible position and size to reacquire. Switch modes to release. Poses includes all tracks unless Focus Inference is enabled.");
    } primary_selection;
    struct : halp::spinbox_i32<"Subject ID", halp::range{0, 1000000, 1}>
    {
      halp_meta(description, "TrackID mode only. No primary output when this ID is absent.");
    } subject_id;
    struct : halp::toggle<"Preview Primary Only">
    {
      halp_meta(description, "Draw only the selected subject, without hiding other tracks from the data outlets.");
      bool value = false;
    } preview_primary;
    struct : halp::toggle<"SimCC Peak Scores">
    {
      halp_meta(description, "For SimCC models trained with raw target peaks, use the weaker "
          "X/Y peak instead of sigmoid logits. Retune Min Confidence for this scale. "
          "CIGPose already uses peaks. Explicit model metadata takes priority.");
      bool value = false;
    } simcc_peaks;
    struct : halp::enum_t<CropOrientation, "Crop Orientation">
    {
      halp_meta(description, "Track ROI on top-down landmarks: Auto follows COCO torso inversion; "
          "Detector retains detector alignment; Inverted adds a half-turn. Does not rotate camera-conditioned 3D or MediaPipe crops.");
    } crop_orientation;

    struct : halp::toggle<"Joint Gate">
    {
      halp_meta(description, "Reject isolated landmark jumps before smoothing. Works with or without Track IDs. Rejected joints have zero confidence.");
      bool value = false;
    } joint_gate;
    struct : halp::hslider_f32<"Joint Speed", halp::range{0.5, 20., 6.}>
    {
      halp_meta(description, "Joint Gate: approximate subject sizes per second relative to subject motion. Lower rejects more fast gestures.");
    } joint_speed;
    struct : halp::toggle<"Re-ID Overrides Gate">
    {
      halp_meta(description, "Allow a strong appearance match to bypass the track motion gate, not the joint gate.");
      bool value = true;
    } reid_override;
    struct : halp::enum_t<TargetLoss, "Target Loss">
    {
      halp_meta(description, "Follow or Lock: blank the primary outputs, hold, or extrapolate screen position while waiting. Held and predicted samples have zero confidence.");
    } target_loss;
    struct : halp::spinbox_i32<"Follow Grace (ms)", halp::range{0, 2000, 0}>
    {
      halp_meta(description, "How long Follow waits for a missing ID before selecting another. Lock uses this only for Hold/Predict, then blanks without releasing.");
    } follow_grace;
    struct : halp::toggle<"Validate SimCC">
    {
      halp_meta(description, "Reject padded or saturated coordinates, discount competing peaks, and use detector evidence for instance scores. Combine with SimCC Peak Scores for raw peak exports.");
      bool value = false;
    } validate_simcc;
    struct : halp::hslider_f32<"SimCC Peak Scale", halp::range{0.1, 10., 1.}>
    {
      halp_meta(description, "Raw peak corresponding to full confidence, before clipping. Only affects peak scores. Use 1 for native MMPose scores.");
    } peak_scale;
    struct : halp::toggle<"Landmark Priority">
    {
      halp_meta(description, "Track ROI: keep a supported top-down crop through detector misses and inconsistent replacements. Follow protects the current ID against oversized challengers.");
      bool value = false;
    } landmark_priority;
    struct : halp::toggle<"Bilateral Correction">
    {
      halp_meta(description, "Joint Gate: compare mirrored chain assignments before smoothing. Requires recent confident measurements of both sides.");
      bool value = false;
    } bilateral;

    // Append only: old presets store absolute port indices.
    struct : halp::enum_t<Onnx::Prediction::Mode, "Joint Loss">
    {
      halp_meta(description, "Fill short gaps in Prediction Geometry only. Enable to also reconstruct bracketed gaps in Temporal Geometry. Never feeds tracking or One Euro.");
    } joint_loss;
    struct : halp::hslider_f32<"Prediction Threshold", halp::range{0., 1., 0.}>
    {
      halp_meta(description, "Zero follows Min Confidence. Weaker or rejected points are not measurements.");
    } prediction_threshold;
    halp::hslider_f32<"Prediction Horizon (ms)", halp::range{0., 500., 100.}> prediction_horizon;
    halp::hslider_f32<"Velocity Half-Life (ms)", halp::range{10., 500., 100.}> velocity_half_life;
    halp::hslider_f32<"Regression History (ms)", halp::range{10., 300., 80.}> velocity_history;
    halp::hslider_f32<"Recovery (ms)", halp::range{0., 200., 35.}> prediction_recovery;
    struct : halp::toggle<"Preview Prediction">
    {
      halp_meta(description, "Mark predicted and held native joints. Does not change Geometry or Detection.");
      bool value = false;
    } preview_prediction;
    struct : halp::toggle<"Local Redetection">
    {
      halp_meta(description, "Lock with Track ROI: search a local image region when the target crop is lost. May run one additional detector pass.");
      bool value = false;
    } local_redetection;
    struct : halp::hslider_f32<"Min Lock Span", halp::range{0., 1., 0.}>
    {
      halp_meta(description, "Lock only: minimum longer box side in frame heights. Smaller subjects remain in Poses. Zero disables the floor.");
    } lock_span;
    struct : halp::spinbox_i32<"Search Delay (ms)", halp::range{0, 2000, 550}>
    {
      halp_meta(description, "Local Redetection with Landmark Priority: wait this long after detector confirmation while landmarks still support the crop. Missing crops retry immediately.");
    } search_delay;
    struct : halp::toggle<"Adaptive Refresh">
    {
      halp_meta(description, "Track ROI: outside Lock, defer periodic detection for stable Priority or fully occupied hand crops. Retry recent FaceMesh and BlazePose crops on loss. Discovery of new subjects may take longer.");
      bool value = false;
    } adaptive_refresh;
    struct : halp::toggle<"Focus Inference">
    {
      halp_meta(description, "Two-stage Lock with Track ROI: after acquisition skip unrelated landmark crops. Poses and native outlets will omit bystanders. Leave off for multi-person mappings.");
      bool value = false;
    } focus_inference;

    struct : halp::combobox_t<"Detector Input", PixelInput>
    {
      halp_meta(description, "Detection Model pixel order and scaling. Auto uses the model contract or family defaults. Raw 0-255 for embedded normalization.");
    } detector_input;
    struct : halp::combobox_t<"Landmark Input", PixelInput>
    {
      halp_meta(description, "Landmark Model pixel order and scaling, including single-stage models. Leave on Auto unless the export requires a different transform.");
    } landmark_input;
    struct : halp::lineedit<"Detector Mean / Std", "0 0 0 1 1 1">
    {
      halp_meta(description, "Custom only. Three means then three positive divisors, space separated, in tensor channel order and 0-255 units. Invalid input uses Auto.");
    } detector_stats;
    struct : halp::lineedit<"Landmark Mean / Std", "0 0 0 1 1 1">
    {
      halp_meta(description, "Custom only. Three means then three positive divisors, space separated, in tensor channel order and 0-255 units. Invalid input uses Auto.");
    } landmark_stats;

  } inputs;

  struct
  {
    halp::texture_output<"Out"> image;

    struct
    {
      halp_meta(name, "Detection");
      std::optional<DetectedPose> value;
    } detection;

    struct
    {
      halp_meta(name, "Geometry");
      std::vector<float> value;
    } geometry;

    // --- Multi-instance outputs (populated when Track IDs is on) ---
    struct
    {
      halp_meta(name, "Poses");
      std::vector<DetectedPose> value; // every tracked instance, each w/ track_id
    } poses;

    struct
    {
      halp_meta(name, "Poses Geometry");
      // Fixed-stride, zero-padded: Max Instances slots, each holding one
      // instance's geometry in the current Data Format — the same payload the
      // Geometry outlet emits for a single pose. Purely geometric (track ids and
      // classes live on the Poses outlet) EXCEPT in the Flattened format, which
      // is the legacy [track_id, class_id, box, keypoints] record, and
      // BodyParams (rig origin + parametric body parameters). The stride is
      // the longest payload of the frame, so slot i always starts at
      // i * (size / Max Instances), and count gives the number of live slots.
      std::vector<float> value;
    } poses_geometry;

    struct
    {
      halp_meta(name, "Count");
      int value{}; // number of live tracked instances this frame
    } count;

    halp::val_port<"Temporal Geometry", std::vector<float>> temporal_geometry;
    halp::val_port<"Frame Interval (ms)", float> frame_interval;
    halp::val_port<"Temporal Age (ms)", float> temporal_age;
    halp::val_port<"Temporal Time (s)", double> temporal_time;
    halp::val_port<"Prediction Geometry", std::vector<float>> prediction_geometry;
    halp::val_port<"Prediction Status", std::vector<float>> prediction_status;
    halp::val_port<"Temporal Status", std::vector<float>> temporal_status;
    // Appended: do not shift the ports saved in older documents.
    halp::val_port<"Crowd", std::vector<float>> crowd;
  } outputs;

// The score section layouts and halp::look arrived together. Standalone
// bindings pin an older Avendish and only need the ports, not this node UI.
#if __has_include(<score/graphics/layouts/GraphicsStripDetailLayout.hpp>)
  // The node layout is independent of the serialized inlet order above.
  // Use stable sections: changing a mode must not move ports or cable anchors.
  struct ui
  {
    halp_meta(name, "Pose Detector")
    halp_meta(layout, halp::layouts::tabs)
    halp_meta(background, halp::colors::background_dark)

    using Primary = PrimarySelection;
    using Method = Onnx::Temporal::Method;
    using Loss = Onnx::Prediction::Mode;
    static constexpr halp::look combo{.widget = halp::control_widget::combo};
    static constexpr auto predictionEnabled()
    {
      return halp::enabled_when<
          &ins::joint_loss, Loss::Hold, Loss::Subject, Loss::Velocity, Loss::Damped,
          Loss::AlphaBeta, Loss::Regression, Loss::Kalman, Loss::Articulated,
          Loss::Angular, Loss::IMM>{};
    }

    struct
    {
      halp_meta(name, "Models")
      halp_meta(layout, halp::layouts::hbox)
      halp_meta(spacing, 8.)
      struct
      {
        halp_meta(name, "Pipeline")
        halp_meta(layout, halp::layouts::section)
        halp_meta(background, halp::colors::background_mid)
        halp::item<&ins::model> model;
        halp::item<&ins::det_model> det_model;
        halp::item<&ins::workflow> workflow;
        halp::item<&ins::landmark_input> landmark_input;
        struct
        {
          halp_meta(layout, halp::layouts::vbox)
          static constexpr auto condition()
          {
            return halp::enabled_when<
                &ins::landmark_input, PixelInput::RGB_Custom, PixelInput::BGR_Custom>{};
          }
          halp::item<&ins::landmark_stats, halp::label_as("Mean / Std")> stats;
        } custom;
      } pipeline;
      struct
      {
        halp_meta(name, "Object detection")
        halp_meta(layout, halp::layouts::section)
        halp_meta(background, halp::colors::background_mid)
        halp::item<&ins::detection_class> detection_class;
        halp::item<&ins::class_file> class_file;
        halp::item<&ins::detector_tiles> detector_tiles;
        halp::item<&ins::detector_input> detector_input;
        struct
        {
          halp_meta(layout, halp::layouts::vbox)
          static constexpr auto condition()
          {
            return halp::enabled_when<
                &ins::detector_input, PixelInput::RGB_Custom, PixelInput::BGR_Custom>{};
          }
          halp::item<&ins::detector_stats, halp::label_as("Mean / Std")> stats;
        } custom;
      } objects;
      struct
      {
        halp_meta(name, "Decoder overrides")
        halp_meta(layout, halp::layouts::section)
        halp_meta(background, halp::colors::background_mid)
        halp::item<&ins::simcc_peaks> simcc_peaks;
        halp::item<&ins::peak_scale> peak_scale;
        halp::item<&ins::validate_simcc> validate_simcc;
      } advanced;
    } models_tab;

    struct
    {
      halp_meta(name, "Tracking")
      halp_meta(layout, halp::layouts::hbox)
      halp_meta(spacing, 8.)
      struct
      {
        halp_meta(name, "Detections")
        halp_meta(layout, halp::layouts::section)
        halp_meta(background, halp::colors::background_mid)
        halp::item<&ins::min_confidence> min_confidence;
        halp::item<&ins::min_size> min_size;
        halp::item<&ins::hold_frames, halp::label_as("Hold (frames)")> hold_frames;
      } accept;
      struct
      {
        halp_meta(name, "Identities")
        halp_meta(layout, halp::layouts::section)
        halp_meta(background, halp::colors::background_mid)
        halp::item<&ins::max_instances> max_instances;
        halp::item<&ins::track_ids> track_ids;
        struct
        {
          halp_meta(layout, halp::layouts::vbox)
          static constexpr auto condition()
          {
            return halp::enabled_when<&ins::track_ids, true>{};
          }
          halp::item<&ins::track_memory, halp::label_as("Memory (frames)")> track_memory;
          halp::item<&ins::birth_gate> birth_gate;
          halp::item<&ins::strict_confirm> strict_confirm;
        } multi;
      } tracks;
      struct
      {
        halp_meta(name, "Primary output")
        halp_meta(layout, halp::layouts::section)
        halp_meta(background, halp::colors::background_mid)
        halp::item<&ins::primary_selection, combo> primary_selection;
        struct
        {
          halp_meta(layout, halp::layouts::vbox)
          static constexpr auto condition()
          {
            return halp::enabled_when<&ins::track_ids, true>{};
          }
          struct
          {
            halp_meta(layout, halp::layouts::vbox)
            static constexpr auto condition()
            {
              return halp::enabled_when<&ins::primary_selection, Primary::TrackID>{};
            }
            halp::item<&ins::subject_id> subject_id;
          } exact;
          struct
          {
            halp_meta(layout, halp::layouts::vbox)
            static constexpr auto condition()
            {
              return halp::enabled_when<&ins::primary_selection, Primary::Follow, Primary::Lock>{};
            }
            halp::item<&ins::target_loss, combo> target_loss;
            halp::item<&ins::follow_grace> follow_grace;
          } loss;
          struct
          {
            halp_meta(layout, halp::layouts::vbox)
            static constexpr auto condition()
            {
              return halp::enabled_when<&ins::primary_selection, Primary::Lock>{};
            }
            halp::item<&ins::lock_span> lock_span;
          } size;
        } tracked;
      } subject;
    } tracking_tab;

    struct
    {
      halp_meta(name, "Crops")
      halp_meta(layout, halp::layouts::hbox)
      halp_meta(spacing, 8.)
      struct
      {
        halp_meta(name, "Landmark crop")
        halp_meta(layout, halp::layouts::section)
        halp_meta(background, halp::colors::background_mid)
        halp::item<&ins::track_roi> track_roi;
        struct
        {
          halp_meta(layout, halp::layouts::vbox)
          static constexpr auto condition()
          {
            return halp::enabled_when<&ins::track_roi, true>{};
          }
          halp::item<&ins::crop_orientation, combo> crop_orientation;
          halp::item<&ins::landmark_priority> landmark_priority;
        } framing;
      } feedback;
      struct
      {
        halp_meta(name, "Inference")
        halp_meta(layout, halp::layouts::section)
        halp_meta(background, halp::colors::background_mid)
        static constexpr auto condition()
        {
          return halp::enabled_when<&ins::track_roi, true>{};
        }
        halp::item<&ins::detector_cadence> detector_cadence;
        struct
        {
          halp_meta(layout, halp::layouts::vbox)
          static constexpr auto condition()
          {
            return halp::enabled_when<
                &ins::primary_selection, Primary::Confidence, Primary::Largest,
                Primary::Follow, Primary::TrackID>{};
          }
          halp::item<&ins::adaptive_refresh> adaptive_refresh;
        } refresh;
      } schedule;
      struct
      {
        halp_meta(name, "Lock recovery")
        halp_meta(layout, halp::layouts::section)
        halp_meta(background, halp::colors::background_mid)
        static constexpr auto condition()
        {
          return halp::enabled_when<&ins::primary_selection, Primary::Lock>{};
        }
        struct
        {
          halp_meta(layout, halp::layouts::vbox)
          static constexpr auto condition()
          {
            return halp::enabled_when<&ins::track_ids, true>{};
          }
          struct
          {
            halp_meta(layout, halp::layouts::vbox)
            static constexpr auto condition()
            {
              return halp::enabled_when<&ins::track_roi, true>{};
            }
            halp::item<&ins::focus_inference> focus_inference;
            halp::item<&ins::local_redetection> local_redetection;
            struct
            {
              halp_meta(layout, halp::layouts::vbox)
              static constexpr auto condition()
              {
                return halp::enabled_when<&ins::local_redetection, true>{};
              }
              struct
              {
                halp_meta(layout, halp::layouts::vbox)
                static constexpr auto condition()
                {
                  return halp::enabled_when<&ins::landmark_priority, true>{};
                }
                halp::item<&ins::search_delay> search_delay;
              } support;
            } delay;
          } focused;
        } tracking;
      } search;
    } crops_tab;

    struct
    {
      halp_meta(name, "Motion")
      halp_meta(layout, halp::layouts::hbox)
      halp_meta(spacing, 8.)
      struct
      {
        halp_meta(name, "Track motion")
        halp_meta(layout, halp::layouts::section)
        halp_meta(background, halp::colors::background_mid)
        static constexpr auto condition()
        {
          return halp::enabled_when<&ins::track_ids, true>{};
        }
        halp::item<&ins::motion_gate> motion_gate;
        struct
        {
          halp_meta(layout, halp::layouts::vbox)
          static constexpr auto condition()
          {
            return halp::enabled_when<&ins::motion_gate, Onnx::Track::MotionGate::MaxSpeed>{};
          }
          halp::item<&ins::max_speed> max_speed;
        } speed;
        struct
        {
          halp_meta(layout, halp::layouts::vbox)
          static constexpr auto condition()
          {
            return halp::enabled_when<&ins::reid, true>{};
          }
          halp::item<&ins::reid_override> reid_override;
        } bypass;
      } tracks;
      struct
      {
        halp_meta(name, "Joint motion")
        halp_meta(layout, halp::layouts::section)
        halp_meta(background, halp::colors::background_mid)
        halp::item<&ins::joint_gate> joint_gate;
        struct
        {
          halp_meta(layout, halp::layouts::vbox)
          static constexpr auto condition()
          {
            return halp::enabled_when<&ins::joint_gate, true>{};
          }
          halp::item<&ins::joint_speed> joint_speed;
          halp::item<&ins::bilateral> bilateral;
        } validation;
      } joints;
      struct
      {
        halp_meta(name, "Appearance")
        halp_meta(layout, halp::layouts::section)
        halp_meta(background, halp::colors::background_mid)
        static constexpr auto condition()
        {
          return halp::enabled_when<&ins::track_ids, true>{};
        }
        halp::item<&ins::reid_model> reid_model;
        halp::item<&ins::reid> reid;
        struct
        {
          halp_meta(layout, halp::layouts::vbox)
          static constexpr auto condition()
          {
            return halp::enabled_when<&ins::reid, true>{};
          }
          halp::item<&ins::reid_preprocess, combo> reid_preprocess;
          halp::item<&ins::reid_weight> reid_weight;
          halp::item<&ins::reid_memory, halp::label_as("Memory (frames)")> reid_memory;
          halp::item<&ins::reid_margin> reid_margin;
        } parameters;
      } appearance;
    } motion_tab;

    struct
    {
      halp_meta(name, "Timing")
      halp_meta(layout, halp::layouts::hbox)
      halp_meta(spacing, 8.)
      struct
      {
        halp_meta(name, "Filtering")
        halp_meta(layout, halp::layouts::section)
        halp_meta(background, halp::colors::background_mid)
        halp::item<&ins::smoothing> smoothing;
        struct
        {
          halp_meta(layout, halp::layouts::vbox)
          static constexpr auto condition()
          {
            return halp::enabled_when<&ins::smoothing, true>{};
          }
          halp::item<&ins::smoothing_amount, halp::label_as("Amount")> smoothing_amount;
        } strength;
        halp::item<&ins::temporal_method, combo> temporal_method;
        struct
        {
          halp_meta(layout, halp::layouts::vbox)
          static constexpr auto condition()
          {
            return halp::enabled_when<
                &ins::temporal_method, Method::KalmanRTS, Method::RobustPolynomial,
                Method::Linear, Method::Hermite>{};
          }
          halp::item<&ins::lookahead> lookahead;
        } delay;
      } filter;
      struct
      {
        halp_meta(name, "Prediction")
        halp_meta(layout, halp::layouts::section)
        halp_meta(background, halp::colors::background_mid)
        halp::item<&ins::joint_loss> joint_loss;
        struct
        {
          halp_meta(layout, halp::layouts::vbox)
          static constexpr auto condition()
          {
            return predictionEnabled();
          }
          halp::item<&ins::prediction_threshold, halp::label_as("Threshold")> prediction_threshold;
          halp::item<&ins::prediction_horizon, halp::label_as("Horizon (ms)")> prediction_horizon;
          halp::item<&ins::prediction_recovery> prediction_recovery;
        } predict;
      } gaps;
      struct
      {
        halp_meta(name, "Velocity")
        halp_meta(layout, halp::layouts::section)
        halp_meta(background, halp::colors::background_mid)
        struct
        {
          halp_meta(layout, halp::layouts::vbox)
          static constexpr auto condition()
          {
            return halp::enabled_when<
                &ins::joint_loss, Loss::Damped, Loss::Kalman, Loss::Articulated,
                Loss::Angular, Loss::IMM>{};
          }
          halp::item<&ins::velocity_half_life, halp::label_as("Half-life (ms)")> velocity_half_life;
        } decay;
        struct
        {
          halp_meta(layout, halp::layouts::vbox)
          static constexpr auto condition()
          {
            return halp::enabled_when<&ins::joint_loss, Loss::Regression>{};
          }
          halp::item<&ins::velocity_history, halp::label_as("Fit window (ms)")> velocity_history;
        } regression;
      } velocity;
    } timing_tab;

    struct
    {
      halp_meta(name, "Output")
      halp_meta(layout, halp::layouts::hbox)
      halp_meta(spacing, 8.)
      struct
      {
        halp_meta(name, "Geometry")
        halp_meta(layout, halp::layouts::section)
        halp_meta(background, halp::colors::background_mid)
        halp::item<&ins::data_format> data_format;
        halp::item<&ins::skeleton_type> skeleton_type;
      } data;
      struct
      {
        halp_meta(name, "Preview")
        halp_meta(layout, halp::layouts::section)
        halp_meta(background, halp::colors::background_mid)
        halp::item<&ins::output_mode, combo> output_mode;
        halp::item<&ins::draw_skeleton> draw_skeleton;
        halp::item<&ins::draw_landmarks> draw_landmarks;
        halp::item<&ins::draw_boxes> draw_boxes;
        halp::item<&ins::line_width> line_width;
        halp::item<&ins::preview_primary> preview_primary;
        struct
        {
          halp_meta(layout, halp::layouts::vbox)
          static constexpr auto condition()
          {
            return predictionEnabled();
          }
          halp::item<&ins::preview_prediction> preview_prediction;
        } estimated;
      } preview;
      struct
      {
        halp_meta(name, "Body mesh")
        halp_meta(layout, halp::layouts::section)
        halp_meta(background, halp::colors::background_mid)
        halp::item<&ins::body_model> body_model;
        halp::item<&ins::mesh_space> mesh_space;
        halp::item<&ins::mesh_keypoints> mesh_keypoints;
        halp::item<&ins::draw_mesh> draw_mesh;
      } mesh;
    } output_tab;
  };
#endif

  PoseDetector() noexcept;
  ~PoseDetector();

  void operator()();

  // The models load, and are freed, on the worker; they run inline.
  struct worker
  {
    std::function<void(std::unique_ptr<PoseJob>)> request;
    static std::function<void(PoseDetector&)> work(std::unique_ptr<PoseJob> job);
  } worker;

private:
  Onnx::Temporal::History<PoseKeypoint> m_temporal;
  Onnx::Prediction::Bank m_predictions;
  Onnx::Prediction::Settings predictionSettings() const;
  void observeLandmarks(const DetectedPose&);
  std::span<const Onnx::Skel::Bone> predictionEdges(size_t n) const;
  friend struct PoseDetectorReplay; // test harness: deterministic simulated arrivals
  void onFreshFrame(double arrival_seconds);
  void processFrame(double arrival_seconds);
  // --- Two-stage building blocks ---
  // Stage 1: run the detector on the full frame (and on the Detector Tiles),
  // return detections in image-normalized [0,1] coordinates (letterbox
  // removed).
  // keep_class: -2 = use the target-domain default class filter (person/animal),
  // -1 = keep all classes, >=0 = keep only that class id.
  // ctx_override runs the detector on a specific context instead of det_ctx
  // (used when a detector model sits in the LANDMARK port, e.g. RetinaFace alone
  // drawn as a 5-keypoint pose — its session is `ctx`, not `det_ctx`).
  // score_thr < 0 keeps each detector family's built-in quality floor; >= 0
  // raises the accept threshold to max(floor, score_thr) — how Min Confidence
  // (with hysteresis, see detThreshold) reaches the stage-1 detector.
  std::vector<Onnx::Detection::Detection> runDetector(
      const Onnx::ModelRole& role, const Onnx::ImageView& src,
      Onnx::ModelDomain target = Onnx::ModelDomain::Body, int keep_class = -2,
      Onnx::OnnxRunContext* ctx_override = nullptr, float score_thr = -1.f,
      int tile_budget = 0);
  // One detector pass over `src` (the whole frame or one tile): what
  // runDetector runs once, or on the frame and each tile with Detector Tiles.
  std::vector<Onnx::Detection::Detection> detectRegion(
      const Onnx::ModelRole& role, const Onnx::ImageView& src,
      Onnx::ModelDomain target, int keep_class,
      Onnx::OnnxRunContext* ctx_override, float score_thr);

  std::vector<Onnx::Detection::Detection> detectTile(
      const Onnx::ModelRole& role, const Onnx::ImageView& src,
      Onnx::ModelDomain target, int keep_class, Onnx::OnnxRunContext* ctx_override,
      float score_thr, int x, int y, int tw, int th);

  // Stage 2: run the landmark/pose model on the crop defined by M
  // (crop-pixels -> image-pixels), then map keypoints back through M.
  // crop_padded: the ROI is a padded detector crop (two-stage / multi-instance),
  // so a keypoint pegged to the crop edge is a SimCC/heatmap decode artifact to
  // drop. False for whole-frame, where edge keypoints can be real.
  // Returns whether it found a pose; on a miss, holds the last one or passes
  // the frame through, unless !hold_on_miss (the caller tries another ROI).
  bool runLandmark(
      const Onnx::ModelRole& role, PoseWorkflow draw, const Onnx::ImageView& src,
      const Onnx::Affine& M, int track_id = -1, bool crop_padded = false,
      bool hold_on_miss = true);
  // runLandmark's second half: publishes what landmarkKeypoints left in
  // m_kp_scratch (and its world / mesh scratch), mean_conf its return value.
  bool publishLandmark(
      const Onnx::ModelRole& role, PoseWorkflow draw, const Onnx::ImageView& src,
      float mean_conf, int track_id = -1, bool hold_on_miss = true);

  // Stage 2 core: run the landmark model on one crop and decode keypoints into
  // `out` (image-normalized [0,1]); no smoothing/drawing/output. Returns the
  // mean confidence, or -1 on decode failure. Shared by single + multi paths.
  // `out_world` (when non-null) receives the model's world-space 3D keypoints
  // (meters, hip-origin; BlazePose family) — empty if the model has none.
  // det_score: the detector score of the instance the crop came from (1 for
  // the whole frame). Models without per-joint confidence (InstantHMR) use it
  // as their confidence; the others ignore it. A model with a camera
  // translation / body parameters leaves them in m_trans_scratch /
  // m_params_scratch (cleared otherwise).
  float landmarkKeypoints(
      const Onnx::ModelRole& role, const Onnx::ImageView& src, const Onnx::Affine& M,
      std::vector<PoseKeypoint>& out, std::vector<PoseKeypoint>* out_world = nullptr,
      bool crop_padded = false, float det_score = 1.f);

  // --- Multi-instance back-end (Track IDs path) ---
  // Run the detector (top-K) or per-track ROIs, landmark each, track, per-id
  // smooth, draw all, and fill the poses / primary / geometry / count outputs.
  void runMultiInstance(
      const Onnx::ModelRole& role, PoseWorkflow draw, const Onnx::ImageView& src);
  // Landmark every ROI into m_instances, batching all crops into one inference
  // when the model's batch dim allows it (else one inference per crop).
  // m_roi_scores[i] is the detector score of rois[i] (see landmarkKeypoints).
  void runLandmarkBatch(
      const Onnx::ModelRole& role, PoseWorkflow draw, const Onnx::ImageView& src,
      const std::vector<Onnx::ROI::Rect>& rois);
  // Drop every instance of m_instances whose keypoint bounds overlap a more
  // confident one's by more than `iou` (the same subject landmarked twice).
  void dedupeInstances(float iou);
  // Track m_instances, assign ids + per-id smoothed keypoints + colors, then
  // draw all and publish every output port.
  void emitInstances(PoseWorkflow draw, bool do_track);
  // Crop each entry of m_track_in, run the Re-ID model (batched if it allows),
  // and write an L2-normalized embedding into each m_track_in[i].embedding.
  void embedInstances();

  // Draw a detector's own keypoints/box directly (detector used standalone).
  void runDetectorAsPose(const Onnx::ModelRole& role, const Onnx::ImageView& src);

  // Single-stage YOLO-pose on the full frame.
  void runYOLOPose(const Onnx::ImageView& src, const Onnx::Affine& M);

  // Single-stage RTMO on the full frame (dets + keypoints).
  void runSpikePose(SpikePoseStream&, const Onnx::ImageView& src, bool detect);
  void runRTMO(const Onnx::ImageView& src);

  // Detection-only: run the Detection Model, emit boxes as keypoint-less poses
  // (optionally tracked). Drawn as rectangles; box lives in each pose's metadata.
  void runBoxDetection(const Onnx::ModelRole& detRole, const Onnx::ImageView& src);

  // Map a manual workflow selection onto a concrete model role.
  Onnx::ModelRole roleForWorkflow(PoseWorkflow w) const;
  // InstantHMR per-model setup (output indices, CLIFF form, image size, body
  // params smoothing kinds); clears it for any other landmark model.
  void loadInstantHmr(Onnx::OnnxRunContext& lctx, Onnx::ModelRole& role);
  // Smoothing kind of each MHR pose parameter (m_params_angle_mask[0:204]):
  // from the Body Model's parameter transform when one is loaded, else the
  // same derivation hardcoded. No-op unless an InstantHMR model is loaded.
  void setHmrParamKinds();

public:
  // The body_params smoothing kinds (Onnx::ParamKind per entry), for tests.
  std::span<const std::uint8_t> paramKindsForTest() const noexcept;

private:

  // Common visualization. mesh_slot: the pose's evaluated body mesh (an index
  // into m_mesh_slots, see PoseDetector_mesh.cpp), -1 = none.
  void drawSkeleton(
      const DetectedPose& pose, PoseWorkflow workflow, int mesh_slot = -1);
  // Draw all of m_instances onto one output image (multi-instance path).
  void drawAllSkeletons(PoseWorkflow workflow, int primary);
  // Draw one pose's connections + points into an open ctx overlay.
  void drawOnePose(
      Overlay& ov, const DetectedPose& pose, PoseWorkflow workflow, int w,
      int h);
  void generateGeometryOutput(
      const DetectedPose& pose, PoseWorkflow workflow, int mesh_slot = -1);

  // Skeleton remap: set m_remap_* from the control + workflow, remap a pose's
  // keypoints in place (native -> target), and finalize a single-instance pose
  // (remap + draw + geometry). Remap drives both overlay and output ports.
  void setRemapState(PoseWorkflow workflow, int num_kps);
  void remapPose(DetectedPose& pose);
  void finalizeSingle(PoseWorkflow workflow);
  // Append one pose's flattened geometry (current Data Format) to `out`.
  void appendGeometry(
      std::vector<float>& out, const DetectedPose& pose, PoseWorkflow workflow,
      int mesh_slot = -1);
  void passthrough(const Onnx::ImageView& src);
  // Class id -> display name (custom file, else built-in COCO-80, else null).
  const char* className(int id) const;
  // Death-gate helpers (Track IDs path): age the tracker on a no-detection
  // frame, re-emit still-live coasted poses, or fall back to passthrough.
  void ageTracker();
  bool reEmitCoasted(PoseWorkflow draw);
  void coastOrPassthrough(PoseWorkflow draw, const Onnx::ImageView& src);
  // Single-instance equivalent of coastOrPassthrough: re-emit the last good pose
  // for up to Detection-Hold frames on a transient miss, else passthrough.
  void holdOrPassthrough(const Onnx::ImageView& src);

  // Detector accept score with enter/exit hysteresis: the user's Min Confidence
  // is the enter threshold; once a detection is live we hold marginal ones down
  // to a lower exit threshold so a subject hovering near the cut stops blinking.
  float detThreshold() const noexcept
  {
    const float enter
        = std::clamp(static_cast<float>(inputs.min_confidence.value), 0.05f, 0.95f);
    return m_had_detection ? 0.66f * enter : enter;
  }

  // The class the two-stage detector keeps: the Detection Class port when set,
  // else -2, the landmark model's domain default.
  int detectorClass() const noexcept
  {
    const int c = static_cast<int>(inputs.detection_class.value);
    return c >= 0 ? c : -2;
  }

  // Temporal One-Euro smoothing of the detected keypoints (in place), and of
  // the 3D payload (world / translation / body_params, via smooth3D).
  // conf_hold: discount weak joint measurements before filtering. Off for models whose confidence is one instance-wide score
  // (InstantHMR: the detector's), where it would only be a uniform extra lag.
  void applySmoothing(DetectedPose& pose, bool conf_hold = true,
                      bool weight_world_visibility = false);
  // Single-instance One-Euro of the 3D payload in metres/radians (see
  // smoothing3D); the multi-instance path smooths per track id instead.
  void smooth3D(DetectedPose& pose, bool weight_world_visibility);
  // Drop the single-instance temporal filter state (2D + 3D), e.g. on a model
  // change or a sustained loss. Alloc-free: the vectors keep their capacity.
  void resetSmoothers();

  // ROI as a rect (image px) from a detection, by landmark kind.
  Onnx::ROI::Rect
  detectionRect(const Onnx::ModelRole& role,
                const Onnx::Detection::Detection& det, int W, int H);
  // MoveNet, which finds one person in the whole frame: the letterboxed frame
  // locates them, then a second pass runs on MoveNet's own crop around them
  // (upstream's cropping algorithm). With Track ROI, the previous frame's
  // keypoints give that crop directly.
  void runMoveNet(
      const Onnx::ModelRole& role, PoseWorkflow draw, const Onnx::ImageView& src,
      int mw, int mh);
  // A MediaPipe hand landmark model behind a whole-hand box (no palm
  // keypoints, so no orientation): its crop from detectionRect is an upright
  // square, refined by one landmark pass to the rotated rect MediaPipe derives
  // from the landmarks (refineHandRect, or the second batch of
  // runMultiInstance).
  static bool refinesHandRoi(
      const Onnx::ModelRole& role, const Onnx::Detection::Detection& det) noexcept
  {
    return role.kind == Onnx::ModelKind::HandLandmark && det.keypoints.size() < 3;
  }
  // That refinement for one crop; `rect` itself when the pass finds no hand.
  Onnx::ROI::Rect refineHandRect(
      const Onnx::ModelRole& role, const Onnx::ImageView& src,
      const Onnx::ROI::Rect& rect, int mw, int mh);
  // A top-down hand model (RTMPose-hand) has no presence output: a crop with
  // no hand still decodes 21 points, at a low mean confidence. Those
  // instances are dropped below Min Confidence (the MediaPipe hand model's
  // presence score gets the same threshold in its decoder). Body models are
  // not gated: a whole-body model's many low-confidence face and hand points
  // pull a real person's mean down.
  static bool gatesOnMeanConfidence(const Onnx::ModelRole& role) noexcept
  {
    return role.domain == Onnx::ModelDomain::Hand
           && role.kind != Onnx::ModelKind::HandLandmark;
  }
  // ROI rect derived from the previous frame's landmarks (tracking loop).
  Onnx::ROI::Rect roiRectFromKeypoints(
      PoseWorkflow draw, const std::vector<PoseKeypoint>& kps, int W, int H,
      int model_w, int model_h);
  // Temporally smooth the ROI rect so the crop stays steady.
  Onnx::ROI::Rect smoothRoi(Onnx::ROI::Rect r);

  // --- Model changes (PoseDetector.cpp) ---
  // Asks for the model of a port whose file changed, or drops the model of a
  // port with no usable file.
  template <typename Loader, typename Port>
  void syncModel(
      Loader& loader, const Port& port, bool usable, bool needed,
      void (PoseDetector::*installed)());
  // A model was installed, or dropped: the sessions and what derives from
  // them, and the temporal state that belonged to the previous one.
  void landmarkInstalled();
  void detectorInstalled();
  void reidInstalled();
  // A model/workflow change invalidates the temporal tracking/smoothing state.
  void resetTracking();

  // --- Body mesh (PoseDetector_mesh.cpp) ---
  // Asks for the Body Model when its file changes. An unreadable file logs
  // once and leaves the mesh off.
  void loadBodyModel();
  void bodyModelInstalled();
  // What this frame's outputs need from the mesh: vertices (a mesh Data
  // Format, Draw Mesh) and/or MHR70 keypoints (Mesh Keypoints). All false =
  // no body model, or nothing asks for it: the mesh costs nothing.
  struct MeshNeeds
  {
    bool verts = false, keypoints = false;
    bool any() const noexcept { return verts || keypoints; }
  };
  MeshNeeds meshNeeds() const noexcept;
  // Evaluate one pose's mesh into m_mesh_slots[slot] and, with Mesh
  // Keypoints, move its world / 2D keypoints onto the mesh (native joint
  // order: call before the Skeleton remap). False = no mesh for this pose.
  bool evaluateMesh(DetectedPose& pose, int slot, const MeshNeeds& needs);
  // Multi-instance: a slot per m_instances entry, reused by track id, then
  // evaluate; fills m_inst_mesh. Single path: slot 0 -> m_single_mesh.
  void evaluateInstanceMeshes();
  void evaluateSingleMesh(DetectedPose& pose);
  int claimMeshSlot(int track_id);
  // Rasterize the given slots' meshes onto the output image (Draw Mesh).
  void drawMeshes(unsigned char* dst, int w, int h, std::span<const int> slots);

  ModelLoader<const PoseModel, PoseJob, ModelFile, &PoseJob::landmark> m_landmark_models;
  ModelLoader<const PoseModel, PoseJob, ModelFile, &PoseJob::detector> m_det_models;
  ModelLoader<const PoseModel, PoseJob, ModelFile, &PoseJob::reid> m_reid_models;
  ModelLoader<const Onnx::Mhr::Model, PoseJob, ModelFile, &PoseJob::body> m_body_models;
  // The sessions of the installed models (see *Installed()).
  std::shared_ptr<Onnx::OnnxRunContext> ctx;     // main / landmark model
  std::shared_ptr<Onnx::OnnxRunContext> det_ctx; // optional stage-1 detector
  std::shared_ptr<Onnx::OnnxRunContext> reid_ctx; // optional appearance ReID
  boost::container::vector<float> storage;
  boost::container::vector<float> det_storage;

  // Cache for avoiding re-initialization
  PoseWorkflow m_last_workflow{PoseWorkflow::Auto};
  Onnx::ModelRole m_landmark_role;
  Onnx::ModelRole m_detector_role;
  Onnx::PoseSmoother m_smoother;
  // Prior published native sample for the historical face/hand confidence blend.
  CrowdSummary m_crowd;
  double m_arrival_seconds{};
  Onnx::ExtraJointSmoothing<PoseKeypoint> m_display_smoothing;
  std::vector<PoseKeypoint> m_prev_detail_kps;
  // Single-instance 3D payload smoothers (the tracker owns the per-id ones).
  Onnx::PoseSmoother m_world_smoother;  // 3 filters per world joint
  Onnx::PoseSmoother m_trans_smoother;  // translation (3)
  Onnx::PoseSmoother m_params_smoother; // body_params
  Onnx::PoseSmoother m_offset_smoother; // rig_offset (3), world's tuning
  // One Onnx::ParamKind per DetectedPose::body_params entry: Angle (rad,
  // smoothed with unwrapping), Static (identity: a slow pure low-pass), else
  // Linear (Onnx::smoothParams). Model-specific, so set by the family that
  // fills body_params when its model loads; empty = all linear. Its size must
  // match body_params for the mask to apply.
  std::vector<std::uint8_t> m_params_angle_mask;
  // beta anchor (per unit/s at Smoothing Amount 0.5) of the body_params
  // One-Euro, set with the mask (see smoothing3D): 0 = pure low-pass.
  float m_params_beta{0.f};

  // --- InstantHMR (human mesh recovery), resolved once at model load ---
  Onnx::HmrOutputs m_hmr_out;      // output indices of the loaded graph
  bool m_hmr_cliff_focal{false};   // metadata cliff_focal: angular CLIFF form
  // Detector score of the single-path crop, stashed before runLandmark (1 for
  // the whole frame / a tracking ROI): InstantHMR's joint confidence.
  float m_landmark_score{1.f};

  // Multi-instance persistent-ID tracker (ByteTrack-style; opt-in via Track IDs).
  Onnx::Track::PoseTracker m_tracker;

  // Tracking-loop state (two-stage path)
  std::array<LandmarkWindow, 16> m_windows{};
  int m_window_count{};
  int m_primary_id{-1};
  bool m_was_locked{};
  double m_last_search{-1.};
  double m_last_global{-1.}, m_last_multi{-1.}, m_last_crop{-1.};
  Onnx::ROI::Rect m_good_crop{};
  int m_stable_frames{}, m_spare_frames{};
  bool m_recover{}, m_was_focused{};
  // Per-input work counters for replay, including refinement passes.
  int m_region_calls{}, m_crop_count{}, m_batch_slots{};
  float m_lock_area{};
  int lockedPrimary() const;
  void searchTarget(const Onnx::ModelRole&, const Onnx::ImageView&);
  int m_challenger{-1};
  double m_challenge_since{-1.};
  Onnx::JointGate m_joint_gate;
  DetectedPose m_follow_pose{};
  double m_follow_seen{-1.};
  float m_follow_vx{}, m_follow_vy{};
  int m_follow_layout{-1};
  bool waitingForTarget() const;
  int m_frame_w{}, m_frame_h{};
  bool m_was_multi{}, m_was_roi{}, m_was_priority{};
  CropOrientation m_orientation{};
  bool m_tracking{false};               // valid ROI carried from prev frame?
  Onnx::RectSmoother m_roi_smoother;    // temporal ROI stabilization
  std::vector<PoseKeypoint> m_last_keypoints; // image-normalized, prev frame
  // Pre-remap (native-skeleton) snapshot of the last single-pose keypoints. The
  // tracking-ROI loop indexes NATIVE joint ids (e.g. BlazePose hips 23/24), so
  // it must not see keypoints that finalizeSingle() remapped to another layout.
  std::vector<PoseKeypoint> m_native_keypoints;
  int m_lost_frames{0};                 // consecutive frames without a pose
  Onnx::ROI::Rect m_prev_roi{};         // last smoothed ROI (plausibility check)
  bool m_have_prev_roi{false};

  // Single-instance visible hold + box stabilization (the multi-instance path
  // coasts via the tracker; these are the single-instance equivalents).
  std::optional<DetectedPose> m_last_single_pose; // last good pose, for re-emit
  PoseWorkflow m_last_single_draw{PoseWorkflow::Auto};
  int m_hold_frames{0};                 // consecutive re-emitted (held) frames
  bool m_had_detection{false};          // a detection is live (hysteresis)
  Onnx::RectSmoother m_box_smoother;    // temporal One-Euro on the output box

  Onnx::ReidSpec m_reid_spec;
  boost::container::vector<float> m_reid_batch; // packed [N,3,H,W] reid input
  boost::container::vector<float> m_reid_tmp;   // per-crop reid build scratch

  // YoloxDetector input range, probed per detection model (see runDetector).
  PixelOverride m_detector_input, m_landmark_input;
  enum class YoloxRange : uint8_t { Unknown, Unit, Raw } m_yolox_range{};
  std::string m_last_cfg_log; // de-dup for the debug config trace

  // Custom box class names, loaded once when the Class Names File path changes.
  std::vector<std::string> m_class_names;
  std::string m_last_class_file;

  // --- Cached scratch reused every frame (zero steady-state allocation) ---
  std::vector<DetectedPose> m_instances;          // this frame's instances
  std::vector<int> m_instance_roi; // the ROI of runLandmarkBatch each came from
  // The multi-hand refinement pass (runMultiInstance): which ROIs want it,
  // its ROIs, the first-pass instance each refines, the first-pass results.
  std::vector<bool> m_roi_refine;
  std::vector<Onnx::ROI::Rect> m_refine_rois;
  std::vector<int> m_refine_of;
  std::vector<DetectedPose> m_refine_first;
  std::vector<PoseKeypoint> m_kp_scratch;         // landmark decode -> keypoints
  std::vector<PoseKeypoint> m_world_scratch;      // landmark decode -> world 3D
  std::vector<Onnx::Track::Detection> m_track_in; // tracker input
  std::vector<Onnx::Detection::Detection> m_dets; // detector output (top-K)
  std::vector<std::pair<float, int>> m_box_sel;   // (score,idx) top-K box select
  std::vector<Onnx::ROI::Rect> m_rois;            // ROIs to landmark this frame
  std::vector<float> m_roi_scores;                // detector score per m_rois
  std::vector<float> m_trans_scratch;             // landmark decode -> translation
  std::vector<float> m_params_scratch;            // landmark decode -> body params
  std::vector<float> m_geom_scratch;  // packed per-instance geometry payloads
  std::vector<int> m_geom_ends;       // end offset of each payload in the above
  boost::container::vector<float> m_batch_storage; // packed [N,C,H,W] input
  std::vector<int64_t> m_bbox;                     // batched SimCC [N,2] bbox
  std::vector<float> m_cliff;                      // InstantHMR [N,3] CLIFF input
  // The landmark model declared a dynamic batch but failed a batched run:
  // per-crop from then on (reset when a landmark model is loaded).
  bool m_landmark_no_batch{false};
  // GPU provider: pad the landmark batch to the largest person count seen so
  // far (m_landmark_batch_cap), so a changing count doesn't re-plan the graph
  // every time (see runLandmarkBatch). Reset when a landmark model is loaded.
  bool m_landmark_pad_batch{false};
  int m_landmark_batch_cap{0};
  int m_frames_since_detect{0};                   // detector-cadence counter
  // Detector Tiles scanned per detection pass when they are scanned a few at
  // a time (multi-hand Track ROI, see runMultiInstance); 0 = all of them.
  static constexpr int kTilesPerPass = 2;
  std::vector<Onnx::Detection::Tile> m_tiles; // the Detector Tiles grid
  int m_tile_cursor{0}; // the next tile of the rolling scan

  // Detector anchor/prior caches: the geometry only depends on the model, so
  // regenerating it per frame would heap-allocate tens of KB at frame rate.
  std::vector<Onnx::Vec2> m_ssd_anchors;
  Onnx::ModelKind m_ssd_kind{};
  int m_ssd_input{0}, m_ssd_num_boxes{-1};
  std::vector<Onnx::Detection::PriorBox> m_prior_cache;
  Onnx::ModelKind m_prior_kind{};
  int m_prior_w{0}, m_prior_h{0};

  // Skeleton remap state (recomputed per emit from the Skeleton control).
  bool m_remap_active{false};
  Onnx::Skel::SourceSkeleton m_remap_src{Onnx::Skel::SourceSkeleton::Coco17};
  Onnx::Skel::TargetSkeleton m_active_target{Onnx::Skel::TargetSkeleton::Native};
  std::vector<PoseKeypoint> m_remap_scratch; // reused remap output buffer
  std::vector<float> m_offset_scratch; // landmark decode -> rig_offset

  // --- Body mesh (MHR) state, see PoseDetector_mesh.cpp ---
  // One per simultaneously evaluated person: the MHR workspace (with its
  // cached identity blend, so a person keeps its slot across frames by
  // track id) and that person's evaluated mesh. Sized lazily up to Max
  // Instances, then reused: no allocation in the steady state.
  struct MeshSlot
  {
    Onnx::Mhr::Workspace ws;
    std::vector<float> verts;   // V*3, camera space (OpenCV axes), metres
    std::vector<float> kp;      // 70*3 rig-local MHR70 (Mesh Keypoints only)
    int track_id = -1;          // the person whose identity ws caches
    int claimed = -1;           // m_mesh_frame of the last use (LRU)
    bool has_verts = false;
  };
  // The installed Body Model (m_body_models): every Workspace keeps a pointer
  // to the Model it was sized for.
  std::shared_ptr<const Onnx::Mhr::Model> m_mhr;
  std::vector<MeshSlot> m_mesh_slots;
  std::vector<int> m_inst_mesh; // per m_instances entry: its slot, or -1
  int m_single_mesh{-1};        // slot of the single-path pose (held too)
  int m_mesh_frame{0};
  Onnx::MeshOps::Raster m_mesh_raster; // Draw Mesh depth + colour layer
};

} // namespace OnnxModels
