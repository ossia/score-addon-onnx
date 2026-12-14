#include "PoseDetector_internal.hpp"
#include "SpikePoseStream.hpp"

#include <OnnxModels/JobPool.hpp>

#include <chrono>
#include <stdexcept>

namespace OnnxModels
{

PoseDetector::PoseDetector() noexcept = default;
PoseDetector::~PoseDetector() = default;

// COCO-80 class names (the label set used by every YOLOX/YOLO/RTMDet COCO
// detector). Used to print a readable box label instead of the raw class id,
// unless the user loaded a custom class-names file.
static constexpr const char* COCO80_NAMES[] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana",
    "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table",
    "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier", "toothbrush"};

// Resolve a class id to a readable name: user-loaded custom list first, then the
// built-in COCO-80 table; returns nullptr when out of range (caller prints the
// numeric id).
const char* PoseDetector::className(int id) const
{
  if(id < 0)
    return nullptr;
  if(id < static_cast<int>(m_class_names.size()))
    return m_class_names[id].c_str();
  if(id < static_cast<int>(std::size(COCO80_NAMES)))
    return COCO80_NAMES[id];
  return nullptr;
}

// Lightweight ModelSpec -> ModelIO view for the classifier.
static Onnx::ModelIO toModelIO(const Onnx::ModelSpec& s)
{
  Onnx::ModelIO io;
  io.inputs.reserve(s.inputs.size());
  io.outputs.reserve(s.outputs.size());
  for(const auto& p : s.inputs)
    io.inputs.push_back({p.name, p.shape});
  for(const auto& p : s.outputs)
    io.outputs.push_back({p.name, p.shape});
  return io;
}

// classify(), retried from probed output shapes when the declared ones are
// too dynamic to tell (see probeOutputShapes).
static Onnx::ModelRole classifyModel(Onnx::OnnxRunContext& ctx)
{
  auto io = toModelIO(ctx.readModelSpec());
  auto role = Onnx::classify(io);
  if(role.kind == Onnx::ModelKind::Unknown && probeOutputShapes(ctx, io))
    role = Onnx::classify(io);
  Onnx::readPoseMetadata(role, [&](std::string_view key) { return ctx.metadataValue(key); });
  return role;
}

// Per-model InstantHMR setup, run each time a landmark model is loaded: the
// output indices, the CLIFF form from the graph metadata, and the smoothing
// kinds of its body parameters. Any other model clears all of it.
void PoseDetector::loadInstantHmr(Onnx::OnnxRunContext& lctx, Onnx::ModelRole& role)
{
  m_hmr_out = {};
  m_hmr_cliff_focal = false;
  m_params_angle_mask.clear();
  m_params_beta = 0.f;

  const auto io = toModelIO(lctx.readModelSpec());
  if(role.kind != Onnx::ModelKind::InstantHmr)
  {
    // The distilled 4-output export has no 3D head: its joints_3d must come
    // from the MHR skeleton forward pass, which the graph does not contain.
    // classify() leaves it Unknown (the node then does nothing); say why.
    if(role.kind == Onnx::ModelKind::Unknown && Onnx::isInstantHmrMhrOnly(io))
      std::fprintf(
          stderr,
          "[pose] %s: InstantHMR mhr-only export (no joints_3d output): not "
          "supported, it needs the MHR body model forward pass. Export the "
          "model with its 3D joint head.\n",
          std::string(inputs.model.file.filename).c_str());
    return;
  }

  m_hmr_out = Onnx::resolveHmrOutputs(io);

  // Metadata written by upstream tools/pth_to_onnx.py. cliff_focal selects the
  // CLIFF form the checkpoint was TRAINED with: a mismatch does not error, it
  // silently misplaces the person in depth. Absent (the HF file) = pixel form.
  const auto cf = lctx.metadataValue("cliff_focal");
  m_hmr_cliff_focal = (cf == "true" || cf == "True" || cf == "1");
  // image_size only matters when the graph's spatial dims are dynamic; static
  // ones win in landmarkKeypoints / runLandmarkBatch anyway.
  if(const auto is = lctx.metadataValue("image_size"); !is.empty())
  {
    int v = 0;
    for(char c : is)
    {
      if(c < '0' || c > '9')
      {
        v = 0;
        break;
      }
      v = v * 10 + (c - '0');
    }
    if(v >= 32 && v <= 4096)
    {
      const auto& s = lctx.readModelSpec().inputs[0].shape;
      if(s.size() != 4 || s[2] <= 0)
        role.input_h = v;
      if(s.size() != 4 || s[3] <= 0)
        role.input_w = v;
    }
  }

  // body_params = mhr_params (204) ++ shape_params (45): the pose part's
  // smoothing kinds come from setHmrParamKinds, the identity is static.
  const int n_pose = m_hmr_out.mhr_params >= 0 ? kMhrPoseParams : 0;
  const int n_shape = m_hmr_out.shape_params >= 0 ? kMhrShapeParams : 0;
  m_params_angle_mask.assign(n_pose + n_shape, Onnx::ParamLinear);
  for(int i = n_pose; i < n_pose + n_shape; ++i)
    m_params_angle_mask[i] = Onnx::ParamStatic;
  setHmrParamKinds();
  m_params_beta = 2.0f; // upstream mhr_params beta, per rad/s
}

void PoseDetector::setHmrParamKinds()
{
  if(m_hmr_out.mhr_params < 0
     || m_params_angle_mask.size() < size_t(Onnx::Mhr::kNumModelParams))
    return;
  // Angle (smoothed with unwrapping) only where the parameter is 2*pi-periodic:
  // every coefficient it has in MHR's parameter transform is +-1 on a joint
  // rotation (Onnx::Mhr::periodicParams). The spine bends / leans / twists and
  // the limb and neck twists are spread over several joints with fractional
  // weights (e.g. l_upleg_twist: 0.2..0.8 over 4 joints), so wrapping them
  // would snap the mesh: they are linear, like the translations (0:3), the
  // *_flexible size channels (130:136) and the bone scales (136:204).
  if(m_mhr)
  {
    const auto periodic = Onnx::Mhr::periodicParams(*m_mhr);
    for(int i = 0; i < Onnx::Mhr::kNumModelParams; ++i)
      m_params_angle_mask[i] = periodic[i] ? Onnx::ParamAngle : Onnx::ParamLinear;
    return;
  }
  // No body model loaded: the same derivation, computed once from Meta's MHR
  // assets (identical at every LOD; checked against the file by the tests).
  // Half-open ranges; 151 is scale_knee_knock, a unit knee rotation.
  static constexpr std::pair<int, int> kPeriodic[]
      = {{3, 7},   {8, 9},   {10, 11}, {12, 13}, {14, 15}, {16, 17},
         {18, 24}, {25, 33}, {34, 37}, {38, 43}, {44, 47}, {48, 50},
         {51, 54}, {55, 59}, {60, 63}, {64, 130}, {151, 152}};
  for(int i = 0; i < Onnx::Mhr::kNumModelParams; ++i)
    m_params_angle_mask[i] = Onnx::ParamLinear;
  for(auto [a, b] : kPeriodic)
    for(int i = a; i < b; ++i)
      m_params_angle_mask[i] = Onnx::ParamAngle;
}

std::span<const std::uint8_t> PoseDetector::paramKindsForTest() const noexcept
{
  return m_params_angle_mask;
}

Onnx::ModelRole PoseDetector::roleForWorkflow(PoseWorkflow w) const
{
  // Keep the real model's input dims/layout; override the kind by selection.
  Onnx::ModelRole r = m_landmark_role;
  using K = Onnx::ModelKind;
  using S = Onnx::ModelStage;
  using D = Onnx::ModelDomain;
  switch(w)
  {
    case PoseWorkflow::BlazePose:
      r.kind = K::BlazePoseLandmark; r.stage = S::Landmark; r.domain = D::Body;
      break;
    case PoseWorkflow::RTMPose_COCO:
    case PoseWorkflow::RTMPose_Whole:
      r.kind = K::SimccPose; r.stage = S::Landmark; r.domain = D::Body;
      break;
    case PoseWorkflow::ViTPose:
      r.kind = K::HeatmapPose; r.stage = S::Landmark; r.domain = D::Body;
      break;
    case PoseWorkflow::AnimalPose:
      // keep the classified kind (SimccPose or HeatmapPose); just mark animal
      r.stage = S::Landmark; r.domain = D::Animal;
      break;
    case PoseWorkflow::YOLOPose:
      r.kind = K::YoloPose; r.stage = S::SingleStage; r.domain = D::Body;
      break;
    case PoseWorkflow::MediaPipeHands:
      r.kind = K::HandLandmark; r.stage = S::Landmark; r.domain = D::Hand;
      break;
    case PoseWorkflow::FaceMesh:
      r.kind = K::FaceMeshLandmark; r.stage = S::Landmark; r.domain = D::Face;
      break;
    case PoseWorkflow::BlazeFace:
      r.kind = K::BlazeFaceDetector; r.stage = S::Detector; r.domain = D::Face;
      break;
    case PoseWorkflow::MobileFaceNet:
      r.kind = K::MobileFaceNet; r.stage = S::Landmark; r.domain = D::Face;
      break;
    case PoseWorkflow::RTMPoseFace:
      r.kind = K::SimccPose; r.stage = S::Landmark; r.domain = D::Face;
      break;
    case PoseWorkflow::InstantHMR:
      r.kind = K::InstantHmr; r.stage = S::Landmark; r.domain = D::Body;
      break;
    case PoseWorkflow::BoxDetection:
      // Detection-only: the relevant model is the Detection Model; the box path
      // dispatches on m_detector_role directly, so leave the landmark role as-is.
      break;
    case PoseWorkflow::Auto:
    default:
      break;
  }
  return r;
}

template <typename Loader, typename Port>
void PoseDetector::syncModel(
    Loader& loader, const Port& port, bool usable, bool needed,
    void (PoseDetector::*installed)())
{
  if(!usable)
  {
    if(loader.model() || loader.loading())
    {
      loader.release(worker);
      (this->*installed)();
    }
    return;
  }
  if(needed && !loader.requested().is(port))
    loader.request(worker, ModelFile::of(port));
}

void PoseDetector::resetTracking()
{
  m_temporal.reset();
  m_predictions.reset();
  if(const auto& m = m_landmark_models.model(); m && m->spike)
    m->spike->fresh = true;
  m_have_prev_roi = false;
  m_tracking = false;
  m_last_keypoints.clear();
  m_roi_smoother.reset();
  resetSmoothers(); // 2D + 3D filters and the confidence-hold history
  m_box_smoother.reset();
  m_tracker.reset();
  m_crowd.size = 0;
  m_joint_gate.reset();
  m_follow_seen = m_last_search = -1.;
  m_last_crop = m_last_global = m_last_multi = -1.;
  m_stable_frames = m_spare_frames = m_landmark_batch_cap = 0;
  m_recover = false;
  m_lock_area = 0.f;
  m_window_count = 0;
  m_primary_id = m_challenger = -1;
  m_challenge_since = -1.;
  m_lost_frames = 0;
  m_frames_since_detect = 0;
  m_last_single_pose.reset();
  m_hold_frames = 0;
  m_had_detection = false;
  // m_params_angle_mask / m_params_beta / m_hmr_out are NOT cleared here:
  // they belong to the landmark model and are rebuilt by loadInstantHmr()
  // every time one is installed (a Detection Model change resets the tracking
  // without touching the landmark model, and must not lose them).
}

void PoseDetector::landmarkInstalled()
{
  const auto& m = m_landmark_models.model();
  ctx = m ? m->ctx : nullptr;
  resetTracking();
  if(!m)
  {
    m_landmark_role = {};
    m_hmr_out = {};
    m_hmr_cliff_focal = false;
    m_params_angle_mask.clear();
    m_params_beta = 0.f;
    return;
  }
  failures.succeeded();
  m_landmark_role = m->role;
  m_landmark_no_batch = false;
  m_landmark_batch_cap = 0;
  const auto& pv = ctx->provider;
  m_landmark_pad_batch = pv == "cuda" || pv == "tensorrt" || pv == "rocm";
  loadInstantHmr(*ctx, m_landmark_role);
}

void PoseDetector::detectorInstalled()
{
  const auto& m = m_det_models.model();
  det_ctx = m ? m->ctx : nullptr;
  m_detector_role = m ? m->role : Onnx::ModelRole{};
  m_yolox_range = {};
  resetTracking();
}

void PoseDetector::reidInstalled()
{
  const auto& m = m_reid_models.model();
  reid_ctx = m ? m->ctx : nullptr;
  m_reid_spec = m ? m->reid : Onnx::ReidSpec{};
  resetTracking();
}

namespace
{
// A landmark or detection model: its session, from the file (the port's
// mapping may be gone by now), and its role. The graph metadata InstantHMR
// reads at install is read here too.
std::shared_ptr<const PoseModel> makeRoleModel(const ModelFile& f)
{
  auto m = std::make_shared<PoseModel>();
  m->ctx = Onnx::loadRunContext(f.path);
  if(m->ctx->metadataValue("score.pose.stream") == "spikepose.mam-v2.1")
  {
    // Identify this export by its metadata, never its filename. Only on
    // CUDA reopen it with the validated convolution algorithm, on the load
    // worker and without keeping both sessions alive. TF32 off alone is not
    // enough: HEURISTIC and EXHAUSTIVE both change integer spike decisions.
    if(m->ctx->provider == "cuda")
    {
      m->ctx.reset();
      m->ctx = Onnx::loadRunContext(f.path, {.tf32 = false, .default_conv_algo = true});
    }
    m->spike = std::make_shared<SpikePoseStream>(m->ctx->readModelSpec());
    m->role = {Onnx::ModelKind::HeatmapPose, Onnx::ModelStage::Landmark,
               Onnx::ModelDomain::Body, false, 256, 256, 16, 3};
  }
  else
    m->role = classifyModel(*m->ctx);
  (void)m->ctx->metadata();
  return m;
}

std::shared_ptr<const PoseModel> makeReidModel(const ModelFile& f)
{
  auto m = std::make_shared<PoseModel>();
  m->ctx = Onnx::loadRunContext(f.path);
  m->reid = Onnx::classifyReid(toModelIO(m->ctx->readModelSpec()));
  return m;
}

std::shared_ptr<const Onnx::Mhr::Model> makeBodyModel(const ModelFile& f)
{
  std::string err;
  auto model = Onnx::Mhr::Model::loadFile(f.path, &err);
  if(!model)
    throw std::runtime_error(err.empty() ? "unreadable" : err);
  return std::make_shared<const Onnx::Mhr::Model>(std::move(*model));
}

template <typename F, typename L>
auto reportLoadFailure(F port, L loader)
{
  return [port, loader](PoseDetector& self, std::string_view what) {
    auto& p = (self.inputs.*port);
    const auto& failed = (self.*loader).requested();
    self.failures.failed(
        PoseDetector::name(), failed.path,
        std::string("cannot load the model: ").append(what));
    // Not when another file was picked since: that one is still to load.
    if(failed.is(p))
      p.current_model_invalid = true;
  };
}
}

std::function<void(PoseDetector&)> PoseDetector::worker::work(std::unique_ptr<PoseJob> job)
{
  struct Recycle
  {
    std::unique_ptr<PoseJob>& j;
    ~Recycle() { JobPool<PoseJob>::instance().release(std::move(j)); }
  } recycle{job};
  if(!job)
    return {};

  using Models = decltype(PoseDetector::m_landmark_models);
  if(job->landmark.active())
    return Models::work<&PoseDetector::m_landmark_models, PoseDetector>(
        job->landmark, makeRoleModel, [](PoseDetector& self) { self.landmarkInstalled(); },
        reportLoadFailure(&PoseDetector::ins::model, &PoseDetector::m_landmark_models));
  if(job->detector.active())
    return decltype(PoseDetector::m_det_models)::work<&PoseDetector::m_det_models, PoseDetector>(
        job->detector, makeRoleModel, [](PoseDetector& self) { self.detectorInstalled(); },
        reportLoadFailure(&PoseDetector::ins::det_model, &PoseDetector::m_det_models));
  if(job->reid.active())
    return decltype(PoseDetector::m_reid_models)::work<&PoseDetector::m_reid_models, PoseDetector>(
        job->reid, makeReidModel, [](PoseDetector& self) { self.reidInstalled(); },
        reportLoadFailure(&PoseDetector::ins::reid_model, &PoseDetector::m_reid_models));
  return decltype(PoseDetector::m_body_models)::work<&PoseDetector::m_body_models, PoseDetector>(
      job->body, makeBodyModel, [](PoseDetector& self) { self.bodyModelInstalled(); },
      [](PoseDetector& self, std::string_view what) {
    // Once per file; the node goes on without a mesh.
    std::fprintf(
        stderr, "[pose] body model %s: %.*s -- no mesh\n",
        self.m_body_models.requested().path.c_str(), (int)what.size(), what.data());
  });
}

void PoseDetector::passthrough(const Onnx::ImageView& src)
{
  ONNX_PROF_SCOPE(Draw);
  outputs.detection.value.reset();
  outputs.geometry.value.clear();
  outputs.poses.value.clear();
  outputs.poses_geometry.value.clear();
  outputs.count.value = 0;
  outputs.image.create(src.w, src.h);
  // Honor Skeleton-only here too: fill black on a no-detection frame instead of
  // copying the input (otherwise the raw frame flashes through during dropouts).
  const bool skeleton_only
      = (inputs.output_mode.value == PoseRenderMode::SkeletonOnly);
  fillCanvas(
      reinterpret_cast<unsigned char*>(outputs.image.texture.bytes), src.data,
      src.w, src.h, skeleton_only);
  outputs.image.texture.changed = true;

  // A genuine blank frame: the detector-accept hysteresis goes back to strict.
  m_had_detection = false;
  m_challenger = -1;

  // Coast: keep temporal state for a few frames so a brief detection dropout
  // doesn't restart smoothing/tracking and lurch on re-acquisition. Only after
  // a sustained loss do we drop everything.
  ++m_lost_frames;
  if(m_lost_frames > 8)
  {
    resetSmoothers(); // 2D + 3D filters and the confidence-hold history
    m_roi_smoother.reset();
    m_box_smoother.reset();
    m_tracking = false;
    m_window_count = 0;
    m_joint_gate.reset();
    if(!m_was_locked && !waitingForTarget()) m_primary_id = -1;
    m_last_keypoints.clear();
    m_last_single_pose.reset();
    m_hold_frames = 0;
  }
}

// The reference evaluates one performer in a tube crop. With a camera feed,
// either frame that performer yourself or supply a person detector. Never
// thread one person's MAM state into a second simultaneous detection.
void PoseDetector::runSpikePose(SpikePoseStream& s, const Onnx::ImageView& src, bool detect)
{
  const int side = s.side;
  const float w = src.w, h = src.h;
  if(inputs.track_ids.value)
  {
    s.fresh = true;
    failures.failed(name(), inputs.model.file.filename, "SpikePose: disable Track IDs (single performer)");
    passthrough(src);
    return;
  }
  Onnx::ROI::Rect r{0.5f * w, 0.5f * h, w, h, 0.f};
  if(detect)
  {
    const auto boxes = runDetector(m_detector_role, src, Onnx::ModelDomain::Body,
                                   detectorClass(), nullptr, detThreshold());
    if(boxes.size() != 1)
    {
      s.fresh = true;
      passthrough(src);
      return;
    }
    const auto& d = boxes.front();
    const float size = 1.5f * std::max(d.w * w, d.h * h);
    r = {d.xc * w, d.yc * h, size, size, 0.f};
    if(!finitef(r.cx) || !finitef(r.cy) || !finitef(size) || size > 4.f * std::max(w, h)
       || !rectValid(r, src.w, src.h))
    {
      s.fresh = true;
      passthrough(src);
      return;
    }
  }
  if(s.width != src.w || s.height != src.h || !rectPlausible(r, m_prev_roi))
    s.fresh = true;
  if(s.fresh)
    resetSmoothers();
  s.width = src.w;
  s.height = src.h;
  m_prev_roi = r;
  // Upstream quantize_person_bbox + cv2.resize: clip the box to the
  // frame, then interpolate pixel centres, clamping at the crop's edges.
  const int x = std::clamp(int(std::floor(r.cx - r.w * 0.5f)), 0, src.w - 1);
  const int y = std::clamp(int(std::floor(r.cy - r.h * 0.5f)), 0, src.h - 1);
  const int cw = std::clamp(int(std::ceil(r.cx + r.w * 0.5f)), x + 1, src.w) - x;
  const int ch = std::clamp(int(std::ceil(r.cy + r.h * 0.5f)), y + 1, src.h) - y;
  const Onnx::ImageView crop{src.data + y * src.rowBytes() + x * src.channels,
                             cw, ch, src.channels, src.rowBytes()};
  const float sx = float(cw) / side, sy = float(ch) / side;
  const Onnx::Affine sample{sx, 0.f, (sx - 1.f) * 0.5f, 0.f, sy, (sy - 1.f) * 0.5f};
  const auto ns = m_landmark_input.apply(normMeanStd(
      Onnx::TensorLayout::NchwRgb, {123.675f, 116.28f, 103.53f},
      {58.395f, 57.12f, 57.375f}));
  Onnx::sampleAffineToTensor(ns.layout, crop, sample, side, side, ns.mean.data(),
                             ns.invstd.data(), s.in[0].GetTensorMutableData<float>());
  s.step(*ctx);
  const auto* data = s.out[0].GetTensorData<float>();
  m_kp_scratch.resize(s.joints);
  float sum{};
  for(int i = 0; i < s.joints; ++i, data += 3)
  {
    const float conf = std::clamp(data[2], 0.f, 1.f);
    m_kp_scratch[i] = {(sx * data[0] + x) / w, (sy * data[1] + y) / h, 0.f, conf};
    sum += conf;
  }
  m_world_scratch.clear();
  m_trans_scratch.clear();
  m_params_scratch.clear();
  m_offset_scratch.clear();
  publishLandmark(m_landmark_role, PoseWorkflow::ViTPose, src, sum / s.joints, -1, true);
}

void PoseDetector::operator()()
{
  if(!available)
    return;

  auto& in_tex = inputs.image.texture;
  if(!in_tex.changed)
    return;
  if(!in_tex.bytes)
    return;

  // Treat each changed texture as fresh. Timestamp its arrival before inference;
  // neither a nominal camera fps nor image content is a frame clock.
  using Clock = std::chrono::steady_clock;
  static const auto origin = Clock::now();
  const double time = std::chrono::duration<double>(Clock::now() - origin).count();
  onFreshFrame(time);
}

Onnx::Prediction::Settings PoseDetector::predictionSettings() const
{
  if(inputs.joint_loss.value == Onnx::Prediction::Mode::Off)
    return {.horizon = 0.};
  const float threshold = inputs.prediction_threshold.value;
  return {inputs.joint_loss.value,
          threshold > 0.f ? threshold : inputs.min_confidence.value,
          .001 * std::clamp(double(inputs.prediction_horizon.value), 0., 500.),
          .001 * std::clamp(double(inputs.velocity_half_life.value), 10., 500.),
          .001 * std::clamp(double(inputs.velocity_history.value), 10., 300.),
          .001 * std::clamp(double(inputs.prediction_recovery.value), 0., 200.)};
}

void PoseDetector::onFreshFrame(double time)
try
{
  outputs.temporal_geometry.value.clear();
  outputs.temporal_status.value.clear();
  outputs.prediction_geometry.value.clear();
  outputs.prediction_status.value.clear();
  outputs.temporal_age.value = outputs.frame_interval.value = 0.f;
  outputs.temporal_time.value = -1.;
  m_arrival_seconds = time;
  m_region_calls = m_crop_count = m_batch_slots = 0;
  outputs.crowd.value.clear();
  processFrame(time);
  if(outputs.crowd.value.empty())
  {
    m_crowd.size = 0;
    if(inputs.track_ids.value)
      outputs.crowd.value.assign(18, 0.f);
  }
  if(inputs.temporal_method.value != Onnx::Temporal::Method::Off)
  {
    const auto cfg = predictionSettings();
    const double target = m_temporal.emit(
        std::clamp(double(inputs.lookahead.value), 0., 50.) * .001,
        inputs.smoothing_amount.value,
        outputs.temporal_geometry.value, cfg.horizon, cfg.threshold,
        cfg.mode == Onnx::Prediction::Mode::Off ? nullptr : &outputs.temporal_status.value);
    outputs.temporal_time.value = target;
    if (target >= 0.)
      outputs.temporal_age.value = float((time - target) * 1000.);
  }
}
catch (const std::exception& e)
{
  m_temporal.reset();
  m_predictions.reset();
  outputs.temporal_geometry.value.clear();
  outputs.temporal_status.value.clear();
  outputs.prediction_geometry.value.clear();
  outputs.prediction_status.value.clear();
  outputs.crowd.value.clear();
  m_crowd.size = 0;
  failures.failed(name(), inputs.model.file.filename, e.what());
}
catch (...)
{
  m_temporal.reset();
  m_predictions.reset();
  outputs.temporal_geometry.value.clear();
  outputs.temporal_status.value.clear();
  outputs.prediction_geometry.value.clear();
  outputs.prediction_status.value.clear();
  outputs.crowd.value.clear();
  m_crowd.size = 0;
  failures.failed(name(), inputs.model.file.filename, "unknown error");
}

void PoseDetector::processFrame(double time)
{
  auto& in_tex = inputs.image.texture;
  // Parse the custom class-names file once, when it changes (the file_port
  // loads the bytes for us). One name per line; blank lines kept so line N maps
  // to class id N.
  if(std::string fn{inputs.class_file.file.filename}; fn != m_last_class_file)
  {
    m_last_class_file = std::move(fn);
    m_class_names.clear();
    const std::string_view bytes{inputs.class_file.file.bytes};
    for(std::size_t pos = 0; pos < bytes.size();)
    {
      const std::size_t nl = bytes.find('\n', pos);
      const std::size_t end = (nl == std::string_view::npos) ? bytes.size() : nl;
      std::string_view line = bytes.substr(pos, end - pos);
      if(!line.empty() && line.back() == '\r')
        line.remove_suffix(1);
      m_class_names.emplace_back(line);
      if(nl == std::string_view::npos)
        break;
      pos = nl + 1;
    }
  }

  // The body mesh file, parsed on the worker when it changes.
  loadBodyModel();

  const bool have_landmark = !inputs.model.current_model_invalid
                             && inputs.model.file.bytes.size() >= 32;
  const bool have_det = !inputs.det_model.current_model_invalid
                        && inputs.det_model.file.bytes.size() >= 32;
  const bool reid_usable = !inputs.reid_model.current_model_invalid
                           && inputs.reid_model.file.bytes.size() >= 32;
  const bool have_reid = inputs.reid.value && reid_usable;

  // New files load on the worker; the models running meanwhile, if any, keep
  // running until theirs arrive. A model that cannot be built is reported
  // once and stays disabled until another file is picked for its port; a
  // per-frame inference failure does not disable anything (see the function
  // catch below). Without its re-identification model the tracker keeps
  // running on motion alone.
  syncModel(m_landmark_models, inputs.model, have_landmark, true, &PoseDetector::landmarkInstalled);
  syncModel(m_det_models, inputs.det_model, have_det, true, &PoseDetector::detectorInstalled);
  syncModel(m_reid_models, inputs.reid_model, reid_usable, have_reid, &PoseDetector::reidInstalled);

  const PoseWorkflow wf = inputs.workflow.value;

  // Box Detection runs the Detection Model with no landmark stage: explicit
  // workflow, or Auto with a Detection Model and no Landmark Model loaded.
  const bool box_only
      = have_det
        && (wf == PoseWorkflow::BoxDetection
            || (wf == PoseWorkflow::Auto && !have_landmark));
  if(!box_only && !have_landmark)
  {
    m_temporal.reset();
    m_predictions.reset();
    return;
  }

  ONNX_PROF_FRAME(); // counts only frames that actually process

  const bool det_changed = m_detector_input.update(
      inputs.detector_input.value, inputs.detector_stats.value);
  const bool lm_changed = m_landmark_input.update(
      inputs.landmark_input.value, inputs.landmark_stats.value);
  if(det_changed || lm_changed)
    m_yolox_range = {};
  if(det_changed || lm_changed || wf != m_last_workflow || m_frame_w != in_tex.width || m_frame_h != in_tex.height
     || m_was_multi != inputs.track_ids.value)
  {
    m_frame_w = in_tex.width;
    m_frame_h = in_tex.height;
    m_was_multi = inputs.track_ids.value;
    m_last_workflow = wf;
    resetTracking();
  }

  const bool locked = inputs.primary_selection.value == PrimarySelection::Lock;
  const bool focused = locked && inputs.focus_inference.value && inputs.track_roi.value;
  if(focused != m_was_focused)
  {
    m_was_focused = focused;
    m_stable_frames = m_spare_frames = m_landmark_batch_cap = 0;
    m_recover = true;
    m_frames_since_detect = inputs.detector_cadence.value;
  }
  if(locked != m_was_locked || (locked && time < m_follow_seen))
  {
    m_was_locked = locked;
    m_primary_id = m_challenger = -1;
    m_follow_seen = m_last_search = -1.;
    m_lock_area = 0.f;
  }

  if (m_was_priority != inputs.landmark_priority.value
      || m_was_roi != inputs.track_roi.value
      || m_orientation != inputs.crop_orientation.value)
  {
    m_orientation = inputs.crop_orientation.value;
    m_was_roi = inputs.track_roi.value;
    m_was_priority = inputs.landmark_priority.value;
    m_window_count = 0;
    m_have_prev_roi = m_tracking = false;
    m_roi_smoother.reset();
    m_last_crop = -1.;
    m_stable_frames = 0;
    m_frames_since_detect = 0;
  }

  // Until the models this frame runs have arrived.
  if(box_only ? !det_ctx : (!ctx || (have_det && !det_ctx)))
  {
    m_temporal.reset();
    m_predictions.reset();
    return;
  }
  m_predictions.begin(time, predictionSettings());
  outputs.frame_interval.value = 1000.
                                 * m_temporal.begin(
                                     time,
                                     inputs.temporal_method.value,
                                     in_tex.width,
                                     in_tex.height,
                                     inputs.track_ids.value);

  Onnx::ImageView src{
      reinterpret_cast<const uint8_t*>(in_tex.bytes), in_tex.width,
      in_tex.height, 4, in_tex.width * 4};

  // --- Box Detection: run the Detection Model, emit boxes (no landmark) ---
  if(box_only)
  {
    runBoxDetection(m_detector_role, src);
    return;
  }

  if(auto& stream = m_landmark_models.model()->spike)
  {
    runSpikePose(*stream, src, have_det);
    return;
  }

  const Onnx::ModelRole role
      = (wf == PoseWorkflow::Auto) ? m_landmark_role : roleForWorkflow(wf);
  const PoseWorkflow draw
      = (wf == PoseWorkflow::Auto) ? workflowForRole(role) : wf;

  // --- Two-stage: detector + landmark ---
  if(have_det && role.stage == Onnx::ModelStage::Landmark)
  {
    // Track IDs on -> multi-instance pipeline (all people, ids, per-id color).
    if(inputs.track_ids.value)
    {
      runMultiInstance(role, draw, src);
      return;
    }

    const int mw = role.input_w > 0 ? role.input_w : 256;
    const int mh = role.input_h > 0 ? role.input_h : 256;

    // --- ROI: tracking loop (skip detector) vs fresh detection -------------
    const bool bounded = topDownFeedback(role);
    const bool anchored = bounded && inputs.track_roi.value;
    const bool priority = anchored && inputs.landmark_priority.value;
    const int cadence = std::max(1, int(inputs.detector_cadence.value));
    const bool can_track = inputs.track_roi.value
                           && (bounded || role.kind == Onnx::ModelKind::BlazePoseLandmark
                               || role.kind == Onnx::ModelKind::HandLandmark
                               || role.kind == Onnx::ModelKind::FaceMeshLandmark);
    const bool adaptive = can_track && inputs.adaptive_refresh.value;
    const bool retry_crop = adaptive && (role.kind == Onnx::ModelKind::FaceMeshLandmark
                                          || role.kind == Onnx::ModelKind::BlazePoseLandmark);
    if(!retry_crop || time <= m_last_crop)
      m_last_crop = -1.;
    // A subject the tracked ROI lost is re-detected on the same frame instead
    // of blanking it: a fast hand or body outruns its previous-frame crop now
    // and then.
    bool found = false;
    for(int attempt = 0; attempt < 2; ++attempt)
    {
      Onnx::ROI::Rect rect;
      bool from_tracking = false;
      bool retry = false;
      Onnx::Vec2 anchorSize{};
      m_landmark_score = 1.f; // a tracking ROI has no detector score
      if (attempt == 0 && can_track && m_tracking
          && (bounded || !m_last_keypoints.empty())
          && (!bounded || m_frames_since_detect + 1 < cadence)
          && (!priority || supportedWindow(m_windows[0], m_arrival_seconds)))
      {
        // Derive the ROI from last frame's landmarks — no detector this frame.
        auto cand = bounded ? m_windows[0].rect : roiRectFromKeypoints(
            draw, m_last_keypoints, src.w, src.h, mw, mh);
        if(bounded)
          m_landmark_score = m_windows[0].score;
        // Only trust it if it's well-formed and didn't teleport/shrink vs the
        // previous ROI — otherwise re-detect (prevents drift/center-collapse).
        if(rectValid(
               cand, in_tex.width, in_tex.height,
               role.domain == Onnx::ModelDomain::Hand)
           && (!m_have_prev_roi || rectPlausible(cand, m_prev_roi)))
        {
          rect = cand;
          from_tracking = true;
          if(bounded)
            ++m_frames_since_detect;
        }
      }
      // A hand across a face can suppress the global face detector for
      // longer than the mesh. Retry the last *successful* crop on a later
      // frame, never twice on the failed input. Only a fresh passing pose
      // is published. Do not coast, extend the deadline or skip detection
      // indefinitely if the subject has actually left.
      if(retry_crop && attempt == 0 && !m_tracking && m_last_crop >= 0.
         && retryRecentCrop(time - m_last_crop, m_lost_frames)
         && hasCropDetail(src, m_good_crop))
      {
        rect = m_good_crop;
        from_tracking = true;
        retry = true;
      }
      if(!from_tracking)
      {
        m_frames_since_detect = 0;
        auto dets = runDetector(
            m_detector_role, src, role.domain, detectorClass(), nullptr,
            detThreshold());
        if (priority && m_tracking && attempt == 0
            && supportedWindow(m_windows[0], m_arrival_seconds))
        {
          auto& win = m_windows[0];
          for (const auto& d : dets)
          {
            auto r = detectionRect(role, d, src.w, src.h);
            if (rectValid(
                    r, src.w, src.h, role.domain == Onnx::ModelDomain::Hand)
                && confirmWindow(
                    win,
                    r,
                    {d.w * src.w, d.h * src.h},
                    d.score,
                    m_arrival_seconds))
              break;
          }
          rect = win.rect;
          from_tracking = true;
          m_landmark_score = win.score;
        }
        else
        {
          if (dets.empty())
          {
            // Nothing to track: no tracked ROI was usable, or it lost the
            // subject too.
            holdOrPassthrough(src);
            m_tracking = false;
            m_last_keypoints.clear();
            return;
          }
          // A periodic refresh is a correction, not a request to switch faces
          // or hands when two detector scores cross. Reacquire normally on loss.
          if (anchored && m_tracking && attempt == 0)
          {
            auto best = dets.begin();
            float overlap = 0.f;
            for (auto it = dets.begin(); it != dets.end(); ++it)
            {
              const float score = roiOverlap(
                  m_windows[0].rect, detectionRect(role, *it, src.w, src.h));
              if (score > overlap)
              {
                overlap = score;
                best = it;
              }
            }
            if (overlap <= .3f)
              resetSmoothers();
            else if (best != dets.begin())
              std::iter_swap(best, dets.begin());
          }
          anchorSize = {dets.front().w * src.w, dets.front().h * src.h};
          rect
              = detectionRect(role, dets.front(), in_tex.width, in_tex.height);
          if (anchored)
            refreshOrientation(
                rect,
                role,
                m_orientation,
                std::span(m_windows).first(
                    m_tracking && attempt == 0 ? 1 : 0));
          if (refinesHandRoi(role, dets.front()))
            rect = refineHandRect(role, src, rect, mw, mh);
          // Models without per-joint confidence (InstantHMR) report the score of
          // the detection they were cropped from.
          m_landmark_score = std::clamp(dets.front().score, 0.f, 1.f);
          // Only reset the ROI smoother on a genuine RE-ACQUISITION (the previous
          // frame was a dropout, m_lost_frames>0) so we don't blend across the gap.
          // For a continuous top-down stream (which re-detects every frame, so
          // from_tracking is always false) the smoother must stay WARM — otherwise
          // smoothRoi restarts cold every frame, never actually smooths, and the
          // per-frame crop jitter shows up as jumpy keypoints (rtmpose-coco).
          if (m_lost_frames > 0 || !m_have_prev_roi || attempt > 0)
          {
            m_roi_smoother.reset();
            m_have_prev_roi = false;
          }
        }
      }

      // Stabilize the crop. Deadband first: if the tracked ROI barely changed,
      // reuse the previous one verbatim so a static subject gives a static crop
      // (kills the feedback shake); otherwise smooth toward the new ROI.
      // A hand's tracked ROI is used as is, like MediaPipe's: a hand moves fast,
      // and a smoothed ROI trails it out of the crop (the keypoints are still
      // smoothed downstream). The smoother then holds nothing of it: reset, so
      // a later detection starts from its own rect, not from the last one.
      const bool raw_roi
          = anchored || retry || (from_tracking && role.kind == Onnx::ModelKind::HandLandmark);
      if(raw_roi)
        m_roi_smoother.reset();
      if(from_tracking && !retry && m_have_prev_roi && rectClose(rect, m_prev_roi))
        rect = m_prev_roi;
      else if(!raw_roi)
        rect = smoothRoi(rect);
      if((anchored || inputs.joint_gate.value) && !hasCropDetail(src, rect))
      {
        m_tracking = false;
        if(from_tracking)
          continue;
        holdOrPassthrough(src);
        return;
      }
      m_prev_roi = rect;
      m_have_prev_roi = true;
      const Onnx::Affine M = Onnx::ROI::rectToAffine(rect, mw, mh);
      found = runLandmark(role, draw, src, M, /*track_id=*/-1, /*crop_padded=*/true,
                          /*hold_on_miss=*/!from_tracking);
      if(found && retry_crop)
      {
        m_good_crop = rect;
        m_last_crop = time;
      }
      if(anchored && found)
      {
        auto& window = m_windows[0];
        if(!from_tracking)
          window = {rect, {}, m_landmark_score, m_arrival_seconds, anchorSize};
        m_tracking = followLandmarks(
            window,
            role,
            m_kp_scratch,
            src.w,
            src.h,
            !from_tracking,
            m_orientation,
            priority);
        return;
      }
      if(found || !from_tracking)
        break;
    }

    // --- Tracking gate: keep tracking only if the landmark model is confident
    if(can_track && !bounded && found && outputs.detection.value
       && outputs.detection.value->mean_confidence
              >= std::max(0.2f, static_cast<float>(inputs.min_confidence)))
    {
      m_tracking = true;
      m_last_keypoints = m_native_keypoints; // pre-remap native joints
    }
    else
    {
      m_tracking = false; // lost -> re-detect next frame
      m_last_keypoints.clear();
    }
    return;
  }

  // --- Single model ---
  switch(role.stage)
  {
    case Onnx::ModelStage::Detector:
      runDetectorAsPose(role, src);
      break;
    case Onnx::ModelStage::SingleStage:
    {
      if(role.kind == Onnx::ModelKind::RtmoPose)
      {
        runRTMO(src);
      }
      else
      {
        const int ms = role.input_w > 0 ? role.input_w : 640;
        const Onnx::Affine M = Onnx::ROI::wholeFrameFitAffine(
            in_tex.width, in_tex.height, ms, ms);
        runYOLOPose(src, M);
      }
      break;
    }
    case Onnx::ModelStage::Landmark:
    default:
    {
      const int mw = role.input_w > 0 ? role.input_w : 256;
      const int mh = role.input_h > 0 ? role.input_h : 256;
      if(role.kind == Onnx::ModelKind::MoveNetPose)
      {
        runMoveNet(role, draw, src, mw, mh);
        break;
      }
      m_landmark_score = 1.f;
      // InstantHMR crops a person box and is conditioned on where that box
      // sits in the frame: with no detector, the frame IS the box (upstream's
      // square 1.2x crop of it, black outside), not the letterbox the other
      // landmark models get, so the crop and its CLIFF vector agree.
      const Onnx::Affine M
          = role.kind == Onnx::ModelKind::InstantHmr
                ? Onnx::ROI::rectToAffine(
                      instantHmrFrameRect(in_tex.width, in_tex.height, mw, mh),
                      mw, mh)
                : Onnx::ROI::wholeFrameFitAffine(in_tex.width, in_tex.height, mw, mh);
      runLandmark(role, draw, src, M);
      break;
    }
  }
}

} // namespace OnnxModels
