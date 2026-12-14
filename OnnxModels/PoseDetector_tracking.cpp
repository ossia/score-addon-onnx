#include "PoseDetector_internal.hpp"

#include <cstdlib>

namespace OnnxModels
{

static Onnx::Symmetry symmetryOf(const Onnx::ModelRole& role, bool enabled)
{
  if (!enabled)
    return Onnx::Symmetry::Off;
  using D = Onnx::ModelDomain;
  switch (role.domain)
  {
    case D::Body:
      return Onnx::Symmetry::Body;
    case D::Animal:
      return Onnx::Symmetry::Animal;
    case D::Face:
      return Onnx::Symmetry::Face;
    default:
      return Onnx::Symmetry::Off;
  }
}

static std::span<const Onnx::Skel::Bone> gateEdges(const Onnx::ModelRole& role, size_t n)
{
  using namespace Onnx::Skel;
  if(n == 21) return hand21_bones;
  if(n == 68) return dlib68_bones;
  if(n == 70) return mhr70_bones;
  if(n == 133 || (n == 17 && role.domain != Onnx::ModelDomain::Animal))
    return coco17_bones;
  return {}; // robust translation and joint velocity still work on arbitrary meshes
}

// A retained pose is usable as a control, not a new observation.
static void clearEvidence(DetectedPose& p)
{
  p.mean_confidence = 0.f;
  for(auto& k : p.keypoints) k.confidence = 0.f;
  for(auto& k : p.world) k.confidence = 0.f;
}

// Keep identity memory independent from the grace period for generating output.
// A numeric ID is evidence, not authority: after occlusion even an established
// track can be matched to a small object inside the old crop.
int PoseDetector::lockedPrimary() const
{
  const auto& a = m_follow_pose.box;
  const float age = std::max(0.f, float(m_arrival_seconds - m_follow_seen));
  const float dx = std::clamp(m_follow_vx * std::min(age, .1f), -.12f, .12f);
  const float dy = std::clamp(m_follow_vy * std::min(age, .1f), -.12f, .12f);
  const float aspect = float(std::max(1, m_frame_w)) / std::max(1, m_frame_h);
  const float size = std::max(a.w * aspect, a.h);
  const bool edge = a.x < 0.f || a.y < 0.f || a.x + a.w > 1.f || a.y + a.h > 1.f;
  const float floor = inputs.lock_span.value;
  int best = -1;
  float cost = 1e9f;
  for(int i = 0; i < int(m_instances.size()); ++i)
  {
    const auto& p = m_instances[i];
    const auto& b = p.box;
    const bool same = p.track_id == m_primary_id;
    if(!(p.mean_confidence > 0.f && b.w > 0.f && b.h > 0.f)
       || std::max(b.w * aspect, b.h) < floor)
      continue;
    const float area = b.w * b.h;
    if(m_follow_seen < 0.)
    {
      if(-area < cost)
      {
        best = i;
        cost = -area;
      }
      continue;
    }
    if(p.class_id != m_follow_pose.class_id)
      continue;
    const float ratio = area / std::max(1e-8f, m_lock_area);
    const float x = b.x - a.x + .5f * (b.w - a.w) - dx;
    const float y = b.y - a.y + .5f * (b.h - a.h) - dy;
    const float distance = std::hypot(x * aspect, y) / std::max(.001f, size);
    // Search expands with elapsed time, but an unrelated smaller bystander
    // never becomes a good match just because the timeout expired.
    const float radius = (same ? .52f : .32f) + std::min(1.35f, age * 2.f);
    // A cropped subject may re-enter after the camera zooms out. Only
    // relax scale near a clipped edge after an actual interruption.
    const bool returning = age > .35f && ((edge && distance < .85f && !same)
                                         || (floor > 0.f && distance < 1.25f));
    if(!(ratio >= (returning ? .14f : .29f) && ratio <= 5.f && distance <= radius))
      continue;
    if(!same && (age > 2.f || !supportsChallenge(p)))
      continue;
    const float score = distance + .25f * std::abs(std::log(ratio)) - (same ? .65f : 0.f);
    if(score < cost)
    {
      cost = score;
      best = i;
    }
  }
  return best;
}

bool PoseDetector::waitingForTarget() const
{
  return inputs.track_ids.value
         && (inputs.primary_selection.value == PrimarySelection::Follow
             || inputs.primary_selection.value == PrimarySelection::Lock)
         && inputs.follow_grace.value > 0 && m_follow_seen >= 0.
         && m_follow_layout == int(inputs.skeleton_type.value)
         && m_arrival_seconds >= m_follow_seen
         && m_arrival_seconds - m_follow_seen <= .001 * inputs.follow_grace.value;
}

// Death gate: on a no-detection frame, age the multi-instance tracker.
// update({}) predicts every track forward (Kalman) and advances
// time_since_update, so the death sweep (max_age) fires and a track surviving a
// brief dropout keeps its id on re-acquisition instead of being matched as a
// fresh detection -> new id. Without this the tracker is frozen, not aged.
void PoseDetector::ageTracker()
{
  // An empty list, NOT m_track_in.clear(): m_track_in's elements (and their
  // keypoint / 3D payload vectors) are reused across frames by emitInstances,
  // and clearing would free them, re-allocating on the next detection frame.
  static const std::vector<Onnx::Track::Detection> no_detections;
  m_tracker.update(no_detections);
}

// Rebuild m_instances from the still-live, recently-seen tracker tracks (their
// Kalman-coasted box + One-Euro keypoints) and draw/publish them, so an
// instance doesn't visually blink during a 1-2 frame dropout. Returns false if
// no track is fresh enough to show (caller then falls back to passthrough).
bool PoseDetector::reEmitCoasted(PoseWorkflow draw)
{
  // Only show a coasted ghost for the user's Detection-Hold window; a subject
  // that genuinely left shouldn't linger (the track itself still survives to
  // max_age for ID reuse). 0 = no visible coast.
  const int coast_limit
      = std::clamp(static_cast<int>(inputs.hold_frames.value), 0, 60);
  if(coast_limit <= 0)
    return false;
  m_instances.clear();
  const int limit = instanceBudget(draw, inputs.max_instances.value);
  for(const auto& tk : m_tracker.tracks())
  {
    if(int(m_instances.size()) == limit)
      break;
    if(!tk.confirmed || tk.time_since_update <= 0
       || tk.time_since_update > coast_limit)
      continue;
    const auto bb = tk.box();
    const bool has_box = bb.w > 0.f && bb.h > 0.f;
    // A box-only track (box detection: no keypoints) must still coast on its
    // Kalman box — the previous `kpts_smooth.empty()` skip is exactly why boxes
    // blinked on every dropout regardless of the gates. Skip only a track with
    // nothing to draw at all.
    if(tk.kpts_smooth.empty() && !has_box)
      continue;
    DetectedPose p;
    const auto& shown = inputs.smoothing.value && inputs.smoothing_amount.value > 1.f
                            && !tk.display.points.empty() ? tk.display.points : tk.kpts_smooth;
    p.keypoints.reserve(shown.size());
    for(const auto& k : shown)
      p.keypoints.push_back({k.x, k.y, k.z, k.score});
    // The 3D payload coasts with the id too (its last smoothed value, held
    // still — there is no motion model for it), so a CameraXYZ / BodyParams
    // consumer doesn't see the instance lose its 3D on a dropout frame while
    // its 2D keypoints are still shown.
    p.world.reserve(tk.world_smooth.size());
    for(const auto& k : tk.world_smooth)
      p.world.push_back({k.x, k.y, k.z, k.score});
    p.translation = tk.translation_smooth;
    p.body_params = tk.params_smooth;
    p.rig_offset = tk.rig_offset_smooth;
    if(has_box)
      p.box = {bb.cx - bb.w * 0.5f, bb.cy - bb.h * 0.5f, bb.w, bb.h};
    p.mean_confidence = tk.score;
    p.track_id = tk.id;
    if(inputs.joint_gate.value)
      clearEvidence(p);
    m_instances.push_back(std::move(p));
  }
  if(m_instances.empty())
    return false;
  // do_track=false: we already aged the tracker; just remap/draw/publish.
  emitInstances(draw, /*do_track=*/false);
  return true;
}

// Tracking-path no-detection handler: age the tracker, re-emit coasted poses if
// any are fresh, else passthrough.
void PoseDetector::coastOrPassthrough(
    PoseWorkflow draw, const Onnx::ImageView& src)
{
  if(inputs.track_ids.value)
  {
    ageTracker();
    if(reEmitCoasted(draw))
      return;
    if(waitingForTarget())
    {
      m_instances.clear();
      emitInstances(draw, false);
      return;
    }
  }
  passthrough(src);
}

// Single-instance no-detection handler: re-emit the last good pose (its smoothed
// keypoints + smoothed box, drawn again) for up to Detection-Hold frames so a
// 1-2 frame detector dropout / low-confidence frame doesn't blink, then blank.
void PoseDetector::holdOrPassthrough(const Onnx::ImageView& src)
{
  const int hold = std::clamp(static_cast<int>(inputs.hold_frames.value), 0, 60);
  if(hold > 0 && m_last_single_pose && m_hold_frames < hold)
  {
    ++m_hold_frames;
    ++m_lost_frames; // still counts toward passthrough's sustained-loss reset
    outputs.detection.value = m_last_single_pose;
    if(inputs.joint_gate.value)
      clearEvidence(*outputs.detection.value);
    // The held pose's mesh is still in its slot (a hold evaluates nothing).
    drawSkeleton(*m_last_single_pose, m_last_single_draw, m_single_mesh);
    generateGeometryOutput(
        *outputs.detection.value, m_last_single_draw, m_single_mesh);
    // Keep m_had_detection true: a held subject should re-acquire at the lenient
    // (exit) detector threshold, not snap back to the strict enter threshold.
    return;
  }
  passthrough(src);
}

void PoseDetector::resetSmoothers()
{
  m_smoother.reset();
  m_world_smoother.reset();
  m_prev_detail_kps.clear();
  m_display_smoothing.points.clear();
  m_trans_smoother.reset();
  m_params_smoother.reset();
  m_offset_smoother.reset();
}

void PoseDetector::smooth3D(DetectedPose& pose, bool weight_world_visibility)
{
  const Smoothing3D p3
      = smoothing3D(inputs.smoothing_amount.value, m_params_beta);
  const float dt = Onnx::kNominalFrameDt;
  if(!pose.world.empty())
  {
    m_world_smoother.configure(p3.world_min_cutoff, p3.world_beta);
    Onnx::smoothXYZ(m_world_smoother, std::span<PoseKeypoint>(pose.world), dt,
                    [weight_world_visibility](const PoseKeypoint& k) {
                      return weight_world_visibility ? Onnx::landmarkTrust(k.confidence) : 1.f;
                    });
  }
  if(!pose.translation.empty())
  {
    m_trans_smoother.configure(p3.trans_min_cutoff, p3.trans_beta);
    Onnx::smoothParams(
        m_trans_smoother, std::span<float>(pose.translation), {}, dt);
  }
  if(!pose.body_params.empty())
  {
    m_params_smoother.configure(p3.params_min_cutoff, p3.params_beta);
    Onnx::smoothParams(
        m_params_smoother, std::span<float>(pose.body_params),
        m_params_angle_mask, dt);
  }
  // The pelvis in the rig frame comes from the same joint head as world:
  // same tuning. The mesh origin is then translation - rig_offset, both
  // smoothed, so the mesh follows exactly the translation the keypoints use.
  if(!pose.rig_offset.empty())
  {
    m_offset_smoother.configure(p3.world_min_cutoff, p3.world_beta);
    Onnx::smoothParams(
        m_offset_smoother, std::span<float>(pose.rig_offset), {}, dt);
  }
}

void PoseDetector::observeLandmarks(const DetectedPose& pose)
{
  m_temporal.add(pose.track_id, pose.keypoints, pose.world);
  if(inputs.joint_loss.value != Onnx::Prediction::Mode::Off)
    m_predictions.add(
        pose.track_id, pose.keypoints, pose.world,
        double(m_frame_w) / std::max(1, m_frame_h), predictionEdges(pose.keypoints.size()),
        outputs.prediction_geometry.value, outputs.prediction_status.value);
}

void PoseDetector::applySmoothing(DetectedPose& pose, bool conf_hold, bool weight_world_visibility)
{
  if(inputs.joint_gate.value)
    m_joint_gate.apply(
        pose.keypoints,
        pose.world,
        m_arrival_seconds,
        float(m_frame_w) / std::max(1, m_frame_h),
        inputs.joint_speed.value,
        gateEdges(m_landmark_role, pose.keypoints.size()),
        symmetryOf(m_landmark_role, inputs.bilateral.value));
  else
    m_joint_gate.reset();
  observeLandmarks(pose);
  m_lost_frames = 0; // we have a pose this frame
  if(!inputs.smoothing.value)
  {
    // Smoothing off: drop the filter state so switching it back on starts
    // from the current pose instead of pulling toward the one before the
    // toggle. Free when already clear.
    resetSmoothers();
    return;
  }
  smooth3D(pose, weight_world_visibility); // metric 3D payload: its own real-unit filters
  if(pose.keypoints.empty())
    return;
  const float amt
      = std::clamp(static_cast<float>(inputs.smoothing_amount.value), 0.f, 1.f);

  // One-Euro is a jitter-vs-lag trade governed by TWO params (see the original
  // paper + MediaPipe's LandmarksSmoothingCalculator):
  //   * min_cutoff — the smoothing when the point is (nearly) still. Low = very
  //     smooth at rest. This is what kills jiggle.
  //   * beta       — how fast the cutoff opens up with speed. This is what keeps
  //     motion responsive (low lag). For NORMALIZED [0,1] coords the per-frame
  //     velocity is tiny (~0.01-0.1), so beta must be O(1-10), not 0.02 — that
  //     was why max smoothing felt "too smooth/laggy": no speed adaptivity.
  // Map the single Amount slider onto both: more amount => lower rest-cutoff and
  // (slightly) higher beta so heavy smoothing still tracks fast motion.
  const float min_cutoff = 5.0f * std::pow(0.02f / 5.0f, amt); // 5 -> 0.02 Hz
  const float beta = 1.0f + 4.0f * amt;                        // 1 -> 5

  // Filter the raw normalized coordinates. NOTE: an earlier "scale-aware"
  // variant divided each coord by the per-frame keypoint-bbox diagonal. Because
  // the One-Euro STATE is kept in those units while the bbox size changes every
  // frame, a frame with a small/sparse bbox multiplied the lagged state by a
  // tiny scale and collapsed *every* point toward (0,0) — the "all points jump
  // to the top-left" glitch. Scale normalization needs a STABLE per-subject
  // scale; revisit once per-track IDs (ByteTrack) provide one.
  m_smoother.configure(min_cutoff, beta);
  m_smoother.ensure(pose.keypoints.size() * 3);
  const bool detail = detailLandmarks(m_landmark_role);
  const bool have_prev = detail && m_prev_detail_kps.size() == pose.keypoints.size();
  for(size_t i = 0; i < pose.keypoints.size(); ++i)
  {
    auto& k = pose.keypoints[i];
    if(detail)
    {
      // Keep the established hand/face response, including instance-wide
      // presence scores. Hand tracking feeds these coordinates back into its ROI.
      if(!finitef(k.x) || !finitef(k.y) || !finitef(k.z))
        continue;
      k.x = m_smoother.f[i * 3].filter(k.x, 1.f);
      k.y = m_smoother.f[i * 3 + 1].filter(k.y, 1.f);
      k.z = m_smoother.f[i * 3 + 2].filter(k.z, 1.f);
      if(have_prev)
      {
        const float w = std::clamp(k.confidence, 0.f, 1.f);
        const auto& prev = m_prev_detail_kps[i];
        if(finitef(prev.x) && finitef(prev.y))
        {
          k.x = w * k.x + (1.f - w) * prev.x;
          k.y = w * k.y + (1.f - w) * prev.y;
          k.z = w * k.z + (1.f - w) * prev.z;
        }
      }
      continue;
    }
    const float trust = conf_hold ? Onnx::landmarkTrust(k.confidence) : 1.f;
    k.x = Onnx::filterLandmark(m_smoother.f[i * 3], k.x, trust);
    k.y = Onnx::filterLandmark(m_smoother.f[i * 3 + 1], k.y, trust);
    k.z = Onnx::filterLandmark(m_smoother.f[i * 3 + 2], k.z, trust);
  }
  if(detail)
    m_prev_detail_kps = pose.keypoints;
}

// ROI rect derived from the previous frame's landmarks (MediaPipe tracking
// loop): bbox of the confident keypoints, expanded, with a rotation taken from
// a domain-appropriate keypoint pair so the crop follows the subject.
Onnx::ROI::Rect PoseDetector::roiRectFromKeypoints(
    PoseWorkflow draw, const std::vector<PoseKeypoint>& kps, int W, int H,
    int model_w, int model_h)
{
  Onnx::ROI::Rect r{}; // w==0 means "invalid" (caller falls back to detecting)
  if(kps.empty())
    return r;

  auto kp = [&](int i) -> Onnx::Vec2 {
    return (i >= 0 && i < (int)kps.size()) ? Onnx::Vec2{kps[i].x * W, kps[i].y * H}
                                           : Onnx::Vec2{0, 0};
  };
  auto conf = [&](int i) {
    return (i >= 0 && i < (int)kps.size()) ? kps[i].confidence : 0.f;
  };
  auto mid = [&](int a, int b) -> Onnx::Vec2 {
    return {(kp(a).x + kp(b).x) * 0.5f, (kp(a).y + kp(b).y) * 0.5f};
  };

  // bbox of confident keypoints (image px) + count
  int nconf = 0;
  float minx = 1e9f, miny = 1e9f, maxx = -1e9f, maxy = -1e9f;
  for(const auto& k : kps)
  {
    if(k.confidence < 0.2f)
      continue;
    ++nconf;
    const float x = k.x * W, y = k.y * H;
    minx = std::min(minx, x); maxx = std::max(maxx, x);
    miny = std::min(miny, y); maxy = std::max(maxy, y);
  }
  if(nconf < 3 || maxx <= minx)
    return r; // too sparse/degenerate -> invalid -> re-detect
  const float bbox_cx = 0.5f * (minx + maxx);
  const float bbox_cy = 0.5f * (miny + maxy);
  const float bw = maxx - minx, bh = maxy - miny;

  switch(draw)
  {
    case PoseWorkflow::BlazePose:
    {
      // Match the DETECTOR's alignment rect: hip-centered, size = 2 x radius to
      // the farthest body point, rotated so hips->shoulders points "up". Using
      // the keypoint bbox center/size instead re-frames the crop and makes the
      // landmark model drift (and can collapse to image center). Every joint
      // counts, visible or not: BlazePose places occluded joints too (their
      // confidence is MediaPipe's visibility), and the pose itself passed its
      // presence gate.
      const Onnx::Vec2 hip = mid(23, 24), sh = mid(11, 12);
      float R = 0.f;
      for(int i = 0; i < std::min<int>(33, kps.size()); ++i)
        R = std::max(R, float(std::hypot(kp(i).x - hip.x, kp(i).y - hip.y)));
      const float size = 2.0f * R * 1.15f;
      const float target = float(M_PI) / 2.0f;
      r.cx = hip.x;
      r.cy = hip.y;
      r.w = r.h = size;
      r.angle = target - std::atan2(-(sh.y - hip.y), sh.x - hip.x);
      break;
    }
    case PoseWorkflow::MediaPipeHands:
    {
      // MediaPipe's own landmarks -> ROI rule, which the hand landmark
      // model's crops were trained on.
      if(kps.size() != 21)
        return r;
      r = Onnx::ROI::handRectFromLandmarks(kp);
      break;
    }
    case PoseWorkflow::FaceMesh:
    case PoseWorkflow::MobileFaceNet:
    {
      const int e0 = (draw == PoseWorkflow::FaceMesh) ? 33 : 36;
      const int e1 = (draw == PoseWorkflow::FaceMesh) ? 263 : 45;
      const float size = std::max(bw, bh) * 1.5f;
      r.cx = bbox_cx; r.cy = bbox_cy; r.w = r.h = size;
      r.angle = -std::atan2(
          -(kp(e1).y - kp(e0).y), kp(e1).x - kp(e0).x);
      break;
    }
    default:
    {
      // A top-down hand model (RTMPose-hand): the box of all its joints,
      // padded like the hand-detector boxes it was trained on. With two hands
      // close together, some joints can land on the other hand: their box
      // then covers both, the next crop's joints spread over both again, and
      // the crop never recovers. So the joints must stay within reach of the
      // palm (no fingertip is 1.6 palm lengths from the palm's centre, the
      // palm length being wrist to middle MCP, which a stray finger does not
      // move); a hand with joints beyond it is re-detected instead.
      if(kps.size() == 21)
      {
        const float palm = std::hypot(kp(9).x - kp(0).x, kp(9).y - kp(0).y);
        const Onnx::Vec2 c{
            (kp(0).x + kp(5).x + kp(9).x + kp(13).x + kp(17).x) / 5.f,
            (kp(0).y + kp(5).y + kp(9).y + kp(13).y + kp(17).y) / 5.f};
        if(!(palm > 1.f))
          return r;
        float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
        for(int i = 0; i < 21; ++i)
        {
          if(std::hypot(kp(i).x - c.x, kp(i).y - c.y) > 2.f * palm)
            return r;
          x0 = std::min(x0, kp(i).x);
          x1 = std::max(x1, kp(i).x);
          y0 = std::min(y0, kp(i).y);
          y1 = std::max(y1, kp(i).y);
        }
        r = Onnx::ROI::topdownRect(
            Onnx::Rect{x0, y0, x1 - x0, y1 - y0}, model_w, model_h, 1.25f);
        break;
      }
      // top-down (RTMPose/ViTPose/YOLO): axis-aligned bbox, aspect-fixed.
      // Recompute the bbox from only WELL-confident points: wholebody (133)
      // emits many low-confidence face/hand points that, if included, blow up
      // the bbox and send the crop off the subject. Require >=0.35 here.
      float bx0 = 1e9f, by0 = 1e9f, bx1 = -1e9f, by1 = -1e9f;
      int n = 0;
      for(const auto& k : kps)
      {
        if(k.confidence < 0.35f)
          continue;
        ++n;
        const float x = k.x * W, y = k.y * H;
        bx0 = std::min(bx0, x); bx1 = std::max(bx1, x);
        by0 = std::min(by0, y); by1 = std::max(by1, y);
      }
      if(n < 3 || bx1 <= bx0)
        return Onnx::ROI::Rect{}; // invalid -> re-detect
      float sw = (bx1 - bx0) * 1.25f, sh = (by1 - by0) * 1.25f;
      const float a = float(model_w) / float(model_h);
      if(sw > sh * a) sh = sw / a; else sw = sh * a;
      r.cx = 0.5f * (bx0 + bx1); r.cy = 0.5f * (by0 + by1);
      r.w = sw; r.h = sh; r.angle = 0.f;
      break;
    }
  }
  return r;
}

Onnx::ROI::Rect PoseDetector::smoothRoi(Onnx::ROI::Rect r)
{
  if(!inputs.track_roi.value && !inputs.smoothing.value)
    return r;
  // ROI is smoothed a bit more aggressively than keypoints (it should be very
  // stable for a still subject); reuse the smoothing amount, biased lower.
  const float amt
      = std::clamp(static_cast<float>(inputs.smoothing_amount.value), 0.f, 1.f);
  const float min_cutoff = 15.0f * std::pow(0.005f / 15.0f, amt);
  m_roi_smoother.configure(min_cutoff, 0.01f);
  float v[5] = {r.cx, r.cy, r.w, r.h, r.angle};
  m_roi_smoother.smooth(v, 1.0f);
  return Onnx::ROI::Rect{v[0], v[1], v[2], v[3], v[4]};
}

// Multi-instance two-stage path (Track IDs on): detect top-K (or reuse per-track
// ROIs on detector-skip frames), landmark each into m_instances, then emit.
void PoseDetector::runMultiInstance(
    const Onnx::ModelRole& role, PoseWorkflow draw, const Onnx::ImageView& src)
{
  const int W = inputs.image.texture.width, H = inputs.image.texture.height;
  const int mw = role.input_w > 0 ? role.input_w : 256;
  const int mh = role.input_h > 0 ? role.input_h : 256;
  const int max_inst = std::clamp(static_cast<int>(inputs.max_instances.value), 1, 16);

  // A top-down hand model (RTMPose-hand) is steady on the box of its own
  // landmarks, the crop a hand detector gives it.
  const bool hands = role.domain == Onnx::ModelDomain::Hand;
  const bool hand_topdown = hands && role.kind != Onnx::ModelKind::HandLandmark;
  const bool bounded = topDownFeedback(role) && !hands && inputs.track_roi.value;
  const bool priority = bounded && inputs.landmark_priority.value;
  std::array<LandmarkWindow, 16> proposed{};
  const bool roi_trackable
      = role.kind == Onnx::ModelKind::BlazePoseLandmark
        || role.kind == Onnx::ModelKind::HandLandmark
        || role.kind == Onnx::ModelKind::FaceMeshLandmark || hand_topdown;
  const int cadence = std::max(1, int(inputs.detector_cadence.value));
  // Lock needs the original detector phase for identity recovery. Even
  // delaying one refresh on a still pose can lose the next inversion.
  const bool adaptive = inputs.adaptive_refresh.value && inputs.track_roi.value
                        && inputs.primary_selection.value != PrimarySelection::Lock;
  const bool focus = m_was_focused && m_follow_seen >= 0.;
  const float age = float(m_arrival_seconds - m_follow_seen);
  const auto& box = m_follow_pose.box;
  const Onnx::ROI::Rect expected{
      (box.x + .5f * box.w + std::clamp(m_follow_vx * std::min(.1f, age), -.12f, .12f)) * W,
      (box.y + .5f * box.h + std::clamp(m_follow_vy * std::min(.1f, age), -.12f, .12f)) * H,
      box.w * W, box.h * H, 0.f};
  auto skipCrop = [&](const Onnx::ROI::Rect& r) {
    return focus && !plausibleCrop(r, expected, age);
  };
  const double dt = m_arrival_seconds - m_last_multi;
  m_last_multi = m_arrival_seconds;
  const bool recover = m_recover || dt <= 0. || dt > .25;
  const int detect_cadence = adaptive
      ? refreshPeriod(cadence, m_stable_frames, m_arrival_seconds - m_last_global, recover)
      : cadence;
  m_recover = false;
  if(adaptive && recover)
    m_frames_since_detect = detect_cadence;

  // --- Gather this frame's ROIs (image px), then batch-landmark them. ---
  // m_roi_scores parallels m_rois (not m_dets: an invalid rect is skipped).
  m_rois.clear();
  m_roi_scores.clear();
  m_roi_refine.clear();

  // MediaPipe's multi-hand loop, for the hand models with Track ROI:
  // every live hand keeps its landmark-derived ROI every frame, and the
  // detector (every Detector Cadence frames, or when no hand is tracked) only
  // ADDS the hands no tracked ROI covers. The Detector Tiles are then scanned
  // a few per detection pass instead of all at once. Landmark Priority also
  // merges top-down windows, but validates each detector correction against
  // its previous framing instead of replacing the tracked batch.
  const bool merge = inputs.track_roi.value
                     && (role.kind == Onnx::ModelKind::HandLandmark || hand_topdown);

  bool refine = false; // see refineHandRect
  const bool use_track_rois
      = inputs.track_roi.value && roi_trackable && !m_tracker.tracks().empty()
        && (merge || m_frames_since_detect + 1 < detect_cadence);
  if (priority)
  {
    ++m_frames_since_detect;
    for (int j = 0; j < m_window_count && int(m_rois.size()) < max_inst; ++j)
    {
      const auto& win = m_windows[j];
      if(skipCrop(win.rect))
        continue;
      if (!supportedWindow(win, m_arrival_seconds)
          || !hasCropDetail(src, win.rect))
      {
        m_frames_since_detect = detect_cadence;
        continue;
      }
      proposed[m_rois.size()] = win;
      m_rois.push_back(win.rect);
      m_roi_scores.push_back(win.score);
      m_roi_refine.push_back(false);
    }
  }
  else if (
      bounded && m_window_count > 0 && m_window_count <= max_inst
      && m_frames_since_detect + 1 < detect_cadence)
  {
    ++m_frames_since_detect;
    for(int i = 0; i < m_window_count; ++i)
      if(!hasCropDetail(src, m_windows[i].rect))
        m_window_count = 0;
    for(int i = 0; i < m_window_count; ++i)
    {
      if(skipCrop(m_windows[i].rect))
        continue;
      if(m_rois.size() != size_t(i))
        m_windows[m_rois.size()] = m_windows[i];
      m_rois.push_back(m_windows[i].rect);
      m_roi_scores.push_back(m_windows[i].score);
      m_roi_refine.push_back(false);
    }
  }
  else if(use_track_rois)
  {
    ++m_frames_since_detect;
    for(const auto& tk : m_tracker.tracks())
    {
      if(tk.time_since_update != 0 || tk.kpts_smooth.empty())
        continue;
      m_kp_scratch.clear();
      m_kp_scratch.reserve(tk.kpts_smooth.size());
      for(const auto& k : tk.kpts_smooth)
        m_kp_scratch.push_back({k.x, k.y, k.z, k.score});
      const Onnx::ROI::Rect r
          = roiRectFromKeypoints(draw, m_kp_scratch, W, H, mw, mh);
      if(!skipCrop(r) && rectValid(r, W, H, hands) && static_cast<int>(m_rois.size()) < max_inst
         && (!inputs.joint_gate.value || hasCropDetail(src, r)))
      {
        m_rois.push_back(r);
        m_roi_scores.push_back(1.f); // a tracking ROI has no detector score
        m_roi_refine.push_back(false);
      }
    }
    if(m_rois.empty())
      m_frames_since_detect = detect_cadence; // force re-detect next frame
  }
  const int n_tracked = static_cast<int>(m_rois.size());

  const bool search = inputs.local_redetection.value && inputs.track_roi.value
                      && inputs.primary_selection.value == PrimarySelection::Lock
                      && m_follow_seen >= 0. && m_arrival_seconds - m_follow_seen <= 2.;
  const bool detect
      = (merge || priority)
            ? (n_tracked == 0 || m_frames_since_detect >= detect_cadence)
            : m_rois.empty();
  if(detect)
  {
    m_frames_since_detect = 0;
    m_last_global = m_arrival_seconds;
    // Merging: the whole frame and the next tiles of the rolling scan.
    m_dets = runDetector(
        m_detector_role, src, role.domain, detectorClass(), nullptr, -1.f,
        merge ? kTilesPerPass : 0);
    // App-side NMS before the tracker: the end2end / PINTO / pre-decoded
    // detector branches assume the graph already deduplicated, but some exports
    // emit overlapping boxes for one subject. Two boxes -> two ROIs -> two
    // competing tracks -> per-frame ID churn. NMS here is idempotent for the
    // branches that already ran it inside runDetector. People are not checked
    // for nesting: in a crowd, one person's box often lies within another's.
    m_dets = Onnx::Detection::nms(
        std::move(m_dets), 0.45f, role.domain == Onnx::ModelDomain::Body ? 0.f : 0.8f);
    if(search)
    {
      const Onnx::ROI::Rect previous{(box.x + .5f * box.w) * W, (box.y + .5f * box.h) * H,
                                      box.w * W, box.h * H, 0.f};
      const bool supported = priority && std::any_of(
          proposed.begin(), proposed.begin() + n_tracked, [&](const LandmarkWindow& win) {
            return roiOverlap(win.rect, previous) > .35f
                   && m_arrival_seconds - win.confirmed < .001 * inputs.search_delay.value;
          });
      if(!supported)
        searchTarget(role, src);
    }
    // Cull before top-K so unrelated detections cannot evict the target.
    if(focus)
      std::erase_if(m_dets, [&](const auto& d) {
        return skipCrop(detectionRect(role, d, W, H));
      });
    if (!priority && static_cast<int>(m_dets.size()) > max_inst)
    {
      std::partial_sort(
          m_dets.begin(), m_dets.begin() + max_inst, m_dets.end(),
          [](const auto& a, const auto& b) { return a.score > b.score; });
      m_dets.resize(max_inst);
    }
    for(const auto& d : m_dets)
    {
      if (!priority && static_cast<int>(m_rois.size()) >= max_inst)
        break;
      auto r = detectionRect(role, d, W, H);
      if(!rectValid(r, W, H, hands))
        continue;
      if(bounded)
        refreshOrientation(r, role, m_orientation, std::span(m_windows).first(m_window_count));
      if((bounded || inputs.joint_gate.value) && !hasCropDetail(src, r))
        continue;
      if (priority)
      {
        const Onnx::Vec2 size{d.w * W, d.h * H};
        int best = -1;
        float overlap = .3f;
        bool conflict = false;
        for (int j = 0; j < n_tracked; ++j)
        {
          const float iou = roiOverlap(m_rois[j], r);
          if (iou > overlap)
          {
            overlap = iou;
            best = j;
          }
          conflict |= conflictingProposal(proposed[j], r, size);
        }
        if (best >= 0)
        {
          auto& win = proposed[best];
          if (win.confirmed != m_arrival_seconds
              && confirmWindow(win, r, size, d.score, m_arrival_seconds))
          {
            m_rois[best] = win.rect;
            m_roi_scores[best] = win.score;
          }
          continue;
        }
        if (conflict || int(m_rois.size()) >= max_inst)
          continue;
        proposed[m_rois.size()] = {r, {}, d.score, m_arrival_seconds, size};
      }
      // A hand already tracked: its landmark ROI is the better crop.
      const bool covered = std::any_of(
          m_rois.begin(), m_rois.begin() + n_tracked,
          [&](const Onnx::ROI::Rect& t) { return roiOverlap(r, t) > 0.3f; });
      if(covered)
        continue;
      m_rois.push_back(r);
      m_roi_scores.push_back(std::clamp(d.score, 0.f, 1.f));
      m_roi_refine.push_back(refinesHandRoi(role, d));
      refine = refine || m_roi_refine.back();
    }
  }

  if(m_rois.empty())
  {
    m_stable_frames = 0;
    m_window_count = 0;
    coastOrPassthrough(draw, src);
    return;
  }

  runLandmarkBatch(role, draw, src, m_rois); // batched if the model allows
  bool stable = adaptive && !recover && !m_instances.empty()
                && m_instances.size() == m_rois.size() && n_tracked == int(m_rois.size());

  // When separating SimCC instance and joint evidence, associate the
  // detector-anchored window, not an extent that collapses when only a few
  // peaks survive. Keep the same center and undo top-down crop padding.
  if ((inputs.validate_simcc.value && role.kind == Onnx::ModelKind::SimccPose)
      || (priority && role.domain == Onnx::ModelDomain::Body))
  {
    for(size_t i = 0; i < m_instances.size(); ++i)
    {
      const auto& r = m_rois[m_instance_roi[i]];
      const float w = r.w / (1.25f * W), h = r.h / (1.25f * H);
      m_instances[i].box = {r.cx / W - .5f * w, r.cy / H - .5f * h, w, h};
    }
  }

  // m_instance_roi still addresses this batch here, before filtering,
  // association, remapping and rendering. Never feed a held pose back in.
  m_window_count = 0;
  if (priority)
  {
    for (size_t i = 0; i < m_instances.size(); ++i)
    {
      const int j = m_instance_roi[i];
      auto& win = proposed[j];
      if (followLandmarks(
              win,
              role,
              m_instances[i].keypoints,
              W,
              H,
              j >= n_tracked,
              m_orientation,
              true))
      {
        m_windows[m_window_count++] = win;
        const auto& r = m_rois[j];
        if(stable)
          stable = win.quality >= .85f && rectClose(win.rect, r)
                   && m_arrival_seconds - win.confirmed <= .20;
      }
      else
      {
        stable = false;
        m_frames_since_detect = detect_cadence;
      }
    }
  }
  else if (bounded && m_instances.size() == m_rois.size())
  {
    m_window_count = int(m_rois.size());
    for(size_t i = 0; i < m_instances.size(); ++i)
    {
      const int j = m_instance_roi[i];
      if(detect)
        m_windows[j] = {m_rois[j], {}, m_roi_scores[j]};
      if(!followLandmarks(m_windows[j], role, m_instances[i].keypoints, W, H, detect, m_orientation))
      {
        // Do not extrapolate weak joints. Refresh immediately but retain the
        // last orientation for matching detections across this one frame.
        m_frames_since_detect = detect_cadence;
      }
    }
  }

  // Whole-hand boxes: a second batch on the rects the first pass's landmarks
  // give (see refineHandRect), for the hands detected from such a box. Each
  // replaces its first-pass result, which stays when the second crop misses.
  if(refine && !m_instances.empty())
  {
    m_refine_rois.clear();
    m_refine_of.clear();
    m_roi_scores.clear();
    for(size_t i = 0; i < m_instances.size(); ++i)
    {
      const auto& p = m_instances[i];
      if(!m_roi_refine[m_instance_roi[i]] || p.keypoints.size() != 21)
        continue;
      const auto r = Onnx::ROI::handRectFromLandmarks([&](int k) {
        return Onnx::Vec2{p.keypoints[k].x * W, p.keypoints[k].y * H};
      });
      if(rectValid(r, W, H, hands))
      {
        m_refine_rois.push_back(r);
        m_refine_of.push_back(static_cast<int>(i));
        m_roi_scores.push_back(std::clamp(p.mean_confidence, 0.f, 1.f));
      }
    }
    if(!m_refine_rois.empty())
    {
      std::swap(m_instances, m_refine_first);
      runLandmarkBatch(role, draw, src, m_refine_rois);
      for(size_t k = 0; k < m_instances.size(); ++k)
        m_refine_first[m_refine_of[m_instance_roi[k]]] = std::move(m_instances[k]);
      std::swap(m_instances, m_refine_first);
    }
  }

  if(gatesOnMeanConfidence(role))
  {
    const float thr = static_cast<float>(inputs.min_confidence);
    std::erase_if(m_instances, [thr](const DetectedPose& p) {
      return !(p.mean_confidence >= thr);
    });
  }

  if(const float min_size = inputs.min_size.value; min_size > 0.f)
    std::erase_if(m_instances, [&](const DetectedPose& p) {
      return !(poseSize(p, W, H) >= min_size);
    });

  // One hand landmarked twice (a tracked ROI and a detection beside it, or two
  // tiles' detections NMS kept apart): the landmarks coincide. Keep the more
  // confident one, as MediaPipe does on its landmark-derived rects.
  if(role.domain == Onnx::ModelDomain::Hand && m_instances.size() > 1)
    dedupeInstances(0.5f);

  // A tracked subject lost on a frame without detection: detect on the next.
  if(!detect && m_instances.size() < static_cast<size_t>(n_tracked))
    m_frames_since_detect = detect_cadence;
  if(adaptive)
  {
    // Hysteresis is based on observed landmarks, never held output. Keep
    // discovery at normal cadence for models without reliable crop feedback.
    if(stable && !priority)
    {
      // Keep scanning at normal cadence until *all* requested hands are
      // present. Otherwise the first hand delays discovery of the second.
      stable = merge && n_tracked == max_inst
               && std::all_of(m_instances.begin(), m_instances.end(), [](const auto& p) {
                    return p.mean_confidence >= .75f;
                  });
    }
    // A duplicate removed after a global hand scan is not a loss. Only
    // force the next pass when a tracked crop (rather than a proposal) failed.
    m_recover = (!merge && m_instances.size() < size_t(n_tracked))
                || m_frames_since_detect >= detect_cadence;
    m_stable_frames = stable && !m_recover ? std::min(30, m_stable_frames + 1) : 0;
  }
  else
    m_stable_frames = 0;

  if(m_instances.empty())
  {
    coastOrPassthrough(draw, src);
    return;
  }
  emitInstances(draw, /*do_track=*/true);
}

void PoseDetector::dedupeInstances(float iou)
{
  auto bounds = [](const DetectedPose& p) {
    float x0 = 1e30f, y0 = 1e30f, x1 = -1e30f, y1 = -1e30f;
    for(const auto& k : p.keypoints)
    {
      x0 = std::min(x0, k.x);
      x1 = std::max(x1, k.x);
      y0 = std::min(y0, k.y);
      y1 = std::max(y1, k.y);
    }
    return std::array<float, 4>{x0, y0, x1, y1};
  };
  std::sort(m_instances.begin(), m_instances.end(), [](const auto& a, const auto& b) {
    return a.mean_confidence > b.mean_confidence;
  });
  size_t kept = 0;
  for(size_t i = 0; i < m_instances.size(); ++i)
  {
    const auto b = bounds(m_instances[i]);
    bool dup = false;
    for(size_t j = 0; j < kept && !dup; ++j)
    {
      const auto c = bounds(m_instances[j]);
      const float iw = std::min(b[2], c[2]) - std::max(b[0], c[0]);
      const float ih = std::min(b[3], c[3]) - std::max(b[1], c[1]);
      if(iw <= 0.f || ih <= 0.f)
        continue;
      const float inter = iw * ih;
      const float uni
          = (b[2] - b[0]) * (b[3] - b[1]) + (c[2] - c[0]) * (c[3] - c[1]) - inter;
      dup = uni > 0.f && inter / uni > iou;
    }
    if(!dup)
    {
      if(kept != i)
        m_instances[kept] = std::move(m_instances[i]);
      ++kept;
    }
  }
  m_instances.resize(kept);
}

void CrowdSummary::update(
    std::span<const DetectedPose> poses, double now, std::vector<float>& out)
{
  // [count, center XY, standard deviation XY, matched count, mean velocity XY,
  //  mean speed, 3x3 zone counts in row-major order]. Image units, seconds.
  out.assign(18, 0.f);
  std::array<Sample, maxTrackedBoxes> current;
  int n = 0, matched = 0;
  const double dt = now - time;
  for(const auto& pose : poses)
  {
    const auto& b = pose.box;
    if(n == maxTrackedBoxes)
      break;
    if(pose.track_id < 0 || !(pose.mean_confidence > 0.f && b.w > 0.f && b.h > 0.f))
      continue;
    const float x = b.x + .5f * b.w, y = b.y + .5f * b.h;
    if(!finitef(x) || !finitef(y) || x < 0.f || x > 1.f || y < 0.f || y > 1.f)
      continue;
    current[n++] = {pose.track_id, x, y};
    const float dx = x - out[1], dy = y - out[2];
    out[1] += dx / n;
    out[2] += dy / n;
    out[3] += dx * (x - out[1]);
    out[4] += dy * (y - out[2]);
    ++out[9 + 3 * std::min(2, int(y * 3)) + std::min(2, int(x * 3))];
    if(dt < .001 || dt > .25)
      continue;
    for(int j = 0; j < size; ++j)
    {
      if(previous[j].id != pose.track_id)
        continue;
      const float vx = (x - previous[j].x) / dt;
      const float vy = (y - previous[j].y) / dt;
      out[6] += vx;
      out[7] += vy;
      out[8] += std::sqrt(vx * vx + vy * vy);
      ++matched;
      break;
    }
  }
  out[0] = n;
  out[3] = std::sqrt(std::max(0.f, out[3] / std::max(1, n)));
  out[4] = std::sqrt(std::max(0.f, out[4] / std::max(1, n)));
  out[5] = matched;
  if(matched)
    for(int i = 6; i <= 8; ++i)
      out[i] /= matched;
  std::copy_n(current.begin(), n, previous.begin());
  size = n;
  time = now;
}

// Track m_instances, assign ids + per-id smoothed keypoints + colors, draw all,
// and publish every output port (poses/detection/geometry/poses_geometry/count).
void PoseDetector::emitInstances(PoseWorkflow draw, bool do_track)
{
  m_lost_frames = 0;

  // Every instance carries its bbox in metadata (detector box for box-only
  // detections or native single-stage boxes, else the confident-keypoint bbox).
  for(auto& pose : m_instances)
    fillBoxFromKeypoints(pose);

  const bool lock = inputs.track_ids.value && inputs.primary_selection.value == PrimarySelection::Lock;
  if(do_track)
  {
    // The tracker owns per-id One-Euro smoothing (no cross-identity bleed).
    Onnx::Track::Config cfg = m_tracker.config();
    cfg.smooth = inputs.smoothing.value;
    cfg.display_amount = inputs.smoothing_amount.value;
    cfg.arrival_seconds = m_arrival_seconds;
    cfg.weight_world_visibility = draw == PoseWorkflow::BlazePose;
    cfg.weight_joint_scores = !detailLandmarks(m_landmark_role)
                              && draw != PoseWorkflow::InstantHMR
                              && draw != PoseWorkflow::MediaPipeHands
                              && draw != PoseWorkflow::FaceMesh;
    if(inputs.smoothing.value)
    {
      const float amt = std::clamp(
          static_cast<float>(inputs.smoothing_amount.value), 0.f, 1.f);
      cfg.smooth_min_cutoff = 5.0f * std::pow(0.02f / 5.0f, amt);
      cfg.smooth_beta = 1.0f + 4.0f * amt;
    }
    cfg.use_reid = inputs.reid.value && reid_ctx && m_reid_spec.valid;
    cfg.w_emb = std::clamp(static_cast<float>(inputs.reid_weight.value), 0.f, 1.f);
    // Coast window (how long a lost track is kept) and the long-term gallery
    // (how long a departed person's appearance is remembered for re-acquisition)
    // are user-controllable. The gallery only runs with Re-ID on and a non-zero
    // memory.
    cfg.max_age = std::max(1, static_cast<int>(inputs.track_memory.value));
    cfg.gallery_ttl = std::max(0, static_cast<int>(inputs.reid_memory.value));
    cfg.use_gallery = cfg.use_reid && cfg.gallery_ttl > 0;
    cfg.reacquire_margin
        = std::clamp(static_cast<float>(inputs.reid_margin.value), 0.f, 1.f);
    // Per-decision tracing to stderr, enabled by SCORE_ONNX_TRACK_DEBUG=1
    // (checked once). Shows which ids are picked at birth/death/re-acquire.
    static const bool track_debug
        = std::getenv("SCORE_ONNX_TRACK_DEBUG") != nullptr;
    cfg.debug = track_debug;

    // Plausibility gates (anti-jitter). Each is independent so methods can be
    // A/B-compared; defaults reproduce the pre-gate baseline.
    cfg.motion_gate = inputs.motion_gate.value;
    cfg.gate_relax_on_reid = inputs.reid_override.value;
    cfg.gate_size = lock;
    cfg.max_size_ratio = 3.f;
    cfg.symmetry = symmetryOf(m_landmark_role, inputs.bilateral.value);
    cfg.joint_speed = inputs.joint_gate.value ? float(inputs.joint_speed.value) : 0.f;
    cfg.aspect = float(m_frame_w) / std::max(1, m_frame_h);
    cfg.edges = gateEdges(m_landmark_role, m_instances.empty() ? 0 : m_instances.front().keypoints.size());
    cfg.max_speed = std::max(0.01f, static_cast<float>(inputs.max_speed.value));
    cfg.birth_gate = inputs.birth_gate.value;
    cfg.strict_confirm = inputs.strict_confirm.value;
    // Min Confidence gates which detections may BIRTH a track (user-facing
    // "minimum confidence to start showing something"). The low-score pool still
    // feeds ByteTrack's second association, so continuity isn't lost.
    cfg.new_track
        = std::clamp(static_cast<float>(inputs.min_confidence.value), 0.05f, 0.95f);
    // Only first-stage (high-score) detections can birth a track, so the
    // high-score cut follows a Min Confidence below its 0.5 default: models
    // that score their real subjects lower (top-down hand models, ~0.4-0.6)
    // must still start tracks, now that only confirmed tracks are shown.
    cfg.track_high = std::min(0.5f, cfg.new_track);
    cfg.track_low = std::min(0.1f, 0.5f * cfg.track_high);
    // Per-id 3D payload smoothing, same real-unit tuning as the single path.
    {
      const Smoothing3D p3
          = smoothing3D(inputs.smoothing_amount.value, m_params_beta);
      cfg.smooth_dt = Onnx::kNominalFrameDt;
      cfg.world_min_cutoff = p3.world_min_cutoff;
      cfg.world_beta = p3.world_beta;
      cfg.trans_min_cutoff = p3.trans_min_cutoff;
      cfg.trans_beta = p3.trans_beta;
      cfg.params_min_cutoff = p3.params_min_cutoff;
      cfg.params_beta = p3.params_beta;
      cfg.params_angle_mask = m_params_angle_mask;
    }
    m_tracker.configure(cfg);

    // One-line config trace (on change) so it's obvious WHY re-id is/ isn't
    // active and what the lost-track window actually is. Explains a reid=no at
    // birth (toggle on but no reid_ctx / invalid spec) and a too-short max_age.
    if(cfg.debug)
    {
      char buf[256];
      std::snprintf(
          buf, sizeof(buf),
          "[track] cfg: reid_toggle=%d reid_ctx=%d reid_spec_valid=%d -> "
          "use_reid=%d | max_age=%d gallery_ttl=%d gate=%.2f margin=%.2f",
          (int)inputs.reid.value, reid_ctx ? 1 : 0, m_reid_spec.valid ? 1 : 0,
          cfg.use_reid ? 1 : 0, cfg.max_age, cfg.gallery_ttl, cfg.gallery_gate,
          cfg.reacquire_margin);
      if(std::string(buf) != m_last_cfg_log)
      {
        m_last_cfg_log = buf;
        std::fprintf(stderr, "%s\n", buf);
      }
    }

    // Reuse m_track_in's elements (resize, then overwrite every field) instead
    // of rebuilding them: each carries keypoint + 3D payload vectors whose
    // capacity then survives from frame to frame (no steady-state allocation).
    m_track_in.resize(m_instances.size());
    for(size_t ii = 0; ii < m_instances.size(); ++ii)
    {
      const auto& pose = m_instances[ii];
      Onnx::Track::Detection& td = m_track_in[ii];
      td.keypoints.clear();
      td.embedding.clear(); // refilled by embedInstances when Re-ID is on
      td.world.clear();
      for(const auto& k : pose.world)
        td.world.push_back({k.x, k.y, k.z, k.confidence});
      td.translation.assign(pose.translation.begin(), pose.translation.end());
      td.params.assign(pose.body_params.begin(), pose.body_params.end());
      td.rig_offset.assign(pose.rig_offset.begin(), pose.rig_offset.end());
      // Tracker box (center form) from the pose bbox; keypoints (if any) feed
      // the OKS cue, otherwise the tracker leans on IoU + Re-ID. A non-finite
      // box (a NaN model coordinate reaching here) would poison the Kalman state
      // permanently, so neutralize it: degenerate box + zero score (won't birth
      // or match). Index alignment with m_instances must be preserved, so we
      // sanitize rather than skip.
      const auto& pb = pose.box;
      const bool box_ok = finitef(pb.x) && finitef(pb.y) && finitef(pb.w)
                          && finitef(pb.h) && pb.w > 0.f && pb.h > 0.f;
      if(box_ok)
        td.box = {pb.x + pb.w * 0.5f, pb.y + pb.h * 0.5f, pb.w, pb.h};
      else
        td.box = {0.5f, 0.5f, 1e-3f, 1e-3f};
      td.score = box_ok ? pose.mean_confidence : 0.f;
      td.keypoints.reserve(pose.keypoints.size());
      for(const auto& k : pose.keypoints)
      {
        if(finitef(k.x) && finitef(k.y))
          td.keypoints.push_back({k.x, k.y, k.z, k.confidence});
        else // neutralize a NaN keypoint without breaking OKS's equal-size need
          td.keypoints.push_back({td.box.cx, td.box.cy, 0.f, 0.f});
      }
    }

    if(cfg.use_reid)
      embedInstances(); // crop + Re-ID -> m_track_in[i].embedding

    const auto& ids = m_tracker.update(m_track_in);
    for(size_t i = 0; i < m_instances.size(); ++i)
    {
      const int id = (i < ids.size()) ? ids[i] : -1;
      m_instances[i].track_id = id;
      if(id < 0)
        continue;
      for(const auto& tk : m_tracker.tracks())
      {
        if(tk.id != id)
          continue;
        auto& pose = m_instances[i];
        if(cfg.joint_speed > 0.f)
        {
          auto copy = [](auto& dst, const auto& src) {
            for(size_t j = 0; j < std::min(dst.size(), src.size()); ++j)
              dst[j] = {src[j].x, src[j].y, src[j].z, src[j].score};
          };
          copy(pose.keypoints, tk.kpts);
          copy(pose.world, tk.gated_world);
        }
        observeLandmarks(pose);
        if(!inputs.smoothing.value) break;
        const auto& shown = tk.display.points.empty() ? tk.kpts_smooth : tk.display.points;
        if(shown.size() == m_instances[i].keypoints.size())
          for(size_t k = 0; k < shown.size(); ++k)
          {
            m_instances[i].keypoints[k].x = shown[k].x;
            m_instances[i].keypoints[k].y = shown[k].y;
            if(!tk.display.points.empty()) m_instances[i].keypoints[k].z = shown[k].z;
          }
        // The per-id smoothed 3D payload. A payload this frame's decode lacked
        // (e.g. a non-finite translation dropped) is filled with the track's
        // last good one — the same hold the coasted re-emit gives. The world
        // confidences are passed through the tracker unsmoothed.
        auto& inst = m_instances[i];
        if(!tk.world_smooth.empty()
           && (inst.world.empty() || inst.world.size() == tk.world_smooth.size()))
        {
          inst.world.resize(tk.world_smooth.size());
          for(size_t k = 0; k < tk.world_smooth.size(); ++k)
          {
            inst.world[k].x = tk.world_smooth[k].x;
            inst.world[k].y = tk.world_smooth[k].y;
            inst.world[k].z = tk.world_smooth[k].z;
            inst.world[k].confidence = tk.world_smooth[k].score;
          }
        }
        if(!tk.translation_smooth.empty())
          inst.translation.assign(
              tk.translation_smooth.begin(), tk.translation_smooth.end());
        if(!tk.params_smooth.empty())
          inst.body_params.assign(
              tk.params_smooth.begin(), tk.params_smooth.end());
        if(!tk.rig_offset_smooth.empty())
          inst.rig_offset.assign(
              tk.rig_offset_smooth.begin(), tk.rig_offset_smooth.end());
        // Smooth the bbox too: the tracker's Kalman box state is temporally
        // filtered, so emit it instead of the raw per-frame detection box.
        const auto bb = tk.box();
        if(bb.w > 0.f && bb.h > 0.f)
          m_instances[i].box
              = {bb.cx - bb.w * 0.5f, bb.cy - bb.h * 0.5f, bb.w, bb.h};
        break;
      }
    }

    // Only confirmed tracks are shown, as the coasted ones are: an instance
    // without an id is a tentative track (seen fewer than min_hits frames) or
    // a detection the tracker dropped, most often a one-frame false
    // detection. It still fed the tracker above, so a real subject appears
    // once its track is confirmed.
    std::erase_if(m_instances, [](const DetectedPose& p) { return p.track_id < 0; });
  }

  if(do_track)
    m_crowd.update(m_instances, m_arrival_seconds, outputs.crowd.value);

  // Body meshes, from the smoothed per-id parameters (a coasted instance's
  // held ones alike), BEFORE the remap: Mesh Keypoints rewrites the native
  // MHR70 world / keypoints, which the remap then carries like the model's.
  evaluateInstanceMeshes();

  // Remap every instance to the chosen target skeleton, AFTER tracking/
  // smoothing (which ran on the native layout). The overlay and every output
  // port below then share the remapped layout.
  setRemapState(
      draw, m_instances.empty()
                ? 0
                : static_cast<int>(m_instances.front().keypoints.size()));
  if(m_remap_active)
    for(auto& pose : m_instances)
      remapPose(pose);

  int primary = lock ? (do_track ? lockedPrimary() : -1)
                     : selectPrimary(m_instances, inputs.primary_selection.value,
                                     inputs.subject_id.value, m_primary_id);
  if (inputs.landmark_priority.value
      && inputs.primary_selection.value == PrimarySelection::Follow
      && primary >= 0 && m_primary_id >= 0
      && m_instances[primary].track_id != m_primary_id)
  {
    const int incumbent = selectPrimary(
        m_instances, PrimarySelection::TrackID, m_primary_id, m_primary_id);
    const auto& candidate = m_instances[primary];
    if (incumbent >= 0 && do_track && supportsChallenge(candidate))
    {
      if (m_challenger != candidate.track_id
          || m_arrival_seconds < m_challenge_since)
      {
        m_challenger = candidate.track_id;
        m_challenge_since = m_arrival_seconds;
      }
      if (m_arrival_seconds - m_challenge_since < .10)
        primary = incumbent;
    }
    else
    {
      if (incumbent >= 0)
        primary = incumbent;
      m_challenger = -1;
    }
  }
  else
    m_challenger = -1;
  // A competing detection is not evidence that the primary has returned.
  // Never feed a held/predicted primary into Poses, association or the filters.
  const bool follow = inputs.primary_selection.value == PrimarySelection::Follow
                      && inputs.track_ids.value && inputs.follow_grace.value > 0;
  const bool missing = lock ? primary < 0 : !do_track || std::none_of(
      m_instances.begin(), m_instances.end(),
      [this](const auto& p) { return p.track_id == m_primary_id; });
  const bool waiting = missing && waitingForTarget();
  if(waiting || (follow && !do_track)) primary = -1;
  if(!waiting && (!lock || primary >= 0))
    m_primary_id = primary < 0 ? -1 : m_instances[primary].track_id;
  if((lock || follow) && primary >= 0)
  {
    const auto& current = m_instances[primary];
    const double dt = m_arrival_seconds - m_follow_seen;
    m_follow_vx = m_follow_vy = 0.f;
    if(m_follow_seen >= 0. && current.track_id == m_follow_pose.track_id && dt > 0. && dt < .2)
    {
      const auto& a = m_follow_pose.box;
      const auto& b = current.box;
      m_follow_vx = float((b.x - a.x + .5f * (b.w - a.w)) / dt);
      m_follow_vy = float((b.y - a.y + .5f * (b.h - a.h)) / dt);
    }
    if(lock)
    {
      const float area = current.box.w * current.box.h;
      const float blend = dt > 0. ? std::min(1.f, float(dt * 7.)) : 1.f;
      m_lock_area = m_follow_seen < 0. ? area : std::lerp(m_lock_area, area, blend);
    }
    m_follow_pose = current;
    m_follow_seen = m_arrival_seconds;
    m_follow_layout = int(inputs.skeleton_type.value);
  }
  else if(lock && m_follow_seen >= 0.)
  {
    // Other subjects may still have healthy ROIs. Do not wait a full
    // detector cadence before searching for the one that was actually lost.
    if(inputs.local_redetection.value && m_arrival_seconds - m_follow_seen <= 2.)
      m_frames_since_detect = inputs.detector_cadence.value;
  }
  else if(!waiting)
    m_follow_seen = -1.;
  drawAllSkeletons(draw, primary);

  outputs.poses.value = m_instances;
  if(primary >= 0)
  {
    outputs.detection.value = m_instances[primary];
    // Geometry is the primary instance only, in every Data Format (box formats
    // included) — Poses Geometry is the per-instance outlet.
    generateGeometryOutput(
        m_instances[primary], draw,
        m_inst_mesh[primary]); // fills outputs.geometry
  }
  else if(waiting && inputs.target_loss.value != TargetLoss::Blank)
  {
    outputs.detection.value = m_follow_pose;
    auto& held = *outputs.detection.value;
    clearEvidence(held);
    const float dt = inputs.target_loss.value == TargetLoss::Predict
                         ? std::min(.1f, float(m_arrival_seconds - m_follow_seen)) : 0.f;
    const float dx = std::clamp(dt * m_follow_vx, -.15f, .15f);
    const float dy = std::clamp(dt * m_follow_vy, -.15f, .15f);
    held.box.x += dx;
    held.box.y += dy;
    for(auto& k : held.keypoints) { k.x += dx; k.y += dy; }
    generateGeometryOutput(held, draw);
  }
  else
  {
    outputs.detection.value.reset();
    outputs.geometry.value.clear();
  }

  // Fixed-stride multi geometry: max_inst slots, each holding ONLY that
  // instance's geometric payload in the current Data Format — exactly the
  // floats the Geometry outlet emits for one pose (keypoint array, bone lines,
  // or box). Zero-padded to a constant per-frame stride so slot i always starts
  // at i * stride (GPU-friendly). No id/class header: the metadata lives on the
  // Poses outlet, and Count gives the number of live slots.
  const int max_inst = instanceBudget(draw, inputs.max_instances.value);
  auto& pg = outputs.poses_geometry.value;
  bool filled = false; // else cleared below (not up front: see the fill)
  if(!m_instances.empty())
  {
    // Build every live instance's payload back-to-back into scratch, recording
    // where each ends; the stride is then the LONGEST payload, so a mixed frame
    // (body + hand, or an instance with a joint dropped by the confidence
    // filter) never truncates the richer instances — shorter ones zero-pad.
    m_geom_scratch.clear();
    m_geom_ends.clear();
    for(size_t i = 0; i < m_instances.size(); ++i)
    {
      if(static_cast<int>(m_geom_ends.size()) >= max_inst)
        break;
      appendGeometry(m_geom_scratch, m_instances[i], draw, m_inst_mesh[i]);
      m_geom_ends.push_back(static_cast<int>(m_geom_scratch.size()));
    }

    int stride = 0, begin = 0;
    for(const int end : m_geom_ends)
    {
      stride = std::max(stride, end - begin);
      begin = end;
    }

    if(stride > 0)
    {
      // Each float is written once: the payloads, then zeros only where
      // there is padding. A body mesh makes this block megabytes, so no full
      // zero-fill before the copy;
      // resize() keeps the capacity (and only initializes growth).
      pg.resize(static_cast<size_t>(max_inst) * stride);
      begin = 0;
      for(size_t slot = 0; slot < m_geom_ends.size(); ++slot)
      {
        const int end = m_geom_ends[slot];
        const auto dst = pg.begin() + slot * stride;
        std::copy(
            m_geom_scratch.begin() + begin, m_geom_scratch.begin() + end, dst);
        std::fill(dst + (end - begin), dst + stride, 0.f);
        begin = end;
      }
      std::fill(pg.begin() + m_geom_ends.size() * stride, pg.end(), 0.f);
      filled = true;
    }
  }
  if(!filled)
    pg.clear();
  outputs.count.value = static_cast<int>(m_instances.size());
}

// Crop each instance's person box, run the Re-ID model (batched if it allows),
// L2-normalize the feature vector, and store it in m_track_in[i].embedding.
void PoseDetector::embedInstances()
{
  if(!reid_ctx || !m_reid_spec.valid || m_track_in.empty())
    return;
  auto& rctx = *reid_ctx;
  const auto& spec = rctx.readModelSpec();
  if(spec.inputs.empty() || spec.outputs.empty())
    return;

  const int W = inputs.image.texture.width, H = inputs.image.texture.height;
  Onnx::ImageView src{
      reinterpret_cast<const uint8_t*>(inputs.image.texture.bytes), W, H, 4,
      W * 4};
  const int mw = m_reid_spec.in_w, mh = m_reid_spec.in_h;
  const int D = m_reid_spec.embed_dim;
  const int oidx = m_reid_spec.out_index;
  const int N = static_cast<int>(m_track_in.size());

  // Resolve preprocessing (channel order + mean/std), Auto by input size.
  ReidPreprocess pp = inputs.reid_preprocess.value;
  if(pp == ReidPreprocess::Auto)
    pp = (mw == 112 && mh == 112) ? ReidPreprocess::ArcFaceRGB
         : (mw <= 128 && mh <= 128) ? ReidPreprocess::RawBGR
                                    : ReidPreprocess::ImageNetRGB;
  bool bgr = false;
  std::array<float, 3> mean{0, 0, 0}, stdv{255, 255, 255};
  switch(pp)
  {
    case ReidPreprocess::ImageNetRGB:
      mean = {0.485f * 255, 0.456f * 255, 0.406f * 255};
      stdv = {0.229f * 255, 0.224f * 255, 0.225f * 255};
      break;
    case ReidPreprocess::RawBGR:
      bgr = true; mean = {0, 0, 0}; stdv = {1, 1, 1};
      break;
    case ReidPreprocess::RawRGB:
      mean = {0, 0, 0}; stdv = {1, 1, 1};
      break;
    case ReidPreprocess::ZeroOneRGB:
      mean = {0, 0, 0}; stdv = {255, 255, 255};
      break;
    case ReidPreprocess::ArcFaceRGB:
      mean = {127.5f, 127.5f, 127.5f}; stdv = {128, 128, 128};
      break;
    default:
      break;
  }

  // Layout + normalization for the reid model input (NCHW RGB/BGR or NHWC RGB).
  const NormSpec rns = m_reid_spec.nhwc
      ? normAB(Onnx::TensorLayout::NhwcRgb, 1.f, 0.f)
      : normMeanStd(
          bgr ? Onnx::TensorLayout::NchwBgr : Onnx::TensorLayout::NchwRgb, mean,
          stdv);

  // Affine mapping track i's (padded) box -> model-crop pixels.
  auto affineFor = [&](int i) -> Onnx::Affine {
    const auto& b = m_track_in[i].box; // normalized center form
    const Onnx::Rect box_px{
        (b.cx - b.w * 0.5f) * W, (b.cy - b.h * 0.5f) * H, b.w * W, b.h * H};
    const Onnx::ROI::Rect r = Onnx::ROI::topdownRect(box_px, mw, mh, 1.1f);
    return Onnx::ROI::rectToAffine(r, mw, mh);
  };

  auto storeRow = [&](int i, const float* row) {
    auto& e = m_track_in[i].embedding;
    e.resize(D);
    float norm = 0.f;
    for(int k = 0; k < D; ++k) { e[k] = row[k]; norm += row[k] * row[k]; }
    norm = std::sqrt(norm);
    if(norm > 1e-9f) for(auto& v : e) v /= norm;
  };

  const bool can_batch = m_reid_spec.batchable && N >= 2;
  if(can_batch)
  {
    const int CHW = 3 * mw * mh;
    m_reid_batch.resize(static_cast<size_t>(N) * CHW, boost::container::default_init);
    for(int i = 0; i < N; ++i)
      Onnx::sampleAffineToTensor(
          rns.layout, src, affineFor(i), mw, mh, rns.mean.data(),
          rns.invstd.data(), m_reid_batch.data() + static_cast<size_t>(i) * CHW);
    std::vector<int64_t> in_shape = spec.inputs[0].shape;
    if(in_shape.size() == 4) in_shape[0] = N;
    else in_shape = {N, 3, mh, mw};
    Ort::Value in0 = Onnx::vec_to_tensor<float>(m_reid_batch, in_shape);
    Ort::Value outs[4]{
        Ort::Value{nullptr}, Ort::Value{nullptr}, Ort::Value{nullptr},
        Ort::Value{nullptr}};
    const size_t n_out = std::min<size_t>(4, spec.output_names_char.size());
    Ort::Value ins[1] = {std::move(in0)};
    rctx.infer(spec, ins, std::span<Ort::Value>(outs, n_out));
    if(oidx < static_cast<int>(n_out) && outs[oidx].IsTensor()
       && outs[oidx].GetTensorTypeAndShapeInfo().GetElementType()
              == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
    {
      const float* data = outs[oidx].GetTensorData<float>();
      for(int i = 0; i < N; ++i)
        storeRow(i, data + static_cast<size_t>(i) * D);
    }
  }
  else
  {
    for(int i = 0; i < N; ++i)
    {
      Onnx::FloatTensor ft = fusedAffineTensor(
          spec.inputs[0], src, affineFor(i), mw, mh, rns, m_reid_tmp);
      Ort::Value outs[4]{
          Ort::Value{nullptr}, Ort::Value{nullptr}, Ort::Value{nullptr},
          Ort::Value{nullptr}};
      const size_t n_out = std::min<size_t>(4, spec.output_names_char.size());
      Ort::Value ins[1] = {std::move(ft.value)};
      rctx.infer(spec, ins, std::span<Ort::Value>(outs, n_out));
      std::swap(m_reid_tmp, ft.storage);
      if(oidx < static_cast<int>(n_out) && outs[oidx].IsTensor()
         && outs[oidx].GetTensorTypeAndShapeInfo().GetElementType()
                == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        storeRow(i, outs[oidx].GetTensorData<float>());
    }
  }
}

} // namespace OnnxModels
