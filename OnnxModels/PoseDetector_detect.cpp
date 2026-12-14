#include "PoseDetector_internal.hpp"

namespace OnnxModels
{

// ASCII case-insensitive substring test (model I/O names are ASCII).
static bool icontains(std::string_view hay, std::string_view needle) noexcept
{
  auto eq = [](char a, char b) {
    auto lower = [](char c) { return (c >= 'A' && c <= 'Z') ? char(c + 32) : c; };
    return lower(a) == lower(b);
  };
  return std::search(hay.begin(), hay.end(), needle.begin(), needle.end(), eq)
         != hay.end();
}

// ROI rect (image px) from a detection, mirroring the per-kind dialect choice.
Onnx::ROI::Rect PoseDetector::detectionRect(
    const Onnx::ModelRole& role, const Onnx::Detection::Detection& det, int W,
    int H)
{
  const int mw = role.input_w > 0 ? role.input_w : 256;
  const int mh = role.input_h > 0 ? role.input_h : 256;
  // A palm detection (7 keypoints: wrist, MCPs, thumb) gives the hand's
  // orientation; a whole-hand box (RTMDet-hand, body-head-hand YOLOX) none.
  const bool palm = role.domain == Onnx::ModelDomain::Hand && det.keypoints.size() >= 3;
  switch(role.kind)
  {
    case Onnx::ModelKind::BlazePoseLandmark:
    {
      if(det.keypoints.size() >= 2)
        return Onnx::ROI::mediapipeRect(det, W, H, Onnx::ROI::poseParams());
      // A person box (YOLOX...): no alignment points, so an upright square
      // around it, with the margin the pose detector's ROI leaves.
      const float side = std::max(det.w * W, det.h * H) * Onnx::ROI::kPoseBoxCropScale;
      return Onnx::ROI::Rect{det.xc * W, det.yc * H, side, side, 0.f};
    }
    case Onnx::ModelKind::HandLandmark:
    {
      if(palm)
        return Onnx::ROI::mediapipeRect(det, W, H, Onnx::ROI::handParams());
      // Upright square around the hand box; the caller refines it from the
      // landmarks (see refinesHandRoi).
      const float side
          = std::max(det.w * W, det.h * H) * Onnx::ROI::kHandBoxCropScale;
      return Onnx::ROI::Rect{det.xc * W, det.yc * H, side, side, 0.f};
    }
    case Onnx::ModelKind::FaceMeshLandmark:
      return Onnx::ROI::mediapipeRect(det, W, H, Onnx::ROI::faceParams());
    case Onnx::ModelKind::MobileFaceNet:
      return Onnx::ROI::mediapipeRect(det, W, H, Onnx::ROI::mobileFaceParams());
    case Onnx::ModelKind::InstantHmr:
    {
      // Upstream's crop: the square max(bw,bh) * 1.2 around the raw box
      // centre (square because the input is 224x224). The CLIFF vector is
      // derived back from this rect (instantHmrCliff), so the two stay tied.
      const Onnx::Rect box{
          det.box().x * W, det.box().y * H, det.w * W, det.h * H};
      return Onnx::ROI::topdownRect(box, mw, mh, kHmrCropExpand);
    }
    default:
    {
      // A top-down HAND pose (RTMPose-hand) behind a PALM detector only gets a
      // palm-sized box; the fingers extend well beyond it. MediaPipe's rotated
      // hand rect (2.6x, shifted toward the fingers) covers them, and the
      // rotated crop is more accurate than an axis-aligned 3.2x box.
      if(palm)
        return Onnx::ROI::mediapipeRect(det, W, H, Onnx::ROI::handParams());
      // 2D-FAN behind BlazeFace (6 keypoints): BlazeFace's box is far tighter
      // than the S3FD box face-alignment crops around, so a larger square,
      // raised toward the forehead (tuned on COCO-WholeBody faces).
      if(role.kind == Onnx::ModelKind::HeatmapPose && role.domain == Onnx::ModelDomain::Face
         && det.keypoints.size() == 6)
      {
        const float side = std::max(det.w * W, det.h * H) * 1.8f;
        return Onnx::ROI::Rect{det.xc * W, det.yc * H - 0.1f * side, side, side, 0.f};
      }
      // A whole-hand or body box: mmpose's 1.25 padding.
      const Onnx::Rect box{
          det.box().x * W, det.box().y * H, det.w * W, det.h * H};
      auto r = Onnx::ROI::topdownRect(box, mw, mh, 1.25f);
      if(role.cigpose)
      {
        // run_onnx.py preprocess_person crops the intersection with the
        // frame and resizes THAT, even when clipping changed its aspect.
        // Zero-padding a close-up person instead leaves much of the input
        // black and allows unseen joints to jump between padding edges.
        auto edge = [](float v, int limit) { return std::trunc(std::clamp(v, 0.f, float(limit))); };
        const float x0 = edge(r.cx - 0.5f * r.w, W), x1 = edge(r.cx + 0.5f * r.w, W);
        const float y0 = edge(r.cy - 0.5f * r.h, H), y1 = edge(r.cy + 0.5f * r.h, H);
        r = {0.5f * (x0 + x1), 0.5f * (y0 + y1), x1 - x0, y1 - y0, 0.f};
      }
      return r;
    }
  }
}

Onnx::ROI::Rect PoseDetector::refineHandRect(
    const Onnx::ModelRole& role, const Onnx::ImageView& src,
    const Onnx::ROI::Rect& rect, int mw, int mh)
{
  const Onnx::Affine M = Onnx::ROI::rectToAffine(rect, mw, mh);
  const float mc = landmarkKeypoints(
      role, src, M, m_kp_scratch, nullptr, /*crop_padded=*/true);
  if(mc < 0.f || m_kp_scratch.size() != 21)
    return rect;
  const float W = src.w, H = src.h;
  const auto r = Onnx::ROI::handRectFromLandmarks([&](int i) {
    return Onnx::Vec2{m_kp_scratch[i].x * W, m_kp_scratch[i].y * H};
  });
  return rectValid(r, src.w, src.h, /*small_subjects=*/true) ? r : rect;
}

// Retry only missing targets, not every global detection. The previous
// published crop includes model padding; compare in crop space, not raw
// detector box space. The tile is a strided view, not a second image.
void PoseDetector::searchTarget(const Onnx::ModelRole& role, const Onnx::ImageView& src)
{
  const float age = float(m_arrival_seconds - m_follow_seen);
  if(age < 0.f || (m_last_search >= 0. && m_arrival_seconds - m_last_search < .06))
    return;
  const auto& b = m_follow_pose.box;
  const int w = src.w, h = src.h;
  const float cx = (b.x + .5f * b.w + std::clamp(std::min(.1f, age) * m_follow_vx, -.12f, .12f)) * w;
  const float cy = (b.y + .5f * b.h + std::clamp(std::min(.1f, age) * m_follow_vy, -.12f, .12f)) * h;
  const float size = std::max(b.w * w, b.h * h);
  if(!(size > 1.f && std::isfinite(cx) && std::isfinite(cy)))
    return;
  auto compatible = [&](const auto& d) {
    const auto r = detectionRect(role, d, w, h);
    const float scale = std::max(r.w, r.h) / size;
    return scale > .75f && scale < 2.f && std::hypot(r.cx - cx, r.cy - cy) < .5f * size;
  };
  if(std::any_of(m_dets.begin(), m_dets.end(), compatible))
    return;
  const int side = int(std::min(float(std::min(w,h)), (2.f + std::min(age, 1.f)) * size));
  if(side < 32 || (side == w && side == h))
    return;
  const int x = std::clamp(int(cx) - side / 2, 0, w - side);
  const int y = std::clamp(int(cy) - side / 2, 0, h - side);
  m_last_search = m_arrival_seconds;
  auto local = detectTile(m_detector_role, src, role.domain, detectorClass(), nullptr, -1.f,
                          x, y, side, side);
  for(auto& d : local)
    if(compatible(d))
      m_dets.push_back(std::move(d));
}

std::vector<Onnx::Detection::Detection> PoseDetector::detectTile(
      const Onnx::ModelRole& role, const Onnx::ImageView& src,
      Onnx::ModelDomain target, int keep_class, Onnx::OnnxRunContext* ctx_override,
      float score_thr, int x, int y, int tw, int th)
{
  const int W = src.w, H = src.h;
  const int rb = src.rowBytes();
  const Onnx::ImageView tile{
      src.data + static_cast<size_t>(y) * rb + static_cast<size_t>(x) * src.channels,
      tw, th, src.channels, rb};
  auto td = detectRegion(role, tile, target, keep_class, ctx_override, score_thr);
  // Tile-normalized -> frame-normalized.
  const float sx = float(tw) / W, sy = float(th) / H;
  const float ox = float(x) / W, oy = float(y) / H;
  for(auto& d : td)
  {
    d.xc = ox + d.xc * sx;
    d.yc = oy + d.yc * sy;
    d.w *= sx;
    d.h *= sy;
    for(auto& kp : d.keypoints)
      kp = {ox + kp.x * sx, oy + kp.y * sy};
  }
  return td;
}

std::vector<Onnx::Detection::Detection> PoseDetector::runDetector(
    const Onnx::ModelRole& role, const Onnx::ImageView& src, Onnx::ModelDomain target,
    int keep_class, Onnx::OnnxRunContext* ctx_override, float score_thr, int tile_budget)
{
  auto dets = detectRegion(role, src, target, keep_class, ctx_override, score_thr);
  const int rows = std::clamp(static_cast<int>(inputs.detector_tiles.value), 1, 4);
  // A YOLOX grid whose input range is still undecided probes it with up to
  // three inferences per pass: only on the whole frame, never per tile.
  const auto& pixels = ctx_override ? m_landmark_input : m_detector_input;
  if(rows <= 1
     || (role.kind == Onnx::ModelKind::YoloxDetector
         && role.yolox_input == Onnx::YoloxInput::Unspecified
         && !pixels.spec && m_yolox_range == YoloxRange::Unknown))
    return dets;

  // Detector Tiles: the whole frame finds the large subjects, then overlapping
  // square tiles find the small ones. A hand a few percent of the frame high is
  // a dozen pixels at a 128-192 px detector input once the whole frame is
  // shrunk into it, below what the detectors were trained on; in a tile it is
  // `rows` to 3x larger. Tiles overlap by a quarter so a subject cut by one tile
  // edge is whole in its neighbour; the duplicates merge below.
  Onnx::Detection::tileGrid(src.w, src.h, rows, m_tiles);
  const int nt = static_cast<int>(m_tiles.size());
  // All tiles, or the next tile_budget of a rolling scan.
  const int n_run = tile_budget > 0 ? std::min(tile_budget, nt) : nt;
  const int first = tile_budget > 0 ? m_tile_cursor % nt : 0;
  m_tile_cursor = (first + n_run) % nt;
  std::vector<Onnx::Detection::Detection> tiled;
  for(int k = 0; k < n_run; ++k)
  {
    const auto& t = m_tiles[(first + k) % nt];
    auto td = detectTile(role, src, target, keep_class, ctx_override, score_thr,
                         t.x, t.y, t.w, t.h);
    for(auto& d : td)
      tiled.push_back(std::move(d));
  }
  // IoU is invariant to the per-axis scaling of normalized coordinates, so the
  // merge runs on them directly. People overlap in crowds: a looser overlap,
  // and only a tile's view of a body cut by its edge is folded in.
  const bool body = target == Onnx::ModelDomain::Body;
  return Onnx::Detection::mergeTileDetections(
      std::move(dets), std::move(tiled), body ? 0.45f : 0.3f, body ? 0.8f : 0.6f);
}

std::vector<Onnx::Detection::Detection>
PoseDetector::detectRegion(
    const Onnx::ModelRole& role, const Onnx::ImageView& src, Onnx::ModelDomain target,
    int keep_class, Onnx::OnnxRunContext* ctx_override, float score_thr)
{
  Onnx::OnnxRunContext* dctx_ptr
      = ctx_override ? ctx_override : this->det_ctx.get();
  if(!dctx_ptr)
    return {};

  // Accept threshold: keep the family's quality floor, or raise it to the
  // user/hysteresis value when one was passed (score_thr >= 0).
  auto useThr = [score_thr](float floor) {
    return (score_thr >= 0.f) ? std::max(floor, score_thr) : floor;
  };

  // Standalone detectors run from the Landmark Model socket.
  const auto& pixels = ctx_override ? m_landmark_input : m_detector_input;
  ++m_region_calls;
  auto& dctx = *dctx_ptr;
  const auto& spec = dctx.readModelSpec();
  if(spec.inputs.empty() || spec.inputs[0].shape.size() != 4)
    return {};

  const int model = role.input_w > 0 ? role.input_w : 128;

  // The model's declared anchor count (from the box output's second dim).
  int num_boxes = 0;
  for(const auto& o : spec.outputs)
    if(o.shape.size() == 3
       && (o.shape.back() == 12 || o.shape.back() == 16 || o.shape.back() == 18))
      num_boxes = static_cast<int>(o.shape[1]);

  // Map detections from the letterboxed model square back to image-normalized
  // [0,1] coordinates (works for both centered and top-left letterboxes).
  const float iw = src.w, ih = src.h;
  auto removeLetterbox
      = [&](std::vector<Onnx::Detection::Detection>& dets,
            const Onnx::LetterboxInfo& lb) {
          auto fix = [&](float nx, float ny, float& ox, float& oy) {
            ox = ((nx * model - lb.pad_x) / lb.scale) / iw;
            oy = ((ny * model - lb.pad_y) / lb.scale) / ih;
          };
          for(auto& d : dets)
          {
            fix(d.xc, d.yc, d.xc, d.yc);
            d.w = (d.w * model / lb.scale) / iw;
            d.h = (d.h * model / lb.scale) / ih;
            for(auto& k : d.keypoints)
            {
              float ox, oy;
              fix(k.x, k.y, ox, oy);
              k = {ox, oy};
            }
          }
        };

  // --- End2end person/hand detector (YOLOX / RTMDet): BGR NCHW, top-left
  // letterbox, dets+labels output. ---
  if(role.kind == Onnx::ModelKind::PersonDetector)
  {
    // Heuristic: small input (<=320) -> RTMDet (mean/std); else YOLOX (raw).
    std::array<float, 3> mean_bgr{0, 0, 0}, std_bgr{1, 1, 1};
    if(model <= 320)
    {
      mean_bgr = {103.53f, 116.28f, 123.675f};
      std_bgr = {57.375f, 57.12f, 58.395f};
    }
    Onnx::LetterboxInfo lb;
    Ort::Value input_value{nullptr};
    {
      auto t = fusedLetterboxTensor(
          spec.inputs[0], src, model, model, /*center=*/false,
          pixels.apply(normMeanStd(Onnx::TensorLayout::NchwBgr, mean_bgr, std_bgr)),
          det_storage, lb);
      input_value = std::move(t.value);
      std::swap(det_storage, t.storage);
    }
    Ort::Value ins[1] = {std::move(input_value)};
    Ort::Value outs[4]{
        Ort::Value{nullptr}, Ort::Value{nullptr}, Ort::Value{nullptr},
        Ort::Value{nullptr}};
    const size_t n_out = std::min<size_t>(4, spec.output_names_char.size());
    dctx.infer(spec, ins, std::span<Ort::Value>(outs, n_out));

    // -2 (domain default) -> person(0); else the requested class (-1 = all).
    const int keep = (keep_class == -2) ? 0 : keep_class;
    // Only the expanded box-only budget opts in to weaker small-person
    // candidates. Do not change crop selection for landmark workflows.
    const bool dense = inputs.workflow.value == PoseWorkflow::BoxDetection
                       && inputs.max_instances.value > 16;
    auto dets = Onnx::Detection::decodeEnd2End(
        std::span<Ort::Value>(outs, n_out), model, keep, useThr(dense ? 0.2f : 0.3f));
    removeLetterbox(dets, lb);
    return dets;
  }

  // --- PINTO multi-class detector ([N,7] batchno,classid,score,xyxy): BGR,
  // top-left letterbox. Used as a body/person detector (class 0). ---
  if(role.kind == Onnx::ModelKind::MultiClassDetector)
  {
    // A dynamic-input "post" export resizes internally to 160x128 and gives
    // its boxes in that space whatever it is fed (PINTO 426/434/449/459), so
    // feed it that size or the boxes land at the wrong scale.
    const int mw = role.input_w > 0 ? role.input_w : 160;
    const int mh = role.input_h > 0 ? role.input_h : 128;
    // The YOLOX / YOLOv9 "post" exports (..._score_x1y1x2y2) take raw 0-255;
    // Gold-YOLO (..._x1y1x2y2_score) takes [0,1] and saturates on raw input
    // (every row scores 1.0 with inverted boxes).
    const bool sbb = !spec.outputs.empty()
                     && icontains(spec.outputs[0].name, "score_x"); // score before box
    const float range = sbb ? 1.f : 255.f;
    Onnx::LetterboxInfo lb;
    Ort::Value input_value{nullptr};
    {
      auto t = fusedLetterboxTensor(
          spec.inputs[0], src, mw, mh, /*center=*/false,
          pixels.apply(normMeanStd(Onnx::TensorLayout::NchwBgr, {0, 0, 0}, {range, range, range})),
          det_storage, lb);
      input_value = std::move(t.value);
      std::swap(det_storage, t.storage);
    }
    Ort::Value ins[1] = {std::move(input_value)};
    Ort::Value outs[2]{Ort::Value{nullptr}, Ort::Value{nullptr}};
    const size_t n_out = std::min<size_t>(2, spec.output_names_char.size());
    dctx.infer(spec, ins, std::span<Ort::Value>(outs, n_out));

    // -2 (domain default): the body/head/hand(/face) exports label body 0,
    // head 1, hand 2, face 3, so a hand or face landmark stage gets its own
    // class. Other layouts (wholebody12/25) need the Detection Class port.
    int keep = keep_class;
    if(keep_class == -2)
    {
      keep = 0;
      if(target == Onnx::ModelDomain::Hand)
        keep = 2;
      else if(target == Onnx::ModelDomain::Face)
        keep = 3;
    }
    auto dets = Onnx::Detection::decodeMultiClass(
        std::span<Ort::Value>(outs, n_out), mw, mh, keep, useThr(0.4f), sbb);
    // remove top-left letterbox (non-square aware)
    for(auto& dd : dets)
    {
      auto fix = [&](float nx, float ny, float& ox, float& oy) {
        ox = ((nx * mw - lb.pad_x) / lb.scale) / iw;
        oy = ((ny * mh - lb.pad_y) / lb.scale) / ih;
      };
      fix(dd.xc, dd.yc, dd.xc, dd.yc);
      dd.w = (dd.w * mw / lb.scale) / iw;
      dd.h = (dd.h * mh / lb.scale) / ih;
    }
    return dets;
  }

  // --- PINTO DEIMv2 (label_xyxy_score): RGB, stretched to the input as its
  // demo does (no letterbox), so its normalized boxes are the frame's. ---
  if(role.kind == Onnx::ModelKind::DetrDetector)
  {
    const int mw = role.input_w > 0 ? role.input_w : 640;
    const int mh = role.input_h > 0 ? role.input_h : 640;
    // The DINOv3 backbones (S..X) take ImageNet mean/std; the HGNetv2 ones
    // (Atto..N) raw [0,1]. The graph does not say which: the package's
    // exports carry a "normalize" metadata entry, other files are told
    // apart by name as PINTO's demo does.
    const auto norm = dctx.metadataValue("normalize");
    const bool imagenet
        = norm.empty() ? !icontains(inputs.det_model.file.filename, "hgnetv2")
                       : norm == "imagenet";
    const NormSpec ns
        = imagenet ? normMeanStd(
                         Onnx::TensorLayout::NchwRgb, {123.675f, 116.28f, 103.53f},
                         {58.395f, 57.12f, 57.375f})
                   : normMeanStd(Onnx::TensorLayout::NchwRgb, {0, 0, 0}, {255, 255, 255});
    const Onnx::Affine M{float(src.w) / mw, 0.f, 0.f, 0.f, float(src.h) / mh, 0.f};
    Ort::Value input_value{nullptr};
    {
      auto t = fusedAffineTensor(spec.inputs[0], src, M, mw, mh, pixels.apply(ns), det_storage);
      input_value = std::move(t.value);
      std::swap(det_storage, t.storage);
    }
    Ort::Value ins[1] = {std::move(input_value)};
    Ort::Value outs[1]{Ort::Value{nullptr}};
    dctx.infer(spec, ins, std::span<Ort::Value>(outs, 1));

    // -2 (domain default): Wholebody34/40/49 label body 0, face 16, hand 32
    // (and hand_left 33 / hand_right 34, the same boxes split by side).
    int keep = keep_class;
    if(keep_class == -2)
    {
      keep = 0;
      if(target == Onnx::ModelDomain::Hand)
        keep = 32;
      else if(target == Onnx::ModelDomain::Face)
        keep = 16;
    }
    return Onnx::Detection::decodeLabelXyxyScore(
        std::span<Ort::Value>(outs, 1), keep, useThr(0.3f));
  }

  // --- Raw YOLOX COCO grid: top-left letterbox, class filter.
  // person=0 for body; COCO animals 14..23 for animal pose. ---
  if(role.kind == Onnx::ModelKind::YoloxDetector)
  {
    const int mw = model;
    const int mh = role.input_h > 0 ? role.input_h : model;
    int cls_lo = 0, cls_hi = 0;            // person
    if(target == Onnx::ModelDomain::Animal) { cls_lo = 14; cls_hi = 23; }
    if(keep_class == -1) { cls_lo = 0; cls_hi = 100000; }      // all classes
    else if(keep_class >= 0) { cls_lo = cls_hi = keep_class; } // one class
    // The PINTO YOLOX-COCO exports want BGR [0,1]; the ailia yolox_*.opt ones
    // raw 0-255, and each scores ~0 everywhere on the other range. Nothing in
    // the graph tells them apart, so probe: while undecided, a frame that
    // scores ~0 in [0,1] is re-run raw, and whichever range gives a confident
    // score is kept until the model changes.
    Onnx::LetterboxInfo lb;
    Ort::Value outs[2]{Ort::Value{nullptr}, Ort::Value{nullptr}};
    const size_t n_out = std::min<size_t>(2, spec.output_names_char.size());
    // Older YOLOX exports predate the switch to BGR 0..255. On these a
    // wrong BGR input can still give high scores for *other* classes, so
    // a max-score probe cannot infer this contract. Do not probe a tagged
    // graph or write its fixed range into another session's probe state.
    const bool legacy = pixels.spec ? pixels.mode == PixelInput::RGB_ImageNet
                                    : role.yolox_input == Onnx::YoloxInput::RgbImageNet;
    const bool probe = !pixels.spec && role.yolox_input == Onnx::YoloxInput::Unspecified;
    auto run = [&](float range) {
      Ort::Value input_value{nullptr};
      {
        auto t = fusedLetterboxTensor(
            spec.inputs[0], src, mw, mh, /*center=*/false,
            pixels.apply(legacy ? normMeanStd(Onnx::TensorLayout::NchwRgb,
                                 {123.675f, 116.28f, 103.53f}, {58.395f, 57.12f, 57.375f})
                   : normMeanStd(Onnx::TensorLayout::NchwBgr, {0, 0, 0}, {range, range, range})),
            det_storage, lb, legacy ? 114 : 0);
        input_value = std::move(t.value);
        std::swap(det_storage, t.storage);
      }
      Ort::Value ins[1] = {std::move(input_value)};
      for(auto& o : outs)
        o = Ort::Value{nullptr};
      dctx.infer(spec, ins, std::span<Ort::Value>(outs, n_out));
    };
    const bool raw = role.yolox_input == Onnx::YoloxInput::BgrRaw
                     || (probe && m_yolox_range == YoloxRange::Raw);
    run(raw ? 1.f : 255.f);
    if(probe && m_yolox_range == YoloxRange::Unknown)
    {
      if(Onnx::Detection::yoloxMaxScore(std::span<Ort::Value>(outs, n_out)) >= 0.01f)
        m_yolox_range = YoloxRange::Unit;
      else
      {
        run(1.f);
        if(Onnx::Detection::yoloxMaxScore(std::span<Ort::Value>(outs, n_out)) > 0.3f)
          m_yolox_range = YoloxRange::Raw;
        else
          run(255.f); // nothing in view either way: stay undecided
      }
    }
    auto dets = Onnx::Detection::decodeYoloxGrid(
        std::span<Ort::Value>(outs, n_out), mw, mh, cls_lo, cls_hi, useThr(0.3f),
        0.45f);
    for(auto& dd : dets)
    {
      auto fix = [&](float nx, float ny, float& ox, float& oy) {
        ox = ((nx * mw - lb.pad_x) / lb.scale) / iw;
        oy = ((ny * mh - lb.pad_y) / lb.scale) / ih;
      };
      fix(dd.xc, dd.yc, dd.xc, dd.yc);
      dd.w = (dd.w * mw / lb.scale) / iw;
      dd.h = (dd.h * mh / lb.scale) / ih;
    }
    return dets;
  }

  // --- PriorBox face detectors (RetinaFace / FaceBoxes): BGR - mean, NCHW,
  // variance-encoded SSD priors (decode validated against real exports +
  // PINTO faceboxes_post ground truth). ---
  if(role.kind == Onnx::ModelKind::RetinaFaceDetector
     || role.kind == Onnx::ModelKind::FaceBoxesDetector)
  {
    // Both families export dynamic input sizes; 320 is the validated default.
    const int mw = role.input_w > 0 ? role.input_w : 320;
    const int mh = role.input_h > 0 ? role.input_h : 320;
    Onnx::LetterboxInfo lb;
    Ort::Value input_value{nullptr};
    {
      auto t = fusedLetterboxTensor(
          spec.inputs[0], src, mw, mh, /*center=*/false,
          pixels.apply(normMeanStd(
              Onnx::TensorLayout::NchwBgr, {104.f, 117.f, 123.f}, {1.f, 1.f, 1.f})),
          det_storage, lb);
      input_value = std::move(t.value);
      std::swap(det_storage, t.storage);
    }
    Ort::Value ins[1] = {std::move(input_value)};
    Ort::Value outs[3]{Ort::Value{nullptr}, Ort::Value{nullptr}, Ort::Value{nullptr}};
    const size_t n_out = std::min<size_t>(3, spec.output_names_char.size());
    dctx.infer(spec, ins, std::span<Ort::Value>(outs, n_out));

    std::vector<Onnx::Detection::Detection> dets;
    // PINTO pre-decoded FaceBoxes: pick the boxes output by name.
    int predecoded_idx = -1;
    for(size_t i = 0; i < spec.outputs.size(); ++i)
      if(icontains(spec.outputs[i].name, "x1y1x2y2"))
      {
        predecoded_idx = static_cast<int>(i);
        break;
      }
    if(predecoded_idx >= 0)
      dets = Onnx::Detection::decodePreDecodedBoxes(
          std::span<Ort::Value>(outs, n_out), predecoded_idx, useThr(0.3f));
    else
    {
      // Prior geometry only depends on (family, input size): rebuild on model
      // change, not per frame (4200 priors @320 RetinaFace).
      if(m_prior_kind != role.kind || m_prior_w != mw || m_prior_h != mh)
      {
        m_prior_cache = Onnx::Detection::generatePriorBoxes(
            role.kind == Onnx::ModelKind::RetinaFaceDetector
                ? Onnx::Detection::retinaFacePriorParams()
                : Onnx::Detection::faceBoxesPriorParams(),
            mw, mh);
        m_prior_kind = role.kind;
        m_prior_w = mw;
        m_prior_h = mh;
      }
      // Both families use the canonical SSD variances 0.1/0.2.
      dets = Onnx::Detection::decodePriorBox(
          std::span<Ort::Value>(outs, n_out), m_prior_cache, 0.1f, 0.2f,
          useThr(0.4f));
    }
    dets = Onnx::Detection::nms(std::move(dets), 0.4f);
    // remove top-left letterbox (non-square aware)
    for(auto& dd : dets)
    {
      auto fix = [&](float nx, float ny, float& ox, float& oy) {
        ox = ((nx * mw - lb.pad_x) / lb.scale) / iw;
        oy = ((ny * mh - lb.pad_y) / lb.scale) / ih;
      };
      fix(dd.xc, dd.yc, dd.xc, dd.yc);
      dd.w = (dd.w * mw / lb.scale) / iw;
      dd.h = (dd.h * mh / lb.scale) / ih;
      for(auto& k : dd.keypoints)
      {
        float ox, oy;
        fix(k.x, k.y, ox, oy);
        k = {ox, oy};
      }
    }
    return dets;
  }

  // --- SSD-anchor detectors (BlazePose / palm / BlazeFace) ---
  if(role.kind != Onnx::ModelKind::BlazePoseDetector
     && role.kind != Onnx::ModelKind::PalmDetector
     && role.kind != Onnx::ModelKind::BlazeFaceDetector)
    return {};

  // Pixel mapping out = px*a + b: the palm detectors from 192 px up (full /
  // lite, 2021+) want [0,1] (their tflite metadata: mean 0, std 255); the
  // legacy 128 px palm (896 anchors, MediaPipe <= 0.8.5) and the others [-1,1].
  const bool unit_range
      = role.kind == Onnx::ModelKind::PalmDetector && model > 128;
  const float a = unit_range ? 1.f : 2.f;
  const float b = unit_range ? 0.f : -1.f;

  // Anchor geometry only depends on (family, input size, declared box count):
  // pick the candidate config whose anchor count matches the model (counted in
  // closed form) and (re)generate the anchors only when that key changes —
  // regenerating up to 2254 anchors per frame would allocate at frame rate.
  if(m_ssd_kind != role.kind || m_ssd_input != model
     || m_ssd_num_boxes != num_boxes)
  {
    std::vector<Onnx::Detection::SsdParams> candidates;
    switch(role.kind)
    {
      case Onnx::ModelKind::BlazePoseDetector:
        candidates = {
            Onnx::Detection::blazePoseParams(model),
            Onnx::Detection::blazePoseParams(128),
            Onnx::Detection::blazePoseParams(224)};
        break;
      case Onnx::ModelKind::PalmDetector:
        // The 256 "full" palm model (2944 anchors) uses five layers.
        candidates = {
            Onnx::Detection::palmParams(model),
            Onnx::Detection::SsdParams{
                .input_size = model, .strides = {8, 16, 32, 32, 32}}};
        break;
      default:
        candidates = {Onnx::Detection::blazeFaceParams(model)};
        break;
    }
    Onnx::Detection::SsdParams params = candidates.front();
    for(auto& c : candidates)
      if(num_boxes > 0 && Onnx::Detection::anchorCount(c) == num_boxes)
      {
        params = c;
        break;
      }
    params.input_size = model;
    m_ssd_anchors = Onnx::Detection::generateAnchors(params);
    m_ssd_kind = role.kind;
    m_ssd_input = model;
    m_ssd_num_boxes = num_boxes;
  }

  Onnx::LetterboxInfo lb;
  Ort::Value input_value{nullptr};
  {
    // Detectors are usually NHWC, but some PINTO exports are NCHW. Both want
    // out = (px/255)*a + b; only the layout differs.
    const auto layout
        = role.nhwc ? Onnx::TensorLayout::NhwcRgb : Onnx::TensorLayout::NchwRgb;
    auto t = fusedLetterboxTensor(
        spec.inputs[0], src, model, model, /*center=*/true, pixels.apply(normAB(layout, a, b)),
        det_storage, lb);
    input_value = std::move(t.value);
    std::swap(det_storage, t.storage);
  }

  Ort::Value ins[1] = {std::move(input_value)};
  Ort::Value outs[6]{
      Ort::Value{nullptr}, Ort::Value{nullptr}, Ort::Value{nullptr},
      Ort::Value{nullptr}, Ort::Value{nullptr}, Ort::Value{nullptr}};
  const size_t n_out = std::min<size_t>(6, spec.output_names_char.size());
  dctx.infer(spec, ins, std::span<Ort::Value>(outs, n_out));

  auto dets = Onnx::Detection::decode(
      std::span<Ort::Value>(outs, n_out), m_ssd_anchors, model, useThr(0.5f));
  // MediaPipe's weighted NMS, then the nested-box pass of the plain one.
  dets = Onnx::Detection::nms(Onnx::Detection::weightedNms(std::move(dets), 0.3f), 0.3f);
  removeLetterbox(dets, lb);
  return dets;
}

void PoseDetector::runDetectorAsPose(
    const Onnx::ModelRole& role, const Onnx::ImageView& src)
{
  // The detector sits in the LANDMARK port here (standalone, e.g. RetinaFace
  // drawn as a 5-keypoint face pose), so run it on `ctx`, not `det_ctx`.
  auto dets = runDetector(
      role, src, Onnx::ModelDomain::Body, -2, this->ctx.get(), detThreshold());
  if(dets.empty())
  {
    holdOrPassthrough(src);
    return;
  }

  const auto& d = dets.front();
  if(ossia::safe_isnan(d.score))
  {
    passthrough(src);
    return;
  }

  DetectedPose detected;
  detected.keypoints.reserve(d.keypoints.size());
  for(const auto& k : d.keypoints)
    detected.keypoints.push_back({k.x, k.y, 0.0f, d.score});
  detected.mean_confidence = d.score;
  detected.class_id = d.class_id;
  detected.box = {d.box().x, d.box().y, d.w, d.h};
  applySmoothing(detected);
  fillBoxFromKeypoints(detected); // no-op if box already set above
  outputs.detection.value = std::move(detected);

  const PoseWorkflow draw = workflowForRole(role);
  finalizeSingle(draw);
}

void PoseDetector::runBoxDetection(
    const Onnx::ModelRole& detRole, const Onnx::ImageView& src)
{
  // detection_class: -1 = all classes, >=0 = that class id.
  const int class_sel = static_cast<int>(inputs.detection_class.value);
  m_dets = runDetector(
      detRole, src, Onnx::ModelDomain::Unknown, class_sel, nullptr,
      detThreshold());
  // App-side NMS (idempotent for branches already NMS'd in runDetector): closes
  // the duplicate-box gap for end2end/PINTO detectors that feed the tracker.
  m_dets = Onnx::Detection::nms(std::move(m_dets), 0.45f, 0.8f);
  if(m_dets.empty())
  {
    // Box detection always tracks; age the tracker for ID continuity (coasted
    // re-emission needs keypoints, so box-only tracks just age, not redraw).
    coastOrPassthrough(PoseWorkflow::BoxDetection, src);
    return;
  }

  const int max_inst
      = instanceBudget(PoseWorkflow::BoxDetection, inputs.max_instances.value);
  if(static_cast<int>(m_dets.size()) > max_inst)
  {
    std::partial_sort(
        m_dets.begin(), m_dets.begin() + max_inst, m_dets.end(),
        [](const auto& a, const auto& b) { return a.score > b.score; });
    m_dets.resize(max_inst);
  }

  m_instances.clear();
  m_instances.reserve(m_dets.size());
  for(const auto& d : m_dets)
  {
    DetectedPose p;
    p.mean_confidence = d.score;
    p.class_id = d.class_id;
    const auto b = d.box();
    p.box = {b.x, b.y, d.w, d.h};
    m_instances.push_back(std::move(p));
  }

  // Reuse the multi-instance back-end: tracking (box-only), Re-ID, per-id color,
  // and all the poses / detection / poses_geometry / count outputs.
  emitInstances(PoseWorkflow::BoxDetection, inputs.track_ids.value);
}

} // namespace OnnxModels
