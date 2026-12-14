// Replays a Pose Detector preset over a set of still images and writes what
// the node outputs, for scoring against a dataset's annotations (COCO's
// keypoint AP, see the scripts this is run from). Hidden: run it by name with
//   ONNX_TEST_POSE_BENCH_PRESET  the .scp preset
//   ONNX_TEST_POSE_BENCH_ROOT    the library root its <LIBRARY>: paths are under
//   ONNX_TEST_POSE_BENCH_LIST    lines of "<image id> <image path>"
//   ONNX_TEST_POSE_BENCH_OUT     the JSON to write
//   ONNX_TEST_POSE_BENCH_MULTI   "1" turns Track IDs on: every instance out
//   ONNX_TEST_POSE_BENCH_SKELETON  a Skeleton index to output instead
//   ONNX_TEST_POSE_BENCH_SET     overrides, "<port>=<number>;...", e.g. "4=0.1;12=16"
//   ONNX_TEST_POSE_BENCH_AS_IS   "1" keeps the preset's smoothing, hold and track memory
//   ONNX_TEST_POSE_BENCH_REPEAT  frames per image (default 1): the output of
//                                the last, so tracked ROIs come into play;
//                                every frame is timed ("frame_ms")
//   ONNX_TEST_POSE_BENCH_WORLD  "1": export metric xyzw (w = confidence), check single geometry
//   ONNX_TEST_POSE_BENCH_SEQUENCE  "1": the images are the frames of one video,
//                                  each image's output recorded
//   ONNX_TEST_POSE_BENCH_TIMING    "1" caches a short sequence for FPS runs;
//                                  writes activity instead of keypoint dumps.
//   ONNX_TEST_POSE_BENCH_SWEEP     JSON array of preset control arrays, one per
//                                  timing pass (same models, reset tracking).
// Each image is an independent frame: the node forgets it before the next
// (unless ONNX_TEST_POSE_BENCH_SEQUENCE=1).
#include <tests/TestPaths.hpp>
#include <tests/TestWorker.hpp>
#include <OnnxModels/PoseDetector_internal.hpp>

#include <QFile>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

// Replay simulated arrivals without sleeping or exposing a clock inlet in score.
namespace OnnxModels
{
struct PoseDetectorReplay
{
  static void reset(PoseDetector& node) { node.resetTracking(); }
  static bool localSearch(const PoseDetector& node)
  {
    return node.m_last_search >= 0. && node.m_last_search == node.m_arrival_seconds;
  }
  static void work(const PoseDetector& node, QJsonArray& activity)
  {
    activity.append(node.m_region_calls);
    activity.append(node.m_crop_count);
    activity.append(node.m_batch_slots);
  }
  static void publish(PoseDetector& node, double time, std::vector<DetectedPose> poses,
                      PoseWorkflow workflow = PoseWorkflow::YOLOPose)
  {
    node.m_arrival_seconds = time;
    node.m_instances = std::move(poses);
    node.emitInstances(workflow, true);
  }
  static void arrive(PoseDetector& node, double time) { node.onFreshFrame(time); }
};
}

namespace
{
std::string libraryPath(QString v, const QString& root)
{
  if(v.startsWith("<LIBRARY>:"))
    v = root + '/' + v.mid(10);
  return v.toStdString();
}

struct File
{
  std::string name, bytes;
};

struct PresetFiles
{
  File lm, det, reid, classes, body;
};

// Sets the controls a preset names, by port index (PoseDetector.hpp order).
void applyPreset(
    OnnxModels::PoseDetector& node, const QJsonArray& preset, const QString& root,
    PresetFiles& files)
{
  auto& [lm, det, reid, classes, body] = files;
  auto& in = node.inputs;
  for(const auto& e : preset)
  {
    const auto entry = e.toArray();
    const int idx = entry[0].toInt();
    const auto obj = entry[1].toObject();
    REQUIRE_FALSE(obj.empty());
    const auto v = obj.begin().value();
    const bool b = v.isBool() ? v.toBool() : v.toDouble() != 0.;
    const int i = v.toInt();
    const float f = v.toDouble();
    auto readEnum = [&](auto& port) {
      using E = decltype(port.value);
      if(!v.isString())
        port.value = static_cast<E>(i);
#if AVND_ENUM_REFLECTION_SUPPORTED
      else if(auto e = avnd::enum_cast<E>(v.toString().toStdString()))
        port.value = *e;
      else
        FAIL("Invalid enum at port " << idx << ": " << v.toString().toStdString());
#endif
    };
    switch(idx)
    {
      case 1:
        lm = {libraryPath(v.toString(), root), {}};
        break;
      case 2:
        in.workflow.value = static_cast<decltype(in.workflow.value)>(i);
        break;
      case 3: readEnum(in.output_mode); break;
      case 4:
        in.min_confidence.value = f;
        break;
      case 5:
        in.draw_skeleton.value = b;
        break;
      case 6:
        readEnum(in.data_format);
        break;
      case 7:
        det = {libraryPath(v.toString(), root), {}};
        break;
      case 8:
        in.track_roi.value = b;
        break;
      case 11:
        in.track_ids.value = b;
        break;
      case 12:
        in.max_instances.value = i;
        break;
      case 13:
        in.detector_cadence.value = i;
        break;
      case 14: reid.name = libraryPath(v.toString(), root); break;
      case 15: in.reid.value = b; break;
      case 16: in.reid_weight.value = f; break;
      case 17: readEnum(in.reid_preprocess); break;
      case 18:
        in.draw_boxes.value = b;
        break;
      case 20:
        in.draw_landmarks.value = b;
        break;
      case 19:
        in.detection_class.value = i;
        break;
      case 21:
        in.motion_gate.value = static_cast<decltype(in.motion_gate.value)>(i);
        break;
      case 22:
        in.max_speed.value = f;
        break;
      case 23:
        in.birth_gate.value = b;
        break;
      case 24:
        in.strict_confirm.value = b;
        break;
      case 25:
        in.skeleton_type.value = static_cast<decltype(in.skeleton_type.value)>(i);
        break;
      case 9:
        in.smoothing.value = b;
        break;
      case 10:
        in.smoothing_amount.value = f;
        break;
      case 26: classes.name = libraryPath(v.toString(), root); break;
      case 27:
        in.track_memory.value = i;
        break;
      case 28: in.reid_memory.value = i; break;
      case 29: in.reid_margin.value = f; break;
      case 30:
        in.hold_frames.value = i;
        break;
      case 31: body.name = libraryPath(v.toString(), root); break;
      case 32: in.mesh_keypoints.value = b; break;
      case 33: readEnum(in.mesh_space); break;
      case 34: in.draw_mesh.value = b; break;
      case 35:
        // A generic lambda, so the bench still builds against older nodes.
        [i](auto& ports) {
          if constexpr(requires { ports.detector_tiles; })
            ports.detector_tiles.value = i;
        }(in);
        break;
      case 37: in.line_width.value = f; break;
      case 38:
        readEnum(in.temporal_method);
        break;
      case 39:
        in.lookahead.value = f;
        break;
      case 40:
        readEnum(in.primary_selection);
        break;
      case 41:
        in.subject_id.value = i;
        break;
      case 42:
        in.preview_primary.value = b;
        break;
      case 43:
        in.simcc_peaks.value = b;
        break;
      case 44:
        readEnum(in.crop_orientation);
        break;
      case 45: in.joint_gate.value = b; break;
      case 46: in.joint_speed.value = f; break;
      case 47: in.reid_override.value = b; break;
      case 48: readEnum(in.target_loss); break;
      case 49: in.follow_grace.value = i; break;
      case 50: in.validate_simcc.value = b; break;
      case 51: in.peak_scale.value = f; break;
      case 52: in.landmark_priority.value = b; break;
      case 53: in.bilateral.value = b; break;
      case 54: readEnum(in.joint_loss); break;
      case 55: in.prediction_threshold.value = f; break;
      case 56: in.prediction_horizon.value = f; break;
      case 57: in.velocity_half_life.value = f; break;
      case 58: in.velocity_history.value = f; break;
      case 59: in.prediction_recovery.value = f; break;
      case 60: in.preview_prediction.value = b; break;
      case 61: in.local_redetection.value = b; break;
      case 62: in.lock_span.value = f; break;
      case 63: in.search_delay.value = i; break;
      case 64: in.adaptive_refresh.value = b; break;
      case 65: in.focus_inference.value = b; break;
      case 66: readEnum(in.detector_input); break;
      case 67: readEnum(in.landmark_input); break;
      case 68: in.detector_stats.value = v.toString().toStdString(); break;
      case 69: in.landmark_stats.value = v.toString().toStdString(); break;
      case 36:
        [f](auto& ports) {
          if constexpr(requires { ports.min_size; })
            ports.min_size.value = f;
        }(in);
        break;
      default:
        break;
    }
  }
}

void feed(OnnxModels::PoseDetector& node, const QImage& img, std::optional<double> arrival = {})
{
  auto& t = node.inputs.image.texture;
  t.bytes = const_cast<unsigned char*>(img.constBits());
  t.width = img.width();
  t.height = img.height();
  t.changed = true;
  if(arrival) OnnxModels::PoseDetectorReplay::arrive(node, *arrival);
  else node();
}

QJsonArray points(const std::vector<OnnxModels::PoseKeypoint>& kps, int w, int h)
{
  QJsonArray a;
  for(const auto& k : kps)
  {
    a.append(k.x * w);
    a.append(k.y * h);
    a.append(k.confidence);
  }
  return a;
}
}

TEST_CASE("Pose Detector preset replay over an image set", "[.bench][pose]")
{
  const auto preset_path = TestPaths::env("ONNX_TEST_POSE_BENCH_PRESET");
  const auto root = QString::fromStdString(TestPaths::env("ONNX_TEST_POSE_BENCH_ROOT"));
  const auto list = TestPaths::env("ONNX_TEST_POSE_BENCH_LIST");
  const auto out_path = TestPaths::env("ONNX_TEST_POSE_BENCH_OUT");
  if(preset_path.empty() || list.empty() || out_path.empty())
    SKIP("ONNX_TEST_POSE_BENCH_{PRESET,LIST,OUT} are not set");

  QFile f{QString::fromStdString(preset_path)};
  REQUIRE(f.open(QIODevice::ReadOnly));
  auto preset = QJsonDocument::fromJson(f.readAll()).object()["Preset"].toArray();
  REQUIRE_FALSE(preset.empty());
  for(const auto& kv : QString::fromStdString(TestPaths::env("ONNX_TEST_POSE_BENCH_SET"))
                           .split(';', Qt::SkipEmptyParts))
  {
    const auto p = kv.split('=');
    const double v = p.value(1).toDouble();
    preset.append(QJsonArray{p[0].toInt(), QJsonObject{{"Float", v}}});
  }

  PresetFiles files;
  OnnxModels::PoseDetector node;
  applyPreset(node, preset, root, files);
  const bool world = TestPaths::env("ONNX_TEST_POSE_BENCH_WORLD") == "1";
  if(world)
    node.inputs.data_format.value = OnnxModels::KeypointOutputFormat::WorldXYZConfidence;
  if(TestPaths::env("ONNX_TEST_POSE_BENCH_MULTI") == "1")
    node.inputs.track_ids.value = true;
  if(auto sk = TestPaths::env("ONNX_TEST_POSE_BENCH_SKELETON"); !sk.empty())
    node.inputs.skeleton_type.value
        = static_cast<decltype(node.inputs.skeleton_type.value)>(std::stoi(sk));
  auto bindFile = [](File& src, auto& port) {
    if(src.name.empty()) return;
    src.bytes = TestPaths::slurp(src.name);
    REQUIRE(!src.bytes.empty());
    port.file.bytes = src.bytes;
    port.file.filename = src.name;
  };
  bindFile(files.lm, node.inputs.model);
  bindFile(files.det, node.inputs.det_model);
  bindFile(files.reid, node.inputs.reid_model);
  bindFile(files.classes, node.inputs.class_file);
  bindFile(files.body, node.inputs.body_model);
  // Stills: no temporal filtering, nothing held over to the next image
  // (unless ONNX_TEST_POSE_BENCH_AS_IS=1: the preset's own settings).
  if(TestPaths::env("ONNX_TEST_POSE_BENCH_AS_IS") != "1")
  {
    node.inputs.smoothing.value = false;
    node.inputs.hold_frames.value = 0;
    node.inputs.track_memory.value = 1;
  }
  inlineWorker(node);

  const QImage blank = [] {
    QImage i(64, 64, QImage::Format_RGBA8888);
    i.fill(Qt::black);
    return i;
  }();

  const int repeat = std::max(1, std::atoi(TestPaths::env("ONNX_TEST_POSE_BENCH_REPEAT").c_str()));
  const bool sequence = TestPaths::env("ONNX_TEST_POSE_BENCH_SEQUENCE") == "1";
  const bool timing = TestPaths::env("ONNX_TEST_POSE_BENCH_TIMING") == "1";
  QJsonArray activity;
  QJsonArray results;
  std::ifstream in{list};
  std::string line;
  double ms = 0;
  int frames = 0;
  QJsonArray frame_ms, temporal, prediction;
  const auto pts_file = TestPaths::env("ONNX_TEST_POSE_BENCH_PTS");
  std::ifstream pts{pts_file};
  struct Frame
  {
    long long id{};
    QImage image;
  };
  auto readFrame = [&](Frame& frame) {
    while(std::getline(in, line))
    {
      std::istringstream ls{line};
      std::string path;
      if(ls >> frame.id >> path)
      {
        frame.image = QImage(QString::fromStdString(path)).convertToFormat(QImage::Format_RGBA8888);
        if(!frame.image.isNull()) return true;
      }
      REQUIRE_FALSE(timing);
    }
    return false;
  };
  QJsonArray sweep;
  std::vector<Frame> cache;
  if(timing) // Short FPS runs: keep image decoding and JSON serialization off the hot path.
  {
    REQUIRE(repeat == 1);
    REQUIRE(sequence);
    size_t bytes = 0;
    for(Frame frame; readFrame(frame); )
    {
      bytes += frame.image.sizeInBytes();
      REQUIRE(bytes <= 2ULL * 1024 * 1024 * 1024); // short timing clips only
      cache.push_back(std::move(frame));
    }
    REQUIRE_FALSE(cache.empty());
    const auto path = TestPaths::env("ONNX_TEST_POSE_BENCH_SWEEP");
    if(!path.empty())
    {
      QFile file{QString::fromStdString(path)};
      REQUIRE(file.open(QIODevice::ReadOnly));
      sweep = QJsonDocument::fromJson(file.readAll()).array();
      REQUIRE_FALSE(sweep.empty());
      REQUIRE_FALSE(pts_file.empty());
    }
  }
  Frame next;
  const size_t passes = sweep.empty() ? 1 : sweep.size();
  while(timing ? size_t(frames) < cache.size() * passes : readFrame(next))
  {
    if(!sweep.empty() && frames % cache.size() == 0)
    {
      auto controls = preset;
      for(auto entry : sweep.at(frames / cache.size()).toArray())
      {
        const int port = entry.toArray().at(0).toInt();
        // Do not invalidate file views or reload models between comparisons.
        REQUIRE((port > 1 && port != 7 && port != 14 && port != 26 && port != 31));
        controls.append(entry);
      }
      // Older .scp files end before these controls. Do not inherit an
      // override from a previous pass when replaying the original preset.
      node.inputs.adaptive_refresh.value = false;
      node.inputs.focus_inference.value = false;
      node.inputs.detector_input.value = {};
      node.inputs.landmark_input.value = {};
      node.inputs.detector_stats.value = "0 0 0 1 1 1";
      node.inputs.landmark_stats.value = "0 0 0 1 1 1";
      PresetFiles ignored;
      applyPreset(node, controls, root, ignored);
      OnnxModels::PoseDetectorReplay::reset(node);
      pts.clear();
      pts.seekg(0);
    }
    const auto& [id, img] = timing ? cache[frames % cache.size()] : next;
    if(!sequence)
      for(int k = 0; k < 2; k++)
        feed(node, blank);
    std::optional<double> arrival;
    if(!pts_file.empty())
    {
      std::string stamp;
      REQUIRE(bool(std::getline(pts, stamp)));
      std::istringstream time{stamp};
      double seconds{};
      REQUIRE(bool(time >> seconds));
      REQUIRE((time >> std::ws).eof()); // one timestamp, not a frame-index/time pair
      arrival = seconds;
    }
    for(int k = 0; k < repeat; k++)
    {
      const auto t0 = std::chrono::steady_clock::now();
      feed(node, img, arrival);
      const double t
          = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
      frame_ms.append(t);
      if(k == repeat - 1)
        ms += t;
    }
    frames++;
    if(timing)
    {
      const auto& out = node.outputs;
      QJsonArray row{out.detection.value ? out.detection.value->mean_confidence : 0.f,
                     int(out.poses.value.size()), int(out.geometry.value.size()),
                     int(out.prediction_geometry.value.size()),
                     int(out.temporal_geometry.value.size()), out.temporal_age.value,
                     OnnxModels::PoseDetectorReplay::localSearch(node)};
      OnnxModels::PoseDetectorReplay::work(node, row);
      activity.append(row);
      continue;
    }
    if(node.inputs.joint_loss.value != Onnx::Prediction::Mode::Off)
    {
      QJsonArray data, status, delayed;
      for(float v : node.outputs.prediction_geometry.value) data.append(v);
      for(float v : node.outputs.prediction_status.value) status.append(v);
      for(float v : node.outputs.temporal_status.value) delayed.append(v);
      prediction.append(QJsonObject{{"frame", id}, {"geometry", data},
                                    {"status", status}, {"temporal_status", delayed}});
    }
    if (node.inputs.temporal_method.value != Onnx::Temporal::Method::Off)
    {
      QJsonArray data;
      for (auto v : node.outputs.temporal_geometry.value)
        data.append(v);
      temporal.append(
          QJsonObject{
              {"frame", id},
              {"time", node.outputs.temporal_time.value},
              {"age_ms", node.outputs.temporal_age.value},
              {"interval_ms", node.outputs.frame_interval.value},
              {"geometry", data}});
    }

    std::vector<OnnxModels::DetectedPose> poses = node.outputs.poses.value;
    // Single-instance workflows only fill the detection outlet.
    const auto published = poses.size();
    if(node.inputs.track_ids.value && node.inputs.follow_grace.value > 0 && node.outputs.detection.value
       && node.outputs.detection.value->mean_confidence == 0.f)
      poses.push_back(*node.outputs.detection.value); // synthetic primary, not in Poses
    if(!node.inputs.track_ids.value || poses.empty())
    {
      poses.clear();
      if(node.outputs.detection.value)
        poses.push_back(*node.outputs.detection.value);
    }
    if(world && !node.inputs.track_ids.value && poses.empty())
      REQUIRE(node.outputs.geometry.value.empty());
    const int w = img.width(), h = img.height();
    for(const auto& p : poses)
    {
      QJsonObject r;
      r["image_id"] = id;
      if(node.inputs.primary_selection.value != OnnxModels::PrimarySelection::Confidence)
        r["primary"] = node.outputs.detection.value
                       && p.track_id == node.outputs.detection.value->track_id
                       && (poses.size() <= published || &p == &poses.back());
      r["keypoints"] = points(p.keypoints, w, h);
      if(world)
      {
        QJsonArray a;
        for(const auto& k : p.world)
          for(float v : {k.x, k.y, k.z, k.confidence})
            a.append(v);
        if(!node.inputs.track_ids.value)
        {
          const auto& g = node.outputs.geometry.value;
          REQUIRE(g.size() == size_t(a.size()));
          REQUIRE(std::equal(g.begin(), g.end(), a.begin(),
                             [](float v, QJsonValue q) { return v == q.toDouble(); }));
        }
        r["world"] = a;
      }
      r["score"] = p.mean_confidence;
      r["bbox"] = QJsonArray{p.box.x * w, p.box.y * h, p.box.w * w, p.box.h * h};
      r["track_id"] = p.track_id;
      results.append(r);
    }
  }
  QJsonObject doc;
  // Per frame: primary confidence, track count, live/predicted/delayed
  // geometry buffer lengths, temporal age in ms, local search attempted.
  if(timing) doc["activity"] = activity;
  doc["results"] = results;
  if(!prediction.empty()) doc["prediction"] = prediction;
  if (!temporal.empty())
    doc["temporal"] = temporal;
  doc["ms_per_frame"] = frames ? ms / frames : 0.;
  doc["frame_ms"] = frame_ms;
  QFile out{QString::fromStdString(out_path)};
  REQUIRE(out.open(QIODevice::WriteOnly));
  out.write(QJsonDocument(doc).toJson(QJsonDocument::Compact));
  std::printf("%d frames, %.1f ms/frame\n", frames, frames ? ms / frames : 0.);
}

TEST_CASE("Follow grace does not lend the primary ports to a spectator", "[pose][gate]")
{
  using namespace OnnxModels;
  for(auto policy : {TargetLoss::Blank, TargetLoss::Hold, TargetLoss::Predict})
  {
    PoseDetector node;
    QImage image(96, 64, QImage::Format_RGBA8888);
    image.fill(Qt::black);
    auto& in = node.inputs;
    in.image.texture.bytes = image.bits();
    in.image.texture.width = image.width();
    in.image.texture.height = image.height();
    in.track_ids.value = true;
    in.primary_selection.value = PrimarySelection::Follow;
    in.follow_grace.value = 125;
    in.target_loss.value = policy;
    in.smoothing.value = false;
    in.data_format.value = KeypointOutputFormat::XYZConfidence;
    DetectedPose a{}, b{};
    a.keypoints = {{.55f, .4f, -.25f, .9f}};
    b.keypoints = {{.1f, .4f, .1f, .9f}};
    a.box = {.4f, .2f, .3f, .5f};
    b.box = {0.f, .3f, .2f, .2f};
    a.mean_confidence = b.mean_confidence = .9f;
    auto& out = node.outputs;
    for(int i = 0; i < 6; ++i)
    {
      a.box.x += .01f;
      a.keypoints[0].x += .01f;
      PoseDetectorReplay::publish(node, i * .033, {a, b});
    }
    REQUIRE(out.detection.value);
    const auto subject = *out.detection.value;
    REQUIRE(out.geometry.value.size() == 4);
    CHECK(out.geometry.value[2] == -.25f);
    PoseDetectorReplay::publish(node, .2, {b});
    REQUIRE(out.poses.value.size() == 1);
    CHECK(out.poses.value.front().track_id != subject.track_id);
    if(policy == TargetLoss::Blank)
    {
      CHECK_FALSE(out.detection.value);
      CHECK(out.geometry.value.empty());
    }
    else
    {
      REQUIRE(out.detection.value);
      CHECK(out.detection.value->track_id == subject.track_id);
      CHECK(out.detection.value->mean_confidence == 0.f);
      REQUIRE(out.geometry.value.size() == 4);
      CHECK(out.geometry.value[3] == 0.f);
      if(policy == TargetLoss::Hold)
        CHECK(out.geometry.value[0] == subject.keypoints[0].x);
      else
        CHECK(out.geometry.value[0] > subject.keypoints[0].x);
    }
    PoseDetectorReplay::publish(node, .23, {a,b});
    REQUIRE(out.detection.value);
    CHECK(out.detection.value->track_id == subject.track_id);
    CHECK(out.detection.value->mean_confidence > 0.f);
    PoseDetectorReplay::publish(node, .37, {b});
    REQUIRE(out.detection.value);
    CHECK(out.detection.value->track_id != subject.track_id);
  }
}

TEST_CASE("Lock protects primary outputs across loss, independent of grace", "[pose][gate]")
{
  using namespace OnnxModels;
  for(int grace : {0, 125})
  {
    PoseDetector node;
    QImage image(96, 64, QImage::Format_RGBA8888);
    image.fill(Qt::black);
    auto& in = node.inputs;
    in.image.texture.bytes = image.bits();
    in.image.texture.width = image.width();
    in.image.texture.height = image.height();
    in.track_ids.value = true;
    in.primary_selection.value = PrimarySelection::Lock;
    in.follow_grace.value = grace;
    in.target_loss.value = TargetLoss::Predict;
    in.smoothing.value = false;
    in.track_memory.value = 5;
    DetectedPose dancer{}, spectator{};
    dancer.box = {.25f, .2f, .5f, .6f};
    // Inside the dancer's previous box: passes an IoU-only motion gate.
    spectator.box = {.42f, .4f, .2f, .24f};
    dancer.mean_confidence = spectator.mean_confidence = .9f;
    auto& out = node.outputs;
    for(int i = 0; i < 6; ++i)
      PoseDetectorReplay::publish(node, i * .033, {dancer});
    REQUIRE(out.detection.value);
    const int id = out.detection.value->track_id;
    PoseDetectorReplay::publish(node, .20, {spectator});
    REQUIRE(bool(out.detection.value) == (grace > 0));
    if(grace > 0)
    {
      CHECK(out.detection.value->track_id == id);
      CHECK(out.detection.value->mean_confidence == 0.f);
    }
    for(int i = 0; i < 12; ++i)
      PoseDetectorReplay::publish(node, .30 + .033 * i, {spectator});
    REQUIRE(out.poses.value.size() == 1);
    CHECK(out.poses.value.front().track_id != id);
    CHECK_FALSE(out.detection.value);
    CHECK(out.geometry.value.empty());
    // After track expiry, only a plausible subject may reacquire the output.
    for(int i = 0; i < 6; ++i)
      PoseDetectorReplay::publish(node, .70 + .033 * i, {spectator, dancer});
    REQUIRE(out.detection.value);
    CHECK(out.detection.value->box.w == dancer.box.w);
    CHECK(out.detection.value->track_id != id);
    CHECK(out.poses.value.size() == 2);
  }
}

TEST_CASE("Crowd box slots do not raise the landmark budget", "[pose][crowd]")
{
  using namespace OnnxModels;
  PoseDetector node;
  QImage image(640, 480, QImage::Format_RGBA8888);
  image.fill(Qt::black);
  auto& in = node.inputs;
  in.image.texture.bytes = image.bits();
  in.image.texture.width = image.width();
  in.image.texture.height = image.height();
  in.track_ids.value = true;
  in.max_instances.value = maxTrackedBoxes;
  in.data_format.value = KeypointOutputFormat::Flattened;
  CHECK(instanceBudget(PoseWorkflow::YOLOPose, maxTrackedBoxes) == 16);
  CHECK(instanceBudget(PoseWorkflow::BoxDetection, 1000) == maxTrackedBoxes);
  std::vector<DetectedPose> boxes(maxTrackedBoxes);
  for(int i = 0; i < maxTrackedBoxes; ++i)
  {
    boxes[i].box = {(i % 16) / 16.f, (i / 16) / 8.f, .04f, .09f};
    boxes[i].mean_confidence = .9f;
  }
  for(int i = 0; i < 5; ++i)
    PoseDetectorReplay::publish(node, i * .04, boxes, PoseWorkflow::BoxDetection);
  auto& out = node.outputs;
  REQUIRE(out.count.value == maxTrackedBoxes);
  REQUIRE(out.poses_geometry.value.size() == maxTrackedBoxes * 6);
  REQUIRE(out.crowd.value.size() == 18);
  CHECK(out.crowd.value[0] == maxTrackedBoxes);
  CHECK(out.crowd.value[5] == maxTrackedBoxes);
  boxes.resize(5);
  PoseDetectorReplay::publish(node, .20, boxes, PoseWorkflow::BoxDetection);
  CHECK(out.count.value == 5);
  CHECK(out.poses_geometry.value.back() == 0.f);
}
