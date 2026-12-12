#pragma once
#include <Onnx/helpers/SkeletonFormats.hpp>

#include <algorithm>
#include <cmath>
#include <span>
#include <vector>

namespace Onnx
{
// One history per subject, in native joint order. Screen distances are measured
// in image heights. A moving camera / translating subject is not a limb jump.
class JointGate
{
  struct State
  {
    float x{}, y{}, z{}, vx{}, vy{}, dx{}, dy{}, support{};
    float wx{}, wy{}, wz{};
    double accepted{-1.};
    bool haveWorld{};
  };
  std::vector<State> history;
  std::vector<float> scratch;
  double last{-1.};

  float median()
  {
    auto mid = scratch.begin() + scratch.size() / 2;
    std::nth_element(scratch.begin(), mid, scratch.end());
    return *mid;
  }

  template <typename K> static float& score(K& k)
  {
    if constexpr(requires { k.score; }) return k.score;
    else return k.confidence;
  }

public:
  void reset() { history.clear(); last = -1.; }

  // Reject an unsupported observation before either the live or temporal
  // filters see it. A held estimate always has zero confidence, including z.
  template <typename K>
  void apply(std::vector<K>& points, std::vector<K>& world, double now,
             float aspect, float limit, std::span<const Skel::Bone> edges)
  {
    const size_t n = points.size();
    // WholeBody's 68 facial landmarks otherwise make face motion and size
    // dominate both medians. The first 17 points are the COCO body.
    const size_t anchors = n == 133 ? 17 : n;
    if(n != history.size() || now <= last || now - last > .25) reset();
    if(!n) return;
    const float dt = last < 0. ? 0.f : float(now - last);
    last = now;
    history.resize(n);
    scratch.reserve(n);
    scratch.clear();
    for(size_t i = 0; i < n; ++i)
    {
      auto& s = history[i];
      auto& p = points[i];
      s.support = 0.f;
      s.dx = p.x * aspect - s.x;
      s.dy = p.y - s.y;
      if(!std::isfinite(s.dx) || !std::isfinite(s.dy) || !std::isfinite(p.z)
         || !std::isfinite(score(p)))
      {
        score(p) = p.x = p.y = p.z = 0.f;
      }
      if(i < anchors && s.accepted >= 0. && score(p) > 0.f) scratch.push_back(s.dx);
    }
    float dx = 0.f, dy = 0.f, radius = 0.f;
    if(scratch.size() >= 3)
    {
      dx = median();
      scratch.clear();
      for(size_t i = 0; i < anchors; ++i)
        if(history[i].accepted >= 0. && score(points[i]) > 0.f)
          scratch.push_back(history[i].dy);
      dy = median();
      // Use the previous pose, not the current (possibly gigantic) outlier box.
      scratch.clear();
      for(auto& s : std::span(history).first(anchors))
        if(s.accepted >= 0.) scratch.push_back(s.x);
      const float x = median();
      scratch.clear();
      for(auto& s : std::span(history).first(anchors))
        if(s.accepted >= 0.) scratch.push_back(s.y);
      const float y = median();
      scratch.clear();
      for(auto& s : std::span(history).first(anchors))
        if(s.accepted >= 0.) scratch.push_back(std::hypot(s.x - x, s.y - y));
      radius = median();
    }
    // A moving neighbour supports a fast gesture, but never grants an
    // unlimited exemption. Meshes without topology use global consensus only.
    for(auto [a, b] : edges)
    {
      if(size_t(a) >= n || size_t(b) >= n) continue;
      auto& r = history[a];
      auto& s = history[b];
      if(r.accepted < 0. || s.accepted < 0. || score(points[a]) <= 0.f || score(points[b]) <= 0.f)
        continue;
      const float mismatch = std::hypot(r.dx - s.dx, r.dy - s.dy);
      r.support = std::max(r.support, std::hypot(r.dx - dx, r.dy - dy) - mismatch);
      s.support = std::max(s.support, std::hypot(s.dx - dx, s.dy - dy) - mismatch);
    }
    const float scale = std::clamp(3.f * radius, .1f, 1.f);
    const bool paired = world.size() == n;
    for(size_t i = 0; i < n; ++i)
    {
      auto& s = history[i];
      auto& p = points[i];
      const float age = float(now - s.accepted);
      const float budget = .012f + scale * limit * std::min(age, .08f);
      const float rx = s.dx - dx, ry = s.dy - dy;
      const float residual = std::hypot(rx - s.vx * dt, ry - s.vy * dt);
      const bool jump = s.accepted >= 0. && age < .12f
                        && std::hypot(rx, ry) > budget
                        && residual > budget + std::min(budget, s.support);
      if(jump || !(score(p) > 0.f))
      {
        score(p) = 0.f;
        if(s.accepted >= 0.)
        {
          s.x += dx;
          s.y += dy;
          p.x = s.x / aspect;
          p.y = s.y;
          p.z = s.z;
          s.vx = s.vy = 0.f;
        }
        if(paired)
        {
          auto& w = world[i];
          score(w) = 0.f;
          if(s.haveWorld) { w.x = s.wx; w.y = s.wy; w.z = s.wz; }
        }
        continue;
      }
      const bool recent = s.accepted >= 0. && age < .12f;
      s.vx = recent ? std::clamp(rx / age, -limit * scale, limit * scale) : 0.f;
      s.vy = recent ? std::clamp(ry / age, -limit * scale, limit * scale) : 0.f;
      s.x = p.x * aspect;
      s.y = p.y;
      s.z = p.z;
      s.accepted = now;
      if(paired)
      {
        const auto& w = world[i];
        s.wx = w.x; s.wy = w.y; s.wz = w.z;
        s.haveWorld = true;
      }
    }
  }
};
}
