#pragma once
#include <Onnx/helpers/SkeletonFormats.hpp>
#include <cmath>

#include <algorithm>
#include <array>
#include <span>
#include <vector>

namespace Onnx
{
enum class Symmetry
{
  Off,
  Body,
  Face,
  Animal
};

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

  // A joint outlier and a left/right label exchange are different events.
  // Before rejecting anything, compare both assignments of distal pairs
  // against velocity predictions and the change in adjacent segment lengths.
  template <typename K>
  void correctSides(
      std::vector<K>& points,
      std::vector<K>& world,
      double now,
      float aspect,
      float dx,
      float dy,
      float scale,
      Symmetry layout)
  {
    const auto n = points.size();
    auto exchange = [&](int a, int b)
    {
      std::swap(points[a], points[b]);
      if (world.size() == n)
        std::swap(world[a], world[b]);
      auto update = [&](int i)
      {
        history[i].dx = points[i].x * aspect - history[i].x;
        history[i].dy = points[i].y - history[i].y;
      };
      update(a);
      update(b);
    };
    auto chain
        = [&](int rootL, int rootR, int midL, int midR, int tipL, int tipR)
    {
      const int ids[]{rootL, rootR, midL, midR, tipL, tipR};
      float cost[2]{};
      // A weak tip need not veto the three other votes. Score the same
      // measurements in both hypotheses, including a missing tip in neither.
      int votes = 0;
      for (int j = 2; j < 6; ++j)
      {
        const auto& s = history[ids[j]];
        const float age = float(now - s.accepted);
        if (s.accepted < 0. || age > .12f)
          return false;
        votes += score(points[ids[j]]) >= .10f;
        const auto& parent = history[ids[j - 2]];
        for (int swap = 0; swap < 2; ++swap)
        {
          auto& p = points[ids[j ^ swap]];
          if (!(score(p) >= .10f))
            continue;
          const float px = p.x * aspect, py = p.y;
          const float lead = std::min(.05f, age);
          float error = std::hypot(
              px - s.x - dx - s.vx * lead, py - s.y - dy - s.vy * lead);
          auto& q = points[ids[(j - 2) ^ (j >= 4 ? swap : 0)]];
          if (parent.accepted >= 0. && now - parent.accepted < .12
              && score(q) >= .1f)
          {
            const float prev = std::hypot(s.x - parent.x, s.y - parent.y);
            error
                += .3f
                   * std::abs(std::hypot(px - q.x * aspect, py - q.y) - prev);
          }
          cost[swap] += error * std::clamp(score(p), .3f, 1.f);
        }
      }
      if (votes < 3)
        return false;
      // Both chains collapsed onto one visible limb, not a bilateral swap.
      // Reject only the unsupported duplicate, and only when the previous
      // chains were well apart: a genuine crossing of the tips is allowed.
      auto duplicate = [&](int a, int b)
      {
        return std::hypot(
                   (points[a].x - points[b].x) * aspect,
                   points[a].y - points[b].y)
                   < .04f * scale
               && std::hypot(
                      history[a].x - history[b].x, history[a].y - history[b].y)
                      > .25f * scale;
      };
      if (duplicate(midL, midR) && duplicate(tipL, tipR))
      {
        auto distance = [&](int i)
        { return std::hypot(history[i].dx - dx, history[i].dy - dy); };
        const float l = distance(midL) + distance(tipL);
        const float r = distance(midR) + distance(tipR);
        if (l > 3.f * r)
          score(points[midL]) = score(points[tipL]) = 0.f;
        if (r > 3.f * l)
          score(points[midR]) = score(points[tipR]) = 0.f;
        return false;
      }
      // Do not resolve ambiguous crossings or low-amplitude jitter by fiat.
      if (!(cost[1] + .08f * scale < .55f * cost[0]))
        return false;
      exchange(midL, midR);
      exchange(tipL, tipR);
      return true;
    };
    auto group = [&](int a, int b, int count)
    {
      for (int i = 0; i < count; ++i)
        exchange(a + i, b + i);
    };
    if (layout == Symmetry::Body && (n == 17 || n == 133))
    {
      if (chain(5, 6, 7, 8, 9, 10) && n == 133)
        group(91, 112, 21);
      if (chain(11, 12, 13, 14, 15, 16) && n == 133)
        group(17, 20, 3);
    }
    else if (layout == Symmetry::Body && n == 33)
    {
      if (chain(11, 12, 13, 14, 15, 16))
        for (int i : {17, 19, 21})
          exchange(i, i + 1);
      if (chain(23, 24, 25, 26, 27, 28))
        for (int i : {29, 31})
          exchange(i, i + 1);
    }
    else if (layout == Symmetry::Animal && n == 17)
    {
      chain(5, 8, 6, 9, 7, 10);
      chain(11, 14, 12, 15, 13, 16);
    }
    else if (layout == Symmetry::Face && (n == 68 || n == 98))
    {
      // Mirrored eye corners, anchored at the nose. Exchange the associated
      // eyelids (and WFLW pupils), never just the two endpoints.
      if (n == 68 && chain(27, 27, 36, 45, 39, 42))
        for (int i : {37, 38, 40, 41})
          exchange(i, i < 39 ? 81 - i : 87 - i);
      if (n == 98 && chain(51, 51, 60, 72, 64, 68))
      {
        for (int i : {61, 62, 63, 65, 66, 67})
          exchange(i, i < 64 ? 132 - i : 140 - i);
        exchange(96, 97);
      }
    }
  }

public:
  void reset() { history.clear(); last = -1.; }

  // Reject an unsupported observation before either the live or temporal
  // filters see it. A held estimate always has zero confidence, including z.
  template <typename K>
  void apply(
      std::vector<K>& points,
      std::vector<K>& world,
      double now,
      float aspect,
      float limit,
      std::span<const Skel::Bone> edges,
      Symmetry layout = Symmetry::Off)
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
    const float scale = std::clamp(3.f * radius, .1f, 1.f);
    if (layout != Symmetry::Off && dt > 0.f && dt <= .12f)
      correctSides(points, world, now, aspect, dx, dy, scale, layout);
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
