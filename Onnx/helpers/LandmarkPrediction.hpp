#pragma once
#include <Onnx/helpers/SkeletonFormats.hpp>
#include <Onnx/helpers/TimedLandmarks.hpp>

namespace Onnx::Prediction
{
using Temporal::Vec;
enum class Mode
{
  Off,
  Hold,
  Subject,
  Velocity,
  Damped,
  AlphaBeta,
  Regression,
  Kalman,
  Articulated,
  Angular,
  IMM
};
struct Settings
{
  Mode mode{};
  double threshold{}, horizon{.1}, halfLife{.1}, history{.08}, recovery{.035};
};

// Normalized screen Z may be relative depth in metres (RTMW3D). Never let
// it determine the XY clamp, robust residual weights or mode probabilities.
inline Vec spatial(Vec v, bool world)
{
  return {v.x, v.y, world ? v.z : 0.};
}

// Isotropic covariance; three independent position/velocity filters sharing gains.
struct Filter
{
  Vec p{}, v{};
  double xx{}, xv{}, vv{16.};
  void advance(double dt, double retention, double q, Vec acceleration = {})
  {
    const double t = dt * (.5 + .5 * retention);
    p = p + v * t + acceleration * (.5 * dt * dt);
    v = v * retention + acceleration * dt;
    xx += 2 * t * xv + t * t * vv + q * dt * dt * dt / 3.;
    xv = retention * (xv + t * vv) + q * dt * dt / 2.;
    vv = retention * retention * vv + q * dt;
  }
  double correct(Vec z, double noise, bool world)
  {
    const auto d = z - p;
    const double inv = 1. / (xx + noise), k = xx * inv, l = xv * inv;
    p = p + d * k;
    v = v + d * l;
    xx = k * noise;
    vv -= l * xv;
    xv = l * noise;
    return std::pow(inv, 1.5)
           * std::exp(-.5 * spatial(d, world).norm2() * inv);
  }
};

// Four interacting motion hypotheses, same state coordinates. Acceleration is
// an external input estimated from consecutive corrected velocities. Mix both
// within-model uncertainty and the between-model spread before each update.
struct Mixture
{
  Filter models[4]{};
  double weight[4]{.25, .25, .25, .25};
  Vec acceleration{};
  void observe(Vec z, double dt, double noise, Vec previous, bool world)
  {
    const double stay = std::exp(-dt / .18);
    Filter next[4];
    double likelihood[4]{}, total = 0.;
    for (int i = 0; i < 4; ++i)
    {
      auto& f = next[i];
      f.vv = 0.;
      const double prior = weight[i] * stay + (1. - stay) / 4.;
      double w[4];
      for (int j = 0; j < 4; ++j)
      {
        w[j] = weight[j] * ((i == j ? stay : 0.) + (1. - stay) / 4.) / prior;
        f.p = f.p + models[j].p * w[j];
        f.v = f.v + models[j].v * w[j];
      }
      for (int j = 0; j < 4; ++j)
      {
        const auto& m = models[j];
        const auto a = spatial(m.p - f.p, world),
                   b = spatial(m.v - f.v, world);
        f.xx += w[j] * (m.xx + a.norm2() / 3.);
        f.vv += w[j] * (m.vv + b.norm2() / 3.);
        f.xv += w[j] * (m.xv + (a.x * b.x + a.y * b.y + a.z * b.z) / 3.);
      }
      if (i == 0)
      {
        f.v = {};
        f.vv = f.xv = 0.;
      }
      f.advance(
          dt,
          i == 2 ? std::exp2(-dt / .05) : 1.,
          i == 0   ? .01
          : i == 3 ? 6.
                   : 2.,
          i == 3 ? acceleration : Vec{});
      likelihood[i] = prior * std::max(1e-25, f.correct(z, noise, world));
      total += likelihood[i];
    }
    Vec v{};
    for (int i = 0; i < 4; ++i)
    {
      models[i] = next[i];
      weight[i] = likelihood[i] / total;
      v = v + next[i].v * weight[i];
    }
    acceleration = (v - previous) * (.3 / dt) + acceleration * .7;
    acceleration
        = acceleration
          * std::min(
              1.,
              30. / std::sqrt(1e-12 + spatial(acceleration, world).norm2()));
  }
  Vec displacement(double t, double damp) const
  {
    return models[1].v * (t * weight[1]) + models[2].v * (damp * weight[2])
           + (models[3].v * damp + acceleration * (.5 * damp * damp))
                 * weight[3];
  }
};

// Bounded history only allocated for the regression mode. Work relative to
// the latest observation's timestamp to preserve precision on long runs.
struct Line
{
  std::array<Temporal::Sample, 32> a{};
  int end{}, count{};
  Vec add(
      double now,
      Vec p,
      double score,
      double window,
      double sigma,
      bool world)
  {
    a[end] = {now, p, score * score};
    end = (end + 1) % a.size();
    count = std::min(count + 1, int(a.size()));
    Vec v{}, b = p;
    for (int pass = 0; pass < 2; ++pass)
    {
      double w = 0., x = 0., xx = 0.;
      Vec y{}, xy{};
      for (int j = 1; j <= count; ++j)
      {
        const auto& s = a[(end + a.size() - j) % a.size()];
        const double t = s.t - now;
        if (-t > window + 1e-9)
          break;
        double r = s.w / (1. + 4 * t * t / (window * window));
        if (pass)
          r *= std::min(
              1.,
              2.5 * sigma
                  / std::sqrt(
                      1e-16 + spatial(s.p - b - v * t, world).norm2()));
        w += r;
        x += r * t;
        xx += r * t * t;
        y = y + s.p * r;
        xy = xy + s.p * (r * t);
      }
      const double d = w * xx - x * x;
      if (d < 1e-14)
        return {};
      v = (xy * w - y * x) * (1. / d);
      b = (y - v * x) * (1. / w);
    }
    return v;
  }
};

struct Estimate
{
  Vec p{};
  Temporal::Status status{};
  double support{};
};

// Only fresh, post-gate measurements enter here. Never use an output sample
// as a measurement. Keep the original observation as the extrapolation origin.
class Stream
{
  struct Joint
  {
    double seen{-1.}, recoverUntil{};
    Vec p{}, v{}, origin{}, offset{}, anchor{}, relative{}, correction{};
    int parent{-1};
    Filter f;
  };
  std::vector<Joint> joints;
  std::vector<Line> lines;
  std::vector<Mixture> mixtures;
  std::vector<double> scratch;
  Vec translation{};
  double last{-1.};
  Mode mode{};

public:
  std::vector<Estimate> output;
  void reset()
  {
    last = -1.;
    output.clear();
  }
  template <typename Point>
  void update(
      const std::vector<Point>& points,
      double now,
      const Settings& cfg,
      double aspect,
      std::span<const Skel::Bone> edges,
      bool world = false)
  {
    using S = Temporal::Status;
    const auto n = points.size();
    if (mode != cfg.mode || last < 0 || now <= last || now - last > .25
        || n != joints.size())
    {
      mode = cfg.mode;
      joints.assign(n, {});
      translation = {};
      last = -1.;
      if (cfg.mode == Mode::Regression)
        lines.resize(n);
      if (cfg.mode == Mode::IMM)
        mixtures.resize(n);
    }
    output.resize(n);
    auto limited = [world](Vec d, double bound)
    {
      const double r = spatial(d, world).norm2();
      Vec result = r > bound * bound ? d * (bound / std::sqrt(r)) : d;
      if (!world)
        result.z = std::clamp(d.z, -.5, .5);
      return result;
    };
    const double sigma = world ? .015 : .008;
    auto position = [&](size_t i)
    {
      const auto& k = points[i];
      return Vec{k.x * aspect, k.y, k.z};
    };
    auto valid
        = [&](size_t i) { return Temporal::usable(points[i], cfg.threshold); };
    const double tau = cfg.halfLife / 0.6931471805599453;
    const bool relative
        = cfg.mode == Mode::Articulated || cfg.mode == Mode::Angular;
    const bool global = relative || cfg.mode == Mode::Subject;
    const auto previous = translation;
    if (global && last >= 0.)
    {
      scratch.resize(n);
      auto median = [&](double Vec::* axis)
      {
        size_t count = 0;
        for (size_t i = 0; i < n; ++i)
          if (valid(i) && joints[i].seen == last)
            scratch[count++] = (position(i) - joints[i].p).*axis;
        if (!count)
          return 0.;
        auto mid = scratch.begin() + count / 2;
        std::nth_element(scratch.begin(), mid, scratch.begin() + count);
        return *mid;
      };
      translation = translation
                    + Vec{median(&Vec::x), median(&Vec::y), median(&Vec::z)};
    }
    // Snapshot a supported neighbour at gap onset, before updating any joint.
    if (relative && last >= 0.)
      for (auto [a, b] : edges)
      {
        if (size_t(a) >= n || size_t(b) >= n || valid(a) == valid(b))
          continue;
        if (valid(b))
          std::swap(a, b);
        auto& j = joints[b];
        const auto& parent = joints[a];
        if (j.seen == last && parent.seen == last && j.parent < 0)
        {
          j.parent = a;
          j.anchor = parent.p;
          j.relative = j.v - parent.v;
        }
      }
    for (size_t i = 0; i < n; ++i)
    {
      auto& j = joints[i];
      auto& e = output[i];
      const double age = now - j.seen;
      const bool returning = last >= 0. && j.seen >= 0. && j.seen != last;
      if (valid(i))
      {
        const auto p = position(i);
        const double c = std::clamp(double(points[i].confidence), .05, 1.),
                     noise = sigma * sigma / (c * c);
        const bool fresh
            = j.seen < 0 || age > .25
              || (returning && age > cfg.horizon + now - last + 1e-9);
        if (fresh)
        {
          j = {};
          j.f = {p, {}, noise, 0., 16.};
          if (cfg.mode == Mode::Regression)
            lines[i].count = 0;
          if (cfg.mode == Mode::IMM)
          {
            auto& mix = mixtures[i];
            mix = {};
            for (auto& m : mix.models)
              m = j.f;
          }
        }
        else if (age > 1e-5)
        {
          switch (cfg.mode)
          {
            case Mode::Kalman:
            case Mode::Articulated:
            case Mode::Angular:
              j.f.advance(age, 1., 2.);
              j.f.correct(p, noise, world);
              j.v = j.f.v;
              break;
            case Mode::AlphaBeta:
            {
              const auto pred = j.f.p + j.v * age;
              j.f.p = pred + (p - pred) * .72;
              j.v = j.v + (p - pred) * (.24 / age);
              break;
            }
            case Mode::IMM:
              mixtures[i].observe(p, age, noise, j.v, world);
              j.v = {};
              for (int k = 0; k < 4; ++k)
                j.v = j.v + mixtures[i].models[k].v * mixtures[i].weight[k];
              break;
            default:
              j.v = (p - j.p) * (1. / age);
              break;
          }
        }
        if (cfg.mode == Mode::Regression)
          j.v = lines[i].add(now, p, c, cfg.history, sigma, world);
        if (returning && !fresh && cfg.recovery > 0
            && (e.status == S::Predicted || e.status == S::Held))
        {
          // Smooth the correction only, not subsequent measurements or velocity.
          j.correction = limited(e.p + j.v * (now - last) - p, .15);
          j.recoverUntil = last + cfg.recovery;
        }
        j.p = p;
        j.seen = now;
        j.origin = translation;
        j.parent = -1;
        if (global && !fresh && last >= 0. && !returning && now - last > 1e-5)
          j.offset = j.v - (translation - previous) * (1. / (now - last));
        e = {p, S::Observed, 1.};
        if (now < j.recoverUntil && cfg.recovery > 0)
          e.p = p
                + j.correction
                      * std::min(1., (j.recoverUntil - now) / cfg.recovery);
        continue;
      }
      if (cfg.horizon <= 0. || j.seen < 0 || age > cfg.horizon + 1e-9)
      {
        e = {};
        continue;
      }
      const double damp = -tau * std::expm1(-age / tau);
      Vec d{};
      switch (cfg.mode)
      {
        case Mode::Hold:
          break;
        case Mode::Subject:
          d = translation - j.origin;
          break;
        case Mode::Damped:
        case Mode::Kalman:
          d = j.v * damp;
          break;
        case Mode::IMM:
          d = mixtures[i].displacement(age, damp);
          break;
        case Mode::Angular:
        case Mode::Articulated:
        {
          d = translation - j.origin + j.offset * damp;
          if (j.parent < 0 || !valid(j.parent))
            break;
          const Vec arm = spatial(j.p - j.anchor, world);
          Vec delta = j.relative * damp;
          if (cfg.mode == Mode::Angular && arm.norm2() > 1e-8)
          {
            // Rodrigues rotation in metric space; in screen space only XY is isotropic.
            auto cross = [](Vec a, Vec b)
            {
              return Vec{
                  a.y * b.z - a.z * b.y,
                  a.z * b.x - a.x * b.z,
                  a.x * b.y - a.y * b.x};
            };
            Vec r = arm, v = j.relative;
            if (!world)
              r.z = v.z = 0.;
            Vec axis = cross(r, v);
            double len = std::sqrt(axis.norm2());
            const double theta
                = std::min(1.57, damp * len / std::max(1e-8, r.norm2()));
            if (len > 1e-9)
              delta = delta * .25
                      + (r * (std::cos(theta) - 1.)
                         + cross(axis, r) * (std::sin(theta) / len))
                            * .75;
          }
          if (!world)
            delta.z = j.relative.z * damp;
          d = position(j.parent) - j.anchor
              + limited(delta, .02 + .9 * std::sqrt(arm.norm2()));
          break;
        }
        default:
          d = j.v * age;
          break;
      }
      e
          = {j.p + limited(d, world ? .5 : .30),
             cfg.mode == Mode::Hold ? S::Held : S::Predicted,
             1. - .9 * age / cfg.horizon};
    }
    last = now;
  }
};

// Persistent per-ID slots, not detector indices. Oldest unused slot is
// recycled when a new subject enters. Never retain a coast as an observation.
class Bank
{
  struct Slot
  {
    int id{};
    double time{-1.};
    Stream screen, world;
  };
  std::array<Slot, 32> slots;
  double last{-1.};
  Settings cfg{};

public:
  void reset()
  {
    last = -1.;
    for (auto& s : slots)
      s.time = -1.;
  }
  void begin(double now, Settings settings)
  {
    if (cfg.mode != settings.mode || cfg.threshold != settings.threshold
        || now <= last || now - last > .25)
      reset();
    cfg = settings;
    last = now;
  }
  const Stream* current(int id) const
  {
    if (last >= 0.)
      for (auto& s : slots)
        if (s.time == last && s.id == id)
          return &s.screen;
    return nullptr;
  }
  template <typename Point>
  void
  add(int id,
      const std::vector<Point>& screen,
      const std::vector<Point>& world,
      double aspect,
      std::span<const Skel::Bone> edges,
      std::vector<float>& out,
      std::vector<float>& status)
  {
    if (last < 0 || cfg.mode == Mode::Off || screen.empty())
      return;
    auto* slot = &slots.front();
    for (auto& s : slots)
    {
      if (s.id == id && s.time >= 0.)
      {
        slot = &s;
        break;
      }
      if (s.time < slot->time)
        slot = &s;
    }
    if (slot->time == last)
      return;
    if (slot->time < 0 || slot->id != id
        || slot->screen.output.size() != screen.size()
        || slot->world.output.size() != world.size())
    {
      slot->screen.reset();
      slot->world.reset();
    }
    slot->id = id;
    slot->time = last;
    for (auto* dst : {&out, &status})
      dst->insert(
          dst->end(), {float(id), float(screen.size()), float(world.size())});
    for (bool metric : {false, true})
    {
      auto& stream = metric ? slot->world : slot->screen;
      const auto& points = metric ? world : screen;
      const double scale = metric ? 1. : aspect;
      stream.update(
          points,
          last,
          cfg,
          scale,
          points.size() == screen.size() ? edges
                                         : std::span<const Skel::Bone>{},
          metric);
      for (size_t i = 0; i < points.size(); ++i)
      {
        const auto& e = stream.output[i];
        const float score = points[i].confidence;
        out.insert(
            out.end(),
            {float(e.p.x / scale),
             float(e.p.y),
             float(e.p.z),
             detail::finiteValue(score) ? score : 0.f});
        status.insert(status.end(), {float(e.status), float(e.support)});
      }
    }
  }
};
}
