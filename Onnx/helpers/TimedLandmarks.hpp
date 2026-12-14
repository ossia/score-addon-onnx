#pragma once
#include <Onnx/helpers/OneEuro.hpp>

#include <array>

namespace Onnx::Temporal
{
enum class Method
{
  Off,
  KalmanRTS,
  RobustPolynomial,
  Linear,
  Hermite
};
enum class Status { Missing, Observed, Predicted, Reconstructed, Held };
template<typename Point>
bool usable(const Point& v, double threshold)
{
  return detail::finiteValue(v.x) && detail::finiteValue(v.y)
         && detail::finiteValue(v.z) && detail::finiteValue(v.confidence)
         && v.confidence > 0.f && v.confidence >= threshold;
}
struct Vec
{
  double x{}, y{}, z{};
  Vec operator+(Vec b) const { return {x + b.x, y + b.y, z + b.z}; }
  Vec operator-(Vec b) const { return {x - b.x, y - b.y, z - b.z}; }
  Vec operator*(double s) const { return {x * s, y * s, z * s}; }
  double norm2() const { return x * x + y * y + z * z; }
};
inline constexpr int capacity = 9;
struct Sample
{
  double t;
  Vec p;
  double w;
}; // seconds, centred on target

// Weighted least squares in a local basis. Three measurements only support a
// useful *line*: a parabola through three points gives no noise reduction.
inline Vec
polynomial(std::span<const Sample> a, double sigma, double bandwidth, double ridge = 0.)
{
  int degree = a.size() >= 5 ? 2 : a.size() >= 2 ? 1 : 0;
  Vec c[3]{};
  const double scale = std::max({1e-5, -a.front().t, a.back().t});
  for (int pass = 0; pass < 2; ++pass)
  {
    double m[3][3]{};
    Vec b[3]{};
    for (const auto& s : a)
    {
      const double t = s.t / scale, v[]{1., t, t * t};
      const double u = s.t / bandwidth, u2 = u * u;
      double w = s.w / (1. + u2 * u2);
      if (pass) // one Huber IRLS update, shared weight for XYZ
      {
        const auto residual = s.p - (c[0] + c[1] * t + c[2] * (t * t));
        w *= std::min(1., 2.5 * sigma / std::sqrt(1e-16 + residual.norm2()));
      }
      for (int i = 0; i <= degree; ++i)
      {
        b[i] = b[i] + s.p * (w * v[i]);
        for (int j = 0; j <= degree; ++j)
          m[i][j] += w * v[i] * v[j];
      }
    }
    // Above Amount 1 shrink slope and curvature toward a local constant.
    for(int i=1; i<=degree; ++i) m[i][i] += ridge*m[0][0];
    // SPD normal matrix. For near-coincident times drop unidentifiable
    // higher orders; the lower-order leading block is already eliminated.
    for (int i = 0; i <= degree; ++i)
    {
      if (m[i][i] < 1e-14)
      {
        degree = i - 1;
        break;
      }
      for (int j = i + 1; j <= degree; ++j)
      {
        const double r = m[j][i] / m[i][i];
        for (int k = i + 1; k <= degree; ++k)
          m[j][k] -= r * m[i][k];
        b[j] = b[j] - b[i] * r;
      }
    }
    c[1] = c[2] = {};
    for (int i = degree; i >= 0; --i)
    {
      for (int j = i + 1; j <= degree; ++j)
        b[i] = b[i] - c[j] * m[i][j];
      c[i] = b[i] * (1. / m[i][i]);
    }
  }
  return c[0];
}

// Constant velocity + continuous white acceleration. All three axes share
// one 2x2 covariance. Store only the bounded forward pass, then revise the
// target sample using the RTS gain P_filtered F' inv(P_predicted_next).
inline Vec kalman(std::span<const Sample> a, int target, double sigma)
{
  struct State
  {
    Vec p, v;
    double xx, xv, vv;
  };
  std::array<State, capacity> f, pred;
  const double r = sigma * sigma;
  f[0] = {a[0].p, {}, r / a[0].w, 0., 16.};
  constexpr double q = 2.; // acceleration spectral density, position^2 / s^3
  for (int i = 1; i < int(a.size()); ++i)
  {
    const double dt = a[i].t - a[i - 1].t;
    const auto& s = f[i - 1];
    auto h = pred[i]
        = {s.p + s.v * dt,
           s.v,
           s.xx + 2 * dt * s.xv + dt * dt * s.vv + q * dt * dt * dt / 3,
           s.xv + dt * s.vv + q * dt * dt / 2,
           s.vv + q * dt};
    if(a[i].w == 0.) // unobserved target: predict only, then smooth backwards
    {
      f[i] = h;
      continue;
    }
    const Vec delta = a[i].p - h.p;
    const double noise = r / a[i].w;
    const double inv = 1. / (h.xx + noise), kx = h.xx * inv, kv = h.xv * inv;
    f[i]
        = {h.p + delta * kx,
           h.v + delta * kv,
           kx * noise,
           kv * noise,
           h.vv - kv * h.xv};
  }
  auto smooth = f[a.size() - 1];
  for (int i = int(a.size()) - 2; i >= target; --i)
  {
    const auto& s = f[i];
    const auto& h = pred[i + 1];
    const double dt = a[i + 1].t - a[i].t, det = h.xx * h.vv - h.xv * h.xv;
    const double a0 = s.xx + dt * s.xv, a1 = s.xv + dt * s.vv;
    const Vec dx = smooth.p - h.p, dv = smooth.v - h.v;
    smooth.p = s.p + dx * ((a0 * h.vv - s.xv * h.xv) / det)
               + dv * ((s.xv * h.xx - a0 * h.xv) / det);
    smooth.v = s.v + dx * ((a1 * h.vv - s.vv * h.xv) / det)
               + dv * ((s.vv * h.xx - a1 * h.xv) / det);
  }
  return smooth.p;
}

// Interpolate strictly inside a bracket; bound endpoint slopes to avoid
// amplifying a short, noisy interval into a large overshoot.
inline Vec interpolate(std::span<const Sample> a, int right, bool cubic)
{
  const auto& l = a[right - 1];
  const auto& r = a[right];
  const double dt = r.t - l.t, u = -l.t / dt;
  const auto d = r.p - l.p;
  if(!cubic) return l.p + d * u;
  auto tangent = [&](const Sample& x, const Sample& y) {
    const Vec v = (y.p-x.p)*(dt/(y.t-x.t));
    return v*std::min(1., 2.*std::sqrt(d.norm2()/(v.norm2()+1e-16)));
  };
  auto v0 = right > 1 ? tangent(a[right-2], l) : d;
  auto v1 = right+1 < int(a.size()) ? tangent(r, a[right+1]) : d;
  return l.p+d*(u*u*(3.-2.*u))+v0*(u*(1.-u)*(1.-u))-v1*(u*u*(1.-u));
}

// A frame ring (not a past-output ring). It holds only fresh, associated
// native observations. Storage grows at topology high-water marks; a miss
// does not free the slot, and an old pose never becomes a new measurement.
template <typename Point>
class History
{
  struct Pose
  {
    int id;
    std::vector<Point> screen, world;
  };
  struct Frame
  {
    double t{};
    int used{};
    std::vector<Pose> records;
  };
  std::array<Frame, capacity> ring;
  int start{}, count{}, width{}, height{};
  bool ids{};
  Method mode{};
  Frame& frame(int i) { return ring[(start + i) % capacity]; }

public:
  void reset() { count = start = 0; }
  double
  begin(double seconds, Method m, int w, int h, bool track)
  {
    if (mode != m || width != w || height != h || ids != track)
      reset();
    mode = m;
    width = w;
    height = h;
    ids = track;
    if (m == Method::Off)
    {
      reset();
      return 0.;
    }
    double dt = count ? seconds - frame(count - 1).t : 0.;
    if (dt <= 0. || dt > .25)
      reset();
    if (count == capacity)
    {
      start = (start + 1) % capacity;
      --count;
    }
    auto& f = frame(count++);
    f.t = seconds;
    f.used = 0;
    return std::max(0., dt);
  }
  void
  add(int id,
      const std::vector<Point>& screen,
      const std::vector<Point>& world)
  {
    if (!count || screen.empty())
      return;
    auto& f = frame(count - 1);
    if (f.used == int(f.records.size()))
      f.records.emplace_back();
    auto& p = f.records[f.used++];
    p.id = id;
    p.screen = screen;
    p.world = world;
  }
  // Return actual target timestamp and emit native records, never exceeding
  // the time budget. A target's confidence belongs to that measurement.
  double emit(double lag, double amount, std::vector<float>& out,
              double horizon = 0., double threshold = 0.,
              std::vector<float>* status = nullptr)
  {
    out.clear();
    if(status) status->clear();
    if (!count)
      return -1.;
    const double extra = std::clamp(amount - 1., 0., 4.);
    const double noise_gain = extra > 0. ? std::exp2(extra) : 1.;
    amount = std::clamp(amount, 0., 1.);
    const double latest = frame(count - 1).t;
    int target = 0;
    while (target + 1 < count && latest - frame(target).t > lag + 1e-9)
      ++target;
    auto& tf = frame(target);
    for (int pi = 0; pi < tf.used; ++pi)
    {
      const auto& p = tf.records[pi];
      std::array<const Pose*, capacity> ps{};
      ps[target] = &p;
      auto find = [&](int j) -> const Pose*
      {
        auto& f = frame(j);
        for (int i = 0; i < f.used; ++i)
        {
          auto& k = f.records[i];
          if (k.id == p.id && k.screen.size() == p.screen.size()
              && k.world.size() == p.world.size())
            return &k;
        }
        return nullptr;
      };
      int lo = target, hi = target;
      while (lo > 0 && (ps[lo - 1] = find(lo - 1)))
        --lo;
      while (hi + 1 < count && (ps[hi + 1] = find(hi + 1)))
        ++hi;
      out.insert(
          out.end(),
          {float(p.id), float(p.screen.size()), float(p.world.size())});
      if(status) status->insert(status->end(), {float(p.id), float(p.screen.size()), float(p.world.size())});
      for (bool world : {false, true})
      {
        const auto& points = world ? p.world : p.screen;
        const double noise = world ? .015 : .008;
        const double sigma = noise * (.35 + 1.3 * amount) * noise_gain;
        // More polynomial smoothing: include a wider time neighbourhood,
        // clamp residuals sooner. Both modes retain the .5 reference tuning.
        const double huber = noise * (1.65 - 1.3 * amount);
        const double bandwidth = .015 + .040 * amount;
        for (size_t k = 0; k < points.size(); ++k)
        {
          std::array<Sample, capacity> a;
          int n = 0, at = -1;
          for (int j = lo; j <= hi; ++j)
          {
            const auto& v = (world ? ps[j]->world : ps[j]->screen)[k];
            if(!usable(v, threshold)) continue;
            if (j == target)
              at = n;
            const double c = std::clamp(double(v.confidence), .01, 1.);
            a[n++] = {frame(j).t - tf.t, {v.x, v.y, v.z}, c * c};
          }
          const bool gap = at < 0;
          if(gap)
          {
            at = 0;
            while(at < n && a[at].t < 0.) ++at;
            if(horizon <= 0. || at == 0 || at == n
               || -a[at-1].t > horizon + 1e-9 || a[at].t > horizon + 1e-9)
            {
              out.insert(out.end(), {0.f, 0.f, 0.f, 0.f});
              if(status) status->push_back(float(Status::Missing));
              continue;
            }
            if(mode == Method::KalmanRTS)
            {
              // Room is guaranteed: this pose's target was skipped above.
              for(int j=n; j>at; --j) a[j] = a[j-1];
              a[at] = {};
              ++n;
            }
          }
          auto window = std::span<const Sample>(a.data(), n);
          Vec xyz;
          if(mode == Method::RobustPolynomial)
            xyz = polynomial(window, huber, bandwidth, .25 * extra);
          else if(mode == Method::KalmanRTS)
            xyz = kalman(window, at, sigma);
          else
            xyz = gap ? interpolate(window, at, mode == Method::Hermite) : a[at].p;
          if(status) status->push_back(float(gap ? Status::Reconstructed : Status::Observed));
          out.insert(
              out.end(),
              {float(xyz.x),
               float(xyz.y),
               float(xyz.z),
               detail::finiteValue(points[k].confidence) ? points[k].confidence : 0.f});
        }
      }
    }
    return tf.t;
  }
};
}
