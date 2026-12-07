// Standalone microbenchmark: compile with c++ -O3 -std=c++20 -I. ...
// Optional argv[1]: newline-delimited real frame PTS (seconds). Uses their
// intervals for a known trajectory; these are NOT labels on the camera video.
#include <Onnx/helpers/TimedLandmarks.hpp>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>

using namespace Onnx::Temporal;
struct Point
{
  float x, y, z, confidence;
};
using Clock = std::chrono::steady_clock;
constexpr double pi = 3.141592653589793;
// 1 s still, wrist oscillation with abrupt reversals, narrow tap peaks, rest.
double truth(double t)
{
  const double s = std::fmod(t, 4.);
  if (s < 1. || s >= 3.5)
    return .5;
  if (s < 2.5)
    return .5 + .13 * (2 / pi) * std::asin(std::sin((s - 1.) * 4 * pi));
  const double phase = std::fmod(s - 2.5, .25);
  return .5 + .10 * std::max(0., 1. - std::abs(phase - .125) / .03);
}
double quantile(std::vector<double> x, double p)
{
  if (x.empty())
    return 0.;
  auto i = x.begin() + int((x.size() - 1) * p);
  std::nth_element(x.begin(), i, x.end());
  return *i;
}
int main(int argc, char** argv)
{
  std::vector<double> intervals;
  if (argc > 1)
  {
    std::ifstream f(argv[1]);
    double t, prev;
    if (!(f >> prev))
      return 1;
    while (f >> t)
    {
      if (t <= prev)
        return 1;
      intervals.push_back(t - prev);
      prev = t;
    }
    if (intervals.empty())
      return 1;
  }
  std::puts(
      "fps,budget_ms,method,rmse_at_target_milli,rmse_live_milli,rest_rmse_"
      "milli,tap_peak_abs_milli,actual_age50_ms,p95_us_33j");
  for (int fps : {120, 60, 30, 0})
  {
    if (!fps && intervals.empty())
      continue;
    std::vector<double> times, meas, score, legacy, timed;
    std::mt19937 rng(1907);
    std::normal_distribution<double> noise;
    Onnx::OneEuroFilter f1{float(std::sqrt(5. * .02)), 3.f, 1.f};
    // Convert the existing rest cutoff and speed slope from frame units at
    // 30 Hz. At 30 Hz both alphas and the adaptive cutoff match the legacy.
    Onnx::OneEuroFilter f2{f1.min_cutoff * 30, 3.f, 30.f};
    for (double t = 0.; t < 40.;)
    {
      // Reproducible arrival jitter and periodic drops in the simulated clock.
      const int i = int(times.size());
      const double dt
          = fps ? (1. + .06 * std::sin(i * 1.75) + (i % 89 == 88 ? 1 : 0))
                      / fps
                : intervals[i % intervals.size()];
      t += dt;
      const bool weak = (i % 97 == 33);
      const double c = weak ? .20 : .94;
      const double m = truth(t) + .008 * noise(rng) + (weak ? .10 : 0.);
      times.push_back(t);
      meas.push_back(m);
      score.push_back(c);
      legacy.push_back(Onnx::filterLandmark(f1, m, Onnx::landmarkTrust(c)));
      timed.push_back(Onnx::filterLandmark(f2, m, Onnx::landmarkTrust(c), dt));
    }
    for (double budget : {0., 8.4, 17., 25.})
      for (int alg = 0; alg < 7; ++alg)
      {
        History<Point> h;
        std::vector<float> out;
        std::vector<Point> kp(33);
        double err = 0, live = 0, rest = 0;
        int nr = 0, valid = 0;
        std::vector<double> us, ages, peaks;
        std::vector<double> maxval(160, .5), maxref(160, .5);
        for (size_t i = 0; i < times.size(); ++i)
        {
          const double t = times[i];
          int target = i;
          while (target > 0 && t - times[target - 1] <= budget * .001 + 1e-9)
            --target;
          const double tt = times[target];
          double x = meas[target];
          auto begin = Clock::now();
          if (alg >= 5)
          {
            auto method
                = alg == 5 ? Method::KalmanRTS : Method::RobustPolynomial;
            h.begin(t, method, 960, 540, true, true);
            std::fill(
                kp.begin(),
                kp.end(),
                Point{float(meas[i]), 0.f, 0.f, float(score[i])});
            h.add(0, kp, {});
            auto stamp = h.emit(.001 * budget, .5, out);
            if (std::abs(stamp - tt) > 1e-7 || out.size() != 135)
              return 2;
            x = out[3];
          }
          else if (alg == 1)
            x = legacy[target];
          else if (alg == 2)
            x = timed[target];
          else if ((alg == 3 || alg == 4) && i >= 2)
          {
            const int end = std::min(int(i), std::max(2, target + 1));
            double a[] = {meas[end - 2], meas[end - 1], meas[end]};
            std::sort(a, a + 3);
            x = alg == 3 ? (a[0] + a[1] + a[2]) / 3. : a[1];
          }
          const double cost
              = std::chrono::duration<double, std::micro>(Clock::now() - begin)
                    .count();
          if (t < .25)
            continue;
          us.push_back(cost);
          ages.push_back(1000 * (t - tt));
          err += std::pow(x - truth(tt), 2);
          live += std::pow(x - truth(t), 2);
          ++valid;
          const double s = std::fmod(tt, 4.);
          if (s > .1 && s < .9)
          {
            rest += std::pow(x - .5, 2);
            ++nr;
          }
          if (s > 2.5 && s < 3.5)
          {
            int tap = int(tt / 4) * 4 + int((s - 2.5) / .25);
            maxval[tap] = std::max(maxval[tap], x);
            maxref[tap] = std::max(maxref[tap], truth(tt));
          }
        }
        for (size_t i = 0; i < maxref.size(); ++i)
          if (maxref[i] > .51)
            peaks.push_back(std::abs(maxval[i] - maxref[i]) * 1000);
        std::printf(
            "%d,%.1f,%s,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f\n",
            fps,
            budget,
            std::array{
                "raw",
                "legacy",
                "timed-euro",
                "mean3",
                "median3",
                "RTS",
                "poly"}[alg],
            1000 * std::sqrt(err / valid),
            1000 * std::sqrt(live / valid),
            1000 * std::sqrt(rest / nr),
            quantile(peaks, .5),
            quantile(ages, .5),
            alg >= 5 ? quantile(us, .95) : 0.);
      }
  }
}
