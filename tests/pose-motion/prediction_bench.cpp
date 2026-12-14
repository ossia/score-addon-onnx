// Standalone driver. Binary input/output contract: prediction_matrix.py.
#include <Onnx/helpers/LandmarkPrediction.hpp>

#include <chrono>
#include <cstdio>

#include <string_view>
using namespace Onnx;
struct P
{
  float x, y, z, confidence;
};
using Clock = std::chrono::steady_clock;
constexpr const char* names[]
    = {"Off",
       "Hold",
       "Subject",
       "Velocity",
       "Damped",
       "AlphaBeta",
       "Regression",
       "Kalman",
       "Articulated",
       "Angular",
       "IMM",
       "RTS",
       "Polynomial",
       "Linear",
       "Hermite"};
void speed()
{
  puts("method,joints,median_us,p95_us");
  for (int n : {17, 21, 33, 133, 478})
    for (int m = 1; m <= 14; m++)
    {
      std::vector<P> p(n);
      std::vector<float> out, status;
      Prediction::Bank b;
      Temporal::History<P> h;
      std::vector<double> times;
      for (int i = 0; i < 600; i++)
      {
        for (int j = 0; j < n; j++)
          p[j]
              = {float(.4 + .08 * std::sin(i * .1 + j)),
                 .5f,
                 .01f,
                 (j + i) % 11 < 2 ? .1f : .9f};
        double t = i / 120.;
        auto start = Clock::now();
        if (m <= 10)
        {
          out.clear();
          status.clear();
          b.begin(t, {Prediction::Mode(m), .3});
          b.add(3, p, {}, 1.7, Skel::coco17_bones, out, status);
        }
        else
        {
          h.begin(t, Temporal::Method(m - 10), 1920, 1080, true);
          h.add(3, p, {});
          h.emit(.025, .5, out, .1, .3, &status);
        }
        const auto dt
            = std::chrono::duration<double, std::micro>(Clock::now() - start)
                  .count();
        if (i >= 100)
          times.push_back(dt);
        if (out.size() != 3 + 4 * n)
          return;
      }
      std::sort(times.begin(), times.end());
      printf("%s,%d,%.3f,%.3f\n", names[m], n, times[250], times[475]);
    }
}
int main(int argc, char** argv)
{
  if (argc == 1)
  {
    speed();
    return 0;
  }
  // One independent trial per record, all methods see the exact same samples.
  // Delayed rows are aligned to the actual target frame, not the emission time.
  int header[5];
  double args[5];
  while (fread(header, sizeof(int), 5, stdin) == 5)
  {
    auto [frames, n, edges, k, metric] = header;
    if (fread(args, sizeof(double), 5, stdin) != 5)
      return 2;
    auto [aspect, threshold, horizon, lag, recovery] = args;
    std::vector<Skel::Bone> bones(edges);
    std::vector<std::vector<P>> data(frames, std::vector<P>(n));
    std::vector<double> t(frames);
    if (fread(bones.data(), sizeof(Skel::Bone), edges, stdin) != size_t(edges)
        || fread(t.data(), sizeof(double), frames, stdin) != size_t(frames))
      return 3;
    for (auto& p : data)
      if (fread(p.data(), sizeof(P), n, stdin) != size_t(n))
        return 4;
    for (int m = 1; m <= 14; m++)
    {
      std::vector<P> result(frames);
      Prediction::Stream s;
      Temporal::History<P> h;
      std::vector<float> out, status;
      Prediction::Settings cfg{
          Prediction::Mode(m), threshold, horizon, .1, .08, recovery};
      std::vector<P> one(1);
      for (int i = 0; i < frames; ++i)
      {
        if (m <= 10)
        {
          s.update(data[i], t[i], cfg, aspect, bones, metric);
          auto& x = s.output[k];
          result[i]
              = {float(x.p.x / aspect),
                 float(x.p.y),
                 float(x.p.z),
                 float(x.status)};
        }
        else
        {
          one[0] = data[i][k];
          h.begin(t[i], Temporal::Method(m - 10), 1, 1, false);
          if (metric)
            h.add(1, one, one);
          else
            h.add(1, one, {});
          double target = h.emit(lag, .5, out, horizon, threshold, &status);
          auto j = std::lower_bound(t.begin(), t.end(), target) - t.begin();
          int a = metric ? 7 : 3;
          result[j] = {out[a], out[a + 1], out[a + 2], status[metric ? 4 : 3]};
        }
      }
      if (fwrite(result.data(), sizeof(P), frames, stdout) != size_t(frames))
        return 5;
    }
  }
}
