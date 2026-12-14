#pragma once
#include <Onnx/helpers/ImageOps.hpp>
#include <Onnx/helpers/compat/safe_math.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <string_view>
#include <version>

// libc++ can have integral from_chars but no usable floating-point overload
// (FreeBSD and Apple deployment targets before macOS 26).
#if defined(__cpp_lib_to_chars)
#include <charconv>
#else
#include <boost/spirit/home/x3/core/parse.hpp>
#include <boost/spirit/home/x3/numeric/real.hpp>
#include <limits>
#endif

namespace OnnxModels
{
// Appended enum values only: stored as combo indices by some hosts.
enum class PixelInput
{
  Auto,
  RGB_0_1,
  RGB_0_255,
  RGB_Minus1_1,
  RGB_ImageNet,
  BGR_0_1,
  BGR_0_255,
  BGR_Minus1_1,
  BGR_ImageNet,
  RGB_Custom,
  BGR_Custom
};

// Normalization + layout for the fused samplers: out = (channel - mean)*invstd.
struct NormSpec
{
  Onnx::TensorLayout layout{Onnx::TensorLayout::NchwRgb};
  std::array<float, 3> mean{0, 0, 0};
  std::array<float, 3> invstd{1, 1, 1};
  bool operator==(const NormSpec&) const = default;
};

inline NormSpec normMeanStd(
    Onnx::TensorLayout layout, std::array<float, 3> mean, std::array<float, 3> std)
{
  return {layout, mean, {1.f / std[0], 1.f / std[1], 1.f / std[2]}};
}
// out = (px/255)*a + b  <=>  (px - mean)/std  with std = 255/a, mean = -b*std.
inline NormSpec normAB(Onnx::TensorLayout layout, float a, float b)
{
  const float s = 255.f / a;
  return normMeanStd(layout, {-b * s, -b * s, -b * s}, {s, s, s});
}

// Parse the two triples in tensor channel order and in byte units. Reject a
// partial edit as a whole; never send zero divisors or infinities to inference.
inline std::optional<NormSpec> customNorm(
    Onnx::TensorLayout layout, std::string_view text) noexcept
{
  std::array<float, 6> v{};
  for(float& x : v)
  {
    const auto start = text.find_first_not_of(" ");
    if(start == text.npos)
      return {};
    text.remove_prefix(start);
    const auto token = text.substr(0, text.find(' '));
    // Reject nan/inf spellings before conversion, even under -ffast-math.
    if(token.front() == '+' || token.find_first_not_of("0123456789+-.eE") != token.npos)
      return {};
    const char* first = token.data();
    const char* last = first + token.size();
#if defined(__cpp_lib_to_chars)
    const auto [end, err] = std::from_chars(first, last, x);
    if(err != std::errc{} || end != last)
      return {};
#else
    // Parse the bounded view without a temporary string or the host's locale.
    // Accumulate in double before rounding to float, particularly for mean/std.
    namespace x3 = boost::spirit::x3;
    double value{};
    if(!x3::parse(first, last, x3::double_, value) || first != last
       || ossia::safe_isnan(value)
       || std::abs(value) > std::numeric_limits<float>::max())
      return {};
    x = static_cast<float>(value);
    if(value != 0. && x == 0.f)
      return {};
#endif
    if(ossia::safe_isnan(x) || ossia::safe_isinf(x))
      return {};
    text.remove_prefix(token.size());
  }
  if(text.find_first_not_of(" ") != text.npos)
    return {};
  for(int i = 0; i < 3; ++i)
    if(v[i + 3] < 1.e-12f || std::abs(v[i]) > 1.e12f)
      return {};
  return normMeanStd(layout, {v[0], v[1], v[2]}, {v[3], v[4], v[5]});
}

// Resolve once per input frame, outside the per-tile / per-person loops.
// A manual transform overrides normalization, not spatial dimensions or crop.
struct PixelOverride
{
  PixelInput mode{};
  std::optional<NormSpec> spec;

  bool update(PixelInput next, std::string_view custom) noexcept
  {
    using enum PixelInput;
    if(next == mode && next != RGB_Custom && next != BGR_Custom)
      return false;
    const auto prev = spec;
    mode = next;
    using enum Onnx::TensorLayout;
    const bool bgr = next == BGR_0_1 || next == BGR_0_255 || next == BGR_Minus1_1
                     || next == BGR_ImageNet || next == BGR_Custom;
    const auto layout = bgr ? NchwBgr : NchwRgb;
    switch(next)
    {
      case RGB_0_1:
      case BGR_0_1: spec = normAB(layout, 1.f, 0.f); break;
      case RGB_0_255:
      case BGR_0_255: spec = NormSpec{layout}; break;
      case RGB_Minus1_1:
      case BGR_Minus1_1: spec = normAB(layout, 2.f, -1.f); break;
      case RGB_ImageNet:
      case BGR_ImageNet:
        spec = normMeanStd(layout, {123.675f, 116.28f, 103.53f}, {58.395f, 57.12f, 57.375f});
        if(bgr)
        {
          std::swap(spec->mean[0], spec->mean[2]);
          std::swap(spec->invstd[0], spec->invstd[2]);
        }
        break;
      case RGB_Custom:
      case BGR_Custom: spec = customNorm(layout, custom); break;
      default: spec.reset(); break;
    }
    return prev != spec;
  }

  NormSpec apply(NormSpec family) const noexcept
  {
    if(!spec)
      return family;
    auto ns = *spec;
    using enum Onnx::TensorLayout;
    if(Onnx::interleaved(family.layout))
      ns.layout = ns.layout == NchwBgr ? NhwcBgr : NhwcRgb;
    return ns;
  }
};
} // namespace OnnxModels
