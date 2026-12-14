// Per-pixel image hot paths for the pose core. Compiled at -O3 even in Debug
// builds (CMake target score_onnx_imageops) so the tight bilinear/normalize
// loops aren't crippled by an -Og/-O0 host build.
#include <Onnx/helpers/ImageOps.hpp>
#include <Onnx/helpers/lancir.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace Onnx
{
void resize(const ImageView& src, const MutableImageView& dst)
{
  ONNX_PROF_SCOPE(Resize);
  thread_local avir::CLancIR rs;
  avir::CLancIRParams p;
  p.SrcSSize = src.rowBytes(); // bytes == elements for 8-bit
  p.NewSSize = dst.rowBytes();
  rs.resizeImage(
      src.data, src.w, src.h, dst.data, dst.w, dst.h, dst.channels, &p);
}

void warpAffine(
    const ImageView& src, const MutableImageView& dst, const Affine& a)
{
  const int C = dst.channels;
  const int srow = src.rowBytes(), drow = dst.rowBytes();
  const int sw1 = src.w - 1, sh1 = src.h - 1;
  for(int y = 0; y < dst.h; ++y)
  {
    uint8_t* dp = dst.data + static_cast<size_t>(y) * drow;
    const float bx = a.m1 * y + a.m2, by = a.m4 * y + a.m5;
    for(int x = 0; x < dst.w; ++x, dp += C)
    {
      const float sx = a.m0 * x + bx, sy = a.m3 * x + by;
      const int x0 = static_cast<int>(std::floor(sx));
      const int y0 = static_cast<int>(std::floor(sy));
      const float fx = sx - x0, fy = sy - y0;
      const int x0c = std::clamp(x0, 0, sw1), x1c = std::clamp(x0 + 1, 0, sw1);
      const int y0c = std::clamp(y0, 0, sh1), y1c = std::clamp(y0 + 1, 0, sh1);
      const uint8_t* r0 = src.data + static_cast<size_t>(y0c) * srow;
      const uint8_t* r1 = src.data + static_cast<size_t>(y1c) * srow;
      for(int ch = 0; ch < C; ++ch)
      {
        const float v00 = r0[x0c * src.channels + ch];
        const float v10 = r0[x1c * src.channels + ch];
        const float v01 = r1[x0c * src.channels + ch];
        const float v11 = r1[x1c * src.channels + ch];
        const float top = v00 + (v10 - v00) * fx;
        const float bot = v01 + (v11 - v01) * fx;
        dp[ch] = static_cast<uint8_t>(top + (bot - top) * fy + 0.5f);
      }
    }
  }
}

namespace detail
{
// Bilinear RGB sample (alpha ignored), edge-clamped. schan = src channels.
inline void bilinearRGB(
    const uint8_t* data, int srow, int schan, int sw1, int sh1, float sx,
    float sy, float& R, float& G, float& B)
{
  const int x0 = static_cast<int>(std::floor(sx));
  const int y0 = static_cast<int>(std::floor(sy));
  const float fx = sx - x0, fy = sy - y0;
  const int x0c = std::clamp(x0, 0, sw1), x1c = std::clamp(x0 + 1, 0, sw1);
  const int y0c = std::clamp(y0, 0, sh1), y1c = std::clamp(y0 + 1, 0, sh1);
  const uint8_t* r0 = data + static_cast<size_t>(y0c) * srow;
  const uint8_t* r1 = data + static_cast<size_t>(y1c) * srow;
  const auto lerp = [&](int ch) {
    const float v00 = r0[x0c * schan + ch], v10 = r0[x1c * schan + ch];
    const float v01 = r1[x0c * schan + ch], v11 = r1[x1c * schan + ch];
    const float top = v00 + (v10 - v00) * fx, bot = v01 + (v11 - v01) * fx;
    return top + (bot - top) * fy;
  };
  R = lerp(0);
  G = lerp(1);
  B = lerp(2);
}

// out = (channel - mean[c]) * invstd[c], scattered per layout. idx = y*mw+x.
template <TensorLayout L>
inline void writeNorm(
    float* out, int plane, int idx, float R, float G, float B,
    const float m[3], const float is[3])
{
  if constexpr(L == TensorLayout::NchwRgb)
  {
    out[idx] = (R - m[0]) * is[0];
    out[plane + idx] = (G - m[1]) * is[1];
    out[2 * plane + idx] = (B - m[2]) * is[2];
  }
  else if constexpr(L == TensorLayout::NchwBgr)
  {
    out[idx] = (B - m[0]) * is[0];
    out[plane + idx] = (G - m[1]) * is[1];
    out[2 * plane + idx] = (R - m[2]) * is[2];
  }
  else if constexpr(L == TensorLayout::NchwGray)
  {
    // ITU-R 601 luma; a single normalized plane (mean/invstd index 0).
    const float Y = 0.299f * R + 0.587f * G + 0.114f * B;
    out[idx] = (Y - m[0]) * is[0];
  }
  else // interleaved RGB or BGR
  {
    float* d = out + 3 * idx;
    constexpr bool bgr = L == TensorLayout::NhwcBgr;
    d[0] = ((bgr ? B : R) - m[0]) * is[0];
    d[1] = (G - m[1]) * is[1];
    d[2] = ((bgr ? R : B) - m[2]) * is[2];
  }
}

// Bilinear RGB sample with a CONSTANT border: each of the 4 taps that falls
// outside the image reads `border` instead of the clamped edge pixel, as
// cv2.warpAffine(..., BORDER_CONSTANT) does: a sample within one pixel of the
// frame edge blends the edge pixel with the border colour, one further out is
// pure border. The first test is written so that a NaN coordinate also lands
// on the border rather than in the int cast below (UB).
inline void bilinearRGBBorder(
    const uint8_t* data, int srow, int schan, int w, int h, float sx, float sy,
    const float border[3], float& R, float& G, float& B)
{
  if(!(sx > -1.f && sx < static_cast<float>(w) && sy > -1.f
       && sy < static_cast<float>(h)))
  {
    R = border[0];
    G = border[1];
    B = border[2];
    return;
  }
  const int x0 = static_cast<int>(std::floor(sx));
  const int y0 = static_cast<int>(std::floor(sy));
  const float fx = sx - x0, fy = sy - y0;
  const bool x0in = x0 >= 0, x1in = x0 + 1 < w; // x0 < w, x0+1 >= 0 hold here
  const bool y0in = y0 >= 0, y1in = y0 + 1 < h;
  const uint8_t* r0 = y0in ? data + static_cast<size_t>(y0) * srow : nullptr;
  const uint8_t* r1 = y1in ? data + static_cast<size_t>(y0 + 1) * srow : nullptr;
  const auto lerp = [&](int ch) {
    const float b = border[ch];
    const float v00 = (r0 && x0in) ? r0[x0 * schan + ch] : b;
    const float v10 = (r0 && x1in) ? r0[(x0 + 1) * schan + ch] : b;
    const float v01 = (r1 && x0in) ? r1[x0 * schan + ch] : b;
    const float v11 = (r1 && x1in) ? r1[(x0 + 1) * schan + ch] : b;
    const float top = v00 + (v10 - v00) * fx, bot = v01 + (v11 - v01) * fx;
    return top + (bot - top) * fy;
  };
  R = lerp(0);
  G = lerp(1);
  B = lerp(2);
}

template <TensorLayout L>
void sampleAffineImpl(
    const ImageView& src, const Affine& a, int mw, int mh, const float m[3],
    const float is[3], float* out, const uint8_t* border_rgb)
{
  const int schan = src.channels, srow = src.rowBytes();
  const int sw1 = src.w - 1, sh1 = src.h - 1, plane = mw * mh;
  if(!border_rgb)
  {
    // Edge-clamped.
    for(int y = 0; y < mh; ++y)
    {
      const float bx = a.m1 * y + a.m2, by = a.m4 * y + a.m5;
      int idx = y * mw;
      for(int x = 0; x < mw; ++x, ++idx)
      {
        float R, G, B;
        bilinearRGB(
            src.data, srow, schan, sw1, sh1, a.m0 * x + bx, a.m3 * x + by, R, G,
            B);
        writeNorm<L>(out, plane, idx, R, G, B, m, is);
      }
    }
    return;
  }

  // Constant border. A sample whose 4 taps are all inside ([0,w-1]x[0,h-1];
  // a tap exactly on w-1 has weight 0 on its right neighbour) is identical in
  // both modes, so it takes the cheap clamped sampler. Per row, the sample
  // positions are an affine function of x and the inside set is convex: if
  // both row ends are inside, the whole row is (float evaluation of m0*x+bx is
  // monotone in x, so no interior sample can round out of the interval). Only
  // rows that actually straddle the frame edge pay the per-pixel test.
  const float border[3]
      = {static_cast<float>(border_rgb[0]), static_cast<float>(border_rgb[1]),
         static_cast<float>(border_rgb[2])};
  const float fw1 = static_cast<float>(sw1), fh1 = static_cast<float>(sh1);
  const auto inside = [&](float sx, float sy) {
    return sx >= 0.f && sx <= fw1 && sy >= 0.f && sy <= fh1;
  };
  for(int y = 0; y < mh; ++y)
  {
    const float bx = a.m1 * y + a.m2, by = a.m4 * y + a.m5;
    const float xl = static_cast<float>(mw - 1);
    const bool row_inside
        = inside(bx, by) && inside(a.m0 * xl + bx, a.m3 * xl + by);
    int idx = y * mw;
    if(row_inside)
    {
      for(int x = 0; x < mw; ++x, ++idx)
      {
        float R, G, B;
        bilinearRGB(
            src.data, srow, schan, sw1, sh1, a.m0 * x + bx, a.m3 * x + by, R, G,
            B);
        writeNorm<L>(out, plane, idx, R, G, B, m, is);
      }
    }
    else
    {
      for(int x = 0; x < mw; ++x, ++idx)
      {
        const float sx = a.m0 * x + bx, sy = a.m3 * x + by;
        float R, G, B;
        if(inside(sx, sy))
          bilinearRGB(src.data, srow, schan, sw1, sh1, sx, sy, R, G, B);
        else
          bilinearRGBBorder(
              src.data, srow, schan, src.w, src.h, sx, sy, border, R, G, B);
        writeNorm<L>(out, plane, idx, R, G, B, m, is);
      }
    }
  }
}

template <TensorLayout L>
LetterboxInfo letterboxImpl(
    const ImageView& src, int mw, int mh, bool center, uint8_t pad,
    const float m[3], const float is[3], float* out)
{
  LetterboxInfo lb;
  lb.scale = std::min(
      static_cast<float>(mw) / src.w, static_cast<float>(mh) / src.h);
  const int nw = std::max(1, static_cast<int>(std::lround(src.w * lb.scale)));
  const int nh = std::max(1, static_cast<int>(std::lround(src.h * lb.scale)));
  lb.pad_x = center ? (mw - nw) / 2 : 0;
  lb.pad_y = center ? (mh - nh) / 2 : 0;

  const int schan = src.channels, srow = src.rowBytes();
  const int sw1 = src.w - 1, sh1 = src.h - 1, plane = mw * mh;
  const float inv = 1.0f / lb.scale;
  const float padf = static_cast<float>(pad);
  for(int y = 0; y < mh; ++y)
  {
    const bool yin = (y >= lb.pad_y && y < lb.pad_y + nh);
    const float sy = (y - lb.pad_y) * inv;
    int idx = y * mw;
    for(int x = 0; x < mw; ++x, ++idx)
    {
      float R, G, B;
      if(yin && x >= lb.pad_x && x < lb.pad_x + nw)
        bilinearRGB(
            src.data, srow, schan, sw1, sh1, (x - lb.pad_x) * inv, sy, R, G, B);
      else
        R = G = B = padf;
      writeNorm<L>(out, plane, idx, R, G, B, m, is);
    }
  }
  return lb;
}
} // namespace detail

void sampleAffineToTensor(
    TensorLayout L, const ImageView& src, const Affine& a, int mw, int mh,
    const float mean[3], const float invstd[3], float* out,
    prof::Bucket prof_bucket, const uint8_t* border_rgb)
{
  ONNX_PROF_SCOPE_VAR(prof_bucket);
  const uint8_t* b = border_rgb;
  switch(L)
  {
    case TensorLayout::NchwRgb:
      detail::sampleAffineImpl<TensorLayout::NchwRgb>(src, a, mw, mh, mean, invstd, out, b);
      break;
    case TensorLayout::NchwBgr:
      detail::sampleAffineImpl<TensorLayout::NchwBgr>(src, a, mw, mh, mean, invstd, out, b);
      break;
    case TensorLayout::NhwcRgb:
      detail::sampleAffineImpl<TensorLayout::NhwcRgb>(src, a, mw, mh, mean, invstd, out, b);
      break;
    case TensorLayout::NhwcBgr:
      detail::sampleAffineImpl<TensorLayout::NhwcBgr>(src, a, mw, mh, mean, invstd, out, b);
      break;
    case TensorLayout::NchwGray:
      detail::sampleAffineImpl<TensorLayout::NchwGray>(src, a, mw, mh, mean, invstd, out, b);
      break;
  }
}

LetterboxInfo letterboxToTensor(
    TensorLayout L, const ImageView& src, int mw, int mh, bool center,
    uint8_t pad, const float mean[3], const float invstd[3], float* out)
{
  ONNX_PROF_SCOPE(WarpDet);
  switch(L)
  {
    case TensorLayout::NchwRgb:
      return detail::letterboxImpl<TensorLayout::NchwRgb>(src, mw, mh, center, pad, mean, invstd, out);
    case TensorLayout::NchwBgr:
      return detail::letterboxImpl<TensorLayout::NchwBgr>(src, mw, mh, center, pad, mean, invstd, out);
    case TensorLayout::NhwcRgb:
      return detail::letterboxImpl<TensorLayout::NhwcRgb>(src, mw, mh, center, pad, mean, invstd, out);
    case TensorLayout::NhwcBgr:
      return detail::letterboxImpl<TensorLayout::NhwcBgr>(src, mw, mh, center, pad, mean, invstd, out);
    case TensorLayout::NchwGray:
      return detail::letterboxImpl<TensorLayout::NchwGray>(src, mw, mh, center, pad, mean, invstd, out);
  }
  return {};
}

LetterboxInfo letterbox(
    const ImageView& src, const MutableImageView& dst, uint8_t pad, bool center)
{
  const int C = dst.channels, drow = dst.rowBytes();
  LetterboxInfo lb;
  lb.scale = std::min(
      static_cast<float>(dst.w) / src.w, static_cast<float>(dst.h) / src.h);
  const int nw = std::max(1, static_cast<int>(std::lround(src.w * lb.scale)));
  const int nh = std::max(1, static_cast<int>(std::lround(src.h * lb.scale)));
  lb.pad_x = center ? (dst.w - nw) / 2 : 0;
  lb.pad_y = center ? (dst.h - nh) / 2 : 0;

  for(int y = 0; y < dst.h; ++y)
  {
    uint8_t* row = dst.data + static_cast<size_t>(y) * drow;
    std::fill(row, row + dst.w * C, pad);
  }
  MutableImageView inner{
      dst.data + static_cast<size_t>(lb.pad_y) * drow + lb.pad_x * C, nw, nh, C,
      drow};
  const float inv = 1.0f / lb.scale;
  warpAffine(src, inner, Affine{inv, 0.f, 0.f, 0.f, inv, 0.f});
  return lb;
}
} // namespace Onnx
