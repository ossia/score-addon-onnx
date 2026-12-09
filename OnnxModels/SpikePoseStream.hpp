#pragma once
#include <Onnx/helpers/OnnxContext.hpp>

#include <algorithm>
#include <array>
#include <stdexcept>

namespace OnnxModels
{
// One instance per loaded landmark model (not a session cache). The exporter
// in tools/ fixes both the order and the sizes; reject other graphs at load.
struct SpikePoseStream
{
  static constexpr int side = 256, joints = 16;
  std::array<Ort::Value, 3> in{Ort::Value{nullptr}, Ort::Value{nullptr}, Ort::Value{nullptr}},
      out{Ort::Value{nullptr}, Ort::Value{nullptr}, Ort::Value{nullptr}};
  bool fresh = true;
  int width{}, height{};

  explicit SpikePoseStream(const Onnx::ModelSpec& spec)
  {
    Ort::AllocatorWithDefaultOptions alloc;
    auto tensor = [&](const auto& p, std::string_view name, std::initializer_list<int64_t> shape) {
      if(p.name != name || p.elem_type != Onnx::TensorElemType::Float
         || !std::ranges::equal(p.shape, shape))
        throw std::runtime_error("unexpected SpikePose MAM-v2 port: " + p.name);
      return Ort::Value::CreateTensor<float>(alloc, shape.begin(), shape.size());
    };
    if(spec.inputs.size() != in.size() || spec.outputs.size() != out.size())
      throw std::runtime_error("unexpected SpikePose MAM-v2 port count");
    in[0] = tensor(spec.inputs[0], "image", {1, 3, side, side});
    in[1] = tensor(spec.inputs[1], "memory", {1, joints, 64, 64});
    in[2] = tensor(spec.inputs[2], "motion", {1, joints, 3});
    out[0] = tensor(spec.outputs[0], "points", {1, joints, 3});
    out[1] = tensor(spec.outputs[1], "next_memory", {1, joints, 64, 64});
    out[2] = tensor(spec.outputs[2], "next_motion", {1, joints, 3});
  }

  void step(Onnx::OnnxRunContext& ctx)
  {
    if(fresh)
    {
      std::fill_n(in[1].GetTensorMutableData<float>(), joints * 64 * 64, 0.f);
      std::fill_n(in[2].GetTensorMutableData<float>(), joints * 3, 0.f);
    }
    ctx.infer(ctx.readModelSpec(), in, out);
    std::swap(in[1], out[1]);
    std::swap(in[2], out[2]);
    fresh = false;
  }
};
}
