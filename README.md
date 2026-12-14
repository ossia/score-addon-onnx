# Onnx
A new and wonderful [ossia score](https://ossia.io) add-on

## Build dependencies

`OSSIA_USE_SYSTEM_LIBRARIES=ON` uses the installed ONNX Runtime headers and
library, including for the tokenizer extension; it does not download another
runtime or require the official archive's directory layout. If either dependency
is missing, the addon is not built. Without this option, the addon downloads the
platform's prebuilt ONNX Runtime package. Native downloads use SHA256-pinned
NuGet packages; see [onnxruntime.cmake](cmake/onnxruntime.cmake).

The tokenizer submodule uses the **ossia/onnxruntime-extensions** fork, not
Microsoft's upstream repository. If an old checkout reports `not our ref`,
check the submodule URL against `.gitmodules`. In a single checkout, run
`git submodule sync -- 3rdparty/onnxruntime-extensions` followed by
`git submodule update --init --recursive -- 3rdparty/onnxruntime-extensions`.
Linked worktrees can share the parent repository's submodule URL; check the
other worktrees before changing that shared configuration.

`SCORE_ONNX_ENABLE_EXTENSIONS` defaults to `ON` on native builds and preserves the
QwenLLM and FastVLM objects. The extension's `token_api_only` preset requires
Microsoft GSL 4.0.0 and nlohmann JSON 3.11.3. For network-isolated builds, prefetch
their source trees and pass `FETCHCONTENT_SOURCE_DIR_GSL` and
`FETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON` to CMake. The score Flatpak manifest does
this with checksum-pinned archives and shares the single `/app` ONNX Runtime
installation between this addon and sherpa-plugins.

## Live camera pose

Start with the [Pose Detector preset guide](docs/PoseDetector-presets.md) for camera setup, performer and crowd tracking, face and hand control, 3D and outlet routing.

See [live pose diagnosis, presets and replay](tests/pose-motion/README.md) for
ViTPose / CIGPose on the webcam take and the single-performer SpikePose MAM-v2
export and parity checks. No third-party checkpoints are bundled.
