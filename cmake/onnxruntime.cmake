if(OSSIA_USE_SYSTEM_LIBRARIES)
  find_library(ONNXRUNTIME_LIBRARY onnxruntime)
  find_path(ONNXRUNTIME_INCLUDE_DIR
    onnxruntime_cxx_api.h
    PATH_SUFFIXES
      onnxruntime
  )

  if(NOT ONNXRUNTIME_LIBRARY)
    message("ONNXRUNTIME_LIBRARY not found")
    return()
  endif()
  if(NOT ONNXRUNTIME_INCLUDE_DIR)
    message("ONNXRUNTIME_INCLUDE_DIR not found")
    return()
  endif()

  add_library(onnxruntime INTERFACE)
  add_library(onnxruntime::onnxruntime ALIAS onnxruntime)

  # Even in the distro case we still dlopen
  # as for instance some distors like debian don't export all the symbols
  # so at least we can fail gracefully
  target_compile_definitions(onnxruntime INTERFACE ORT_API_MANUAL_INIT=1)

  target_link_libraries(onnxruntime
    INTERFACE
       "${ONNXRUNTIME_LIBRARY}"
  )
  target_include_directories(onnxruntime
    INTERFACE
      "${ONNXRUNTIME_INCLUDE_DIR}"
  )
  return()
endif()

# Not found through package manager, let's look it up manually
if(FETCHCONTENT_FULLY_DISCONNECTED)
  return()
endif()

# One onnxruntime release on every platform, wasm included. Keep it in sync with
# SHERPA_ONNXRUNTIME_VERSION in sat-mtl/sherpa-plugins (cmake/sherpa-onnx.cmake):
# its prebuilt libsherpa-onnx-c-api binds to the onnxruntime this file fetches.
set(ONNXRUNTIME_VERSION "1.32.0")

# Which ossia/sdk asset this build takes: onnxruntime-<version>-<tag>.tar.xz with
# <tag> one of wasm, macos-arm64, macos-x86_64, linux-x86_64, linux-aarch64,
# windows-x86_64, windows-arm64. A universal macOS build takes both macOS assets
# and lipos them.
set(_ort_universal 0)
if(EMSCRIPTEN)
  set(_ort_tag "wasm")
elseif(APPLE)
  set(_ort_archs "${CMAKE_OSX_ARCHITECTURES}")
  if(NOT _ort_archs)
    set(_ort_archs "${CMAKE_SYSTEM_PROCESSOR}")
  endif()
  if(_ort_archs MATCHES "arm64|aarch64" AND _ort_archs MATCHES "x86_64")
    set(_ort_universal 1)
    set(_ort_tag "macos-arm64")
  elseif(_ort_archs MATCHES "x86_64")
    set(_ort_tag "macos-x86_64")
  else()
    set(_ort_tag "macos-arm64")
  endif()
else()
  # MSVC-style compilers (clang-cl, cl) report the target in
  # CMAKE_<LANG>_COMPILER_ARCHITECTURE_ID; CMAKE_SYSTEM_PROCESSOR is the host's
  # unless a toolchain file says otherwise.
  set(_ort_cpu "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}")
  if(NOT _ort_cpu)
    set(_ort_cpu "${CMAKE_SYSTEM_PROCESSOR}")
  endif()
  if(_ort_cpu MATCHES "^([Aa][Rr][Mm]64|aarch64)")
    set(_ort_arch "arm64")
  else()
    set(_ort_arch "x86_64")
  endif()
  if(WIN32)
    set(_ort_tag "windows-${_ort_arch}")
  elseif(_ort_arch STREQUAL "arm64")
    set(_ort_tag "linux-aarch64")
  else()
    set(_ort_tag "linux-x86_64")
  endif()
endif()

# CUDA / TensorRT. ossia/sdk publishes CPU runtimes only (plus CoreML/XNNPACK
# on Apple and XNNPACK on Linux aarch64). The score build on Windows and Linux
# x86_64 takes Microsoft's GPU NuGet package instead, as it always has: its
# libonnxruntime_providers_cuda / _tensorrt are what LivePose's CUDA path
# (scripts/bundle-cuda-*.sh there) completes with the CUDA runtime. Standalone /
# portability builds (pd/max/python/dump/...) have no CUDA toolkit and only need
# the C++ API to compile and run for introspection, so they take the SDK's CPU
# runtime. AVND_ADDON_SCORE is set by Avendish's AvendishAddon.cmake (1 when
# building in/against ossia score, 0 standalone).
#
# A CUDA/TensorRT build of onnxruntime published by ossia/sdk may replace the
# NuGet packages here; until then, turn this OFF to ship the CPU runtime in a
# score build.
set(_ort_gpu_default OFF)
if(AVND_ADDON_SCORE AND _ort_tag MATCHES "^(linux|windows)-x86_64$")
  set(_ort_gpu_default ON)
endif()
option(SCORE_ONNX_NUGET_GPU
  "Take Microsoft's CUDA/TensorRT NuGet onnxruntime (Windows/Linux x86_64) instead of the ossia/sdk CPU runtime"
  ${_ort_gpu_default})
set(_ort_gpu ${SCORE_ONNX_NUGET_GPU})
if(_ort_gpu AND NOT _ort_tag MATCHES "^(linux|windows)-x86_64$")
  message(FATAL_ERROR
    "SCORE_ONNX_NUGET_GPU: Microsoft publishes GPU onnxruntime packages for "
    "Windows and Linux x86_64 only, not ${_ort_tag}")
endif()

if(NOT _ort_gpu)
  # ossia/sdk builds or repackages onnxruntime per platform
  # (common/build-onnxruntime.sh there, the `extra` stage) and publishes one
  # archive per platform, laid out as:
  #   include/              session headers + coreml / xnnpack provider factories
  #   lib/                  macOS : libonnxruntime.<ver>.dylib, + .1.dylib and
  #                                 .dylib symlinks; install name
  #                                 @rpath/libonnxruntime.1.dylib
  #                         Linux : libonnxruntime.so.<ver>, + .so.1 and .so
  #                                 symlinks; SONAME libonnxruntime.so.1
  #                         Windows: onnxruntime.dll + onnxruntime.lib
  #                         wasm  : libonnxruntime.a (static)
  #   LICENSE, ThirdPartyNotices.txt
  # The binaries carry the same identity as Microsoft's (SONAME, install name,
  # OrtGetApiBase@VERS_<ver>), so libraries built against one bind to the other.
  #
  # Why not Microsoft's packages:
  # - macOS: they are built for macOS 14.0 and refuse to load on the 12.0 score
  #   declares, and osx-x64 is gone since 1.24. The SDK builds both arches from
  #   source (github.com/ossia/onnxruntime) for score's deployment target.
  # - wasm: Microsoft publishes no wasm asset that another emcc link can consume
  #   (the npm onnxruntime-web payload is a finished MODULARIZE=1 module). The
  #   supported way is onnxruntime's own --build_wasm_static_lib, which bundles
  #   every dependency (protobuf-lite, onnx, re2, mlas, ...) into one
  #   libonnxruntime.a (https://onnxruntime.ai/docs/build/web.html). The SDK runs
  #   it with the emscripten the rest of the wasm build uses, with
  #   -fwasm-exceptions/JSPI and threads; the hand-published csukuangfj assets
  #   used before were legacy-EH, so they left __resumeException undefined against
  #   score's link, and threads varied release to release (the guard below still
  #   checks for them).
  # - Everywhere else: one source and one version for every platform.
  #
  # Every plugin that needs onnxruntime for wasm fetches this same archive under
  # the same FetchContent name, so whichever is configured first provides it for
  # the rest and they have to agree on the version.
  #
  # Local testing: -DFETCHCONTENT_SOURCE_DIR_ONNXRUNTIME=<extracted archive>
  # (and FETCHCONTENT_SOURCE_DIR_ONNXRUNTIME_X86_64 for the second half of a
  # universal macOS build) skips the download.
  # TODO: set to the first ossia/sdk release carrying the 1.32.0 assets (ossia/sdk#62).
  set(OSSIA_SDK_RELEASE "sdk46" CACHE STRING
    "ossia/sdk release carrying onnxruntime-<version>-<platform>.tar.xz")
  set(ONNXRUNTIME_SDK_BASE_URL "" CACHE STRING
    "Where to download onnxruntime-<version>-<platform>.tar.xz from (empty: the OSSIA_SDK_RELEASE release of ossia/sdk)")
  set(ONNXRUNTIME_SDK_HASH "" CACHE STRING
    "SHA256 of this platform's onnxruntime-<version>-<platform>.tar.xz (empty: the one pinned in cmake/onnxruntime.cmake)")

  # SHA256 of each asset of OSSIA_SDK_RELEASE, checked when set.
  # TODO: fill in once the release exists; until then the download is not verified.
  set(_ort_sha256_wasm "")
  set(_ort_sha256_macos-arm64 "")
  set(_ort_sha256_macos-x86_64 "")
  set(_ort_sha256_linux-x86_64 "")
  set(_ort_sha256_linux-aarch64 "")
  set(_ort_sha256_windows-x86_64 "")
  set(_ort_sha256_windows-arm64 "")

  if(ONNXRUNTIME_SDK_BASE_URL)
    set(_ort_base_url "${ONNXRUNTIME_SDK_BASE_URL}")
  else()
    set(_ort_base_url "https://github.com/ossia/sdk/releases/download/${OSSIA_SDK_RELEASE}")
  endif()

  include(FetchContent)
  # name tag hash
  function(_ort_fetch_sdk _name _tag _hash)
    if(NOT _hash)
      set(_hash "${_ort_sha256_${_tag}}")
    endif()
    set(_url "${_ort_base_url}/onnxruntime-${ONNXRUNTIME_VERSION}-${_tag}.tar.xz")
    set(_url_hash "")
    if(_hash)
      set(_url_hash URL_HASH "SHA256=${_hash}")
    else()
      string(TOUPPER "${_name}" _uname)
      if(NOT FETCHCONTENT_SOURCE_DIR_${_uname})
        message(STATUS "onnxruntime: no SHA256 pinned for ${_url}; not verified")
      endif()
    endif()
    FetchContent_Declare(${_name} URL "${_url}" ${_url_hash})
    FetchContent_MakeAvailable(${_name})
    set(${_name}_URL "${_url}" PARENT_SCOPE)
    set(${_name}_SOURCE_DIR "${${_name}_SOURCE_DIR}" PARENT_SCOPE)
  endfunction()

  _ort_fetch_sdk(onnxruntime "${_ort_tag}" "${ONNXRUNTIME_SDK_HASH}")
  set(ONNXRUNTIME_URL "${onnxruntime_URL}")

  # Fail here, not at link or load time, if the archive is not the one we asked
  # for: wrong platform, wrong version, or another layout.
  if(EMSCRIPTEN)
    set(_ort_expect "lib/libonnxruntime.a")
  elseif(APPLE)
    set(_ort_expect "lib/libonnxruntime.${ONNXRUNTIME_VERSION}.dylib")
  elseif(WIN32)
    set(_ort_expect "lib/onnxruntime.dll;lib/onnxruntime.lib")
  else()
    set(_ort_expect "lib/libonnxruntime.so.${ONNXRUNTIME_VERSION}")
  endif()
  list(APPEND _ort_expect "include/onnxruntime_c_api.h" "include/onnxruntime_cxx_api.h")
  foreach(_f IN LISTS _ort_expect)
    if(NOT EXISTS "${onnxruntime_SOURCE_DIR}/${_f}")
      message(FATAL_ERROR "onnxruntime: ${onnxruntime_SOURCE_DIR} (${ONNXRUNTIME_URL}) has no ${_f}")
    endif()
  endforeach()
  file(STRINGS "${onnxruntime_SOURCE_DIR}/include/onnxruntime_c_api.h" _ort_api
       REGEX "^#define[ \t]+ORT_API_VERSION[ \t]+[0-9]+")
  string(REGEX REPLACE ".*ORT_API_VERSION[ \t]+([0-9]+).*" "\\1" _ort_api "${_ort_api}")
  string(REGEX REPLACE "^[0-9]+\\.([0-9]+).*" "\\1" _ort_minor "${ONNXRUNTIME_VERSION}")
  if(NOT _ort_api STREQUAL _ort_minor)
    message(FATAL_ERROR
      "onnxruntime: ${onnxruntime_SOURCE_DIR} has ORT_API_VERSION ${_ort_api}, "
      "${ONNXRUNTIME_VERSION} has ${_ort_minor}")
  endif()

  if(_ort_universal)
    # arm64 + x86_64: one fat dylib under the arm64 archive's name; its symlinks
    # and headers serve as they are. Redone only when the arm64 half was
    # (re-)extracted, i.e. when it is thin.
    _ort_fetch_sdk(onnxruntime_x86_64 "macos-x86_64" "")
    set(_ort_real "${onnxruntime_SOURCE_DIR}/lib/libonnxruntime.${ONNXRUNTIME_VERSION}.dylib")
    set(_ort_x64 "${onnxruntime_x86_64_SOURCE_DIR}/lib/libonnxruntime.${ONNXRUNTIME_VERSION}.dylib")
    if(NOT EXISTS "${_ort_x64}")
      message(FATAL_ERROR "onnxruntime: ${onnxruntime_x86_64_SOURCE_DIR} has no lib/libonnxruntime.${ONNXRUNTIME_VERSION}.dylib")
    endif()
    execute_process(COMMAND lipo -archs "${_ort_real}"
      OUTPUT_VARIABLE _ort_have OUTPUT_STRIP_TRAILING_WHITESPACE
      COMMAND_ERROR_IS_FATAL ANY)
    if(NOT _ort_have MATCHES "x86_64")
      execute_process(
        COMMAND lipo -create "${_ort_real}" "${_ort_x64}" -output "${_ort_real}.fat"
        COMMAND_ERROR_IS_FATAL ANY)
      file(RENAME "${_ort_real}.fat" "${_ort_real}")
    endif()
  endif()

  # The NuGet-era layout carried VERSION_NUMBER at the root, and
  # sat-mtl/sherpa-plugins reads it to check that its prebuilt matches.
  if(NOT EXISTS "${onnxruntime_SOURCE_DIR}/VERSION_NUMBER")
    file(WRITE "${onnxruntime_SOURCE_DIR}/VERSION_NUMBER" "${ONNXRUNTIME_VERSION}\n")
  endif()
else()
  # Microsoft's GPU packages (CUDA + TensorRT execution providers).
  # github.com/microsoft/onnxruntime's release assets are gone; the NuGet
  # packages carry the same binaries and headers.
  if(WIN32)
    set(_ort_rid "win-x64")
    set(_ort_nuget_package "Microsoft.ML.OnnxRuntime.Gpu.Windows")
    set(_ort_nuget_hash "485c1af4e5719d7336c2f1cdf6d3342a3fcec88d3bad9621e33a283fff77c4c7")
  else()
    set(_ort_rid "linux-x64")
    set(_ort_nuget_package "Microsoft.ML.OnnxRuntime.Gpu.Linux")
    set(_ort_nuget_hash "3d01949bc846d41961b37988d1e63d782a6effcb93b650a6e0577fef982d38b5")
  endif()

  string(TOLOWER "${_ort_nuget_package}" _ort_nuget_id)
  set(ONNXRUNTIME_URL "https://api.nuget.org/v3-flatcontainer/${_ort_nuget_id}/${ONNXRUNTIME_VERSION}/${_ort_nuget_id}.${ONNXRUNTIME_VERSION}.nupkg")

  include(FetchContent)
  FetchContent_Declare(onnxruntime
    URL "${ONNXRUNTIME_URL}"
    URL_HASH SHA256=${_ort_nuget_hash}
    DOWNLOAD_NAME "${_ort_nuget_id}.${ONNXRUNTIME_VERSION}.zip"
  )
  FetchContent_MakeAvailable(onnxruntime)

  # Lay the package out as the ossia/sdk archives: include/, lib/, VERSION_NUMBER.
  set(_ort_native "${onnxruntime_SOURCE_DIR}/runtimes/${_ort_rid}/native")
  set(_ort_lib "${onnxruntime_SOURCE_DIR}/lib")
  if(NOT EXISTS "${onnxruntime_SOURCE_DIR}/VERSION_NUMBER")
    if(EXISTS "${onnxruntime_SOURCE_DIR}/buildTransitive/native/include/onnxruntime_c_api.h")
      set(_ort_headers "${onnxruntime_SOURCE_DIR}/buildTransitive/native/include")
    else()
      set(_ort_headers "${onnxruntime_SOURCE_DIR}/build/native/include")
    endif()
    if(NOT EXISTS "${_ort_native}" OR NOT EXISTS "${_ort_headers}/onnxruntime_c_api.h")
      message(FATAL_ERROR "${_ort_nuget_package} ${ONNXRUNTIME_VERSION} has no ${_ort_rid} runtime")
    endif()

    file(REMOVE_RECURSE "${onnxruntime_SOURCE_DIR}/include" "${_ort_lib}")
    file(COPY "${_ort_headers}/" DESTINATION "${onnxruntime_SOURCE_DIR}/include")
    file(MAKE_DIRECTORY "${_ort_lib}")

    file(GLOB _ort_natives "${_ort_native}/*")
    if(NOT WIN32)
      set(_ort_real "libonnxruntime.so.${ONNXRUNTIME_VERSION}")
      list(REMOVE_ITEM _ort_natives "${_ort_native}/libonnxruntime.so")
      file(COPY_FILE "${_ort_native}/libonnxruntime.so" "${_ort_lib}/${_ort_real}")
      file(CREATE_LINK "${_ort_real}" "${_ort_lib}/libonnxruntime.so.1" SYMBOLIC)
      file(CREATE_LINK "libonnxruntime.so.1" "${_ort_lib}/libonnxruntime.so" SYMBOLIC)
    endif()
    if(_ort_natives)
      file(COPY ${_ort_natives} DESTINATION "${_ort_lib}")
    endif()
    if(NOT WIN32)
      file(GLOB _ort_libs LIST_DIRECTORIES false "${_ort_lib}/*")
      foreach(_f IN LISTS _ort_libs)
        if(NOT IS_SYMLINK "${_f}")
          file(CHMOD "${_f}" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE
               GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
        endif()
      endforeach()
    endif()

    file(WRITE "${onnxruntime_SOURCE_DIR}/VERSION_NUMBER" "${ONNXRUNTIME_VERSION}\n")
  endif()
endif()

# Find the .so & header files and put them in CMake variables
# NO_CMAKE_FIND_ROOT_PATH: a cross-compiling toolchain (emscripten) sets
# CMAKE_FIND_ROOT_PATH_MODE_LIBRARY/INCLUDE to ONLY, which would re-root these
# explicit paths into the target sysroot and never find the package we just
# downloaded. It is a no-op on a native build, where no root path is set.
find_library(onnxruntime_LIBRARY
    NAMES onnxruntime
    PATHS "${onnxruntime_SOURCE_DIR}/lib"
    NO_DEFAULT_PATH
    NO_CMAKE_FIND_ROOT_PATH
)

if(NOT onnxruntime_LIBRARY)
  if(OSSIA_SDK AND LINUX)
    set(onnxruntime_LIBRARY "${onnxruntime_SOURCE_DIR}/lib/libonnxruntime.so")
  else()
    message(FATAL_ERROR "Could not find onnxruntime library")
  endif()
endif()

# score's wasm binary is linked with -pthread, which implies --shared-memory, and
# wasm-ld refuses shared memory as soon as ONE input object lacks the `atomics`
# target feature. The hand-published archives used before shipped both threaded
# and non-threaded (see the wasm note above); ossia/sdk's are threaded, but a
# FETCHCONTENT_SOURCE_DIR_ONNXRUNTIME or ONNXRUNTIME_SDK_BASE_URL can point at
# anything. A non-threaded one only surfaces at the very end of the build, as a link error in the final
# executable -- an hour in, with nothing to show for it. Detect it here instead
# and disable the addon: the browser build loses the onnx objects, everything
# else still links.
#
# An archive of wasm objects says so directly: each entry of a `target_features`
# section is a length-prefixed name whose length byte (0x07 for "atomics") is
# non-printable, so every feature name lands in a run of its own and matching it
# exactly cannot collide with a mangled symbol.
#
# An archive built with LTO holds bitcode instead, where the features are a
# function attribute and no `target_features` section exists yet -- it is
# emitted at codegen. Nothing can be read out of it with strings(1): the
# attribute lives in the bit-packed string table. Ask the compiler instead.
if(EMSCRIPTEN)
  file(STRINGS "${onnxruntime_LIBRARY}" _ort_wasm_atomics
    REGEX "^atomics$"
    LENGTH_MINIMUM 7
    LENGTH_MAXIMUM 7
    LIMIT_COUNT 1)

  if(NOT _ort_wasm_atomics)
    set(_ort_probe "${CMAKE_CURRENT_BINARY_DIR}/onnxruntime-atomics-probe")
    file(REMOVE_RECURSE "${_ort_probe}")
    file(MAKE_DIRECTORY "${_ort_probe}")

    execute_process(
      COMMAND "${CMAKE_AR}" t "${onnxruntime_LIBRARY}"
      OUTPUT_VARIABLE _ort_members
      ERROR_QUIET)
    string(REGEX MATCH "[^\r\n]+" _ort_member "${_ort_members}")

    if(_ort_member)
      execute_process(
        COMMAND "${CMAKE_AR}" x "${onnxruntime_LIBRARY}" "${_ort_member}"
        WORKING_DIRECTORY "${_ort_probe}"
        ERROR_QUIET)
      get_filename_component(_ort_member_file "${_ort_member}" NAME)
      execute_process(
        COMMAND "${CMAKE_CXX_COMPILER}" -x ir -S -emit-llvm
                -o - "${_ort_probe}/${_ort_member_file}"
        OUTPUT_VARIABLE _ort_ir
        ERROR_QUIET)
      if(_ort_ir MATCHES "\"target-features\"=\"[^\"]*\\+atomics")
        set(_ort_wasm_atomics ON)
      endif()
    endif()

    file(REMOVE_RECURSE "${_ort_probe}")
  endif()

  if(NOT _ort_wasm_atomics)
    message(WARNING
      "onnxruntime ${ONNXRUNTIME_VERSION} for wasm was built WITHOUT threads "
      "(no 'atomics' target feature in ${onnxruntime_LIBRARY}); it cannot be "
      "linked into score's -pthread build. Disabling score-addon-onnx. Use "
      "ossia/sdk's onnxruntime-${ONNXRUNTIME_VERSION}-wasm.tar.xz, which is threaded.")
    return()
  endif()
endif()

if(WIN32)
  find_file(onnxruntime_DLL
    "onnxruntime.dll"
    PATHS "${onnxruntime_SOURCE_DIR}/lib"
    NO_DEFAULT_PATH
  )
  file(GLOB onnxruntime_DLLS "${onnxruntime_SOURCE_DIR}/lib/*.dll")
endif()

# The prebuilt runtime shared library/libraries, to bundle into the standalone
# Max/TouchDesigner/Godot packages (avnd_addon_package SUPPORT). The objects
# dlopen these at startup and find them relative to their own module (see
# Onnx/helpers/compat/dylib_loader.hpp get_module_folder()).
if(EMSCRIPTEN)
  set(ONNXRUNTIME_SUPPORT_FILES "")
elseif(APPLE)
  file(GLOB ONNXRUNTIME_SUPPORT_FILES "${onnxruntime_SOURCE_DIR}/lib/*.dylib")
elseif(WIN32)
  file(GLOB ONNXRUNTIME_SUPPORT_FILES "${onnxruntime_SOURCE_DIR}/lib/*.dll")
else()
  file(GLOB ONNXRUNTIME_SUPPORT_FILES "${onnxruntime_SOURCE_DIR}/lib/*.so*")
endif()

find_path(onnxruntime_INCLUDE_DIRS
    NAMES onnxruntime_cxx_api.h
    PATHS "${onnxruntime_SOURCE_DIR}/include"
    NO_DEFAULT_PATH
    NO_CMAKE_FIND_ROOT_PATH
)
if(NOT onnxruntime_INCLUDE_DIRS)
  if(OSSIA_SDK AND LINUX)
    set(onnxruntime_INCLUDE_DIRS "${onnxruntime_SOURCE_DIR}/include")
  else()
    message(FATAL_ERROR "Could not find onnxruntime headers")
  endif()
endif()

# Create an onnxruntime CMake target which will propagate these variables to the targets
# this target is linked to
if(EMSCRIPTEN)
  add_library(onnxruntime STATIC IMPORTED)
else()
  add_library(onnxruntime SHARED IMPORTED)
endif()

# Windows needs special handling because here linking to a library requires two files:
# The .lib and the .dll
if(WIN32)
  set_target_properties(onnxruntime PROPERTIES
    IMPORTED_LOCATION "${onnxruntime_DLL}"
    IMPORTED_IMPLIB "${onnxruntime_LIBRARY}"
  )
  foreach(_config ${CMAKE_CONFIGURATION_TYPES})
    set_target_properties(onnxruntime PROPERTIES
      IMPORTED_LOCATION_${_config} "${onnxruntime_DLL}"
      IMPORTED_IMPLIB_${_config} "${onnxruntime_LIBRARY}"
    )
  endforeach()
else()
  set_target_properties(onnxruntime PROPERTIES IMPORTED_LOCATION "${onnxruntime_LIBRARY}")
  foreach(_config ${CMAKE_CONFIGURATION_TYPES})
    set_target_properties(onnxruntime PROPERTIES IMPORTED_LOCATION_${_config} "${onnxruntime_LIBRARY}")
  endforeach()
endif()

# ORT_API_MANUAL_INIT makes the objects reach the C API through a dlopen of the
# prebuilt shared library (OnnxModels/Utils.hpp libonnxruntime). Emscripten links
# the static archive straight into the binary and has nothing to dlopen, so leave
# the definition off there and let initOnnxRuntime() take its "already there"
# path.
if(NOT EMSCRIPTEN)
  target_compile_definitions(onnxruntime INTERFACE ORT_API_MANUAL_INIT=1)
endif()
target_include_directories(onnxruntime INTERFACE "${onnxruntime_INCLUDE_DIRS}")

# Good practice: using an alias with :: in the name ensure that
# we're going to get quick errors if the library is not found
add_library(onnxruntime::onnxruntime ALIAS onnxruntime)

# In a standalone / portability build the dump + standalone back-end executables link
# onnxruntime and are run during the build (introspection); make the prebuilt shared
# library findable through rpath, like the celtera ml template. Score builds bundle
# onnxruntime themselves (see the install() block above) and set their own rpath, so
# only do this for the standalone case. Must be set before the targets are created.
if(NOT AVND_ADDON_SCORE)
  list(APPEND CMAKE_BUILD_RPATH "${onnxruntime_SOURCE_DIR}/lib")
  list(APPEND CMAKE_INSTALL_RPATH "${onnxruntime_SOURCE_DIR}/lib")
endif()


# The TensorRT execution provider in onnxruntime's GPU package links a specific
# TensorRT major (libnvinfer.so.10 / nvinfer_10.dll for 1.32.0). score ships no
# TensorRT, so installing it yields a library that can never load, and onnxruntime
# advertises TensorrtExecutionProvider because the file is present -- selecting it then
# falls back to CPU. Enable only alongside a matching TensorRT runtime.
option(SCORE_ONNX_INSTALL_TENSORRT_PROVIDER
       "Install onnxruntime's TensorRT execution provider" OFF)

if(SCORE_DEPLOYMENT_BUILD AND NOT OSSIA_USE_SYSTEM_LIBRARIES AND NOT SCORE_NO_INSTALL_ONNXRUNTIME)
    if(APPLE)
        file(GLOB ONNXRUNTIME_FILES "${onnxruntime_SOURCE_DIR}/lib/*.dylib")
    elseif(WIN32)
        file(GLOB ONNXRUNTIME_FILES "${onnxruntime_SOURCE_DIR}/lib/*.dll")
    else()
        file(GLOB ONNXRUNTIME_FILES "${onnxruntime_SOURCE_DIR}/lib/*.so*")
    endif()

    if(NOT SCORE_ONNX_INSTALL_TENSORRT_PROVIDER)
      list(FILTER ONNXRUNTIME_FILES EXCLUDE REGEX "onnxruntime_providers_tensorrt")
    endif()

  if(APPLE)
    set(SCORE_BUNDLEUTILITIES_DIRS_LIST "${SCORE_BUNDLEUTILITIES_DIRS_LIST};${onnxruntime_SOURCE_DIR}/lib/" CACHE INTERNAL "")

    set(_ort_real "libonnxruntime.${ONNXRUNTIME_VERSION}.dylib")
    set(_ort_aliases "")
    set(_ort_install "")
    foreach(_f IN LISTS ONNXRUNTIME_FILES)
      get_filename_component(_n "${_f}" NAME)
      if(_n STREQUAL "${_ort_real}")
        list(APPEND _ort_install "${_f}")
      elseif(_n MATCHES "^libonnxruntime(\\.1)?\\.dylib$")
        list(APPEND _ort_aliases "${_n}")
      else()
        list(APPEND _ort_install "${_f}")
      endif()
    endforeach()

    install(
      FILES ${_ort_install}
      DESTINATION "ossia score.app/Contents/Frameworks"
      COMPONENT OssiaScore)

    foreach(_alias IN LISTS _ort_aliases)
      install(CODE "
        set(_dir \"\${CMAKE_INSTALL_PREFIX}/ossia score.app/Contents/Frameworks\")
        file(REMOVE \"\${_dir}/${_alias}\")
        execute_process(COMMAND \"${CMAKE_COMMAND}\" -E create_symlink
                        \"${_ort_real}\" \"\${_dir}/${_alias}\")
      " COMPONENT OssiaScore)
    endforeach()
  elseif(WIN32)
    install(
      FILES ${ONNXRUNTIME_FILES}
      DESTINATION "${SCORE_BIN_INSTALL_DIR}"
      COMPONENT OssiaScore)
  else()
    install(
      FILES ${ONNXRUNTIME_FILES}
      DESTINATION lib
      COMPONENT OssiaScore)
  endif()
endif()
