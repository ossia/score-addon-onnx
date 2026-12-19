#pragma once
// Vendored, self-contained copy of ossia::dylib_loader / ossia::get_exe_folder
// (from libossia, ossia/detail/dylib_loader.hpp + ossia/detail/thread.hpp).
//
// When libossia is on the include path (the score build) we MUST use the real
// headers: ossia's get_exe_folder() has external linkage (OSSIA_EXPORT, defined
// in thread.cpp), so redefining it here -- even inline -- yields a
// "duplicate symbol: ossia::get_exe_folder()" at link time. The vendored copies
// below are only for standalone back-ends where ossia is unavailable.
#if __has_include(<ossia/detail/dylib_loader.hpp>)
#define OSSIA_ONNX_HAS_REAL_OSSIA 1
#include <ossia/detail/dylib_loader.hpp>
#include <ossia/detail/thread.hpp>
#else
#define OSSIA_ONNX_HAS_REAL_OSSIA 0
#endif

#if !OSSIA_ONNX_HAS_REAL_OSSIA
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif
#if defined(__APPLE__)
// Declares _NSGetExecutablePath with C linkage. Declaring it ourselves needs a
// linkage-specification (extern "C"), which is only legal at namespace scope --
// not inside the get_exe_folder() body -- so use the system header instead.
#include <mach-o/dyld.h>
#endif
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
namespace ossia
{
class dylib_loader
{
#ifdef _WIN32
  // Paths are UTF-8 here (see get_module_folder): Windows APIs take them as UTF-16,
  // so a plugin installed under a non-ASCII folder still loads.
  static std::wstring widen(std::string_view s)
  {
    if(s.empty())
      return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    return w;
  }

  static std::wstring path_variable()
  {
    std::wstring v;
    if(const DWORD n = GetEnvironmentVariableW(L"PATH", nullptr, 0); n > 0)
    {
      v.resize(n);
      v.resize(GetEnvironmentVariableW(L"PATH", v.data(), n));
    }
    return v;
  }

  static bool same_folder(const std::wstring& a, const std::wstring& b)
  {
    return CompareStringOrdinal(a.data(), (int)a.size(), b.data(), (int)b.size(), TRUE)
           == CSTR_EQUAL;
  }

  // The executable's own folder is searched first already: nothing to add for it.
  static bool is_executable_folder(const std::wstring& folder)
  {
    std::wstring exe(32768, L'\0');
    exe.resize(GetModuleFileNameW(nullptr, exe.data(), (DWORD)exe.size()));
    const auto slash = exe.find_last_of(L"\\/");
    return slash != std::wstring::npos && same_folder(exe.substr(0, slash), folder);
  }

  static bool path_variable_contains(const std::wstring& path, const std::wstring& folder)
  {
    std::size_t start = 0;
    while(start <= path.size())
    {
      const auto end = std::min(path.find(L';', start), path.size());
      if(same_folder(path.substr(start, end - start), folder))
        return true;
      start = end + 1;
    }
    return false;
  }

  // A full path is a runtime shipped beside a Max / TouchDesigner plugin, in a host
  // whose own folder is the one Windows searches. LoadLibrary(path) alone does not
  // look next to that DLL for the DLLs it imports (with the CUDA execution provider:
  // cuBLAS, cuFFT, cuDNN), hence LOAD_WITH_ALTERED_SEARCH_PATH; and libraries loaded
  // later by name -- cuDNN's dispatcher loads cudnn_graph64_9.dll and its engines on
  // first use -- only use the process search path, hence the folder in front of PATH.
  // PATH is left alone when the folder is the executable's (already searched first,
  // and child processes would inherit the change), or already in it.
  static void* load_windows(const char* const so)
  {
    std::wstring path = widen(so);
    const auto slash = path.find_last_of(L"\\/");
    if(slash == std::wstring::npos)
      return (void*)LoadLibraryW(path.c_str());
    for(auto& c : path)
      if(c == L'/')
        c = L'\\';
    if(GetFileAttributesW(path.c_str()) == INVALID_FILE_ATTRIBUTES)
      return nullptr;

    const std::wstring folder = path.substr(0, slash);
    const std::wstring previous = path_variable();
    const bool add = !is_executable_folder(folder) && !path_variable_contains(previous, folder);
    if(add)
      SetEnvironmentVariableW(
          L"PATH", (previous.empty() ? folder : folder + L";" + previous).c_str());

    void* const h = (void*)LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if(!h && add)
    {
      const DWORD err = GetLastError();
      SetEnvironmentVariableW(L"PATH", previous.c_str());
      SetLastError(err);
    }
    return h;
  }
#endif

public:
  explicit dylib_loader(const char* const so)
  {
#ifdef _WIN32
    impl = load_windows(so);
#else
    impl = dlopen(so, RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
#endif
    if(!impl)
    {
      throw std::runtime_error(std::string(so) + ": not found. ");
    }
  }

  explicit dylib_loader(std::vector<std::string_view> sos)
  {
    if(sos.empty())
      throw std::runtime_error("No shared object specified");

    for(const auto so : sos)
    {
#ifdef _WIN32
      impl = load_windows(std::string(so).c_str());
#else
      impl = dlopen(so.data(), RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
#endif
      if(impl)
        return;
    }

    throw std::runtime_error(std::string(sos[0]) + ": not found. ");
  }

  dylib_loader(const dylib_loader&) noexcept = delete;
  dylib_loader& operator=(const dylib_loader&) noexcept = delete;
  dylib_loader(dylib_loader&& other) noexcept
  {
    impl = other.impl;
    other.impl = nullptr;
  }

  dylib_loader& operator=(dylib_loader&& other) noexcept
  {
    impl = other.impl;
    other.impl = nullptr;
    return *this;
  }

  ~dylib_loader()
  {
    if(impl)
    {
#ifdef _WIN32
      FreeLibrary((HMODULE)impl);
#else
      dlclose(impl);
#endif
    }
  }

  template <typename T>
  T symbol(const char* const sym) const noexcept
  {
#ifdef _WIN32
    return (T)GetProcAddress((HMODULE)impl, sym);
#else
    return (T)dlsym(impl, sym);
#endif
  }

  operator bool() const { return bool(impl); }

private:
  void* impl{};
};

#ifdef _WIN32
inline std::string detail_utf8(const std::wstring& w)
{
  if(w.empty())
    return {};
  const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
  std::string s(n, '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), s.data(), n, nullptr, nullptr);
  return s;
}
#endif

// ossia::get_exe_folder() — the directory of the running executable. ossia's
// real implementation lives in libossia's .cpp; the standalone back-ends only
// need it to probe a handful of relative paths next to the binary, so provide
// a small header-only implementation here.
inline std::string get_exe_folder()
{
  std::string path;
#if defined(_WIN32)
  // UTF-8, as dylib_loader expects.
  std::wstring buf(32768, L'\0');
  buf.resize(GetModuleFileNameW(nullptr, buf.data(), (DWORD)buf.size()));
  path = detail_utf8(buf);
#elif defined(__APPLE__)
  char buf[16384];
  uint32_t size = sizeof(buf);
  if(_NSGetExecutablePath(buf, &size) == 0)
    path = buf;
#else
  char buf[16384];
  ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf));
  if(n > 0)
    path.assign(buf, (std::size_t)n);
#endif
  auto pos = path.find_last_of("/\\");
  if(pos != std::string::npos)
    path.resize(pos);
  return path;
}
} // namespace ossia
#endif // !OSSIA_ONNX_HAS_REAL_OSSIA

// ossia::get_module_folder() — the directory of the shared library / plugin that
// contains THIS code, as opposed to the host executable. When loaded as a Max /
// TouchDesigner / Godot plugin, get_exe_folder() returns the host app's folder,
// not the plugin's -- so resources bundled inside the plugin's own package (e.g.
// libonnxruntime in a support/ or sibling folder) can't be found relative to it.
// dladdr / GetModuleHandleEx resolve the address of a function back to the module
// file it lives in. Falls back to get_exe_folder() if resolution fails (e.g. a
// fully static link, where this code is in the main executable anyway).
//
// ossia has no equivalent, so this addon-only helper is defined unconditionally
// (it never collides with libossia).
namespace ossia
{
inline std::string get_module_folder()
{
  std::string path;
#if defined(_WIN32)
  HMODULE hm = nullptr;
  if(GetModuleHandleExW(
         GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
             | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
         reinterpret_cast<LPCWSTR>(&get_module_folder), &hm)
     != 0)
  {
    // UTF-8, as both libossia's dylib_loader and the vendored one above take:
    // the ANSI code page cannot spell most non-ASCII folder names.
    std::wstring buf(32768, L'\0');
    buf.resize(GetModuleFileNameW(hm, buf.data(), (DWORD)buf.size()));
    if(!buf.empty())
    {
      const int n = WideCharToMultiByte(
          CP_UTF8, 0, buf.data(), (int)buf.size(), nullptr, 0, nullptr, nullptr);
      path.resize(n);
      WideCharToMultiByte(
          CP_UTF8, 0, buf.data(), (int)buf.size(), path.data(), n, nullptr, nullptr);
    }
  }
#else
  Dl_info info{};
  if(dladdr(reinterpret_cast<const void*>(&get_module_folder), &info)
     && info.dli_fname)
    path = info.dli_fname;
#endif
  if(path.empty())
    return get_exe_folder();
  auto pos = path.find_last_of("/\\");
  if(pos != std::string::npos)
    path.resize(pos);
  return path;
}
}
