// Max externals on Windows only (see the "jitlib exports round" note in CMakeLists.txt).
// A definition in the target's own objects wins over a library member, so RapidLib's
// roundf() resolves here and the static UCRT's round.obj -- which also defines round,
// already taken from jitlib.lib -- is never pulled in. round() rounds half away from
// zero like roundf(), and every float is exactly representable as a double.
#include <math.h>

extern "C" float __cdecl roundf(float x)
{
  return static_cast<float>(round(static_cast<double>(x)));
}
