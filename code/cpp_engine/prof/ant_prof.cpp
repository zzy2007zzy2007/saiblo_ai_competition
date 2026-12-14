// Definitions for the optional per-phase profiling counters (ant_prof.h).
// Compiled only into the standalone profiling harness, never into the
// production native_game.pyd.
#include "ant_prof.h"

namespace antprof {
unsigned long long marks[M_COUNT] = {0};
unsigned long long sub[S_COUNT] = {0};
}  // namespace antprof
