// Per-phase profiling hooks for the embedded C++ engine.
//
// ONLY active when the engine is compiled with -DANT_PROFILE_PHASES.  The
// production build (native_game.pyd) never defines it, so every hook below
// compiles away to nothing and the generated code is identical to upstream.
//
// Timing uses the invariant TSC (__rdtsc) with a compiler barrier, because
// std::chrono::steady_clock on Windows only has ~100 ns granularity, which is
// too coarse for the ~1 us phases we need to resolve.  Raw TSC ticks are
// written to the CSV; the harness prints `# tsc_hz=...` so the analyzer can
// convert to ns.
//
// The counters live in their own translation unit (ant_prof.cpp) so the
// standalone profiling harness (profile_phases.cpp) can read them after each
// round without touching Game internals.
#ifndef ANT_PROF_ANT_PROF_H
#define ANT_PROF_ANT_PROF_H

#include <atomic>
#include <cstdint>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif

namespace antprof {

enum MarkSlot {
    M_ENTER = 0,   // entry of Game::next_round
    M_ATTACK,      // after attack_ants
    M_CACHE,       // after begin_move_phase (enhanced move cache build)
    M_MOVE_LOOP,   // after the per-ant loop + end_move_phase
    M_TELEPORT,    // after teleport_ants
    M_PHEROMONE,   // after update_pheromone
    M_MANAGE,      // after manage_ants
    M_GENERATE,    // after generate_ants
    M_AGE,         // after increase_ant_age
    M_COIN,        // after update_coin
    M_ITEMS,       // after update_items
    M_COUNT
};

enum SubSlot {
    S_CHOOSE_NS = 0,   // accumulated ticks inside choose_ant_move
    S_RESOLVE_NS,      // accumulated ticks inside resolve_ant_step
    S_CHOOSE_CALLS,    // number of choose_ant_move calls
    S_CACHE_BUILDS,    // number of prepare_enhanced_move_cache() full builds
    S_PLANS,           // number of reverse_weighted_plan() Dijkstra runs
    S_POPS,            // heap pops across all Dijkstra runs
    S_PUSHES,          // heap pushes across all Dijkstra runs
    S_RISK_NS,         // accumulated ticks inside refresh_static_risk_fields
    S_RISK_BUILDS,     // number of actual refresh_static_risk_fields rebuilds
    S_TRAFFIC_NS,      // accumulated ticks inside compute_enhanced_traffic_field
    S_COUNT
};

extern unsigned long long marks[M_COUNT];
extern unsigned long long sub[S_COUNT];

// TSC tick counter.  The signal fence stops the compiler from moving engine
// work across a mark (the stores to `marks` are otherwise freely reorderable).
inline unsigned long long now_ticks() {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    unsigned long long t = __rdtsc();
    std::atomic_signal_fence(std::memory_order_seq_cst);
    return t;
}

// Kept for source compatibility with the original chrono-based version.
inline unsigned long long now_ns() { return now_ticks(); }

inline void mark(int slot) { marks[slot] = now_ticks(); }

// Zero the phase marks (called once per round by the harness).  The `sub`
// counters are cumulative across the run and are NOT reset here.
inline void reset_marks() {
    for (int i = 0; i < M_COUNT; ++i)
        marks[i] = 0;
}

inline void reset() {
    reset_marks();
    for (int i = 0; i < S_COUNT; ++i)
        sub[i] = 0;
}

}  // namespace antprof

#endif  // ANT_PROF_ANT_PROF_H
