// Standalone per-phase profiling harness for the embedded C++ engine.
//
// Links code/cpp_engine/src/*.cpp (the real engine, NOT the pybind module) and
// runs a scripted, fully deterministic game: both players use the same
// fixed-rule bot (no RNG of its own), so a given seed reproduces bit-exactly.
//
// Build (see prof/build_variants.ps1):
//   g++ -std=c++17 -O2 -DANT_PROFILE_PHASES -I../include
//       src/{game,ant,map,building,coin,item,operation,aco,comm_judger,output}.cpp
//       m1_support.cpp prof/ant_prof.cpp prof/profile_phases.cpp -o profile_phases.exe
//
// Output: CSV, one row per round, ns per phase.
#include "../include/game.hpp"
#include "ant_prof.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>
namespace {

// ── Buildable cells per player (map.player == p), copied verbatim from
// map.cpp's tower_blocks lists.  A tower may only be built on such a cell.
const int kBuildCells0[][2] = {
    {6, 1},  {7, 1},  {4, 2},  {6, 2},  {8, 2},  {4, 3},  {5, 3},  {6, 4},
    {8, 4},  {7, 5},  {5, 6},  {5, 7},  {6, 7},  {8, 7},  {7, 8},  {4, 9},
    {5, 9},  {6, 9},  {7, 10}, {5, 11}, {6, 11}, {8, 11}, {5, 12}, {7, 13},
    {6, 14}, {8, 14}, {4, 15}, {5, 15}, {4, 16}, {6, 16}, {8, 16}, {6, 17},
    {7, 17}};
const int kBuildCells1[][2] = {
    {11, 1}, {12, 1}, {9, 2},  {11, 2}, {13, 2}, {13, 3}, {14, 3}, {9, 4},
    {11, 4}, {11, 5}, {12, 6}, {10, 7}, {12, 7}, {13, 7}, {10, 8}, {12, 9},
    {13, 9}, {14, 9}, {10, 10}, {10, 11}, {12, 11}, {13, 11}, {12, 12}, {11, 13},
    {9, 14}, {11, 14}, {13, 15}, {14, 15}, {9, 16}, {11, 16}, {13, 16}, {11, 17},
    {12, 17}};

// Deterministic scripted player.  Emits a fixed op list every round; illegal
// ops are dropped by the engine's cold path, and `feedback()` advances the
// build cursor only for accepted builds.
class ScriptedBot {
  public:
    ScriptedBot(int player, const int (*cells)[2], int count) : player_(player) {
        enemy_ = player == 0 ? Pos(PLAYER_1_BASE_CAMP_X, PLAYER_1_BASE_CAMP_Y)
                             : Pos(PLAYER_0_BASE_CAMP_X, PLAYER_0_BASE_CAMP_Y);
        cells_.reserve(count);
        for (int i = 0; i < count; ++i)
            cells_.emplace_back(cells[i][0], cells[i][1]);
        // Front-line first: closer to the enemy camp builds earlier (creates
        // combat, tower losses and cache invalidation, like a real game).
        std::stable_sort(cells_.begin(), cells_.end(),
                         [&](const std::pair<int, int> &a,
                             const std::pair<int, int> &b) {
                             int da = distance(Pos(a.first, a.second), enemy_);
                             int db = distance(Pos(b.first, b.second), enemy_);
                             if (da != db)
                                 return da < db;
                             if (a.first != b.first)
                                 return a.first < b.first;
                             return a.second < b.second;
                         });
    }

    std::vector<Operation> ops_for(const Game &g, int round) const {
        std::vector<Operation> ops;
        int my_coins = g.coin(player_);
        auto towers = g.tower_details();
        int my_towers = 0;
        for (const auto &t : towers)
            if (t[3] == player_)
                ++my_towers;

        // Base upgrades: fixed rounds, max level is 2 for both tracks.
        if (round == 3 || round == 9)
            ops.emplace_back(Operation::Type::AntUpgrade, -1, -1, -1, -1);
        if (round == 15 || round == 21)
            ops.emplace_back(Operation::Type::BarrackUpgrade, -1, -1, -1, -1);

        // Alternate between growing the tower line and upgrading it.
        if (round % 2 == 0) {
            if (next_cell_ < cells_.size()) {
                const auto &c = cells_[next_cell_];
                ops.emplace_back(Operation::Type::TowerBuild, -1, -1, c.first,
                                 c.second);
            }
        } else {
            for (const auto &t : towers) {
                if (t[3] != player_ || t[7] >= 2)
                    continue;
                int id = t[0];
                int new_type;
                if (t[7] == 0) {
                    static const int kBranch[4] = {1, 2, 3, 4};  // Heavy/Quick/Mortar/Producer
                    new_type = kBranch[id % 4];
                } else {
                    new_type = t[4] * 10 + 1 + (id % 3);
                }
                ops.emplace_back(Operation::Type::TowerUpgrade, id, new_type, -1, -1);
                break;
            }
        }

        // Weapons on a fixed schedule (drives drift_items RNG + AOE paths).
        Pos enemy_base = enemy_;
        Pos own_base = player_ == 0 ? Pos(PLAYER_0_BASE_CAMP_X, PLAYER_0_BASE_CAMP_Y)
                                    : Pos(PLAYER_1_BASE_CAMP_X, PLAYER_1_BASE_CAMP_Y);
        if (round > 10 && round % 13 == 0)
            ops.emplace_back(Operation::Type::LightingStorm, -1, -1, enemy_base.x,
                             enemy_base.y);
        if (round > 10 && round % 17 == 0)
            ops.emplace_back(Operation::Type::EMPBlaster, -1, -1, enemy_base.x,
                             enemy_base.y);
        if (round > 10 && round % 19 == 0)
            ops.emplace_back(Operation::Type::Deflectors, -1, -1, own_base.x,
                             own_base.y);
        if (round > 10 && round % 23 == 0)
            ops.emplace_back(Operation::Type::EmergencyEvasion, -1, -1,
                             own_base.x, own_base.y);
        (void)my_coins;
        (void)my_towers;
        return ops;
    }

    void feedback(const std::vector<Operation> &accepted) {
        for (const auto &op : accepted)
            if (op.get_operation_type() == Operation::Type::TowerBuild &&
                next_cell_ < cells_.size())
                ++next_cell_;
    }

  private:
    int player_ = 0;
    Pos enemy_;
    std::vector<std::pair<int, int>> cells_;
    std::size_t next_cell_ = 0;
};

const char *kHeader =
    "round,ants,towers,round_cyc,attack_cyc,cache_cyc,moveloop_cyc,teleport_cyc,"
    "pheromone_cyc,manage_cyc,generate_cyc,age_cyc,coin_cyc,items_cyc,choose_cyc,"
    "resolve_cyc,choose_calls,cache_builds,plans,pops,pushes,ended";

// Measure the invariant-TSC ticks per second against steady_clock so the
// analyzer can turn ticks into microseconds.
double calibrate_tsc_hz() {
    auto w0 = std::chrono::steady_clock::now();
    unsigned long long t0 = antprof::now_ticks();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    unsigned long long t1 = antprof::now_ticks();
    auto w1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(w1 - w0).count();
    return static_cast<double>(t1 - t0) / secs;
}

// Python (op_type, arg0, arg1) -> C++ Operation, matching binding.cpp's mapping
// (11/21/22/23/24: pos = (a0, a1); 12: id = a0, args = a1; 13: id = a0).
Operation make_operation(int type, int a0, int a1) {
    switch (type) {
    case 11:
    case 21:
    case 22:
    case 23:
    case 24:
        return Operation(type, -1, -1, a0, a1);
    case 12:
        return Operation(12, a0, a1, -1, -1);
    case 13:
        return Operation(13, a0, -1, -1, -1);
    default:
        return Operation(type, -1, -1, -1, -1);
    }
}

using RoundOps = std::array<std::vector<Operation>, 2>;

// Load a per-round op script dumped by verify_equiv.py --dump-script:
//   [[[t,a0,a1], ...], [[t,a0,a1], ...]]   (one entry per round: p0 ops, p1 ops)
bool load_ops_script(const std::string &path, std::vector<RoundOps> &script) {
    FILE *in = std::fopen(path.c_str(), "rb");
    if (in == nullptr)
        return false;
    std::string text;
    char buf[65536];
    std::size_t got = 0;
    while ((got = std::fread(buf, 1, sizeof(buf), in)) > 0)
        text.append(buf, got);
    std::fclose(in);
    nlohmann::json doc = nlohmann::json::parse(text);
    script.clear();
    script.reserve(doc.size());
    for (const auto &round_entry : doc) {
        RoundOps ops;
        for (int p = 0; p < 2; ++p)
            for (const auto &o : round_entry[p])
                ops[p].push_back(make_operation(o[0].get<int>(), o[1].get<int>(),
                                                o[2].get<int>()));
        script.push_back(std::move(ops));
    }
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    unsigned long long seed = 1;
    int rounds = 512;
    std::string out = "profile_phases.csv";
    std::string policy = "enhanced";
    int record_output = 0;  // 0 = embedded default (skip replay recorder)
    std::string ops_file;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (std::strcmp(argv[i], "--seed") == 0)
            seed = std::strtoull(argv[i + 1], nullptr, 10);
        else if (std::strcmp(argv[i], "--rounds") == 0)
            rounds = std::atoi(argv[i + 1]);
        else if (std::strcmp(argv[i], "--out") == 0)
            out = argv[i + 1];
        else if (std::strcmp(argv[i], "--policy") == 0)
            policy = argv[i + 1];
        else if (std::strcmp(argv[i], "--record-output") == 0)
            record_output = std::atoi(argv[i + 1]);
        else if (std::strcmp(argv[i], "--ops") == 0)
            ops_file = argv[i + 1];
    }

    std::vector<RoundOps> ops_script;
    if (!ops_file.empty() && !load_ops_script(ops_file, ops_script)) {
        std::fprintf(stderr, "cannot read ops script %s\n", ops_file.c_str());
        return 1;
    }
    if (!ops_script.empty() && (int)ops_script.size() < rounds)
        rounds = (int)ops_script.size();

    Game g;
    g.init_game(seed, policy, /*cold_handle_illegal=*/true);
    g.set_record_output(record_output != 0);
    ScriptedBot bot0(0, kBuildCells0, (int)(sizeof(kBuildCells0) / sizeof(kBuildCells0[0])));
    ScriptedBot bot1(1, kBuildCells1, (int)(sizeof(kBuildCells1) / sizeof(kBuildCells1[0])));

    FILE *f = std::fopen(out.c_str(), "w");
    if (f == nullptr) {
        std::fprintf(stderr, "cannot open %s\n", out.c_str());
        return 1;
    }
    double tsc_hz = calibrate_tsc_hz();
    std::fprintf(f, "# tsc_hz=%.1f\n", tsc_hz);
    std::fprintf(f, "%s\n", kHeader);

    unsigned long long prev_sub[antprof::S_COUNT] = {0};
    int ended_at = -1;
    for (int r = 0; r < rounds; ++r) {
        std::vector<Operation> ops0, ops1;
        if (!ops_script.empty()) {
            // production-like workload: the exact op stream from verify_equiv.py
            g.apply_operation_list_cold(0, ops_script[r][0]);
            g.apply_operation_list_cold(1, ops_script[r][1]);
        } else {
            ops0 = bot0.ops_for(g, r);
            ops1 = bot1.ops_for(g, r);
            bot0.feedback(g.apply_operation_list_cold(0, ops0));
            bot1.feedback(g.apply_operation_list_cold(1, ops1));
        }

        antprof::reset_marks();
        unsigned long long t0 = antprof::now_ticks();
        bool cont = g.next_round();
        unsigned long long t1 = antprof::now_ticks();

        const unsigned long long *m = antprof::marks;
        int ants = (int)g.ant_snapshot().size();
        int towers = (int)g.tower_snapshot().size();
        std::fprintf(
            f, "%d,%d,%d,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,"
               "%llu,%llu,%llu,%llu,%llu,%llu,%llu,%d\n",
            r + 1, ants, towers, t1 - t0,
            m[antprof::M_ATTACK] - m[antprof::M_ENTER],
            m[antprof::M_CACHE] - m[antprof::M_ATTACK],
            m[antprof::M_MOVE_LOOP] - m[antprof::M_CACHE],
            m[antprof::M_TELEPORT] - m[antprof::M_MOVE_LOOP],
            m[antprof::M_PHEROMONE] - m[antprof::M_TELEPORT],
            m[antprof::M_MANAGE] - m[antprof::M_PHEROMONE],
            m[antprof::M_GENERATE] - m[antprof::M_MANAGE],
            m[antprof::M_AGE] - m[antprof::M_GENERATE],
            m[antprof::M_COIN] - m[antprof::M_AGE],
            (m[antprof::M_ITEMS] ? m[antprof::M_ITEMS] - m[antprof::M_COIN] : 0),
            antprof::sub[antprof::S_CHOOSE_NS] - prev_sub[antprof::S_CHOOSE_NS],
            antprof::sub[antprof::S_RESOLVE_NS] - prev_sub[antprof::S_RESOLVE_NS],
            antprof::sub[antprof::S_CHOOSE_CALLS] - prev_sub[antprof::S_CHOOSE_CALLS],
            antprof::sub[antprof::S_CACHE_BUILDS] - prev_sub[antprof::S_CACHE_BUILDS],
            antprof::sub[antprof::S_PLANS] - prev_sub[antprof::S_PLANS],
            antprof::sub[antprof::S_POPS] - prev_sub[antprof::S_POPS],
            antprof::sub[antprof::S_PUSHES] - prev_sub[antprof::S_PUSHES],
            cont ? 0 : 1);
        for (int i = 0; i < antprof::S_COUNT; ++i)
            prev_sub[i] = antprof::sub[i];

        if (!cont) {
            ended_at = r + 1;
            break;
        }
    }
    std::fclose(f);
    // Component breakdown for counters that are not separate CSV columns.
    {
        int nr = ended_at > 0 ? ended_at : rounds;
        double to_us = 1e6 / tsc_hz;
        std::printf(
            "breakdown: choose=%.2fus resolve=%.2fus risk=%.2fus (%.2f builds/round) "
            "traffic=%.2fus plans/round=%.2f pops/plan=%.2f\n",
            antprof::sub[antprof::S_CHOOSE_NS] * to_us / nr,
            antprof::sub[antprof::S_RESOLVE_NS] * to_us / nr,
            antprof::sub[antprof::S_RISK_NS] * to_us / nr,
            (double)antprof::sub[antprof::S_RISK_BUILDS] / nr,
            antprof::sub[antprof::S_TRAFFIC_NS] * to_us / nr,
            (double)antprof::sub[antprof::S_PLANS] / nr,
            antprof::sub[antprof::S_PLANS]
                ? (double)antprof::sub[antprof::S_POPS] / antprof::sub[antprof::S_PLANS]
                : 0.0);
    }
    std::printf("seed=%llu policy=%s rounds_run=%d ended_at=%d winner=%d "
                "base_hp=(%d,%d) rng=0x%012llx tsc_hz=%.0f out=%s\n",
                seed, policy.c_str(), ended_at > 0 ? ended_at : rounds, ended_at,
                g.get_winner(), g.get_base_hp(0), g.get_base_hp(1),
                g.rng_state_now(), tsc_hz, out.c_str());
    return 0;
}
