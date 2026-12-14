"""Verify the live C040 hook against all 12 frozen C035 roots."""

from __future__ import annotations

import json
import time

from bench_c039_refund_filter_wall import PREFILTER_RESULTS, SOURCES, cohort, setup_bridge


def main():
    bridge, _ = setup_bridge()
    from az_bridge_ai_m52_c040_refund_quick import enable_refund_search, screen_refund

    rows = [json.loads(line) for line in SOURCES["c035"].read_text(encoding="utf-8").splitlines()]
    quiet = {
        (row["seed"], row["round"], row["player"]): row["methods"]["quiet_h16"]
        for line in PREFILTER_RESULTS.read_text(encoding="utf-8").splitlines()
        if (row := json.loads(line))["source"] == "c035"
    }
    totals = {"accepted": 0, "kept_stock": 0, "menu_excluded": 0}
    max_seconds = 0.0
    for row in rows:
        seed, rnd, player = row["seed"], row["round"], row["player"]
        state = next(state for _, p, state in cohort.c027.replay_decisions(cohort.ROOT / row["path"], seed, {rnd})
                     if p == player)
        searcher, _, _ = bridge.build_engine(seed, player)
        stock = cohort._source_stock(searcher, state, player, rnd, row["stock"])
        menu = stock["menu"]
        if len(menu) <= 4:
            assert screen_refund(searcher, state, player, stock["action"], menu,
                                 time.perf_counter() - 1)[2] == "deadline"
        expected = quiet[seed, rnd, player]
        expected_group = len(menu) <= 4 and expected["gate"]
        if len(menu) > 4:
            totals["menu_excluded"] += 1
        enable_refund_search(searcher)
        searcher._decision_idx = rnd
        started = time.perf_counter()
        result = searcher.search(state, player, temperature=1e-6)
        seconds = time.perf_counter() - started
        max_seconds = max(max_seconds, seconds)
        chosen = cohort.c027._bundle_ops(result.chosen_bundle)
        assert chosen == (expected["selected"] if expected_group else stock["action"]), (seed, rnd, player, chosen)
        assert cohort.c027._bundle_ops(result.bundles[result.chosen_index]) == chosen
        assert list(searcher.last_scores) == stock["scores"]
        assert searcher._decision_idx == rnd + 1
        totals["accepted" if expected_group else "kept_stock"] += 1
        print(f"[smoke] seed={seed} r={rnd} p={player} menu={len(menu)} "
              f"accepted={expected_group} seconds={seconds:.3f}", flush=True)
    assert len(rows) == 12 and totals == {"accepted": 6, "kept_stock": 6, "menu_excluded": 2}, totals
    print(f"[summary] {totals} max_seconds={max_seconds:.3f}", flush=True)


if __name__ == "__main__":
    main()
