"""LAB82B follow-up using two completed 20-kHz runs. No new simulation."""
import argparse
import json

import numpy as np

from analyze import HERE, HISTORICAL, NOISE, SAMPLE, TRIALS, attach, basis, compare, matrices
from analyze import modal_h, predict, record, score

NEW = tuple(HERE / f"{case}_20k.csv" for case in ("H0", "H2"))
FLOORS = (0., 0.5, 3., 5.)  # mA/terminal; 3,5 give 10x on illustrative 0.3,0.5 mA floors
BUDGETS = (5, 10, 25, 30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", default="budget_followup_20261202")
    args = parser.parse_args()
    l, r, c, a = matrices()
    c = c + 1e-14*np.eye(58)
    hmap = modal_h(l, a)
    model = l, r, c, a, hmap.T @ np.diag(c.sum(axis=1)) @ hmap, np.asarray(basis())
    assert all(len(np.loadtxt(p, delimiter=",", usecols=0)) == 80001 for p in NEW)
    h20 = np.arange(5, 101)
    f20 = 20_000*h20
    previous_h2 = record(NEW[1], 20000, h20, end_shift=round(50e-6/SAMPLE))
    assert np.isclose(previous_h2["source"]["end_exclusive_s"], 350e-6)
    attach(previous_h2, f20, *model)
    output = []
    for floor in FLOORS:
        old, h2 = compare(100000, HISTORICAL, model, budgets=BUDGETS, port_floor_mA=floor)
        new, _ = compare(20000, NEW, model, archive=h2, budgets=BUDGETS, port_floor_mA=floor)
        for row in new["runs"]:
            if "coeff_pF" in row:
                pred = predict(previous_h2, np.asarray(row["coeff_pF"]))
                row["adjacent_H2_high"] = score(previous_h2["i"], pred, f20 >= 1.1e6)
        output.append(dict(min_current_each_terminal_mA=floor, rates=[old, new]))
    count_limits = (10, 48)
    for n, lim in enumerate(count_limits):
        cases = [o["rates"][n] for o in output]
        counts = [case["odd_passing"] for case in cases]
        assert counts == sorted(counts, reverse=True)
        for case in cases:
            assert case["odd_candidates"] == lim
            for row in case["runs"]:
                if row["method"] == "all_odd":
                    assert len(row["harmonics"]) == lim
    out = HERE / f"{args.prefix}.json"
    out.write_text(json.dumps(dict(status="closed-loop simulation data; no rerun",
                                   sample_interval_s=SAMPLE,
                                   training_noise_real_or_imag_A=NOISE, trials=TRIALS,
                                   scored_cases=output),
                              indent=2, allow_nan=False), encoding="utf-8")
    for o in output:
        for x in o["rates"]:
            print(f"per-port floor={o['min_current_each_terminal_mA']} mA, {x['fs_Hz']} Hz:"
                  f" {x['odd_passing']} usable, {x['odd_high_passing']} high")
            print("last two cycles, V and I pct:", x["H0"]["cycle_delta_pct"], x["H2"]["cycle_delta_pct"])
            for row in x["runs"]:
                if row["budget"] == 5:
                    continue
                if "failure" in row:
                    print(row["method"], row["budget"], row["failure"])
                    continue
                ss = row["H2"]
                print(row["method"], row["budget"],
                      f"full {ss['full']['pct']:.3f}, high {ss['high']['pct']:.3f},"
                      f" shared {ss['shared_high']['pct']:.3f}, noisy high P95 {ss['high']['train_noise_p95_pct']:.3f},"
                      f" min chosen {row['min_selected_terminal_line_mA']:.3f} mA")
    print(out)


if __name__ == "__main__":
    main()
