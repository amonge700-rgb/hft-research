"""Use LAB82B unchanged for spectra, selection, fit, and frozen prediction."""
import json
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "LAB82B_DAB_RATE_GOAL_EIG_20261201"
sys.path.insert(0, str(OLD))
import analyze as lab

H = np.arange(5, 101)
F = 20_000 * H
HIGH = F >= 1.1e6
N = round(50e-6 / lab.SAMPLE)


def operating(path):
    raw = np.loadtxt(path, delimiter=",")
    assert raw.shape == (8 * N + 1, 9) and np.isfinite(raw).all(), path
    np.testing.assert_allclose(raw[:, 0], lab.SAMPLE * np.arange(len(raw)), atol=1e-12, rtol=0)
    vs, i = raw[:-1, 1:5], raw[:-1, 5:]
    cycles = i.reshape(8, N, 4)
    last, prev = cycles[-1], cycles[-2]
    vd = vs[-N:, [0, 2]] - vs[-N:, [1, 3]]
    dm = (last[:, [0, 2]] - last[:, [1, 3]]) / 2
    cm = last[:, [0, 2]] + last[:, [1, 3]]
    return dict(peak_each_cycle_A=np.max(abs(cycles), axis=(1, 2)).tolist(),
                last_peak_by_port_A=np.max(abs(last), axis=0).tolist(),
                last_CM_peak_A=np.max(abs(cm), axis=0).tolist(),
                last_fundamental_sine_peak_A=(2*abs(np.fft.rfft(last, axis=0)[1])/N).tolist(),
                last_rms_by_port_A=np.sqrt(np.mean(last**2, axis=0)).tolist(),
                last_power_p_W=float(np.mean(vd[:, 0]*dm[:, 0])),
                last_volt_seconds_p_mVs=float(1e3*lab.SAMPLE*np.ptp(np.cumsum(vd[:, 0]-vd[:, 0].mean()))),
                max_two_cycle_repeat_pct=float(100*np.max(np.linalg.norm(last-prev, axis=0) /
                                                              np.linalg.norm(last, axis=0))))


def voltage_replay(h2, model):
    # shortcut: closed-loop commutation and feedback cannot be inferred from voltage scaling.
    raw = np.loadtxt(h2, delimiter=",")[-N-1:-1, 1:]
    control_v = raw[:, :4]
    trial_v = control_v * np.array([1, 1, 1.2/1.1, 1.2/1.1])
    l, r, c, a, *_ = model
    s = (1 - np.exp(-2j*np.pi*np.fft.rfftfreq(N, lab.SAMPLE)*lab.SAMPLE)) / lab.SAMPLE
    y = np.array([lab.port_y(sh, l, r, c, a) for sh in s])
    volt = np.stack((control_v, trial_v), axis=2)
    currents = np.fft.irfft(y @ np.fft.rfft(volt, axis=0), n=N, axis=0)
    error = 100 * np.linalg.norm(currents[:, :, 0]-raw[:, 4:]) / np.linalg.norm(raw[:, 4:])
    control = dict(source=str(h2), actual_peak_A=float(np.max(abs(raw[:, 4:]))),
                   matched_input_replay_peak_A=float(np.max(abs(currents[:, :, 0]))),
                   matched_input_waveform_error_pct=float(error),
                   target_voltage_change="archive H2 S+ and S- multiplied by 1.2/1.1; source PWM timing held")
    ii = np.arange(8*N+1)
    out = HERE / "replay_L0_20k.csv"
    np.savetxt(out, np.column_stack((ii*lab.SAMPLE, trial_v[ii%N], currents[ii%N, :, 1])),
               delimiter=",", fmt="%.15e")
    return out, control


def main():
    archive_check = sys.argv[1:] == ["--archive-check"]
    replay = sys.argv[1:] == ["--replay"]
    assert archive_check or replay or not sys.argv[1:], "flags: --archive-check or --replay"
    h0, h2 = [OLD / f"{case}_20k.csv" for case in ("H0", "H2")]
    fit_path = h0 if archive_check else HERE / "L0_20k.csv"
    l, r, c, a = lab.matrices()
    c = c + 1e-14 * np.eye(58)
    hm = lab.modal_h(l, a)
    model = l, r, c, a, hm.T @ np.diag(c.sum(axis=1)) @ hm, np.asarray(lab.basis())
    control = None
    if replay:
        fit_path, control = voltage_replay(h2, model)
    scores, _ = lab.compare(20_000, (fit_path, h2), model, budgets=(25,), port_floor_mA=3)
    goal = next(x for x in scores["runs"] if x["method"] == "Goal_EIG")
    if archive_check:
        info = operating(h0)
        assert abs(info["peak_each_cycle_A"][-1]-8.95997) < 1e-4, info
        assert (scores["odd_passing"], scores["odd_high_passing"], goal["rank"]) == (37, 12, 6)
        assert abs(goal["H2"]["high"]["pct"]-2.735) < .001, goal
        print("LAB82B independent entry check: 37/12 gates, rank 6, H2 high = %.3f%%" % goal["H2"]["high"]["pct"])
        return

    ops = {name: operating(src) for name, src in (("L0", fit_path), ("old_H0", h0), ("old_H2", h2))}
    evals = {}
    for target, path in (("old_H0", h0), ("old_H2", h2)):
        rec = lab.record(path, 20_000, H)
        lab.attach(rec, F, *model)
        evals[target] = {}
        for row in scores["runs"]:
            if "coeff_pF" not in row:
                continue
            pred = lab.predict(rec, np.array(row["coeff_pF"]))
            evals[target][row["method"]] = {
                "full": lab.score(rec["i"], pred, np.ones(len(H), dtype=bool)),
                "high": lab.score(rec["i"], pred, HIGH),
            }
            if target == "old_H2" and row["method"] == "Goal_EIG":
                def waveform(spectrum):
                    bins = np.zeros((N//2+1, 4), dtype=complex)
                    bins[H[HIGH]] = N * spectrum[HIGH]
                    return np.fft.irfft(bins, n=N, axis=0)
                obs, fit = waveform(rec["i"]), waveform(pred)
                check = np.linalg.norm(fit-obs) / np.linalg.norm(obs) * 100
                np.testing.assert_allclose(check, row["H2"]["high"]["pct"], rtol=1e-12)
                labels = [f"{kind}_{chan}_A" for kind in ("archive", "predicted") for chan in lab.CHANNELS]
                waveform_file = "H2_highband_from_replay.csv" if replay else "H2_highband_waveform.csv"
                np.savetxt(HERE / waveform_file, np.column_stack((np.arange(N)*lab.SAMPLE, obs, fit)),
                           delimiter=",", header=",".join(["time_in_cycle_s", *labels]), comments="", fmt="%.12e")

    i = ops["L0"]
    verdicts = dict(maximum_4A_last_two=max(i["peak_each_cycle_A"][-2:]) <= 4,
                    last_two_repeat_max_2pct=i["max_two_cycle_repeat_pct"] <= 2,
                    at_least_25_full_8_high=scores["odd_passing"] >= 25 and scores["odd_high_passing"] >= 8,
                    goal_25_rank_6=goal.get("rank") == 6,
                    goal_25_H0_H2_both_high_le_5pct=all(
                        result.get("Goal_EIG", {}).get("high", {}).get("pct", np.inf) <= 5
                        for result in evals.values()))
    if replay:
        verdicts["last_two_repeat_max_2pct"] = None  # copies are not a stability test
        i["max_two_cycle_repeat_pct"] = None
    result = dict(status=("imposed-voltage periodic replay; not a closed-loop run" if replay else
                          "one new Simulink L0 and two archival transfer tests; no probe simulation"),
                  replay_check=control,
                  fit=fit_path.name, peak_gate_A=4, each_terminal_gate_mA=3, operating=ops,
                  frequency_comparison=scores, frozen=evals, gates=verdicts)
    dest = HERE / ("REPLAY_RESULTS.json" if replay else "RESULTS.json")
    dest.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print("Results:", dest)
    print("Peak last two cycles:", i["peak_each_cycle_A"][-2:])
    print("Training odd harmonics full/high:", scores["odd_passing"], scores["odd_high_passing"])
    for key, values in evals.items():
        if "Goal_EIG" in values:
            print(key, "Goal-EIG full/high: %.3f / %.3f%%" % (values["Goal_EIG"]["full"]["pct"], values["Goal_EIG"]["high"]["pct"]))
    print("Gates:", verdicts)


if __name__ == "__main__":
    main()
