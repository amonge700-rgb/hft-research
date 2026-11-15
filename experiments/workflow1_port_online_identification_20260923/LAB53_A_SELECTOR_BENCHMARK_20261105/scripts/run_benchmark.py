"""LAB53: selector benchmark on independent MATLAB/Simscape anchors."""
from __future__ import annotations

import argparse, csv, hashlib, itertools, json, sys, time
from pathlib import Path
import numpy as np

LAB = Path(__file__).resolve().parents[1]
WF1 = LAB.parent
ANCHOR = WF1 / "LAB52_A_MATLAB_ANCHORS_20261105"
LAB49 = WF1 / "LAB49_CLASSIC_3C_TIME_RESOLUTION_20261104"
sys.path.insert(0, str(LAB49 / "scripts"))
import lab41_core as core  # noqa: E402

BUDGETS = (40, 80, 160)
PAIRS = tuple(itertools.combinations(range(5), 2))
TYPES = ("primary_rise", "primary_fall", "secondary_rise", "secondary_fall", "overlap_rise", "overlap_fall")

def fit_events(case, events, budget):
    A, B, y, _ = core.combine_event_windows({case["name"]: case}, events, budget)
    return core.fit(A, B, y)[0]

def cap_error(caps, truth):
    return float(np.max(np.abs(caps - truth) / truth))

def project(A, B):
    return A - B @ np.linalg.lstsq(B, A, rcond=None)[0]

def fisher_choices(case, events, budget):
    A0, B0, _, _ = core.combine_event_windows({case["name"]: case}, events, budget)
    scale = np.maximum(np.linalg.norm(project(A0, B0), axis=0), 1e-30)
    rows = []
    for pi, pair in enumerate(PAIRS):
        A, B, _, _ = core.combine_event_windows({case["name"]: case}, [events[i] for i in pair], budget)
        F = (project(A, B) / scale).T @ (project(A, B) / scale)
        eig = np.maximum(np.linalg.eigvalsh(F), 1e-15)
        rows.append((pi, float(np.sum(np.log(eig))), float(np.trace(np.linalg.pinv(F))), float(eig[0])))
    return {"Fisher_D": max(rows, key=lambda x: x[1])[0],
            "Fisher_A": min(rows, key=lambda x: x[2])[0],
            "Fisher_E": max(rows, key=lambda x: x[3])[0]}

def prediction_risk(case, train_events, validation_events, budget):
    caps = fit_events(case, train_events, budget)
    scores = [core.holdout_event_score(case, e, caps)["cap_increment_relative_error"] for e in validation_events]
    return float(max(scores)) if scores else float("inf")

def event_features(case, event):
    d = case["data"]; dt = case["bg"]["sample_dt_s"]; c = event["center_index"]
    r = max(4, round(250e-9 / dt)); lo, hi = max(0, c-r), min(len(d), c+r+1)
    cur = d[lo:hi, 4:6]
    noise = np.median(np.abs(np.diff(cur, axis=0) - np.median(np.diff(cur, axis=0), axis=0)), axis=0) / 0.6745
    onehot = [float(event["type"] == t) for t in TYPES]
    return np.asarray(onehot + [event["delta_vp_V"]/400, event["delta_vs_V"]/400,
        event["delta_vps_V"]/800, event["delta_ip_A"], event["delta_is_A"],
        event["rise_fall_10_90_ns"]/100, event["edge_current_response_rms_A"],
        event["post_current_residual_rms_A"], float(np.mean(noise))], dtype=np.float32)

def noisy_case(base, seed, events):
    rng = np.random.default_rng(seed); noisy = base["data"].copy()
    noisy[:, 4:6] += rng.normal(0, 0.00025, size=(len(noisy), 2))
    local_sigmas = rng.uniform(0.00010, 0.00080, size=len(events))
    radius = round(450e-9 / base["bg"]["sample_dt_s"])
    for event, sigma in zip(events, local_sigmas):
        c = event["center_index"]; lo, hi = max(0,c-radius), min(len(noisy),c+radius+1)
        noisy[lo:hi, 4:6] += rng.normal(0, sigma, size=(hi-lo,2))
    return {**base, "data": noisy}, local_sigmas

def fixed_pair(events):
    wanted = ("primary_rise", "secondary_fall")
    idx = [next((i for i,e in enumerate(events) if e["type"] == t), None) for t in wanted]
    return PAIRS.index(tuple(sorted(idx))) if None not in idx and idx[0] != idx[1] else 0

def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--noise-seeds", type=int, default=30); args = ap.parse_args()
    bg = json.loads((LAB49/"raw/background_5ns.json").read_text(encoding="utf-8"))
    features=[]; pair_errors=[]; all_errors=[]; splits=[]; base_ids=[]; truths=[]; selections=[]; rows=[]
    split_for = lambda cfg: "train" if cfg<=6 else "val" if cfg<=8 else "test" if cfg<=10 else "ood"
    start = time.perf_counter()
    for cfg in range(1,13):
        rec = json.loads((ANCHOR/f"cfg_{cfg:02d}.json").read_text(encoding="utf-8"))
        data = np.loadtxt(ANCHOR/rec["csv"], delimiter=",")
        base={"name":f"cfg_{cfg:02d}","data":data,"bg":bg}
        detected=[e for e in core.detect_events(base, data[0,0], data[-1,0]) if core.has_full_window(e,base)]
        assert len(detected)>=7, (cfg,len(detected)); dev=detected[:5]; hold=detected[5:]
        truth=np.asarray([rec["Cp_pF"],rec["Cs_pF"],rec["Cps_pF"]])
        for noise_seed in range(args.noise_seeds):
            seed=cfg*10000+noise_seed; case,_=noisy_case(base,seed,detected)
            feats=np.stack([event_features(case,e) for e in dev]); pe=np.zeros((len(BUDGETS),len(PAIRS))); ae=np.zeros(len(BUDGETS))
            for bi,budget in enumerate(BUDGETS):
                caps_by_pair=[]
                for pi,pair in enumerate(PAIRS):
                    caps=fit_events(case,[dev[i] for i in pair],budget); caps_by_pair.append(caps); pe[bi,pi]=cap_error(caps,truth)
                ae[bi]=cap_error(fit_events(case,dev,budget),truth)
                choice=fisher_choices(case,dev,budget)
                cepr=min(range(len(PAIRS)),key=lambda pi:prediction_risk(case,[dev[i] for i in PAIRS[pi]],[e for j,e in enumerate(dev) if j not in PAIRS[pi]],budget))
                choice["CEPR"]=cepr; choice["Fixed_E3"]=fixed_pair(dev); choice["Oracle"]=int(np.argmin(pe[bi]))
                for method,pi in choice.items():
                    h=[core.holdout_event_score(case,e,caps_by_pair[pi])["cap_increment_relative_error"] for e in hold]
                    rows.append({"split":split_for(cfg),"cfg":cfg,"noise_seed":noise_seed,"budget":budget,"method":method,
                        "pair":f"{PAIRS[pi][0]}+{PAIRS[pi][1]}","max_cap_relative_error":pe[bi,pi],"holdout_worst_relative_error":max(h)})
                rows.append({"split":split_for(cfg),"cfg":cfg,"noise_seed":noise_seed,"budget":budget,"method":"Random2_mean",
                    "pair":"all_pairs_mean","max_cap_relative_error":float(np.mean(pe[bi])),"holdout_worst_relative_error":float("nan")})
                rows.append({"split":split_for(cfg),"cfg":cfg,"noise_seed":noise_seed,"budget":budget,"method":"All_E5",
                    "pair":"all5","max_cap_relative_error":ae[bi],"holdout_worst_relative_error":max(core.holdout_event_score(case,e,fit_events(case,dev,budget))["cap_increment_relative_error"] for e in hold)})
                selections.append([len(features),bi,choice["Fisher_D"],choice["Fisher_A"],choice["Fisher_E"],cepr,choice["Fixed_E3"],choice["Oracle"]])
            features.append(feats); pair_errors.append(pe); all_errors.append(ae); splits.append(split_for(cfg)); base_ids.append(cfg); truths.append(truth)
        print(f"LAB53_CFG_OK cfg={cfg:02d} split={split_for(cfg)} instances={args.noise_seeds}",flush=True)
    X=np.stack(features); P=np.stack(pair_errors); A=np.stack(all_errors)
    assert X.shape[0]==12*args.noise_seeds and np.isfinite(X).all() and np.isfinite(P).all() and np.isfinite(A).all()
    np.savez_compressed(LAB/"DATASET.npz",features=X,pair_errors=P,all_errors=A,splits=np.asarray(splits),base_ids=np.asarray(base_ids),
        truths_pF=np.stack(truths),budgets=np.asarray(BUDGETS),pairs=np.asarray(PAIRS),selections=np.asarray(selections,dtype=int))
    write_csv(LAB/"RESULTS.csv",rows)
    summary={}
    for split in ("test","ood"):
        summary[split]={}
        for budget in BUDGETS:
            summary[split][str(budget)]={}
            for method in sorted({r["method"] for r in rows}):
                v=np.asarray([r["max_cap_relative_error"] for r in rows if r["split"]==split and r["budget"]==budget and r["method"]==method])
                summary[split][str(budget)][method]={"p50":float(np.quantile(v,.5)),"p95":float(np.quantile(v,.95))}
    manifest={"experiment":LAB.name,"command":f"python scripts/run_benchmark.py --noise-seeds {args.noise_seeds}","instances":len(features),
        "split_counts":{s:splits.count(s) for s in sorted(set(splits))},"truth_used_by_estimator":False,"truth_used_by_oracle_only":True,
        "runtime_s":time.perf_counter()-start,"input_sha256":{f"cfg_{i:02d}.csv":hashlib.sha256((ANCHOR/f"cfg_{i:02d}.csv").read_bytes()).hexdigest() for i in range(1,13)}}
    (LAB/"SCORED_RESULTS.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    (LAB/"RUN_MANIFEST.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({"status":"ok","instances":len(features),"runtime_s":manifest["runtime_s"]}))
if __name__ == "__main__": main()
