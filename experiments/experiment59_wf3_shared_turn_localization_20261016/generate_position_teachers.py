"""Generate missing axial-position endpoints from a copy of the existing COMSOL model."""
from pathlib import Path
import hashlib
import json
import sys
import time

import mph
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "experiment45_comsol_teacher_validation_20261013"
sys.path.insert(0, str(OLD))
import verify_teachers as v

SOURCE = OLD / "models" / "open_baseline_dense5p0.mph"
LABELS = ["P1", "P2", "P3", "P4", "S1", "S2", "S3", "S4"]
PERM = np.array([3, 2, 1, 0, 7, 6, 5, 4])


def read_matrix(path):
    return np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(1, 9))


def write_progress(records):
    (HERE / "teacher_progress.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    start = time.monotonic()
    cache = HERE / "position_cache"
    cache.mkdir(exist_ok=True)
    records, data = [], {}
    c0 = read_matrix(OLD / "results" / "open_baseline_dense5p0" / "C.csv")
    l0 = read_matrix(OLD / "results" / "open_baseline_dense5p0" / "L.csv")
    for sign in (-1, 1):
        suffix = "minus" if sign < 0 else "plus"
        folder = OLD / "results" / f"P2_z_{suffix}_dense5p0"
        data[(1, sign)] = (read_matrix(folder / "C.csv"), read_matrix(folder / "L.csv"))
        records.append({"turn": "P2", "sign": sign, "origin": "existing_direct_FEM_5um", "path": str(folder)})
    client = mph.start(cores=6, version="6.4")
    original_positions = v.g.rectangle_positions
    for index in (0, 4, 5):
        for sign in (-1, 1):
            name = f"{LABELS[index]}_z_{'minus' if sign < 0 else 'plus'}"
            cached = cache / f"{name}.npz"
            if cached.exists():
                saved = np.load(cached)
                data[(index, sign)] = (saved["C"], saved["L"])
                records.append({"turn": LABELS[index], "sign": sign, "origin": "resumed_direct_FEM_cache"})
                continue
            tic = time.monotonic()
            model = client.load(SOURCE)
            def shifted(gps, gturn, zoff):
                primary, secondary = original_positions(gps, gturn, zoff)
                positions = list(primary + secondary)
                r, z = positions[index]
                positions[index] = (r, z + sign * 0.05)
                return positions[:4], positions[4:]
            v.g.rectangle_positions = shifted
            try:
                binding = v.geometry(model, 1.5, .25, 0, domain_scale=8, outer_ground=False)
            finally:
                v.g.rectangle_positions = original_positions
            comp = model.java.component("comp1")
            mesh = comp.mesh("mesh1")
            triangles = next(mesh.feature(str(t)) for t in mesh.feature().tags()
                             if str(mesh.feature(str(t)).getType()) == "FreeTri")
            size = triangles.feature("skin45")
            size.selection().set([b for row in binding["bindings"] for b in row["boundaries"]])
            size.set("hmax", "5[um]"); size.set("hmin", ".5[um]")
            mesh.run()
            model.java.study("stdC2").feature("step1").set("activate", ["es", "on", "inductioncurrents", "off"])
            model.java.study("stdLMstat").feature("step1").set("activate", ["es", "off", "inductioncurrents", "on"])
            dc, dl = v.g.dataset(model, "dset1"), v.g.dataset(model, "dset3")
            c, l = np.zeros((8, 8)), np.zeros((8, 8))
            print("START_POSITION_FEM", name, "elements", mesh.getNumElem(), flush=True)
            for column in range(8):
                v.set_excitation(model, "V", np.eye(8)[column])
                model.java.study("stdC2").run()
                c[:, column] = np.asarray(model.evaluate([f"es.Q0_{i+1}" for i in range(8)], dataset=dc)).reshape(8)
                if column in (3, 7): print(name, "C", column + 1, flush=True)
            expressions = ["flux_" + label + "(2*pi*r*Aphi)/5e-7" for label in LABELS]
            for column in range(8):
                v.set_excitation(model, "I", np.eye(8)[column])
                model.java.study("stdLMstat").run()
                values = np.asarray(model.evaluate(expressions + ["mf.intWm"], dataset=dl)).reshape(9)
                l[:, column] = values[:8]
                assert abs(l[column, column] / (2 * values[8]) - 1) < 1e-5
                if column in (3, 7): print(name, "L", column + 1, flush=True)
            assert np.isfinite(c).all() and np.isfinite(l).all()
            assert np.linalg.norm(c - c.T) / np.linalg.norm(c) < 1e-5
            assert np.linalg.norm(l - l.T) / np.linalg.norm(l) < 1e-5
            assert np.linalg.eigvalsh((c + c.T) / 2).min() > 0
            assert np.linalg.eigvalsh((l + l.T) / 2).min() > 0
            np.savez(cached, C=c, L=l)
            row = {"turn": LABELS[index], "sign": sign, "origin": "new_direct_FEM_5um",
                   "seconds": time.monotonic() - tic, "elements": int(mesh.getNumElem()), "binding": binding}
            (cache / f"{name}.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
            records.append(row); data[(index, sign)] = (c, l)
            write_progress(records)
            client.remove(model)
            print("DONE_POSITION_FEM", name, row["seconds"], flush=True)
    source_keys = list(data)
    for index, sign in source_keys:
        reflected = int(PERM[index])
        c, l = data[(index, sign)]
        data[(reflected, -sign)] = (c[np.ix_(PERM, PERM)], l[np.ix_(PERM, PERM)])
        records.append({"turn": LABELS[reflected], "sign": -sign, "origin": "axial_reflection_derived_not_independent_FEM",
                        "source_turn": LABELS[index], "source_sign": sign, "permutation": PERM.tolist()})
    keys = [(index, sign) for index in range(8) for sign in (-1, 1)]
    assert all(key in data for key in keys)
    np.savez(HERE / "position_teachers.npz", C0=c0, L0=l0,
             C=np.stack([data[k][0] for k in keys]), L=np.stack([data[k][1] for k in keys]),
             turn=np.array([k[0] for k in keys]), sign=np.array([k[1] for k in keys]))
    receipt = {"status": "six_new_direct_FEM_endpoints_and_reflected_family_complete",
               "source_model": str(SOURCE), "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
               "new_direct_FEM_count": 6, "existing_direct_FEM_count": 2, "derived_reflection_count": 8,
               "baseline_mesh_um": 5, "seconds": time.monotonic() - start, "records": records,
               "scope": "fixed symmetric ideal geometry, uniform axial single-turn shifts, not independent hardware"}
    (HERE / "teacher_manifest.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print("POSITION_TEACHERS_COMPLETE", receipt["seconds"], flush=True)


if __name__ == "__main__":
    main()
