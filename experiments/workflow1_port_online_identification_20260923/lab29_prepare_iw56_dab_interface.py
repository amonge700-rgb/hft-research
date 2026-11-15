"""Prepare the 56-turn IW capacitance interface; reject non-passive lab L.

No DAB simulation is launched. The lab's 56x56 MAT inductance is audited, not
silently regularized into a different magnetic device.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import struct
import zipfile
import zlib
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
C_PATH = HERE / "LAB28_MAXWELL_C_20261019.csv"
LAB_ARCHIVE = Path(
    r"D:\微信文档\xwechat_files\[local-account]\msg\file\2026-10\最新3.27(1).zip"
)
MAT_SUFFIX = "EE_Transformer_Unit_Inductance_AllM.mat"
OUT_C = HERE / "LAB29_CNODE_IW56_20261020.csv"
OUT_AUDIT = HERE / "LAB29_IW56_INTERFACE_AUDIT_20261020.json"


def read_c() -> np.ndarray:
    with C_PATH.open(newline="", encoding="utf-8") as f:
        rows = [row for row in csv.reader(f) if row]
    assert rows[0][0] == "terminal"
    c = np.array([[float(v) for v in row[1:]] for row in rows[1:]])
    assert c.shape == (56, 56) and np.all(np.isfinite(c))
    return c


def read_lab_l() -> tuple[np.ndarray, str, int]:
    with zipfile.ZipFile(LAB_ARCHIVE) as z:
        matches = [name for name in z.namelist() if name.endswith(MAT_SUFFIX)]
        assert len(matches) == 1, matches
        name = matches[0]
        raw = z.read(name)
        crc = z.getinfo(name).CRC
    assert raw.startswith(b"MATLAB 5.0 MAT-file")
    kind, compressed_size = struct.unpack_from("<II", raw, 128)
    assert kind == 15 and compressed_size > 0
    data = zlib.decompress(raw[136 : 136 + compressed_size])
    assert struct.unpack_from("<II", data, 0) == (14, len(data) - 8)
    assert struct.unpack_from("<II", data, 24) == (5, 8)
    assert struct.unpack_from("<ii", data, 32) == (56, 56)
    assert data[44:45] == b"L"
    assert struct.unpack_from("<II", data, 48) == (9, 56 * 56 * 8)
    l = np.frombuffer(data, dtype="<f8", count=56 * 56, offset=56).reshape((56, 56), order="F").copy()
    assert np.all(np.isfinite(l))
    return l, name, crc


def main() -> None:
    c = read_c()
    l, l_name, l_crc = read_lab_l()

    # Same midpoint-potential map used in EXP-056, expanded from 4+4 to 28+28.
    d = np.zeros((58, 56))
    for node0, turn0 in ((0, 0), (29, 28)):
        for k in range(28):
            d[node0 + k, turn0 + k] = 0.5
            d[node0 + k + 1, turn0 + k] = 0.5
    cn = d @ c @ d.T
    rng = np.random.default_rng(20261020)
    u = rng.normal(size=58)
    energy_error = abs(u @ cn @ u - (d.T @ u) @ c @ (d.T @ u)) / abs(u @ cn @ u)
    assert np.linalg.eigvalsh((c + c.T) / 2).min() > 0
    assert energy_error < 1e-12

    diagonal = np.diag(l)
    ratio = np.abs(l) / np.sqrt(np.outer(diagonal, diagonal))
    np.fill_diagonal(ratio, 0)
    eigenvalues = np.linalg.eigvalsh((l + l.T) / 2)
    audit = {
        "source_C": str(C_PATH),
        "source_C_sha256": hashlib.sha256(C_PATH.read_bytes()).hexdigest(),
        "source_L_archive": str(LAB_ARCHIVE),
        "source_L_member": l_name,
        "source_L_crc32": f"{l_crc:08x}",
        "C_turn_shape": list(c.shape),
        "C_node_shape": list(cn.shape),
        "C_turn_min_eigen_F": float(np.linalg.eigvalsh((c + c.T) / 2).min()),
        "C_node_energy_relative_error": float(energy_error),
        "L_shape": list(l.shape),
        "L_symmetry_relative_error": float(np.linalg.norm(l - l.T) / np.linalg.norm(l)),
        "L_min_eigen_H": float(eigenvalues.min()),
        "L_negative_eigen_count": int(np.count_nonzero(eigenvalues < -1e-12)),
        "L_max_mutual_over_cauchy_bound": float(ratio.max()),
        "L_1_1_H": float(l[0, 0]),
        "L_2_2_H": float(l[1, 1]),
        "L_1_2_H": float(l[0, 1]),
        "L_1_2_principal_minor_H2": float(l[0, 0] * l[1, 1] - l[0, 1] ** 2),
        "status": "C_NODE_MATRIX_READY__SIMSCAPE_NOT_BUILT__FULL_DAB_BLOCKED_BY_NONPASSIVE_L",
    }
    np.savetxt(OUT_C, cn, delimiter=",", fmt="%.17e")
    OUT_AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
