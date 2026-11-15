"""Read-only comparison of the saved COMSOL Maxwell matrix and lab workbook.

Run with the bundled Python runtime. No COMSOL solve or workbook modification.
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
from openpyxl import load_workbook


HERE = Path(__file__).resolve().parent
MATRIX = HERE / "LAB28_MAXWELL_C_20261019.csv"
ARCHIVE = Path(
    r"D:\微信文档\xwechat_files\[local-account]\msg\file\2026-10\最新3.27(1).zip"
)
WORKBOOK_SUFFIX = "高频变压器详细电容参数汇总.xlsx"


def stats(rows):
    lab = np.array([row[2] for row in rows], dtype=float)
    fe = np.array([row[3] for row in rows], dtype=float)
    ratio = fe / lab
    rel = (fe - lab) / lab
    return {
        "count": len(rows),
        "lab_sum_pF": float(lab.sum()),
        "fe_sum_pF": float(fe.sum()),
        "median_abs_relative_error": float(np.median(np.abs(rel))),
        "max_abs_relative_error": float(np.max(np.abs(rel))),
        "median_fe_over_lab": float(np.median(ratio)),
        "min_fe_over_lab": float(np.min(ratio)),
        "max_fe_over_lab": float(np.max(ratio)),
        "pearson_r": float(np.corrcoef(lab, fe)[0, 1]),
        "examples": [
            {"pair": pair, "lab_pF": lab_value, "fe_pF": fe_value}
            for _, pair, lab_value, fe_value in rows[:3]
        ],
        "fe_less_than_lab_count": int(np.sum(fe < lab)),
    }


def main():
    with MATRIX.open(newline="", encoding="utf-8") as f:
        records = list(csv.reader(f))
    c = np.array([[float(x) for x in row[1:]] for row in records[1:] if row]) * 1e12
    assert c.shape == (56, 56)

    with zipfile.ZipFile(ARCHIVE) as z:
        matches = [n for n in z.namelist() if n.endswith(WORKBOOK_SUFFIX)]
        assert len(matches) == 1, matches
        wb = load_workbook(io.BytesIO(z.read(matches[0])), read_only=True, data_only=False)
        sheet_rows = [list(s.values) for s in wb.worksheets]
        formula_count = sum(
            isinstance(v, str) and v.startswith("=")
            for rows in sheet_rows
            for row in rows
            for v in row
        )

    ground = []
    for row in sheet_rows[0][1:]:
        i, value = int(row[1]), float(row[2])
        ground.append((i, f"{i}-ground", value, float(c[i - 1, :].sum())))
    adjacent = []
    for row in sheet_rows[1][1:]:
        match = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", str(row[2]))
        assert match, row
        i, j = map(int, match.groups())
        adjacent.append((i, f"{i}-{j}", float(row[3]), float(-c[i - 1, j - 1])))
    cross = []
    for row in sheet_rows[2][1:]:
        i, j = int(row[1]), int(row[2])
        cross.append((i, f"{i}-{j}", float(row[4]), float(-c[i - 1, j - 1])))

    assert (len(ground), len(adjacent), len(cross)) == (56, 54, 28)
    selected = {tuple(map(int, row[1].split("-"))) for row in adjacent + cross}
    all_edges = [(-c[i, j], (i + 1, j + 1)) for i in range(56) for j in range(i + 1, 56)]
    omitted = [(value, pair) for value, pair in all_edges if pair not in selected]
    result = {
        "matrix_path": str(MATRIX),
        "workbook_archive": str(ARCHIVE),
        "workbook_member": matches[0],
        "workbook_formula_count": formula_count,
        "groups": {
            "ground": stats(ground),
            "adjacent": stats(adjacent),
            "cross": stats(cross),
        },
        "sparse_table_coverage": {
            "selected_pair_count": len(selected),
            "all_pair_count": len(all_edges),
            "selected_mutual_sum_pF": float(sum(v for v, pair in all_edges if pair in selected)),
            "omitted_mutual_sum_pF": float(sum(v for v, _ in omitted)),
            "largest_omitted": [
                {"pair": f"{pair[0]}-{pair[1]}", "mutual_pF": float(value)}
                for value, pair in sorted(omitted, reverse=True)[:5]
            ],
        },
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
