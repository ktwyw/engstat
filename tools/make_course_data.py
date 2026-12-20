"""Write the synthetic course data file(s) into src/engstat/data (reproducible: fixed random seed).

Run from the repository root:  python tools/make_course_data.py
"""
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "src" / "engstat" / "data"

# Tensile tests of steel bar from three suppliers - deliberately messy, with known truth:
# yield strength ~ N(382, 8), N(391, 7), N(368, 9) MPa for suppliers A, B, C; 30 specimens each.
rng = np.random.default_rng(15)
truth = {"A": (382.0, 8.0), "B": (391.0, 7.0), "C": (368.0, 9.0)}
labels = {"A": ["A", "A", "a", "Supplier A"], "B": ["B", " B", "B ", "b"], "C": ["C", "C", "c", "Supplier C"]}
rows, n = [], 0
for sup, (mu, sd) in truth.items():
    values = rng.normal(mu, sd, 30)
    for i, v in enumerate(values):
        n += 1
        label = labels[sup][rng.integers(0, 4)]
        date = f"2026-0{3 + i // 10}-{1 + (i % 10) * 3:02d}"
        unit, txt = "MPa", f"{v:.1f}"
        if sup == "C" and i >= 20:                  # the last ten C certificates are in ksi
            unit, txt = "ksi", f"{v / 6.894757:.2f}"
        if sup == "A" and i == 7:
            txt = f"{v * 10:.0f}"                    # decimal point lost when typing: e.g. 3820 instead of 382.0
        if (sup, i) in (("B", 4), ("C", 12)):
            txt = "" if sup == "B" else "n/a"          # missing results
        rows.append(f"TS-{n:03d},{label},{date},{txt},{unit}")
rows.insert(12, rows[11])                              # a row entered twice
rows.insert(50, rows[49])
header = [
    "# [SYNTHETIC TEACHING DATASET] Tensile test certificates, steel bar S355 grade, three suppliers (seed=15)",
    "# Minimum specified yield strength: 355 MPa (spec), 1 ksi = 6.894757 MPa",
    "specimen_id,supplier,test_date,yield_strength,unit",
]
(OUT / "tensile_tests_messy.csv").write_text("\n".join(header + rows) + "\n", encoding="utf-8")
print(f"wrote tensile_tests_messy.csv ({len(rows)} data rows)")
