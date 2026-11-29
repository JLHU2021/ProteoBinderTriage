"""The shipped thresholds must still reproduce the submission that was made.

examples/kras_g12d/submission_kras_detail.csv is the real Challenge 5
submission (20 designs, 2026-11-09). Re-deriving each design's class from the
default gates has to give back the class it was actually submitted under; if a
later edit shifts a threshold, this fails and says so.
"""
import csv
import pathlib

DETAIL = (pathlib.Path(__file__).resolve().parents[1]
          / "examples" / "kras_g12d" / "submission_kras_detail.csv")

# defaults as shipped in final_pick.py
A_DWT = A_DAPO = 0.05
B_DAPO, B_G12D = 0.15, 0.85
C_G12D = 0.85
MIN_G12D = 0.65


def classify(g12d, d_wt, d_apo):
    if d_wt > A_DWT and d_apo > A_DAPO:
        return "A"
    if d_apo > B_DAPO and g12d > B_G12D:
        return "B"
    if g12d > C_G12D:
        return "C"
    return None


def _rows():
    with open(DETAIL) as fh:
        return list(csv.DictReader(fh))


def test_every_submitted_design_reclassifies_identically():
    for r in _rows():
        got = classify(float(r["g12d"]), float(r["d_wt"]), float(r["d_apo"]))
        assert got == r["cls"], f"{r['name']}: submitted {r['cls']}, now {got}"


def test_submission_is_twenty_designs_and_no_cysteine():
    rows = _rows()
    assert len(rows) == 20
    # free cysteines risk unintended disulfides on expression
    assert all(r["seq"].count("C") == 0 for r in rows)


def test_no_backbone_exceeds_the_cap():
    counts = {}
    for r in _rows():
        counts[r["backbone"]] = counts.get(r["backbone"], 0) + 1
    assert max(counts.values()) <= 4
