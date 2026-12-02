#!/usr/bin/env python3
"""
Challenge 5 · Consolidate rescreen + contact data / 候选汇总与分类

Pulls the results scattered across per-batch CSVs into one table and sorts them
into three classes:

  class A  both gates passed (Δwt > 0.05 and Δapo > 0.05) — all three objectives
  class B  peptide-dependent (Δapo > 0.15, G12D > 0.75) — objectives 1 and 3
  class C  high affinity (G12D > 0.85) — objective 1 alone

Why a mixed submission: ΔipTM is an uncalibrated surrogate, so betting everything
on one class is the mistake that cannot be recovered from.

The B gate here is looser than final_pick.py's — this is a deliberate two-stage
design. This script is the exploration view and is meant to surface everything
worth a human look; final_pick.py tightens to 0.85 because a design taking one of
twenty submission slots has to stand on its own.
本脚本与 final_pick.py 的 B 类门槛不同，是有意的两段式。

Standard library only; runs on a login node. / 只依赖标准库，登录节点直接跑。

Usage / 用法:
    python3 shortlist.py                     # reads $BINDER_RUN_DIR or cwd
    python3 shortlist.py --dir <path> --csv shortlist.csv
"""

import os
import csv
import glob
import argparse


def read_rescreen(d):
    """All *_rescreen.csv -> {basename: row}."""
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "*_rescreen.csv"))):
        batch = os.path.basename(p).replace("_rescreen.csv", "")
        with open(p) as fh:
            for r in csv.DictReader(fh):
                b = os.path.basename(r["file"])
                r["batch"] = batch
                # a design can appear in several batches; keep the higher Δwt
                if b not in out or float(r["d_iptm_wt"]) > float(out[b]["d_iptm_wt"]):
                    out[b] = r
    return out


def read_contacts(d):
    """All *_contacts.csv -> {basename: row}."""
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "*_contacts.csv"))):
        with open(p) as fh:
            for r in csv.DictReader(fh):
                out[os.path.basename(r["file"])] = r
    return out


def backbone(name):
    """KRASG12D_B_l99_s10531_mpnn19_model2.pdb -> l99_s10531

    Strip the extension first: a trajectory-level file is named
    KRASG12D_B_l58_s579619.pdb, so without the strip it would key as
    'l58_s579619.pdb' and be counted as a backbone separate from its own
    MPNN children. Keep this identical to final_pick.backbone_of().
    """
    p = os.path.basename(name).replace(".pdb", "").split("_")
    return f"{p[2]}_{p[3]}" if len(p) > 3 else name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.environ.get("BINDER_RUN_DIR", "."),
                    help="dir holding *_rescreen.csv and *_contacts.csv / 含这两类 CSV 的目录 "
                         "dir holding *_rescreen.csv and *_contacts.csv "
                         "(default: $BINDER_RUN_DIR or cwd)")
    ap.add_argument("--csv", default="shortlist.csv")
    args = ap.parse_args()

    res = read_rescreen(args.dir)
    con = read_contacts(args.dir)
    print(f"{len(res)} rescreen records, {len(con)} contact records / 反筛与接触记录")

    rows = []
    for b, r in res.items():
        c = con.get(b, {})
        pep_pct = float(c.get("pep_pct", 0) or 0)
        ncon = int(c.get("contacts", 0) or 0)
        rows.append({
            "file": b,
            "backbone": backbone(b),
            "batch": r["batch"],
            "len": int(r["len"]),
            "seq": r["seq"],
            "g12d": float(r["g12d_i_ptm"]),
            "wt": float(r["wt_i_ptm"]),
            "apo": float(r["apo_i_ptm"]),
            "d_wt": float(r["d_iptm_wt"]),
            "d_apo": float(r["d_iptm_apo"]),
            "g12d_ipae": float(r["g12d_i_pae"]),
            "pep_pct": pep_pct,
            "contacts": ncon,
            "pep_abs": round(pep_pct * ncon / 100.0, 1),
        })

    # ------------------------------------------------------- classification
    A = [r for r in rows if r["d_wt"] > 0.05 and r["d_apo"] > 0.05]
    A.sort(key=lambda r: -min(r["d_wt"], r["d_apo"]))

    inA = {r["file"] for r in A}
    B = [r for r in rows if r["file"] not in inA
         and r["d_apo"] > 0.15 and r["g12d"] > 0.75]
    B.sort(key=lambda r: -r["d_apo"])

    inAB = inA | {r["file"] for r in B}
    C = [r for r in rows if r["file"] not in inAB and r["g12d"] > 0.85]
    C.sort(key=lambda r: -r["g12d"])

    def show(title, lst, n=25):
        print("\n" + "=" * 104)
        print(f"{title}   n={len(lst)}")
        print("=" * 104)
        print(f"{'G12D':>6} {'Δwt':>7} {'Δapo':>7} {'pep%':>6} {'cont':>5} "
              f"{'pepAbs':>6} {'len':>4}  {'backbone':<14} file")
        for r in lst[:n]:
            print(f"{r['g12d']:6.3f} {r['d_wt']:+7.3f} {r['d_apo']:+7.3f} "
                  f"{r['pep_pct']:6.1f} {r['contacts']:5d} {r['pep_abs']:6.1f} "
                  f"{r['len']:4d}  {r['backbone']:<14} {r['file'][:44]}")

    show("Class A · both gates passed — all three objectives / 三目标兼顾", A)
    show("Class B · peptide-dependent (Δapo>0.15, G12D>0.75) / 肽依赖型", B, 15)
    show("Class C · high affinity (G12D>0.85) / 高亲和力型", C, 15)

    # -------------------------------------------------- per-backbone summary
    bb = {}
    for r in rows:
        k = r["backbone"]
        bb.setdefault(k, {"n": 0, "hit": 0, "best_wt": -9, "best_apo": -9})
        bb[k]["n"] += 1
        if r["d_wt"] > 0.05 and r["d_apo"] > 0.05:
            bb[k]["hit"] += 1
        bb[k]["best_wt"] = max(bb[k]["best_wt"], r["d_wt"])
        bb[k]["best_apo"] = max(bb[k]["best_apo"], r["d_apo"])

    print("\n" + "=" * 70)
    print("Per backbone, where hits >=1 or tested >=8 / 按骨架统计")
    print("=" * 70)
    print(f"{'backbone':<16} {'n':>4} {'hits':>4} {'bestΔwt':>8} {'bestΔapo':>9}")
    for k, v in sorted(bb.items(), key=lambda x: (-x[1]["hit"], -x[1]["best_wt"])):
        if v["hit"] or v["n"] >= 8:
            print(f"{k:<16} {v['n']:4d} {v['hit']:4d} "
                  f"{v['best_wt']:+8.3f} {v['best_apo']:+9.3f}")

    # ----------------------------------------------------------- write out
    out = os.path.join(args.dir, args.csv)
    allr = A + B + C
    seen, final = set(), []
    for r in allr:
        if r["file"] not in seen:
            seen.add(r["file"])
            final.append(r)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(final[0].keys()))
        w.writeheader()
        w.writerows(final)
    print(f"\n{len(rows)} designs tested -> A {len(A)} / B {len(B)} / C {len(C)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
