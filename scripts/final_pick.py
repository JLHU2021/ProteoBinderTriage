#!/usr/bin/env python3
"""
Challenge 5 · Assemble the final 20 designs / 最终 20 条的组装

Merges every counter-screen source (*_rescreen.csv and mpnn*.csv, two different
table shapes that both carry a seq column), de-duplicates by sequence, sorts into
classes A/B/C and picks 20 under an explicit quota. Writes an upload-ready CSV.

Why a mixed submission rather than the top 20 by one number: ΔipTM has never been
calibrated against experiment. It is a surrogate, so betting all twenty slots on
one reading of it is the one mistake that cannot be recovered from. The per-backbone
cap exists for the same reason — if every design comes from one or two backbones and
that binding mode is wrong in the lab, the whole submission returns nothing.

  class A  Δwt > 0.05 and Δapo > 0.05      all three objectives
  class B  Δapo > 0.15 and G12D > 0.85     affinity + peptide dependence
  class C  highest G12D                     affinity alone

The B gate is stricter than shortlist.py's 0.75 on purpose: shortlist is the wide
exploration view, this is the final submission and every design has to stand on its
own. Deliberately stricter than shortlist.py — see that file.

B 类门槛比 shortlist.py 的 0.75 严，这是有意的两段式。

Standard library only. / 只依赖标准库。

Usage / 用法:
    python3 final_pick.py
    python3 final_pick.py --n 20 --max-per-backbone 4 --min-g12d 0.65
"""

import os
import csv
import glob
import argparse
from collections import defaultdict


def backbone_of(name):
    """KRASG12D_B_l99_s10531_mpnn19_model2(.pdb) -> l99_s10531"""
    p = os.path.basename(name).replace(".pdb", "").split("_")
    return f"{p[2]}_{p[3]}" if len(p) > 3 else name


def load_all(d):
    """Merge both table shapes, de-duplicate by seq, keep the higher Δwt."""
    rows = {}

    def put(seq, rec):
        if not seq:
            return
        old = rows.get(seq)
        if old is None or rec["d_wt"] > old["d_wt"]:
            rows[seq] = rec

    for p in sorted(glob.glob(os.path.join(d, "*_rescreen.csv"))):
        src = os.path.basename(p).replace("_rescreen.csv", "")
        for r in csv.DictReader(open(p)):
            put(r.get("seq", ""), {
                "name": os.path.basename(r["file"]).replace(".pdb", ""),
                "backbone": backbone_of(r["file"]),
                "src": src, "seq": r.get("seq", ""), "len": int(r["len"]),
                "g12d": float(r["g12d_i_ptm"]), "wt": float(r["wt_i_ptm"]),
                "apo": float(r["apo_i_ptm"]),
                "d_wt": float(r["d_iptm_wt"]), "d_apo": float(r["d_iptm_apo"]),
                "ipae": float(r.get("g12d_i_pae", 0) or 0),
            })

    for p in sorted(glob.glob(os.path.join(d, "mpnn*.csv"))):
        src = os.path.basename(p).replace(".csv", "")
        for r in csv.DictReader(open(p)):
            traj = r["trajectory"]
            put(r.get("seq", ""), {
                "name": f"{traj}_mpnn{r['mpnn']}",
                "backbone": backbone_of(traj + "_x_x"),
                "src": src, "seq": r.get("seq", ""), "len": int(r["len"]),
                "g12d": float(r["g12d_i_ptm"]), "wt": float(r["wt_i_ptm"]),
                "apo": float(r["apo_i_ptm"]),
                "d_wt": float(r["d_iptm_wt"]), "d_apo": float(r["d_iptm_apo"]),
                "ipae": float(r.get("g12d_i_pae", 0) or 0),
            })
    return list(rows.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.environ.get("BINDER_RUN_DIR", "."),
                    help="dir holding the rescreen and mpnn CSVs / 含各批 CSV 的目录 "
                         "rescreen and mpnn CSVs (default: $BINDER_RUN_DIR or cwd)")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--max-per-backbone", type=int, default=4)
    ap.add_argument("--min-g12d", type=float, default=0.65,
                    help="floor on absolute G12D i_pTM / 低于此值不进最终名单: "
                         "floor on absolute G12D i_pTM; below this the design "
                         "is not predicted to bind at all, so no amount of "
                         "selectivity saves it")
    # --- class gates / 分类门槛 ------------------------------------------
    # These are judgement calls, not fitted values. ΔipTM has never been
    # calibrated against experiment (results are published January 2027), so
    # the gates allocate risk rather than predict affinity.
    # These are judgement calls, not fitted values: ΔipTM has never been
    # calibrated against experiment, so the gates allocate risk rather than
    # predict affinity.
    ap.add_argument("--a-dwt", type=float, default=0.05,
                    help="A-class min ΔipTM vs WT; 0.05 is about the run-to-run noise floor"
                         " / A-class min ΔipTM vs WT; 0.05 is about the "
                         "run-to-run noise floor observed on repeats")
    ap.add_argument("--a-dapo", type=float, default=0.05,
                    help="A-class min ΔipTM vs peptide-free MHC / 对无肽 MHC")
    ap.add_argument("--b-dapo", type=float, default=0.15,
                    help="B-class demands clear peptide dependence, 3x the A gate / "
                         "B-class demands clear peptide dependence")
    ap.add_argument("--b-g12d", type=float, default=0.85,
                    help="B-class gives up mutant specificity, so affinity must earn the slot / "
                         "B-class gives up on mutant specificity, so affinity "
                         "has to earn the slot. Deliberately stricter than "
                         "shortlist.py's 0.75 exploration gate")
    ap.add_argument("--c-g12d", type=float, default=0.85,
                    help="C-class bets on affinity alone / 纯押目标 1")
    ap.add_argument("--out", default="submission_kras.csv")
    args = ap.parse_args()

    rows = [r for r in load_all(args.dir) if r["seq"]]
    print(f"unique sequences after merge / 合并后唯一序列: {len(rows)}")
    for r in rows:
        r["cys"] = r["seq"].count("C")

    ok = [r for r in rows if r["g12d"] >= args.min_g12d
          and 10 <= r["len"] <= 250]
    A = sorted([r for r in ok if r["d_wt"] > args.a_dwt and r["d_apo"] > args.a_dapo],
               key=lambda r: -min(r["d_wt"], r["d_apo"]))
    inA = {r["seq"] for r in A}
    B = sorted([r for r in ok if r["seq"] not in inA
                and r["d_apo"] > args.b_dapo and r["g12d"] > args.b_g12d],
               key=lambda r: -r["d_apo"])
    inAB = inA | {r["seq"] for r in B}
    C = sorted([r for r in ok if r["seq"] not in inAB and r["g12d"] > args.c_g12d],
               key=lambda r: -r["g12d"])
    print(f"candidate pool / 候选池  A {len(A)} / B {len(B)} / C {len(C)}"
          f"   (G12D >= {args.min_g12d})")

    # ------------------------------- pick under the quota and backbone cap
    quota = [("A", A, max(1, args.n * 6 // 10)),
             ("B", B, max(1, args.n * 25 // 100)),
             ("C", C, args.n)]
    picked, per_bb = [], defaultdict(int)
    for tag, pool, lim in quota:
        took = 0
        for r in pool:
            if len(picked) >= args.n or took >= lim:
                break
            if per_bb[r["backbone"]] >= args.max_per_backbone:
                continue
            r["cls"] = tag
            picked.append(r)
            per_bb[r["backbone"]] += 1
            took += 1
    # if the quota did not fill, relax the per-backbone cap and top up
    if len(picked) < args.n:
        seen = {r["seq"] for r in picked}
        for tag, pool, _ in quota:
            for r in pool:
                if len(picked) >= args.n:
                    break
                if r["seq"] in seen:
                    continue
                r["cls"] = tag
                picked.append(r)
                seen.add(r["seq"])
                per_bb[r["backbone"]] += 1

    print("\n" + "=" * 112)
    print(f"final selection / 最终 {len(picked)} 条")
    print("=" * 112)
    print(f"{'#':>2} {'cls':>3} {'G12D':>6} {'Δwt':>7} {'Δapo':>7} {'i_pAE':>6} "
          f"{'len':>4} {'Cys':>3}  {'backbone':<14} source design")
    for i, r in enumerate(picked, 1):
        print(f"{i:2d} {r['cls']:>3} {r['g12d']:6.3f} {r['d_wt']:+7.3f} "
              f"{r['d_apo']:+7.3f} {r['ipae']:6.3f} {r['len']:4d} {r['cys']:3d}  "
              f"{r['backbone']:<14} {r['name'][:40]}")

    print("\nbackbone distribution / 骨架分布:")
    for b, n in sorted(per_bb.items(), key=lambda x: -x[1]):
        if n:
            print(f"  {b:<16} {n}")
    ncys = sum(1 for r in picked if r["cys"])
    if ncys:
        print(f"\n!! {ncys} designs contain cysteine; risk of unintended disulfides on "
              f"expression, consider substituting / 考虑替换")

    # ---------------------------------------------- write the submission
    out = os.path.join(args.dir, args.out)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "sequence", "molecule_class"])
        for i, r in enumerate(picked, 1):
            w.writerow([f"JH_KRASG12D_{r['cls']}{i:02d}_{r['backbone']}",
                        r["seq"], "single_chain"])
    print(f"\nwrote {out} (name, sequence, molecule_class)")

    det = out.replace(".csv", "_detail.csv")
    with open(det, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(picked[0].keys()))
        w.writeheader()
        w.writerows(picked)
    print(f"wrote {det} — every metric behind the decision, for the methodology text")


if __name__ == "__main__":
    main()
