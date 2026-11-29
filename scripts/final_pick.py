#!/usr/bin/env python3
"""
Challenge 5 · 最终 20 条的组装

合并所有反筛来源（*_rescreen.csv 与 mpnn*.csv，两种表结构不同但都有 seq 列），
按序列去重，分 A/B/C 三类，再按组合策略选出 20 条，输出可直接上传的 CSV。

组合策略的理由：ΔipTM 是未经实验校准的代用指标，单押一类风险过大。
同时限制每个骨架的名额——若全部来自一两个骨架，那个结合模式一旦在实验里
不成立，整份提交就全废。

  A 类  Δwt > 0.05 且 Δapo > 0.05            三目标兼顾
  B 类  Δapo > 0.15 且 G12D > 0.85           高亲和力 + 肽依赖
  C 类  G12D 最高                             纯押目标 1

B 类门槛比 shortlist.py 的 0.75 严，这是有意的：shortlist 是探查用的
宽口径清单，这里是最终提交，每一条都要自己站得住。
Deliberately stricter than shortlist.py — see that file.

只依赖标准库。

用法:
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
    """两种表结构合并，按 seq 去重；同一序列保留 Δwt 更高的记录"""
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
                    help="目录，含各批 rescreen/mpnn CSV / dir holding the "
                         "rescreen and mpnn CSVs (default: $BINDER_RUN_DIR or cwd)")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--max-per-backbone", type=int, default=4)
    ap.add_argument("--min-g12d", type=float, default=0.65,
                    help="低于此 G12D 的不进最终名单（目标 1 没戏）/ "
                         "floor on absolute G12D i_pTM; below this the design "
                         "is not predicted to bind at all, so no amount of "
                         "selectivity saves it")
    # --- 分类门槛 / class gates ------------------------------------------
    # 这些数字是人定的，不是拟合出来的。ΔipTM 从未对实验校准过
    # （实验结果 2027 年 1 月才公布），所以它们是风险配置，不是预测。
    # These are judgement calls, not fitted values: ΔipTM has never been
    # calibrated against experiment, so the gates allocate risk rather than
    # predict affinity.
    ap.add_argument("--a-dwt", type=float, default=0.05,
                    help="A 类对 WT 的最小 ΔipTM。0.05 约为同条件重复的噪声水平"
                         " / A-class min ΔipTM vs WT; 0.05 is about the "
                         "run-to-run noise floor observed on repeats")
    ap.add_argument("--a-dapo", type=float, default=0.05,
                    help="A 类对无肽 MHC 的最小 ΔipTM / A-class min ΔipTM vs apo")
    ap.add_argument("--b-dapo", type=float, default=0.15,
                    help="B 类要求明显的肽依赖性，门槛比 A 高三倍 / "
                         "B-class demands clear peptide dependence")
    ap.add_argument("--b-g12d", type=float, default=0.85,
                    help="B 类放弃突变特异性，所以亲和力必须够强才值得一个名额 / "
                         "B-class gives up on mutant specificity, so affinity "
                         "has to earn the slot. Deliberately stricter than "
                         "shortlist.py's 0.75 exploration gate")
    ap.add_argument("--c-g12d", type=float, default=0.85,
                    help="C 类纯押目标 1 / C-class bets on affinity alone")
    ap.add_argument("--out", default="submission_kras.csv")
    args = ap.parse_args()

    rows = [r for r in load_all(args.dir) if r["seq"]]
    print(f"合并后唯一序列 {len(rows)} 条")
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
    print(f"候选池  A {len(A)} / B {len(B)} / C {len(C)}"
          f"   (G12D >= {args.min_g12d})")

    # ---------------------------------------------- 按配额与骨架上限挑选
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
    # 没填满就放宽骨架上限再补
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
    print(f"最终 {len(picked)} 条")
    print("=" * 112)
    print(f"{'#':>2} {'类':>2} {'G12D':>6} {'Δwt':>7} {'Δapo':>7} {'i_pAE':>6} "
          f"{'长度':>4} {'Cys':>3}  {'骨架':<14} 来源设计")
    for i, r in enumerate(picked, 1):
        print(f"{i:2d} {r['cls']:>2} {r['g12d']:6.3f} {r['d_wt']:+7.3f} "
              f"{r['d_apo']:+7.3f} {r['ipae']:6.3f} {r['len']:4d} {r['cys']:3d}  "
              f"{r['backbone']:<14} {r['name'][:40]}")

    print("\n骨架分布:")
    for b, n in sorted(per_bb.items(), key=lambda x: -x[1]):
        if n:
            print(f"  {b:<16} {n}")
    ncys = sum(1 for r in picked if r["cys"])
    if ncys:
        print(f"\n!! {ncys} 条含半胱氨酸——表达时可能形成非预期二硫键，考虑替换")

    # ---------------------------------------------- 写出提交文件
    out = os.path.join(args.dir, args.out)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "sequence", "molecule_class"])
        for i, r in enumerate(picked, 1):
            w.writerow([f"JH_KRASG12D_{r['cls']}{i:02d}_{r['backbone']}",
                        r["seq"], "single_chain"])
    print(f"\n写出 {out}（name, sequence, molecule_class）")

    det = out.replace(".csv", "_detail.csv")
    with open(det, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(picked[0].keys()))
        w.writeheader()
        w.writerows(picked)
    print(f"写出 {det}（含全部指标，供 methodology 引用）")


if __name__ == "__main__":
    main()
