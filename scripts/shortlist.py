#!/usr/bin/env python3
"""
Challenge 5 · 候选汇总与分类 / Consolidate all rescreen + contact data

把散在各批次 CSV 里的结果合成一张表，按提交策略分三类：

  A 类  两项都过（Δwt > 0.05 且 Δapo > 0.05）—— 三目标兼顾，优先
  B 类  肽依赖型（Δapo > 0.15，G12D > 0.75）—— 目标 1、3 强，目标 2 放弃
  C 类  高亲和力型（G12D > 0.85）—— 押目标 1

组合提交的理由：ΔipTM 是未经实验校准的代用指标，单押一类风险太大。

注意本脚本与 final_pick.py 的 B 类门槛不同，是**有意的两段式**：
这里用宽口径（G12D > 0.75）把所有值得一看的都列出来，供人工判断；
final_pick.py 收紧到 0.85，因为进入 20 条提交名单的设计必须自己站得住。
Deliberate two-stage gate — see final_pick.py.

只依赖标准库，登录节点直接跑。

用法 / Usage:
    python3 shortlist.py                     # 默认读 ~/20261018-bindcraft
    python3 shortlist.py --dir <路径> --csv shortlist.csv
"""

import os
import csv
import glob
import argparse


def read_rescreen(d):
    """所有 *_rescreen.csv -> {basename: row}"""
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "*_rescreen.csv"))):
        batch = os.path.basename(p).replace("_rescreen.csv", "")
        with open(p) as fh:
            for r in csv.DictReader(fh):
                b = os.path.basename(r["file"])
                r["batch"] = batch
                # 同一设计可能在多批里出现，保留 Δwt 更高的那次
                if b not in out or float(r["d_iptm_wt"]) > float(out[b]["d_iptm_wt"]):
                    out[b] = r
    return out


def read_contacts(d):
    """所有 *_contacts.csv -> {basename: row}"""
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
                    help="目录，含 *_rescreen.csv 与 *_contacts.csv / "
                         "dir holding *_rescreen.csv and *_contacts.csv "
                         "(default: $BINDER_RUN_DIR or cwd)")
    ap.add_argument("--csv", default="shortlist.csv")
    args = ap.parse_args()

    res = read_rescreen(args.dir)
    con = read_contacts(args.dir)
    print(f"反筛记录 {len(res)} 条，接触记录 {len(con)} 条")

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

    # ---------------------------------------------------------------- 分类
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
        print(f"{title}   共 {len(lst)} 条")
        print("=" * 104)
        print(f"{'G12D':>6} {'Δwt':>7} {'Δapo':>7} {'肽%':>6} {'接触':>5} "
              f"{'绝对肽':>6} {'长度':>4}  {'骨架':<14} 文件")
        for r in lst[:n]:
            print(f"{r['g12d']:6.3f} {r['d_wt']:+7.3f} {r['d_apo']:+7.3f} "
                  f"{r['pep_pct']:6.1f} {r['contacts']:5d} {r['pep_abs']:6.1f} "
                  f"{r['len']:4d}  {r['backbone']:<14} {r['file'][:44]}")

    show("A 类 · 两项都过 —— 三目标兼顾", A)
    show("B 类 · 肽依赖型（Δapo>0.15, G12D>0.75）", B, 15)
    show("C 类 · 高亲和力型（G12D>0.85）", C, 15)

    # ---------------------------------------------------------------- 骨架统计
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
    print("按骨架统计（命中 ≥1 或已测 ≥8 条的）")
    print("=" * 70)
    print(f"{'骨架':<16} {'已测':>4} {'命中':>4} {'最佳Δwt':>8} {'最佳Δapo':>9}")
    for k, v in sorted(bb.items(), key=lambda x: (-x[1]["hit"], -x[1]["best_wt"])):
        if v["hit"] or v["n"] >= 8:
            print(f"{k:<16} {v['n']:4d} {v['hit']:4d} "
                  f"{v['best_wt']:+8.3f} {v['best_apo']:+9.3f}")

    # ---------------------------------------------------------------- 写出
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
    print(f"\n已测设计共 {len(rows)} 条 -> A {len(A)} / B {len(B)} / C {len(C)}")
    print(f"写出 {out}")


if __name__ == "__main__":
    main()
