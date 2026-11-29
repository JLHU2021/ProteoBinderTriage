#!/usr/bin/env python3
"""
Challenge 5 · 热点分析 / Hotspot analysis for KRAS G12D pMHC

目的 / Purpose:
  这道题的三个目标要求结合面以**肽**为主。贴在 a1/a2 螺旋上的设计
  会同时结合 WT 和空 MHC，三项全败。本脚本用 SASA 找出：
    (1) 肽上真正朝外的残基 —— 必须打的地方
    (2) 紧贴肽的槽沿残基 —— 可以辅助，但不能占主导
    (3) 禁区（b2m / a3 / 槽底）—— 绝不能碰

  The three objectives require a peptide-centric interface. A binder sitting
  on the a1/a2 helices binds WT and empty MHC too, failing all three.

自实现 Shrake-Rupley，只依赖 numpy。
Self-implemented Shrake-Rupley; numpy only.

用法 / Usage:
    python3 hotspots_pmhc.py targets/pmhc_g12d.pdb
    python3 hotspots_pmhc.py targets/pmhc_g12d.pdb --probe 1.4 --n-points 960
"""

import sys
import argparse
import numpy as np
from collections import OrderedDict

VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "SE": 1.90, "P": 1.80}
# Tien et al. 2013, theoretical max ASA
MAXASA = {
    "A": 129, "R": 274, "N": 195, "D": 193, "C": 167, "Q": 225, "E": 223,
    "G": 104, "H": 224, "I": 197, "L": 201, "K": 236, "M": 224, "F": 240,
    "P": 159, "S": 155, "T": 172, "W": 285, "Y": 263, "V": 174,
}
THREE2ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "MSE": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T",
    "TRP": "W", "TYR": "Y", "VAL": "V",
}
BACKBONE = {"N", "CA", "C", "O", "OXT"}


def load(path):
    coords, radii, meta = [], [], []
    for line in open(path, errors="replace"):
        if line[:6] not in ("ATOM  ", "HETATM"):
            continue
        name = line[12:16].strip()
        resname = line[17:20].strip()
        if resname not in THREE2ONE:
            continue
        ch = line[21]
        resseq = int(line[22:26])
        el = line[76:78].strip().upper() or name[0]
        if el == "H":
            continue
        coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
        radii.append(VDW.get(el, 1.70))
        meta.append((ch, resseq, resname, name))
    return np.array(coords), np.array(radii), meta


def sphere_points(n):
    """黄金螺旋 / golden-spiral points on unit sphere"""
    i = np.arange(0, n, dtype=float) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(phi)], axis=1)


def shrake_rupley(coords, radii, probe=1.4, n_points=960, chunk=400):
    """返回每个原子的 SASA (A^2)"""
    n = len(coords)
    R = radii + probe
    sph = sphere_points(n_points)
    areas = np.zeros(n)
    maxR = R.max()
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        sub = coords[s:e]
        # 邻居：中心距 < Ri + Rj
        d = np.linalg.norm(sub[:, None, :] - coords[None, :, :], axis=2)
        cutoff = R[s:e, None] + R[None, :]
        neigh_mask = (d < cutoff) & (d > 1e-6)
        for k in range(e - s):
            gi = s + k
            idx = np.where(neigh_mask[k])[0]
            test = coords[gi] + sph * R[gi]            # (P,3)
            if len(idx):
                dd = np.linalg.norm(test[:, None, :] - coords[idx][None, :, :], axis=2)
                buried = (dd < R[idx][None, :]).any(axis=1)
                frac = 1.0 - buried.mean()
            else:
                frac = 1.0
            areas[gi] = 4.0 * np.pi * R[gi] ** 2 * frac
    return areas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdb")
    ap.add_argument("--hla-chain", default="A")
    ap.add_argument("--b2m-chain", default="B")
    ap.add_argument("--pep-chain", default="C")
    ap.add_argument("--probe", type=float, default=1.4)
    ap.add_argument("--n-points", type=int, default=960)
    ap.add_argument("--rim-dist", type=float, default=6.0,
                    help="槽沿残基到肽的最大距离 / max dist from peptide (A)")
    ap.add_argument("--rim-rsa", type=float, default=25.0,
                    help="槽沿残基最小 RSA%% / min RSA for rim residues")
    args = ap.parse_args()

    coords, radii, meta = load(args.pdb)
    print(f"读入 / loaded: {len(coords)} 原子 atoms from {args.pdb}")

    print("计算 SASA（约 1-2 分钟）/ computing SASA ...")
    atom_sasa = shrake_rupley(coords, radii, args.probe, args.n_points)

    # ---- 按残基汇总 / aggregate per residue
    res = OrderedDict()
    for i, (ch, rs, rn, an) in enumerate(meta):
        k = (ch, rs)
        if k not in res:
            res[k] = {"resname": rn, "one": THREE2ONE[rn], "sasa": 0.0,
                      "sc_sasa": 0.0, "atoms": [], "idx": []}
        res[k]["sasa"] += atom_sasa[i]
        if an not in BACKBONE:
            res[k]["sc_sasa"] += atom_sasa[i]
        res[k]["atoms"].append(an)
        res[k]["idx"].append(i)
    for k, v in res.items():
        v["rsa"] = 100.0 * v["sasa"] / MAXASA.get(v["one"], 200)
        v["xyz"] = coords[v["idx"]]

    pep = [(k, v) for k, v in res.items() if k[0] == args.pep_chain]
    hla = [(k, v) for k, v in res.items() if k[0] == args.hla_chain]
    b2m = [(k, v) for k, v in res.items() if k[0] == args.b2m_chain]

    # ================================================== 1. 肽 / peptide
    print("\n" + "=" * 72)
    print("1. 肽的暴露情况 / peptide exposure"
          "   —— 结合面必须以这些残基为主")
    print("=" * 72)
    print(f"{'位置':>4} {'残基':>6} {'总SASA':>8} {'侧链SASA':>9} {'RSA%':>7}  判定 / verdict")
    pep_exposed = []
    for n, (k, v) in enumerate(pep, start=1):
        if v["rsa"] >= 25:
            verdict = "朝外 up   <<< 主要抓手"
        elif v["rsa"] >= 10:
            verdict = "半露 partial"
        else:
            verdict = "埋藏 buried (槽内)"
        if v["rsa"] >= 10:
            pep_exposed.append((n, k, v))
        print(f"P{n:<3d} {v['resname']}{k[1]:<4d} {v['sasa']:8.1f} "
              f"{v['sc_sasa']:9.1f} {v['rsa']:7.1f}  {verdict}")

    # P6 定位
    p6 = None
    for n, k, v in [(n, k, v) for n, (k, v) in enumerate(pep, start=1)]:
        if n == 6:
            p6 = (k, v)
    if p6 is None:
        sys.exit("!! 找不到肽第 6 位 / peptide P6 missing — 检查晶体是否缺坐标")
    p6k, p6v = p6
    print(f"\n突变位点 P6 = {p6v['resname']}{p6k[1]}  RSA {p6v['rsa']:.1f}%  "
          f"侧链 SASA {p6v['sc_sasa']:.1f} A^2")
    if p6v["sc_sasa"] < 10:
        print("   !! P6 侧链几乎完全埋藏 —— 直接接触 Asp6 很困难，")
        print("      特异性可能只能靠间接静电（见 Nat Commun 2022 的 TCR 结构）")
    else:
        print("   P6 侧链有可及面 —— 应尽量让设计直接接触其羧基")

    # P6 侧链原子坐标（用于算距离）
    p6_sc = np.array([coords[i] for i, (ch, rs, rn, an) in enumerate(meta)
                      if (ch, rs) == p6k and an not in BACKBONE])
    if len(p6_sc) == 0:
        p6_sc = p6v["xyz"]

    # ================================================== 2. 槽沿 / groove rim
    print("\n" + "=" * 72)
    print(f"2. 槽沿残基 / groove rim  (距肽 < {args.rim_dist} A, RSA >= {args.rim_rsa}%)")
    print("   —— 可作辅助接触，但不能让界面以这些为主")
    print("=" * 72)
    pep_xyz = np.vstack([v["xyz"] for k, v in pep])
    rim = []
    for k, v in hla:
        d = np.linalg.norm(v["xyz"][:, None, :] - pep_xyz[None, :, :], axis=2).min()
        if d < args.rim_dist and v["rsa"] >= args.rim_rsa:
            d6 = np.linalg.norm(v["xyz"][:, None, :] - p6_sc[None, :, :], axis=2).min()
            rim.append((k, v, d, d6))
    rim.sort(key=lambda x: x[3])
    print(f"{'残基':>8} {'RSA%':>7} {'距肽':>7} {'距P6侧链':>9}")
    for k, v, d, d6 in rim:
        print(f"{v['resname']}{k[1]:<5d} {v['rsa']:7.1f} {d:7.2f} {d6:9.2f}")
    print(f"共 {len(rim)} 个 / {len(rim)} rim residues")

    # ================================================== 3. 禁区 / forbidden
    print("\n" + "=" * 72)
    print("3. 禁区 / forbidden surface —— 设计不得接触")
    print("=" * 72)
    print(f"  b2m 链 {args.b2m_chain}: {len(b2m)} 残基 —— 三种构建体完全相同")
    a3 = [k for k, v in hla if k[1] >= 182]
    print(f"  a3 结构域 (HLA >= 182 近似): {len(a3)} 残基 —— 同上")
    print("  C 端 Twin-Strep 标签: 结合标签不计分（题目明确）")
    print("  这些在验收脚本里用作硬性排除条件，不在设计阶段做约束，")
    print("  所以热点必须压在肽上，让 hallucination 没有理由跑去别处。")

    # ================================================== 4. 热点输出
    print("\n" + "=" * 72)
    print("4. BindCraft 热点字符串 / hotspot strings")
    print("=" * 72)

    def span(keys):
        pts = np.vstack([res[k]["xyz"] for k in keys])
        return np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2).max()

    # --- set A: 以 Asp6 为中心 / Asp6-centred
    setA = [p6k]
    for n, k, v in pep_exposed:
        if k == p6k:
            continue
        d = np.linalg.norm(v["xyz"][:, None, :] - p6_sc[None, :, :], axis=2).min()
        if d < 10.0:
            setA.append(k)
    for k, v, d, d6 in rim[:3]:
        setA.append(k)
    sA = ",".join(f"{k[0]}{k[1]}" for k in setA)
    print(f"\n  组A / set A  (以 P6 为中心 / Asp6-centred)")
    print(f"    {sA}")
    print(f"    成员 {len(setA)} 个，跨度 {span(setA):.1f} A")

    # --- set B: 整条肽的暴露面 / whole peptide face
    setB = [k for n, k, v in pep_exposed]
    for k, v, d, d6 in rim[:2]:
        if k not in setB:
            setB.append(k)
    sB = ",".join(f"{k[0]}{k[1]}" for k in setB)
    print(f"\n  组B / set B  (整条肽暴露面 / whole exposed peptide face)")
    print(f"    {sB}")
    print(f"    成员 {len(setB)} 个，跨度 {span(setB):.1f} A")

    print("\n  说明：BindCraft 热点跨度建议 <= 20-25 A。超了就手工删掉最远的。")
    print("  两组各分 2 张卡。组A 赌直接接触 Asp6，组B 赌整体肽特异性。")


if __name__ == "__main__":
    main()
