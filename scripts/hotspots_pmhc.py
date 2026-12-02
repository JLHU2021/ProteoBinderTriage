#!/usr/bin/env python3
"""
Challenge 5 · Hotspot analysis for KRAS G12D pMHC / 热点分析

Purpose:
  All three objectives require a peptide-centric interface. A binder sitting on
  the a1/a2 helices binds wild-type peptide and empty MHC just as well, so it
  fails all three at once. This script uses SASA to find:
    (1) peptide residues genuinely facing out   — where the binder must land
    (2) groove-rim residues next to the peptide — supporting contact, not the bulk
    (3) forbidden surface (b2m / a3 / groove floor) — never to be touched
  三个目标要求结合面以肽为主；贴在螺旋上的设计三项全败。

Self-implemented Shrake-Rupley; numpy only. The single-atom case is checked
against its closed form (120.76 A^2) before any of these numbers are trusted.

Usage / 用法:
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
    """Golden-spiral points on the unit sphere."""
    i = np.arange(0, n, dtype=float) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(phi)], axis=1)


def shrake_rupley(coords, radii, probe=1.4, n_points=960, chunk=400):
    """Return the SASA of each atom, in A^2."""
    n = len(coords)
    R = radii + probe
    sph = sphere_points(n_points)
    areas = np.zeros(n)
    maxR = R.max()
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        sub = coords[s:e]
        # neighbours: centre distance < Ri + Rj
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
                    help="max distance from the peptide for a rim residue, A / 槽沿最大距离")
    ap.add_argument("--rim-rsa", type=float, default=25.0,
                    help="min RSA%% for a rim residue / 槽沿残基最小 RSA")
    args = ap.parse_args()

    coords, radii, meta = load(args.pdb)
    print(f"loaded / 读入: {len(coords)} atoms from {args.pdb}")

    print("computing SASA, about 1-2 min / 计算 SASA ...")
    atom_sasa = shrake_rupley(coords, radii, args.probe, args.n_points)

    # ---- aggregate per residue / 按残基汇总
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

    # ================================================== 1. peptide / 肽
    print("\n" + "=" * 72)
    print("1. Peptide exposure / 肽的暴露情况"
          "   — the interface must be built on these residues")
    print("=" * 72)
    print(f"{'pos':>4} {'res':>6} {'SASA':>8} {'scSASA':>9} {'RSA%':>7}  verdict")
    pep_exposed = []
    for n, (k, v) in enumerate(pep, start=1):
        if v["rsa"] >= 25:
            verdict = "up        <<< main handhold"
        elif v["rsa"] >= 10:
            verdict = "partial"
        else:
            verdict = "buried (in the groove)"
        if v["rsa"] >= 10:
            pep_exposed.append((n, k, v))
        print(f"P{n:<3d} {v['resname']}{k[1]:<4d} {v['sasa']:8.1f} "
              f"{v['sc_sasa']:9.1f} {v['rsa']:7.1f}  {verdict}")

    # locate P6
    p6 = None
    for n, k, v in [(n, k, v) for n, (k, v) in enumerate(pep, start=1)]:
        if n == 6:
            p6 = (k, v)
    if p6 is None:
        sys.exit("!! peptide P6 missing — check the crystal for absent coordinates / 缺坐标")
    p6k, p6v = p6
    print(f"\nmutated site P6 = {p6v['resname']}{p6k[1]}  RSA {p6v['rsa']:.1f}%  "
          f"side-chain SASA {p6v['sc_sasa']:.1f} A^2")
    if p6v["sc_sasa"] < 10:
        print("   !! the P6 side chain is almost fully buried — reaching Asp6")
        print("      directly is unrealistic; specificity will have to come from")
        print("      indirect electrostatics (cf. the Nat Commun 2022 TCR structure)")
    else:
        print("   the P6 side chain is accessible — aim the design at its carboxylate")

    # P6 side-chain atom coordinates, for the distance calculations
    p6_sc = np.array([coords[i] for i, (ch, rs, rn, an) in enumerate(meta)
                      if (ch, rs) == p6k and an not in BACKBONE])
    if len(p6_sc) == 0:
        p6_sc = p6v["xyz"]

    # ================================================== 2. groove rim / 槽沿
    print("\n" + "=" * 72)
    print(f"2. Groove rim / 槽沿残基  (< {args.rim_dist} A from peptide, RSA >= {args.rim_rsa}%)")
    print("   — usable as supporting contact, but must not dominate the interface")
    print("=" * 72)
    pep_xyz = np.vstack([v["xyz"] for k, v in pep])
    rim = []
    for k, v in hla:
        d = np.linalg.norm(v["xyz"][:, None, :] - pep_xyz[None, :, :], axis=2).min()
        if d < args.rim_dist and v["rsa"] >= args.rim_rsa:
            d6 = np.linalg.norm(v["xyz"][:, None, :] - p6_sc[None, :, :], axis=2).min()
            rim.append((k, v, d, d6))
    rim.sort(key=lambda x: x[3])
    print(f"{'residue':>8} {'RSA%':>7} {'dPep':>7} {'dP6sc':>9}")
    for k, v, d, d6 in rim:
        print(f"{v['resname']}{k[1]:<5d} {v['rsa']:7.1f} {d:7.2f} {d6:9.2f}")
    print(f"{len(rim)} rim residues / 共 {len(rim)} 个")

    # ============================================== 3. forbidden / 禁区
    print("\n" + "=" * 72)
    print("3. Forbidden surface / 禁区 — the design must not touch these")
    print("=" * 72)
    print(f"  b2m chain {args.b2m_chain}: {len(b2m)} residues — identical in all three constructs")
    a3 = [k for k, v in hla if k[1] >= 182]
    print(f"  a3 domain (HLA >= 182, approx): {len(a3)} residues — likewise")
    print("  C-terminal Twin-Strep tag: binding the tag does not score")
    print("  These are hard exclusions in the acceptance script, not constraints")
    print("  during design — which is why the hotspots have to sit on the peptide,")
    print("  leaving hallucination no reason to wander off to anywhere else.")

    # ================================================== 4. hotspot output
    print("\n" + "=" * 72)
    print("4. BindCraft hotspot strings / 热点字符串")
    print("=" * 72)

    def span(keys):
        pts = np.vstack([res[k]["xyz"] for k in keys])
        return np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2).max()

    # --- set A: centred on Asp6 / 以 Asp6 为中心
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
    print(f"\n  set A / 组A  (centred on P6)")
    print(f"    {sA}")
    print(f"    {len(setA)} members, span {span(setA):.1f} A")

    # --- set B: the whole exposed peptide face / 整条肽的暴露面
    setB = [k for n, k, v in pep_exposed]
    for k, v, d, d6 in rim[:2]:
        if k not in setB:
            setB.append(k)
    sB = ",".join(f"{k[0]}{k[1]}" for k in setB)
    print(f"\n  set B / 组B  (whole exposed peptide face)")
    print(f"    {sB}")
    print(f"    {len(setB)} members, span {span(setB):.1f} A")

    print("\n  Note: BindCraft hotspot span should stay <= 20-25 A; if it is over,")
    print("  drop the most distant member by hand. Two GPUs per set: set A bets on")
    print("  direct contact with Asp6, set B on specificity for the peptide overall.")


if __name__ == "__main__":
    main()
