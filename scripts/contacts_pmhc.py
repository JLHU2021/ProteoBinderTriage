#!/usr/bin/env python3
"""
Challenge 5 · 界面接触分析 / Interface contact analysis   [v2]

v2 改动：ColabDesign 把三条靶标链合并成一条（HLA 276 + b2m 99 + 肽 10 = 385，
编号带 +50 偏移），所以改为**按序列定位**切分，不再依赖链 ID。
分离链和合并链两种情况都能处理。

v2: ColabDesign merges the three target chains into one (385 residues with +50
numbering offsets). Identification is now by sequence search, not chain ID.
Handles both merged and separate-chain inputs.

所有位置一律用**段内编号**报告：
  肽   P1..P10
  HLA  1..276（1-181 = a1/a2，182+ = a3）
All positions reported in segment-local numbering, immune to renumbering.

依赖 / Deps: numpy only

用法 / Usage:
  python3 contacts_pmhc.py design.pdb
  python3 contacts_pmhc.py 'kras_g12d_set*/Trajectory/*/*.pdb' -q --csv out.csv
  python3 contacts_pmhc.py 'kras_g12d_set*/Accepted/*.pdb' -q
"""

import sys
import re
import glob
import argparse
import numpy as np
from collections import OrderedDict, defaultdict

THREE2ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "MSE": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T",
    "TRP": "W", "TYR": "Y", "VAL": "V",
}
HLA_HEAD = "GSHSMRYFYTSVSRPGRGE"      # HLA-A*11:01 成熟链 N 端
B2M_HEAD = "IQRTPKIQVYSRHPAENGK"      # b2m N 端
PEP_RE = re.compile("VVVGA[DG]GVGK")  # G12D 与 WT 通配
LEN_HLA, LEN_B2M, LEN_PEP = 276, 99, 10
A3_START = 182                        # HLA 段内编号，a3 结构域起点（近似）
BACKBONE = {"N", "CA", "C", "O", "OXT"}


class Res:
    __slots__ = ("chain", "resseq", "resname", "one", "names", "xyz")

    def __init__(self, chain, resseq, resname):
        self.chain, self.resseq, self.resname = chain, resseq, resname
        self.one = THREE2ONE[resname]
        self.names, self.xyz = [], []


def load(path):
    """返回 OrderedDict: chain -> [Res, ...]（按出现顺序）"""
    chains, cur = OrderedDict(), {}
    for line in open(path, errors="replace"):
        if line[:6] not in ("ATOM  ", "HETATM"):
            continue
        rn = line[17:20].strip()
        if rn not in THREE2ONE:
            continue
        el = line[76:78].strip().upper() or line[12:16].strip()[0]
        if el == "H":
            continue
        alt = line[16]
        if alt not in (" ", "A", "1"):
            continue
        c, rs = line[21], int(line[22:26])
        key = (c, rs)
        r = cur.get(key)
        if r is None:
            r = Res(c, rs, rn)
            cur[key] = r
            chains.setdefault(c, []).append(r)
        r.names.append(line[12:16].strip())
        r.xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    for c in chains:
        for r in chains[c]:
            r.xyz = np.array(r.xyz)
    return chains


def segment(chains):
    """按序列切出 hla / b2m / pep 三段，其余归为 binder。
    返回 dict(name -> list[Res])，找不到的为 None。"""
    seg = {"hla": None, "b2m": None, "pep": None}
    used = set()

    for c, res in chains.items():
        s = "".join(r.one for r in res)
        i = s.find(HLA_HEAD)
        j = s.find(B2M_HEAD)
        m = PEP_RE.search(s)
        k = m.start() if m else -1

        # 三段同链且顺序正常 -> 用边界切，最稳
        if seg["hla"] is None and i >= 0:
            end = j if (j > i) else (k if k > i else i + LEN_HLA)
            seg["hla"] = res[i:end]
            used.update(id(r) for r in seg["hla"])
        if seg["b2m"] is None and j >= 0:
            end = k if (k > j) else j + LEN_B2M
            seg["b2m"] = res[j:end]
            used.update(id(r) for r in seg["b2m"])
        if seg["pep"] is None and k >= 0:
            seg["pep"] = res[k:k + LEN_PEP]
            used.update(id(r) for r in seg["pep"])

    binder = [r for c, res in chains.items() for r in res if id(r) not in used]
    seg["binder"] = binder if binder else None
    return seg


def describe(seg, chains):
    parts = []
    for n in ("hla", "b2m", "pep", "binder"):
        v = seg[n]
        if v is None:
            parts.append(f"{n}=缺失")
        else:
            parts.append(f"{n}={len(v)}aa(链{v[0].chain} {v[0].resseq}-{v[-1].resseq})")
    return "  ".join(parts)


def analyse(path, cutoff=4.5, verbose=True, show_layout=False):
    chains = load(path)
    seg = segment(chains)
    missing = [n for n in ("hla", "b2m", "pep", "binder") if seg[n] is None]
    if missing:
        return {"file": path, "error": f"切分失败 / missing: {','.join(missing)}"}

    if show_layout:
        print(f"链结构 / layout: {describe(seg, chains)}")

    bxyz = np.vstack([r.xyz for r in seg["binder"]])

    counts = {}
    per_res = {}
    for name in ("hla", "b2m", "pep"):
        res = seg[name]
        n_list = []
        for r in res:
            d = np.linalg.norm(r.xyz[:, None, :] - bxyz[None, :, :], axis=2)
            n_list.append(int((d < cutoff).sum()))
        per_res[name] = n_list
        counts[name] = sum(n_list)

    total = sum(counts.values())
    if total == 0:
        return {"file": path, "error": "零接触 / no contacts"}

    hla_n = per_res["hla"]
    n_a1a2 = sum(n for i, n in enumerate(hla_n) if i + 1 < A3_START)
    n_a3 = sum(n for i, n in enumerate(hla_n) if i + 1 >= A3_START)

    pep_res = [i + 1 for i, n in enumerate(per_res["pep"]) if n]
    pep_pct = 100.0 * counts["pep"] / total

    # 突变位点 P6 侧链 / mutation site
    p6 = seg["pep"][5]
    sc = np.array([x for nm, x in zip(p6.names, p6.xyz) if nm not in BACKBONE])
    if len(sc):
        d6 = np.linalg.norm(sc[:, None, :] - bxyz[None, :, :], axis=2)
        p6_min, p6_n = float(d6.min()), int((d6 < cutoff).sum())
    else:
        p6_min, p6_n = float("nan"), 0

    # 接触 P6 的设计残基 / binder residues contacting P6
    p6_partners = []
    if len(sc):
        for r in seg["binder"]:
            dd = np.linalg.norm(r.xyz[:, None, :] - sc[None, :, :], axis=2)
            if (dd < cutoff).any():
                p6_partners.append(f"{r.one}{r.resseq}")

    r = {
        "file": path, "binder_len": len(seg["binder"]), "contacts": total,
        "pep_pct": pep_pct,
        "a1a2_pct": 100.0 * n_a1a2 / total,
        "a3_pct": 100.0 * n_a3 / total,
        "b2m_pct": 100.0 * counts["b2m"] / total,
        "pep_res": pep_res, "n_pep_res": len(pep_res),
        "p6_name": p6.resname, "p6_min_dist": p6_min, "p6_contacts": p6_n,
        "p6_partners": p6_partners,
    }

    if verbose:
        print(f"\n--- {path.split('/')[-1]}")
        print(f"  设计 {r['binder_len']} 残基，{total} 个原子接触对 (< {cutoff} A)")
        print(f"    肽 peptide        : {counts['pep']:5d}  {pep_pct:5.1f}%"
              f"   <<< 越高越好")
        print(f"    HLA a1/a2 (1-181) : {n_a1a2:5d}  {100.0*n_a1a2/total:5.1f}%"
              f"   辅助，可接受")
        print(f"    HLA a3   (182+)   : {n_a3:5d}  {100.0*n_a3/total:5.1f}%"
              f"   !! 应为 0")
        print(f"    b2m               : {counts['b2m']:5d}  "
              f"{100.0*counts['b2m']/total:5.1f}%   !! 应为 0")
        print(f"  接触的肽残基: "
              f"{', '.join('P'+str(x) for x in pep_res) or '无'}")
        print(f"  突变位点 {p6.resname}(P6) 侧链: 最近 {p6_min:.2f} A，"
              f"{p6_n} 个接触对"
              + (f"，来自设计残基 {', '.join(p6_partners)}" if p6_partners else ""))
        flags = []
        if pep_pct < 25:
            flags.append("肽接触 < 25%，大概率分不开 WT")
        if n_a3 + counts["b2m"] > 0:
            flags.append("碰到 a3 / b2m（三构建体完全相同的部分）")
        if p6_n == 0:
            flags.append("没碰到突变位点侧链")
        print("  " + ("!! " + "；".join(flags) if flags else "OK"))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patterns", nargs="+")
    ap.add_argument("--cutoff", type=float, default=4.5)
    ap.add_argument("--csv", default=None)
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args()

    files = []
    for p in args.patterns:
        files.extend(sorted(glob.glob(p)))
    if not files:
        sys.exit("没找到文件 / no files matched")

    rows, first = [], True
    for f in files:
        try:
            r = analyse(f, args.cutoff, verbose=not args.quiet, show_layout=first)
        except Exception as e:
            r = {"file": f, "error": repr(e)}
        first = False
        if "error" in r:
            print(f"!! {f.split('/')[-1]}: {r['error']}")
        else:
            rows.append(r)
    if not rows:
        return

    rows.sort(key=lambda r: (-r["pep_pct"], r["p6_min_dist"]))
    print("\n" + "=" * 104)
    print(f"汇总（按肽接触占比排序）n={len(rows)}")
    print("=" * 104)
    print(f"{'肽%':>6} {'a1a2%':>6} {'a3%':>5} {'b2m%':>5} {'肽残基':>6} "
          f"{'P6距离':>7} {'长度':>5}  文件")
    for r in rows:
        print(f"{r['pep_pct']:6.1f} {r['a1a2_pct']:6.1f} {r['a3_pct']:5.1f} "
              f"{r['b2m_pct']:5.1f} {r['n_pep_res']:6d} {r['p6_min_dist']:7.2f} "
              f"{r['binder_len']:5d}  {r['file'].split('/')[-1]}")

    pep = [r for r in rows if r["pep_pct"] >= 25]
    clean = [r for r in pep if r["a3_pct"] + r["b2m_pct"] == 0]
    best = [r for r in clean if r["p6_contacts"] > 0]
    print(f"\n肽 >= 25%                 : {len(pep)}/{len(rows)}")
    print(f"  且不碰 a3/b2m           : {len(clean)}")
    print(f"  且接触突变位点侧链      : {len(best)}   <<< 最终想要的")
    if rows:
        import statistics as st
        print(f"\n肽接触占比 中位 {st.median(r['pep_pct'] for r in rows):.1f}%  "
              f"最高 {max(r['pep_pct'] for r in rows):.1f}%")

    if args.csv:
        import csv as _csv
        with open(args.csv, "w", newline="") as fh:
            w = _csv.writer(fh)
            w.writerow(["file", "binder_len", "contacts", "pep_pct", "a1a2_pct",
                        "a3_pct", "b2m_pct", "n_pep_res", "pep_res", "p6_name",
                        "p6_min_dist", "p6_contacts", "p6_partners"])
            for r in rows:
                w.writerow([r["file"], r["binder_len"], r["contacts"],
                            f"{r['pep_pct']:.2f}", f"{r['a1a2_pct']:.2f}",
                            f"{r['a3_pct']:.2f}", f"{r['b2m_pct']:.2f}",
                            r["n_pep_res"], " ".join(map(str, r["pep_res"])),
                            r["p6_name"], f"{r['p6_min_dist']:.2f}",
                            r["p6_contacts"], " ".join(r["p6_partners"])])
        print(f"\n写出 {args.csv}")


if __name__ == "__main__":
    main()
