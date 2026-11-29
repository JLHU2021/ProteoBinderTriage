#!/usr/bin/env python3
"""
Challenge 5 · 靶标准备 / Target preparation for KRAS G12D pMHC

从 7OW6 (G12D) 和 7OW5 (WT) 构建三个靶标：
  pmhc_g12d.pdb   A(HLA) + B(b2m) + C(VVVGADGVGK)   <- 设计靶标 / design target
  pmhc_wt.pdb     A(HLA) + B(b2m) + C(VVVGAGGVGK)   <- 反筛 off-target 1
  mhc_apo.pdb     A(HLA) + B(b2m)                    <- 反筛 off-target 2

纯 Python + 无依赖，只读 .pdb 格式（不是 .cif）。
Pure Python, no dependencies. Reads .pdb only (not .cif).

用法 / Usage:
    python3 prep_pmhc.py 7ow6.pdb 7ow5.pdb -o targets/

强制自检 / Mandatory self-checks（TfR1 的教训：编号偏移必须自检）:
  1. 每条链的序列与竞赛给定序列逐位比对
  2. 报告 PDB 编号 -> 竞赛序列位置的偏移量
  3. 报告链断裂（缺失残基）
  4. 报告 G12D 的 Asp 是否真的在肽第 6 位、WT 是否是 Gly
  5. 报告去掉了哪些链和 HETATM
"""

import sys
import argparse
from collections import OrderedDict

# ---------------------------------------------------------------- 竞赛给定序列
HLA_SEQ = (
    "GSHSMRYFYTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEY"
    "WDQETRNVKAQSQTDRVDLGTLRGYYNQSEDGSHTIQIMYGCDVGPDGRFLRGYRQDAY"
    "DGKDYIALNEDLRSWTAADMAAQITKRKWEAAHAAEQQRAYLEGRCVEWLRRYLENGKE"
    "TLQRTDPPKTHMTHHPISDHEATLRCWALGFYPAEITLTWQRDGEDQTQDTELVETRPA"
    "GDGTFQKWAAVVVPSGEEQRYTCHVQHEGLPKPLTLRWELSSQPT"
)
B2M_SEQ = (
    "IQRTPKIQVYSRHPAENGKSNFLNCYVSGFHPSDIEVDLLKNGERIEKVEHSDLSFSKDWSF"
    "YLLYYTEFTPTEKDEYACRVNHVTLSQPKIVKWDRDM"
)
PEP_G12D = "VVVGADGVGK"
PEP_WT = "VVVGAGGVGK"

THREE2ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "U", "PYL": "O",
}


class Residue:
    __slots__ = ("resname", "resseq", "icode", "atoms")

    def __init__(self, resname, resseq, icode):
        self.resname = resname
        self.resseq = resseq
        self.icode = icode
        self.atoms = []

    @property
    def one(self):
        return THREE2ONE.get(self.resname, "X")

    @property
    def key(self):
        return (self.resseq, self.icode)


def parse_pdb(path):
    """返回 OrderedDict: chain_id -> OrderedDict[(resseq, icode)] -> Residue
    只保留 ATOM 与 MSE 的 HETATM；丢弃水、配体、氢；altloc 只留第一个/A。"""
    chains = OrderedDict()
    dropped_het = set()
    for line in open(path, "r", errors="replace"):
        rec = line[:6]
        if rec not in ("ATOM  ", "HETATM"):
            continue
        resname = line[17:20].strip()
        if rec == "HETATM" and resname != "MSE":
            if resname != "HOH":
                dropped_het.add(resname)
            continue
        altloc = line[16]
        if altloc not in (" ", "A", "1"):
            continue
        element = line[76:78].strip().upper()
        if element == "H" or (not element and line[12:16].strip().startswith("H")):
            continue
        ch = line[21]
        resseq = int(line[22:26])
        icode = line[26]
        chains.setdefault(ch, OrderedDict())
        res = chains[ch].get((resseq, icode))
        if res is None:
            res = Residue(resname, resseq, icode)
            chains[ch][(resseq, icode)] = res
        res.atoms.append(line.rstrip("\n"))
    return chains, sorted(dropped_het)


def chain_seq(residues):
    return "".join(r.one for r in residues.values())


def find_offset(pdb_seq, ref_seq, residues):
    """找 pdb 序列在参考序列中的起始位置。返回 (ref_start_index0, n_match, n_compared)。
    用简单滑窗而不是全局比对——pMHC 不应有插入缺失。"""
    best = (None, -1, 0)
    reslist = list(residues.values())
    for start in range(0, max(1, len(ref_seq) - len(pdb_seq) + 1)):
        window = ref_seq[start:start + len(pdb_seq)]
        if len(window) < len(pdb_seq):
            break
        n = sum(1 for a, b in zip(pdb_seq, window) if a == b)
        if n > best[1]:
            best = (start, n, len(pdb_seq))
    return best


def report_chain(label, ch_id, residues, ref_seq, ref_name):
    seq = chain_seq(residues)
    reslist = list(residues.values())
    start, nmatch, ncmp = find_offset(seq, ref_seq, residues)
    ident = 100.0 * nmatch / ncmp if ncmp else 0.0
    first, last = reslist[0], reslist[-1]
    print(f"  链 {ch_id} / chain {ch_id}  ({label})")
    print(f"    残基数 / residues      : {len(reslist)}  "
          f"({first.resname}{first.resseq} .. {last.resname}{last.resseq})")
    print(f"    对 {ref_name} 同一性     : {nmatch}/{ncmp} = {ident:.1f}%")
    if start is not None:
        # uniprot/competition index (1-based) = pdb_resseq + delta
        delta = (start + 1) - first.resseq
        print(f"    编号偏移 / offset      : 竞赛序列位置 = PDB编号 + {delta}")
        print(f"                             competition idx = pdb resnum + {delta}")
    # 链断裂
    gaps = []
    for a, b in zip(reslist, reslist[1:]):
        if b.resseq - a.resseq > 1:
            gaps.append(f"{a.resseq}->{b.resseq} (缺 {b.resseq - a.resseq - 1})")
    if gaps:
        print(f"    !! 链断裂 / gaps       : {', '.join(gaps)}")
    else:
        print(f"    链断裂 / gaps          : 无 / none")
    if ident < 95.0:
        print(f"    !! 警告：同一性低于 95%，请核对是否取错链 / WARNING: identity < 95%")
    return seq, start, delta if start is not None else None


def write_pdb(path, chains, chain_ids, header_lines):
    n = 0
    with open(path, "w") as fh:
        for h in header_lines:
            fh.write(f"REMARK 999 {h}\n")
        serial = 1
        for ch in chain_ids:
            for res in chains[ch].values():
                for atom in res.atoms:
                    fh.write(f"{atom[:6]}{serial:5d}{atom[11:]}\n")
                    serial += 1
                    n += 1
            fh.write("TER\n")
        fh.write("END\n")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("g12d_pdb", help="7OW6.pdb (G12D, TCR-bound crystal)")
    ap.add_argument("wt_pdb", help="7OW5.pdb (wild-type, TCR-bound crystal)")
    ap.add_argument("-o", "--outdir", default=".")
    ap.add_argument("--hla-chain", default="A")
    ap.add_argument("--b2m-chain", default="B")
    ap.add_argument("--pep-chain", default="C")
    args = ap.parse_args()

    import os
    os.makedirs(args.outdir, exist_ok=True)

    results = {}
    for tag, path, pep_ref in (("G12D", args.g12d_pdb, PEP_G12D),
                               ("WT", args.wt_pdb, PEP_WT)):
        print(f"\n===== {tag}  {path} =====")
        chains, dropped = parse_pdb(path)
        print(f"  文件中的链 / chains in file: {', '.join(chains.keys())}")
        keep = [args.hla_chain, args.b2m_chain, args.pep_chain]
        extra = [c for c in chains if c not in keep]
        if extra:
            print(f"  丢弃的链（TCR 等）/ dropped chains: {', '.join(extra)}")
        if dropped:
            print(f"  丢弃的 HETATM / dropped HETATM   : {', '.join(dropped)}")
        for c in keep:
            if c not in chains:
                sys.exit(f"错误：找不到链 {c} / chain {c} not found in {path}")

        report_chain("HLA-A*11:01 heavy", args.hla_chain,
                     chains[args.hla_chain], HLA_SEQ, "竞赛 HLA 序列")
        report_chain("beta2-microglobulin", args.b2m_chain,
                     chains[args.b2m_chain], B2M_SEQ, "竞赛 b2m 序列")
        pep_seq, _, _ = report_chain("peptide", args.pep_chain,
                                     chains[args.pep_chain], pep_ref, f"{tag} 肽序列")

        # 肽第 6 位专项检查
        peplist = list(chains[args.pep_chain].values())
        if len(peplist) == 10:
            p6 = peplist[5]
            want = "D" if tag == "G12D" else "G"
            ok = "OK" if p6.one == want else "!! 不符 / MISMATCH"
            print(f"    肽第6位 / peptide P6   : {p6.resname}{p6.resseq} "
                  f"= {p6.one} (应为 {want}) {ok}")
        else:
            print(f"    !! 肽只有 {len(peplist)} 个残基，不是 10 个 —— "
                  f"晶体可能缺坐标 / peptide has {len(peplist)} residues, not 10")
            print(f"       实际序列 / observed: {pep_seq}")
            print(f"       7OW4 就缺 P5/P6；若 7OW6 也缺，必须换结构或补建")

        results[tag] = chains

    # ------------------------------------------------------------- 写出三个靶标
    print("\n===== 写出靶标 / writing targets =====")
    g = results["G12D"]
    w = results["WT"]
    ids3 = [args.hla_chain, args.b2m_chain, args.pep_chain]
    ids2 = [args.hla_chain, args.b2m_chain]

    jobs = [
        ("pmhc_g12d.pdb", g, ids3, ["from 7OW6 chains A-C, TCR removed",
                                    "DESIGN TARGET - KRAS G12D VVVGADGVGK"]),
        ("pmhc_wt.pdb", w, ids3, ["from 7OW5 chains A-C, TCR removed",
                                  "OFF-TARGET 1 - wild-type VVVGAGGVGK"]),
        ("mhc_apo.pdb", g, ids2, ["from 7OW6 chains A-B, TCR and peptide removed",
                                  "OFF-TARGET 2 - peptide-free MHC"]),
    ]
    for fname, chains, ids, hdr in jobs:
        p = os.path.join(args.outdir, fname)
        n = write_pdb(p, chains, ids, hdr)
        print(f"  {p:28s} 链 {','.join(ids):8s} {n:6d} 原子 / atoms")

    print("\n下一步 / next: python3 hotspots_pmhc.py "
          f"{os.path.join(args.outdir, 'pmhc_g12d.pdb')}")


if __name__ == "__main__":
    main()
