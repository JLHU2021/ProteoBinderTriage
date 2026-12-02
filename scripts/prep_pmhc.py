#!/usr/bin/env python3
"""
Challenge 5 · Target preparation for KRAS G12D pMHC / 靶标准备

Builds the three target states from 7OW6 (G12D) and 7OW5 (WT):
  pmhc_g12d.pdb   A(HLA) + B(b2m) + C(VVVGADGVGK)   <- design target
  pmhc_wt.pdb     A(HLA) + B(b2m) + C(VVVGAGGVGK)   <- off-target 1
  mhc_apo.pdb     A(HLA) + B(b2m)                   <- off-target 2

Pure Python, no dependencies. Reads .pdb only (not .cif).

Usage / 用法:
    python3 prep_pmhc.py 7ow6.pdb 7ow5.pdb -o targets/

Mandatory self-checks. A numbering offset is the quiet killer in this kind of
work — it fails silently and every downstream residue-level analysis is wrong.
That was the lesson from TfR1, so nothing here is trusted without checking:
  1. every chain compared position by position against the competition sequence
  2. report the offset from PDB numbering to competition position
  3. report chain breaks (missing residues)
  4. report whether the G12D Asp really is at peptide position 6, and WT a Gly
  5. report which chains and HETATM records were dropped
强制自检：编号偏移必须自检，这是 TfR1 的教训。
"""

import sys
import argparse
from collections import OrderedDict

# ------------------------------------------- sequences given by the competition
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
    """Return OrderedDict: chain_id -> OrderedDict[(resseq, icode)] -> Residue

    Keeps ATOM records and MSE HETATM; drops water, ligands and hydrogens;
    keeps only the first/A altloc.
    """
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
    """Locate the pdb sequence within the reference.

    Returns (ref_start_index0, n_match, n_compared). A simple sliding window
    rather than a global alignment: a pMHC should carry no indels.
    """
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
    print(f"  chain {ch_id} / 链 {ch_id}  ({label})")
    print(f"    residues / 残基数      : {len(reslist)}  "
          f"({first.resname}{first.resseq} .. {last.resname}{last.resseq})")
    print(f"    identity to {ref_name}  : {nmatch}/{ncmp} = {ident:.1f}%")
    if start is not None:
        # uniprot/competition index (1-based) = pdb_resseq + delta
        delta = (start + 1) - first.resseq
        print(f"    offset / 编号偏移      : competition idx = pdb resnum + {delta}")
        print(f"                             competition idx = pdb resnum + {delta}")
    # chain breaks
    gaps = []
    for a, b in zip(reslist, reslist[1:]):
        if b.resseq - a.resseq > 1:
            gaps.append(f"{a.resseq}->{b.resseq} (missing {b.resseq - a.resseq - 1})")
    if gaps:
        print(f"    !! gaps / 链断裂       : {', '.join(gaps)}")
    else:
        print(f"    gaps / 链断裂          : none")
    if ident < 95.0:
        print(f"    !! WARNING: identity < 95%, check the chain is the right one / 核对链")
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
        print(f"  chains in file / 文件中的链: {', '.join(chains.keys())}")
        keep = [args.hla_chain, args.b2m_chain, args.pep_chain]
        extra = [c for c in chains if c not in keep]
        if extra:
            print(f"  dropped chains (TCR etc.) / 丢弃的链: {', '.join(extra)}")
        if dropped:
            print(f"  dropped HETATM / 丢弃的 HETATM   : {', '.join(dropped)}")
        for c in keep:
            if c not in chains:
                sys.exit(f"error: chain {c} not found in {path} / 找不到链")

        report_chain("HLA-A*11:01 heavy", args.hla_chain,
                     chains[args.hla_chain], HLA_SEQ, "competition HLA")
        report_chain("beta2-microglobulin", args.b2m_chain,
                     chains[args.b2m_chain], B2M_SEQ, "competition b2m")
        pep_seq, _, _ = report_chain("peptide", args.pep_chain,
                                     chains[args.pep_chain], pep_ref, f"{tag} peptide")

        # dedicated check on peptide position 6
        peplist = list(chains[args.pep_chain].values())
        if len(peplist) == 10:
            p6 = peplist[5]
            want = "D" if tag == "G12D" else "G"
            ok = "OK" if p6.one == want else "!! MISMATCH / 不符"
            print(f"    peptide P6 / 肽第6位   : {p6.resname}{p6.resseq} "
                  f"= {p6.one} (expected {want}) {ok}")
        else:
            print(f"    !! peptide has {len(peplist)} residues, not 10 — "
                  f"the crystal may be missing coordinates / 晶体可能缺坐标")
            print(f"       observed / 实际序列: {pep_seq}")
            print(f"       7OW4 is missing P5/P6; if 7OW6 is too, use another structure")

        results[tag] = chains

    # ------------------------------------------------- write the three targets
    print("\n===== writing targets / 写出靶标 =====")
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
        print(f"  {p:28s} chains {','.join(ids):8s} {n:6d} atoms")

    print("\nnext / 下一步: python3 hotspots_pmhc.py "
          f"{os.path.join(args.outdir, 'pmhc_g12d.pdb')}")


if __name__ == "__main__":
    main()
