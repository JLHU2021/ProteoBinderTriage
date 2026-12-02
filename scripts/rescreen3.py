#!/usr/bin/env python3
"""
Challenge 5 · Three-state counter-screen / 三态反筛

The same design sequence is predicted against all three constructs:
    G12D : binder + HLA + b2m + VVVGADGVGK   <- should bind
    WT   : binder + HLA + b2m + VVVGAGGVGK   <- should not bind
    apo  : binder + HLA + b2m, no peptide    <- should not bind

All three predictions run under one identical protocol — same models, same
recycles, same initial-guess setting — so what is compared is the difference,
unaffected by how strict the protocol is. This was validated on Challenge 4:
parent and variants compared under identical conditions eliminated 15 of 33.

Absolute confidence is not trustworthy here; ΔipTM is the signal.
绝对值不可信，ΔipTM 才是信号。

Needs a GPU. Submit with sbatch; do not run on a login node.

Usage / 用法:
  python3 rescreen3.py '<glob of design pdbs>' --out rescreen.csv
  python3 rescreen3.py 'kras_*/MPNN/Relaxed/*.pdb' --out r.csv --models 0 1
"""

import os
import sys
import glob
import json
import argparse
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from contacts_pmhc import load, segment          # reuse the sequence-based split

from colabdesign import mk_afdesign_model, clear_mem


def binder_seq(path):
    """Extract the binder chain sequence from a design PDB."""
    seg = segment(load(path))
    if seg["binder"] is None:
        return None
    return "".join(r.one for r in seg["binder"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patterns", nargs="+")
    ap.add_argument("--targets", default="/work/targets")
    ap.add_argument("--out", default="/work/rescreen3.csv")
    ap.add_argument("--data-dir", default="/opt/BindCraft")
    ap.add_argument("--models", type=int, nargs="+", default=[0],
                    help="AF2 model indices; several are averaged (steadier, slower)")
    ap.add_argument("--recycles", type=int, default=3)
    ap.add_argument("--initial-guess", action="store_true",
                    help="enable initial guess for all three states (default off, pure de novo)")
    args = ap.parse_args()

    # ------------------------------------------------- collect the designs
    files = []
    for p in args.patterns:
        files.extend(sorted(glob.glob(p)))
    if not files:
        sys.exit("no files matched / 没找到文件")

    # de-duplicate by sequence: model1/model2 of one mpnn share a sequence
    seqs = {}
    for f in files:
        s = binder_seq(f)
        if s is None:
            print(f"!! segmentation failed, skipping / 切分失败: {f}")
            continue
        seqs.setdefault(s, f)        # keep the first filename seen as representative
    print(f"{len(files)} design files -> {len(seqs)} unique sequences / 去重后")

    # group by length: prep_inputs depends on binder_len, so one model per length
    by_len = {}
    for s, f in seqs.items():
        by_len.setdefault(len(s), []).append((s, f))
    print("length distribution / 长度分布:", {k: len(v) for k, v in sorted(by_len.items())})

    states = [
        ("g12d", os.path.join(args.targets, "pmhc_g12d.pdb"), "A,B,C"),
        ("wt",   os.path.join(args.targets, "pmhc_wt.pdb"),   "A,B,C"),
        ("apo",  os.path.join(args.targets, "mhc_apo.pdb"),   "A,B"),
    ]
    for _, p, _ in states:
        if not os.path.exists(p):
            sys.exit(f"missing target / 靶标不存在: {p}")

    results = {}          # seq -> {state -> metrics}
    t0 = time.time()
    n_pred = 0
    total_pred = len(seqs) * len(states) * len(args.models)

    for L in sorted(by_len):
        items = by_len[L]
        print(f"\n===== length {L}, {len(items)} sequences =====", flush=True)
        for state, pdb, chains in states:
            clear_mem()
            model = mk_afdesign_model(
                protocol="binder",
                num_recycles=args.recycles,
                data_dir=args.data_dir,
                use_multimer=True,
                use_initial_guess=args.initial_guess,
                use_initial_atom_pos=False)
            model.prep_inputs(
                pdb_filename=pdb,
                chain=chains,
                binder_len=L,
                rm_target_seq=False,
                rm_target_sc=False)

            for s, f in items:
                acc = {}
                for m in args.models:
                    model.predict(seq=s, models=[m],
                                  num_recycles=args.recycles, verbose=False)
                    log = model.aux["log"]
                    for k in ("plddt", "ptm", "i_ptm", "pae", "i_pae"):
                        acc.setdefault(k, []).append(float(log[k]))
                    n_pred += 1
                met = {k: sum(v) / len(v) for k, v in acc.items()}
                results.setdefault(s, {})[state] = met
                el = time.time() - t0
                print(f"  {state:4s} {os.path.basename(f)[:46]:46s} "
                      f"i_pTM {met['i_ptm']:.3f}  i_pAE {met['i_pae']:.3f}   "
                      f"[{n_pred}/{total_pred}  {el/60:.1f} min]", flush=True)

    # ------------------------------------------------------------ write out
    rows = []
    for s, st in results.items():
        if len(st) < 3:
            continue
        g, w, a = st["g12d"], st["wt"], st["apo"]
        rows.append({
            "file": os.path.basename(seqs[s]),
            "len": len(s), "seq": s,
            "g12d_i_ptm": g["i_ptm"], "wt_i_ptm": w["i_ptm"], "apo_i_ptm": a["i_ptm"],
            "g12d_i_pae": g["i_pae"], "wt_i_pae": w["i_pae"], "apo_i_pae": a["i_pae"],
            "g12d_plddt": g["plddt"], "g12d_ptm": g["ptm"],
            "d_iptm_wt":  g["i_ptm"] - w["i_ptm"],
            "d_iptm_apo": g["i_ptm"] - a["i_ptm"],
            "d_ipae_wt":  w["i_pae"] - g["i_pae"],
            "d_ipae_apo": a["i_pae"] - g["i_pae"],
        })
    rows.sort(key=lambda r: -min(r["d_iptm_wt"], r["d_iptm_apo"]))

    import csv
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n" + "=" * 96)
    print("Ranked by min(ΔipTM_wt, ΔipTM_apo) — both off-targets must separate")
    print("=" * 96)
    print(f"{'G12D':>7} {'WT':>7} {'apo':>7} {'Δwt':>7} {'Δapo':>7} {'len':>5}  file")
    for r in rows[:30]:
        print(f"{r['g12d_i_ptm']:7.3f} {r['wt_i_ptm']:7.3f} {r['apo_i_ptm']:7.3f} "
              f"{r['d_iptm_wt']:+7.3f} {r['d_iptm_apo']:+7.3f} {r['len']:5d}  "
              f"{r['file'][:50]}")

    import statistics as st
    dw = [r["d_iptm_wt"] for r in rows]
    da = [r["d_iptm_apo"] for r in rows]
    print(f"\nΔipTM_wt   median {st.median(dw):+.3f}  max {max(dw):+.3f}")
    print(f"ΔipTM_apo  median {st.median(da):+.3f}  max {max(da):+.3f}")
    print(f"\ndesigns with both Δ > 0.05 / 两个 Δ 都 > 0.05: "
          f"{sum(1 for r in rows if r['d_iptm_wt'] > 0.05 and r['d_iptm_apo'] > 0.05)}"
          f"/{len(rows)}")
    print(f"wrote {args.out}   elapsed {(time.time()-t0)/60:.1f} min")

    print("\nReading the result: if the median Δ sits near 0 and even the maximum")
    print("is within ±0.05, this batch cannot separate the three constructs —")
    print("a helix-dominated interface really is of no use here.")


if __name__ == "__main__":
    main()
