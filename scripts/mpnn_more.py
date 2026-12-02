#!/usr/bin/env python3
"""
Challenge 5 · Resample a proven backbone and counter-screen / 补采样并反筛

Background: early jobs ran with max_mpnn_sequences=2, keeping only two sequences
per trajectory. Three backbones (s944719, s579619, s931987) each produced one hit
but were never sampled properly. Hits are a tail event of one or two per twenty,
so four sequences cannot see them — resampling a backbone that has already
produced is worth far more than searching for new ones.

This script regenerates N MPNN sequences for the given trajectory PDBs and runs
the three-state counter-screen on them directly.

Note: with mpnn_fix_interface=true the interface residues are fixed, so the new
sequences share one interface with the original and differ only in the rest of the
fold. Keep that in mind when reading the results.
注意界面残基固定，差异在骨架部分，解读结果时要记住。

Needs a GPU. Submit with sbatch.

Usage / 用法:
  python3 mpnn_more.py '/work/traj/*.pdb' --out /work/mpnn_more.csv
  python3 mpnn_more.py '<glob>' --num 20 --models 0 1 2
"""

import os
import sys
import json
import glob
import csv
import argparse
import time

sys.path.insert(0, "/opt/BindCraft")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from functions.colabdesign_utils import mpnn_gen_sequence
from colabdesign import mk_afdesign_model, clear_mem
from contacts_pmhc import load, segment


def interface_residues(pdb, cutoff=4.0):
    """Binder residues in contact with the target, as 'B9,B13,...'

    Same definition BindCraft uses for hotspots: a heavy-atom distance cutoff.
    """
    ch = load(pdb)
    seg = segment(ch)
    if seg["binder"] is None:
        return None, None
    tgt = []
    for n in ("hla", "b2m", "pep"):
        if seg[n]:
            tgt.extend(seg[n])
    txyz = np.vstack([r.xyz for r in tgt])
    hits = []
    for r in seg["binder"]:
        d = np.linalg.norm(r.xyz[:, None, :] - txyz[None, :, :], axis=2).min()
        if d < cutoff:
            hits.append(f"{r.chain}{r.resseq}")
    return ",".join(hits), len(seg["binder"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patterns", nargs="+", help="trajectory PDBs or a quoted glob / 轨迹 PDB 或 glob")
    ap.add_argument("--adv", default="/work/settings/adv_tight_deep.json")
    ap.add_argument("--targets", default="/work/targets")
    ap.add_argument("--out", default="/work/mpnn_more.csv")
    ap.add_argument("--num", type=int, default=20)
    ap.add_argument("--models", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--recycles", type=int, default=3)
    ap.add_argument("--data-dir", default="/opt/BindCraft")
    args = ap.parse_args()

    adv = json.load(open(args.adv))
    adv["num_seqs"] = args.num

    files = []
    for p in args.patterns:
        files.extend(sorted(glob.glob(p)))
    if not files:
        sys.exit("no trajectory files matched / 没找到轨迹文件")
    print(f"{len(files)} trajectories, generating {args.num} sequences each")

    # --------------------------------------------- 1. generate sequences
    gen = []          # (traj_name, idx, seq)
    for f in files:
        name = os.path.basename(f).replace(".pdb", "")
        iface, blen = interface_residues(f)
        if iface is None:
            print(f"!! segmentation failed, skipping / 切分失败: {name}")
            continue
        print(f"\n--- {name}  binder {blen} aa  {iface.count(',')+1} interface residues")
        print(f"    {iface}")
        try:
            out = mpnn_gen_sequence(f, "B", iface, adv)
        except Exception as e:
            print(f"!! MPNN failed / MPNN 失败: {e!r}")
            continue
        seen = set()
        for n in range(args.num):
            s = out["seq"][n][-blen:]
            if s in seen:
                continue
            seen.add(s)
            gen.append((name, n + 1, s))
        print(f"    {len(seen)} unique sequences")
    if not gen:
        sys.exit("no sequences were generated / 没有生成任何序列")
    print(f"\n{len(gen)} sequences to counter-screen / 待反筛")

    # ------------------------------------- 2. three-state counter-screen
    states = [
        ("g12d", os.path.join(args.targets, "pmhc_g12d.pdb"), "A,B,C"),
        ("wt",   os.path.join(args.targets, "pmhc_wt.pdb"),   "A,B,C"),
        ("apo",  os.path.join(args.targets, "mhc_apo.pdb"),   "A,B"),
    ]
    by_len = {}
    for name, idx, s in gen:
        by_len.setdefault(len(s), []).append((name, idx, s))

    res = {}
    t0, done = time.time(), 0
    total = len(gen) * len(states) * len(args.models)
    for L in sorted(by_len):
        items = by_len[L]
        print(f"\n===== length {L}, {len(items)} sequences =====", flush=True)
        for st, pdb, chains in states:
            clear_mem()
            m = mk_afdesign_model(protocol="binder", num_recycles=args.recycles,
                                  data_dir=args.data_dir, use_multimer=True,
                                  use_initial_guess=False, use_initial_atom_pos=False)
            m.prep_inputs(pdb_filename=pdb, chain=chains, binder_len=L,
                          rm_target_seq=False, rm_target_sc=False)
            for name, idx, s in items:
                acc = {}
                for mi in args.models:
                    m.predict(seq=s, models=[mi], num_recycles=args.recycles,
                              verbose=False)
                    for k in ("plddt", "ptm", "i_ptm", "pae", "i_pae"):
                        acc.setdefault(k, []).append(float(m.aux["log"][k]))
                    done += 1
                met = {k: sum(v) / len(v) for k, v in acc.items()}
                res.setdefault((name, idx, s), {})[st] = met
                print(f"  {st:4s} {name[:38]:38s} mpnn{idx:<3d} "
                      f"i_pTM {met['i_ptm']:.3f}  "
                      f"[{done}/{total}  {(time.time()-t0)/60:.1f} min]", flush=True)

    # ------------------------------------------------------ 3. summary
    rows = []
    for (name, idx, s), st in res.items():
        if len(st) < 3:
            continue
        g, w, a = st["g12d"], st["wt"], st["apo"]
        rows.append({
            "trajectory": name, "mpnn": idx, "len": len(s), "seq": s,
            "g12d_i_ptm": round(g["i_ptm"], 4),
            "wt_i_ptm": round(w["i_ptm"], 4),
            "apo_i_ptm": round(a["i_ptm"], 4),
            "g12d_i_pae": round(g["i_pae"], 4),
            "d_iptm_wt": round(g["i_ptm"] - w["i_ptm"], 4),
            "d_iptm_apo": round(g["i_ptm"] - a["i_ptm"], 4),
        })
    rows.sort(key=lambda r: -min(r["d_iptm_wt"], r["d_iptm_apo"]))

    with open(args.out, "w", newline="") as fh:
        w_ = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w_.writeheader()
        w_.writerows(rows)

    print("\n" + "=" * 92)
    print("Ranked by min(Δwt, Δapo) / 按 min(Δwt, Δapo) 排序")
    print("=" * 92)
    print(f"{'G12D':>7} {'WT':>7} {'apo':>7} {'Δwt':>8} {'Δapo':>8} {'mpnn':>5}  trajectory")
    for r in rows[:25]:
        print(f"{r['g12d_i_ptm']:7.3f} {r['wt_i_ptm']:7.3f} {r['apo_i_ptm']:7.3f} "
              f"{r['d_iptm_wt']:+8.3f} {r['d_iptm_apo']:+8.3f} {r['mpnn']:5d}  "
              f"{r['trajectory'][:46]}")
    hit = [r for r in rows if r["d_iptm_wt"] > 0.05 and r["d_iptm_apo"] > 0.05]
    print(f"\nboth Δ > 0.05 / 两个 Δ 都 > 0.05: {len(hit)}/{len(rows)}")
    for r in hit:
        print(f"  {r['trajectory']}_mpnn{r['mpnn']}  "
              f"G12D {r['g12d_i_ptm']:.3f}  Δwt {r['d_iptm_wt']:+.3f}  "
              f"Δapo {r['d_iptm_apo']:+.3f}")
    print(f"\nwrote {args.out}   elapsed {(time.time()-t0)/60:.1f} min")
    print("Sequences are in the seq column, ready for submission.")


if __name__ == "__main__":
    main()
