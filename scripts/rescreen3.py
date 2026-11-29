#!/usr/bin/env python3
"""
Challenge 5 · 三态反筛 / Three-state rescreen

对同一条设计序列，分别预测：
    G12D : binder + HLA + b2m + VVVGADGVGK   <- 要结合
    WT   : binder + HLA + b2m + VVVGAGGVGK   <- 不要结合
    apo  : binder + HLA + b2m（无肽）          <- 不要结合

三次预测**完全同协议**（同模型、同 recycles、同 initial-guess 设置），
所以比的是差值，不受协议松紧影响。这是 Challenge 4 验证过有效的做法：
亲本与变体在同一条件下比较，33 个变体筛掉 15 个。

绝对值不可信，ΔipTM 才是信号。

需要 GPU，用 sbatch 提交，不要在登录节点跑。

用法 / Usage:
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
from contacts_pmhc import load, segment          # 复用序列定位切分

from colabdesign import mk_afdesign_model, clear_mem


def binder_seq(path):
    """从设计 PDB 取出设计链序列"""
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
                    help="AF2 模型编号，多个会取平均（更稳但更慢）")
    ap.add_argument("--recycles", type=int, default=3)
    ap.add_argument("--initial-guess", action="store_true",
                    help="三态一律开启 initial guess（默认关闭，纯 de novo）")
    args = ap.parse_args()

    # ---------------------------------------------------------- 收集设计
    files = []
    for p in args.patterns:
        files.extend(sorted(glob.glob(p)))
    if not files:
        sys.exit("没找到文件 / no files matched")

    # 按序列去重：同一 mpnn 的 model1/model2 序列相同，只需预测一次
    seqs = {}
    for f in files:
        s = binder_seq(f)
        if s is None:
            print(f"!! 切分失败，跳过: {f}")
            continue
        seqs.setdefault(s, f)        # 保留第一个出现的文件名作代表
    print(f"设计文件 {len(files)} 个 -> 去重后 {len(seqs)} 条序列")

    # 按长度分组：prep_inputs 依赖 binder_len，同长度可复用模型
    by_len = {}
    for s, f in seqs.items():
        by_len.setdefault(len(s), []).append((s, f))
    print("长度分布:", {k: len(v) for k, v in sorted(by_len.items())})

    states = [
        ("g12d", os.path.join(args.targets, "pmhc_g12d.pdb"), "A,B,C"),
        ("wt",   os.path.join(args.targets, "pmhc_wt.pdb"),   "A,B,C"),
        ("apo",  os.path.join(args.targets, "mhc_apo.pdb"),   "A,B"),
    ]
    for _, p, _ in states:
        if not os.path.exists(p):
            sys.exit(f"靶标不存在 / missing target: {p}")

    results = {}          # seq -> {state -> metrics}
    t0 = time.time()
    n_pred = 0
    total_pred = len(seqs) * len(states) * len(args.models)

    for L in sorted(by_len):
        items = by_len[L]
        print(f"\n===== 长度 {L}，{len(items)} 条序列 =====", flush=True)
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

    # ---------------------------------------------------------- 写出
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
    print("按 min(ΔipTM_wt, ΔipTM_apo) 排序 —— 两个负向目标都要拉开才算数")
    print("=" * 96)
    print(f"{'G12D':>7} {'WT':>7} {'apo':>7} {'Δwt':>7} {'Δapo':>7} {'长度':>5}  文件")
    for r in rows[:30]:
        print(f"{r['g12d_i_ptm']:7.3f} {r['wt_i_ptm']:7.3f} {r['apo_i_ptm']:7.3f} "
              f"{r['d_iptm_wt']:+7.3f} {r['d_iptm_apo']:+7.3f} {r['len']:5d}  "
              f"{r['file'][:50]}")

    import statistics as st
    dw = [r["d_iptm_wt"] for r in rows]
    da = [r["d_iptm_apo"] for r in rows]
    print(f"\nΔipTM_wt   中位 {st.median(dw):+.3f}  最大 {max(dw):+.3f}")
    print(f"ΔipTM_apo  中位 {st.median(da):+.3f}  最大 {max(da):+.3f}")
    print(f"\n两个 Δ 都 > 0.05 的设计: "
          f"{sum(1 for r in rows if r['d_iptm_wt'] > 0.05 and r['d_iptm_apo'] > 0.05)}"
          f"/{len(rows)}")
    print(f"写出 {args.out}   总耗时 {(time.time()-t0)/60:.1f} 分钟")

    print("\n解读提示：如果 Δ 的中位数接近 0 且最大值也在 ±0.05 内，")
    print("说明这批设计分不开三种构建体 —— 界面以螺旋为主的设计确实没用。")


if __name__ == "__main__":
    main()
