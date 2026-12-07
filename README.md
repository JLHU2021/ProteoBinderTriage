# ProteoBinderTriage

[![tests](https://github.com/JLHU2021/ProteoBinderTriage/actions/workflows/tests.yml/badge.svg)](https://github.com/JLHU2021/ProteoBinderTriage/actions/workflows/tests.yml)

Selection and counter-screening for de novo binder design — the decision layer
that sits *on top of* BindCraft, AlphaFold2 and ProteinMPNN rather than another
way to generate backbones. It does not design binders; it decides which designed
binders are worth an experiment, and records why the rest were dropped.

Generating candidates is the easy part. Deciding which twenty of several hundred
to put in front of a wet lab, and being able to say why each of the others was
dropped, is where the work actually is. These are the scripts I used to do that
across the five targets of the Anthropic × Adaptyv 2026 design challenge.

Those targets were EGFR domain III, TNF-α, GLP-1R, transferrin receptor 1, and a
KRAS G12D–HLA-A\*11:01 peptide–MHC complex; the submitted designs are public at
[proteinbase.com/jiliang-hu](https://proteinbase.com/jiliang-hu). Experimental
results are scheduled for publication in January 2027 — see
[Honest limitations](#honest-limitations).

---

## The problem this exists to solve

Three challenges in a row, the same failure appeared in a different costume:

| Target | The surface that shouldn't have been there | What it cost | Fix |
|---|---|---|---|
| GLP-1R | the lipid-facing belt of a membrane receptor | designs piled onto a face that is inside the membrane in any real assay | trim the target |
| TfR1 | a domain cut out of a multi-domain protein, exposing a buried hydrophobic pocket | 339 trajectories, 1348 designs, 95 accepted — all unusable; artificial-surface share had a median of 47% | never truncate; use the full chain |
| KRAS G12D pMHC | none — the target was fine, but BindCraft counts a "hotspot contact" at **20 Å** CB–CB | interfaces landed 72–100% on the α1/α2 helices while nominally satisfying hotspots written on the peptide | tighten the criterion, not the target |

The generalisation, which is the actual content of this repository:

> Any surface that is artificial — one that does not exist, or is not
> accessible, in the real assay — will win. AlphaFold hallucination finds it,
> settles on it, and reports excellent interface metrics while doing so.

Guidance does not prevent this. Either the surface must not exist in the input,
or the constraint has to be made to genuinely bind. Both failures were caught
only by checking where the interface actually landed, which is why
`contacts_pmhc.py` exists and why it reports absolute contact counts rather than
percentages alone.

### The 20 Å finding

BindCraft's `default_4stage_multimer.json` ships `inter_contact_distance: 20.0`
with `inter_contact_number: 2`. A real residue–residue contact is about 8 Å
CB–CB. At 20 Å, a design lying on the α1/α2 helices more than a dozen ångström
from the peptide still "satisfies" hotspots written on the peptide, so the
hotspot string carries almost no weight in the loss.

A related trap: the run log will not tell you that this went wrong. BindCraft's
failure CSV carries a `Trajectory_WrongHotspot` column, and it read 0 for every
run here — but that zero is structural, not evidence. In the version used for
these runs the column is created by `generate_filter_pass_csv` and never
incremented: the six other trajectory counters each have an explicit
`update_failures` call in `functions/colabdesign_utils.py`, this one has none,
and no shipped filter carries that name. A design that lands nowhere near its
hotspots is therefore never recorded as having done so.

What was measured is the interface itself: a median peptide share of 12.9%, and
not one design reaching the side chain of the mutated residue — closest approach
4.85 Å.

Tightening to `inter_contact_distance: 10.0` with `weights_con_inter: 2.0`
raised the median peptide share from ~14.9% to ~20%, reproducibly, in two
independent length ranges.

Two caveats on that number. The ~14.9% baseline is the control arm of that
matched comparison; the 12.9% quoted above is the median of an earlier batch, so
the two are not the same population and should not be read as a before/after
pair. And the two parameters were changed together, so the improvement cannot be
attributed to either one on its own — no 2×2 was run.

---

## What is here

```
scripts/
  prep_pmhc.py        build the three target states from crystal structures,
                      with five mandatory self-checks before anything downstream
  hotspots_pmhc.py    Shrake-Rupley SASA (self-implemented, numpy only) →
                      what is exposed, what is rim, what is off-limits
  contacts_pmhc.py    where the interface actually landed, by sequence-located
                      segmentation rather than chain ID
  rescreen3.py        three-state counter-screen under one identical protocol
  mpnn_more.py        resample a backbone that has already produced a hit
  shortlist.py        consolidate every batch, classify, per-backbone statistics
  final_pick.py       assemble the final submission under explicit gates
config/               BindCraft target settings
examples/kras_g12d/   the real Challenge 5 shortlist and submission
tests/                closed-form SASA checks, backbone grouping, and a
                      regression test pinned to the submission that was made
```

### Three-state counter-screening

The KRAS G12D challenge asked for three things at once: bind the mutant peptide
on HLA-A\*11:01, do not bind the same HLA carrying wild-type peptide, and do not
bind empty HLA. The heavy chain and β2m are identical in all three constructs,
so an interface that is not peptide-centric fails all three.

`rescreen3.py` predicts the same sequence against all three constructs under
**one identical protocol** — same models, same recycles, same initial-guess
setting. Absolute confidence from AlphaFold is not trustworthy here; the
difference between states, measured the same way, is. That approach was
validated on the previous challenge, where it separated 33 variants and
eliminated 15.

Reproducibility was checked rather than assumed: one design scored +0.207 /
+0.090 and +0.205 / +0.088 in two fully independent jobs.

### Selection gates

Every threshold in `final_pick.py` is a command-line option with its reasoning
in the help text. The defaults are the ones that produced the real submission:

| Class | Gate | What it is betting on |
|---|---|---|
| A | ΔipTM vs WT > 0.05 **and** vs apo > 0.05 | all three objectives |
| B | ΔipTM vs apo > 0.15 **and** G12D i_pTM > 0.85 | affinity + peptide dependence, specificity abandoned |
| C | highest G12D i_pTM | affinity alone |

with a floor of G12D i_pTM ≥ 0.65 and **at most four designs per backbone**.

The per-backbone cap is the part worth arguing about. If twenty designs come
from one or two backbones and that binding mode turns out to be wrong in the
lab, the entire submission returns nothing. Spreading across eleven backbones
costs expected score and buys information.

`shortlist.py` uses a looser B-class gate (G12D > 0.75) on purpose: it is the
exploration view, meant to show everything worth a human look. `final_pick.py`
tightens to 0.85 because a design taking one of twenty slots has to stand on
its own.

---

## What the data said, including where it contradicted me

- **In silico hit rates (counter-screen pass rates).** Random new backbones
  hit at roughly 2–3%; resampling a backbone
  that has already produced a hit, 10–15%. Backbones that produce keep
  producing; one that has produced nothing stays empty across 20 sequences. The
  highest-value action is therefore to resample a proven backbone, not to search
  for new ones.
- **Screening a backbone on 4 sequences does not work.** One backbone's first
  four sequences scored +0.007, +0.018, −0.000, +0.013 — unremarkable — and its
  full set of twenty contained +0.223 and +0.120. Hits are a tail event of one
  or two per twenty; n = 4 cannot see them. An earlier setting of
  `max_mpnn_sequences: 2` was the single most expensive mistake in the campaign.
- **Peptide contact *percentage* is a poor ranking statistic.** A high
  percentage can simply mean a small denominator: a design at 73.5% had 49 total
  contacts, while one at 29.7% had 276. The second is the one genuinely pressed
  against the peptide. Absolute contact count is the better quantity — and even
  that failed to predict selectivity, so it is reported, not ranked on.
- **Pure-peptide hotspots were worse than peptide + rim anchors.** Hotspots
  confined to a 10-residue chain left the contact term unsatisfiable and designs
  drifted onto the helices entirely.

---

## Honest limitations

- **ΔipTM has never been calibrated against experiment.** It is a surrogate.
  The gates above allocate risk; they do not predict affinity. Experimental
  results for this challenge are scheduled for January 2027, which will be the
  first opportunity to check any of it against ground truth.
- The scripts were written against one target class (peptide–MHC, three chains)
  under competition deadlines. `prep_pmhc.py`, `hotspots_pmhc.py` and
  `contacts_pmhc.py` carry pMHC-specific assumptions — the sequence anchors and
  the P6 mutation-site logic — and would need generalising for another target.
- `mpnn_fix_interface: true` means sequences sampled from one backbone share an
  interface. Differences in ΔipTM within a backbone therefore reflect how the
  rest of the fold changes AlphaFold's confidence, not a different interface.
  The effect is real and reproducible in the model's output; its physical
  meaning is weaker than it first appears.
- Numbering offsets are the quiet killer in this kind of work. Every analysis
  script self-checks its segmentation against a reference sequence instead of
  trusting residue numbers, because getting it wrong fails silently.

---

## Running it

```bash
# targets, with self-checks printed
python3 scripts/prep_pmhc.py 7OW6.pdb 7OW5.pdb -o targets/

# what is exposed and what is off-limits
python3 scripts/hotspots_pmhc.py targets/pmhc_g12d.pdb

# after a design run: where did the interfaces land?
python3 scripts/contacts_pmhc.py 'run*/Accepted/*.pdb' -q --csv contacts.csv

# three-state counter-screen (GPU)
python3 scripts/rescreen3.py 'run*/MPNN/Relaxed/*.pdb' --out rescreen.csv

# consolidate, then assemble
python3 scripts/shortlist.py  --dir .
python3 scripts/final_pick.py --dir . --n 20 --max-per-backbone 4
```

Crystal structures are not bundled: download 7OW6 and 7OW5 from the PDB.
`prep_pmhc.py`, `hotspots_pmhc.py`, `contacts_pmhc.py`, `shortlist.py` and
`final_pick.py` need only Python 3 and numpy; `rescreen3.py` and `mpnn_more.py`
need a GPU, ColabDesign and BindCraft's AlphaFold2 weights.

```bash
python3 -m pytest tests/
```

---

## Credit

BindCraft (Pacesa et al., *Nature* 2025), AlphaFold2, ProteinMPNN and
ColabDesign do the generation and the structure prediction. This repository is
the layer above them: target preparation with self-checks, counter-screening,
and the selection rules — written by me for the Anthropic × Adaptyv 2026
challenge.

MIT licensed.
