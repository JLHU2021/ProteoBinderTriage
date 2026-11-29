# Challenge 5 — KRAS G12D / HLA-A*11:01

The real shortlist and submission from the Anthropic × Adaptyv 2026 design
challenge, submitted 2026-11-09. All 20 passed the novelty check.

| File | What it is |
|---|---|
| `shortlist.csv` | 140 designs that completed the three-state counter-screen, with contact statistics where available |
| `submission_kras.csv` | the 20 submitted sequences, as uploaded |
| `submission_kras_detail.csv` | the same 20 with every metric behind the decision |

Shape of the submission: 20 designs across 11 backbones, no cysteines, lengths
45–99, split 12 A / 5 B / 3 C.

The three best by ΔipTM vs wild-type:

| Design | G12D i_pTM | ΔWT | Δapo |
|---|---|---|---|
| l54_s22565_mpnn13 | 0.912 | +0.260 | +0.075 |
| l99_s10531_mpnn19 | 0.763 | +0.223 | +0.290 |
| l95_s944719_mpnn1 | 0.848 | +0.207 | +0.090 |

`tests/test_selection_regression.py` re-derives each design's class from the
default gates and checks it against the class it was actually submitted under,
so the shipped thresholds cannot drift away from this record unnoticed.

Experimental results are scheduled for January 2027. Nothing here has been
checked against a measurement yet.
