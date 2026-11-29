"""A trajectory and the MPNN sequences sampled from it are one backbone.

Getting this wrong silently splits the per-backbone statistics and defeats
the per-backbone cap that keeps a submission from betting everything on one
binding mode. The two modules must agree.
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from shortlist import backbone
from final_pick import backbone_of

TRAJECTORY = "KRASG12D_B_l58_s579619.pdb"
MPNN_CHILD = "KRASG12D_B_l58_s579619_mpnn13_model2.pdb"


def test_trajectory_and_its_mpnn_children_share_a_backbone():
    assert backbone(TRAJECTORY) == backbone(MPNN_CHILD) == "l58_s579619"


def test_both_implementations_agree():
    for name in (TRAJECTORY, MPNN_CHILD,
                 "KRASG12D_B_l99_s10531_mpnn19_model2.pdb",
                 "KRASG12D_A_l79_s986816.pdb"):
        assert backbone(name) == backbone_of(name)


def test_full_path_is_handled():
    assert backbone("/work/run1/" + MPNN_CHILD) == "l58_s579619"
