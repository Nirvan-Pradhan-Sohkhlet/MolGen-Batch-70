"""Tiny SYNTHETIC demo dataset, used only to smoke-test the pipeline end to end.

The ligands are real, well-known drug molecules, but the protein sequences are
RANDOMLY GENERATED placeholders (three fake "targets"); they are NOT the real targets of
these drugs. Models trained on this data are meaningless chemically. For real results,
train on BindingDB / ChEMBL / PDBbind exports (see README).
"""
from __future__ import annotations

import random
from typing import List

from .data import Pair
from .tokenizer import AMINO_ACIDS

DEMO_SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "CC(=O)Nc1ccc(O)cc1",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "COc1ccc2cc(ccc2c1)C(C)C(=O)O",
    "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1",
    "CC(C)NCC(O)COc1cccc2ccccc12",
    "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21",
    "CCN(CC)CC(=O)Nc1c(C)cccc1C",
    "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O",
    "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1",
    "CN1CCCC1c1cccnc1",
    "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(n1)-c1cccnc1",
    "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
    "CCCc1nn(C)c2c1nc([nH]c2=O)-c1cc(ccc1OCC)S(=O)(=O)N1CCN(C)CC1",
    "Cc1ccc(cc1)-c1cc(nn1-c1ccc(cc1)S(N)(=O)=O)C(F)(F)F",
    "CNCCC(Oc1ccc(cc1)C(F)(F)F)c1ccccc1",
    "CNC1CCC(c2ccc(Cl)c(Cl)c2)c2ccccc12",
    "CCCCc1nc(Cl)c(CO)n1Cc1ccc(cc1)-c1ccccc1-c1nn[nH]n1",
    "OC(=O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O",
    "CCC(=C(c1ccccc1)c1ccc(OCCN(C)C)cc1)c1ccccc1",
    "Nc1nc2n(COCCO)cnc2c(=O)[nH]1",
    "OC1(CCN(CCCC(=O)c2ccc(F)cc2)CC1)c1ccc(Cl)cc1",
    "CC(C(=O)O)c1cccc(c1)C(=O)c1ccccc1",
    "O=C1NC(=O)C(N1)(c1ccccc1)c1ccccc1",
    "CCOC(=O)C1=C(COCCN)NC(C)=C(C1c1ccccc1Cl)C(=O)OC",
    "Cc1nccn1CC1CCc2c(C1=O)c1ccccc1n2C",
    "CC(NC(C)(C)C)C(=O)c1cccc(Cl)c1",
    "COc1cccc(c1)C1(O)CCCCC1CN(C)C",
    "CN(C)CCOC(c1ccccc1)c1ccccc1",
    "OC(=O)COCCN1CCN(CC1)C(c1ccccc1)c1ccc(Cl)cc1",
    "COCCc1ccc(OCC(O)CNC(C)C)cc1",
    "OC1N=C(c2ccccc2Cl)c2cc(Cl)ccc2NC1=O",
]


def random_protein(rng: random.Random, length: int = 60) -> str:
    return "".join(rng.choice(AMINO_ACIDS[:20]) for _ in range(length))


def demo_pairs(n_targets: int = 3, seed: int = 0) -> List[Pair]:
    """Assign each demo molecule to one of `n_targets` random placeholder proteins."""
    rng = random.Random(seed)
    proteins = [random_protein(rng) for _ in range(n_targets)]
    return [Pair(proteins[i % n_targets], smi) for i, smi in enumerate(DEMO_SMILES)]
