"""RDKit-based chemistry utilities: validity, canonicalisation, drug-likeness filters
and generation metrics."""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Sequence, Set

from rdkit import Chem, RDLogger
from rdkit.Chem import QED, Crippen, Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

# Invalid SMILES are expected during generation; keep the console readable.
RDLogger.DisableLog("rdApp.*")

_PAINS: Optional[FilterCatalog] = None
_SASCORER = None
_SASCORER_TRIED = False


def mol_from_smiles(smiles: str) -> Optional[Chem.Mol]:
    """Parse a SMILES string; returns None for invalid or empty molecules."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    return mol


def canonical_smiles(smiles: str) -> Optional[str]:
    mol = mol_from_smiles(smiles)
    return None if mol is None else Chem.MolToSmiles(mol)


def largest_fragment(mol: Chem.Mol) -> Chem.Mol:
    """Strip salts / counter-ions by keeping the fragment with most heavy atoms."""
    frags = Chem.GetMolFrags(mol, asMols=True)
    return max(frags, key=lambda m: m.GetNumHeavyAtoms())


def clean_smiles(smiles: str) -> Optional[str]:
    """Dataset-cleaning helper: parse, keep the largest fragment, canonicalise."""
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    mol = largest_fragment(mol)
    if mol.GetNumAtoms() == 0:
        return None
    return Chem.MolToSmiles(mol)


def sa_score(mol: Chem.Mol) -> Optional[float]:
    """Synthetic accessibility score (1 easy .. 10 hard) via RDKit's Contrib SA_Score.
    Returns None if the contrib module is not shipped with this RDKit build."""
    global _SASCORER, _SASCORER_TRIED
    if not _SASCORER_TRIED:
        _SASCORER_TRIED = True
        try:
            from rdkit.Chem import RDConfig

            sa_dir = os.path.join(RDConfig.RDContribDir, "SA_Score")
            if os.path.isdir(sa_dir):
                sys.path.append(sa_dir)
                import sascorer  # type: ignore

                _SASCORER = sascorer
        except Exception:  # pragma: no cover - depends on the RDKit build
            _SASCORER = None
    if _SASCORER is None:
        return None
    return float(_SASCORER.calculateScore(mol))


def has_pains(mol: Chem.Mol) -> bool:
    global _PAINS
    if _PAINS is None:
        params = FilterCatalogParams()
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
        _PAINS = FilterCatalog(params)
    return _PAINS.HasMatch(mol)


def lipinski_violations(props: Dict[str, float]) -> int:
    return int(
        (props["mol_wt"] > 500)
        + (props["logp"] > 5)
        + (props["hbd"] > 5)
        + (props["hba"] > 10)
    )


def randomize_smiles(smiles: str, rng) -> Optional[str]:
    """A random (non-canonical) SMILES of the same molecule: the atoms are renumbered in a random
    order drawn from `rng` (anything with .shuffle, e.g. `random` or `random.Random`), then written
    without canonicalisation. Returns None if `smiles` cannot be parsed. Reproducible given `rng`."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    order = list(range(mol.GetNumAtoms()))
    rng.shuffle(order)
    return Chem.MolToSmiles(Chem.RenumberAtoms(mol, order), canonical=False)


def ring_sane(mol: Chem.Mol) -> bool:
    """Coarse ring screen for chemically odd rings that RDKit parses and QED does not penalise.

    Rejects a molecule with a ring of more than 7 atoms, a double or aromatic bond inside a 3- or
    4-membered ring (cyclopropene, cyclobutadiene, aromatic azetes), or an aromatic ring that is
    not 5- or 6-membered. A coarse screen, not a stability check."""
    for ring in mol.GetRingInfo().AtomRings():
        if len(ring) > 7:
            return False
        if len(ring) not in (5, 6) and all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            return False
    for b in mol.GetBonds():
        if (b.IsInRingSize(3) or b.IsInRingSize(4)) and (
            b.GetIsAromatic() or b.GetBondType() == Chem.BondType.DOUBLE
        ):
            return False
    return True


def compute_properties(mol: Chem.Mol) -> Dict[str, object]:
    props: Dict[str, object] = {
        "mol_wt": float(Descriptors.MolWt(mol)),
        "logp": float(Crippen.MolLogP(mol)),
        "hbd": int(Lipinski.NumHDonors(mol)),
        "hba": int(Lipinski.NumHAcceptors(mol)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
        "rot_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "qed": float(QED.qed(mol)),
        "sa_score": sa_score(mol),
        "pains": bool(has_pains(mol)),
        "ring_sane": bool(ring_sane(mol)),
    }
    props["lipinski_violations"] = lipinski_violations(props)  # type: ignore[arg-type]
    props["veber_ok"] = bool(props["tpsa"] <= 140 and props["rot_bonds"] <= 10)  # type: ignore[operator]
    return props


def is_drug_like(
    props: Dict[str, object],
    min_qed: float = 0.3,
    max_lipinski_violations: int = 1,
    allow_pains: bool = False,
    require_veber: bool = True,
    require_ring_sane: bool = True,
) -> bool:
    """Drug-likeness filter: Lipinski rule-of-five (default: at most 1 violation),
    Veber rules, QED threshold, optional PAINS exclusion and a ring-sanity screen
    (see `ring_sane`; pass require_ring_sane=False to reproduce results from before it existed)."""
    if require_ring_sane and not props.get("ring_sane", True):
        return False
    if props["lipinski_violations"] > max_lipinski_violations:  # type: ignore[operator]
        return False
    if require_veber and not props["veber_ok"]:
        return False
    if props["qed"] < min_qed:  # type: ignore[operator]
        return False
    if props["pains"] and not allow_pains:
        return False
    return True


def evaluate_smiles(smiles: str) -> Optional[Dict[str, object]]:
    """Canonical SMILES + all properties, or None if the SMILES is invalid."""
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    out: Dict[str, object] = {"smiles": Chem.MolToSmiles(mol)}
    out.update(compute_properties(mol))
    return out


def generation_metrics(
    generated: Sequence[str],
    reference: Optional[Set[str]] = None,
    **filter_kwargs,
) -> Dict[str, float]:
    """Standard generative-chemistry metrics.

    validity   : fraction of generated strings that parse to a molecule
    uniqueness : fraction of valid molecules that are distinct
    novelty    : fraction of unique valid molecules absent from `reference`
    drug_like  : fraction of unique valid molecules passing is_drug_like
    mean_qed   : mean QED of unique valid molecules
    """
    total = len(generated)
    valid: List[str] = []
    for s in generated:
        c = canonical_smiles(s)
        if c is not None:
            valid.append(c)
    unique = sorted(set(valid))

    metrics = {
        "n_generated": float(total),
        "validity": len(valid) / total if total else 0.0,
        "uniqueness": len(unique) / len(valid) if valid else 0.0,
        "novelty": 0.0,
        "drug_like": 0.0,
        "mean_qed": 0.0,
    }
    if unique:
        if reference is not None:
            metrics["novelty"] = sum(s not in reference for s in unique) / len(unique)
        evals = [evaluate_smiles(s) for s in unique]
        evals = [e for e in evals if e is not None]
        if evals:
            metrics["drug_like"] = sum(is_drug_like(e, **filter_kwargs) for e in evals) / len(evals)
            metrics["mean_qed"] = sum(e["qed"] for e in evals) / len(evals)  # type: ignore[misc]
    return metrics
