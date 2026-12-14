"""Convert a BindingDB SDF download (e.g. BindingDB_All_2D_202612.sdf) into the tab-separated layout
that experiments/make_external_test.py reads.

    python experiments/sdf_to_bindingdb_tsv.py data/BindingDB_All_2D_202612.sdf data/BindingDB_All.tsv

Each record is a molfile followed by "> <Field name>" blocks and a "$$$$" terminator. Only the fields
the test builder needs are kept (field names are copied as they are). A record is written when it has
a filled-in Ki or Kd value and a target chain sequence, and (default) its Curation/DataSource does not
mention ChEMBL, a training source. The ligand SMILES is the "Ligand SMILES" field when the record has
one, otherwise it is computed from the molfile with RDKit. The file is streamed; the counts of
records dropped for each reason are printed at the end, so a surprisingly small output can be traced.
"""
import argparse
import re
import sys

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

KEEP = ("chain sequence", "ligand smiles", "target name", "organism", "ki (nm)", "kd (nm)",
        "curation", "number of protein chains")
NAME = re.compile(r"^>\s+<(.*)>\s*(\(\d+\))?\s*$")  # greedy: a field name may itself contain '>'


def records(path):
    """Yield (molfile lines, {kept field: value}) for every record of the SDF."""
    mol, props, field, keep, in_props = [], {}, None, False, False
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\r\n")
            if line.startswith("$$$$"):
                yield mol, props
                mol, props, field, keep, in_props = [], {}, None, False, False
                continue
            m = NAME.match(line) if line.startswith(">") else None
            if m:
                in_props = True
                field = m.group(1)
                keep = any(k in field.lower() for k in KEEP)
                if keep:
                    props[field] = ""
            elif in_props:
                if field is not None:
                    if line == "":
                        field, keep = None, False
                    elif keep:
                        props[field] = (props[field] + " " + line).strip()
            else:
                mol.append(line)
    if props:
        yield mol, props


def smiles_from_molfile(lines):
    mol = Chem.MolFromMolBlock("\n".join(lines))
    return Chem.MolToSmiles(mol) if mol is not None and mol.GetNumAtoms() else None


def convert(src, dst, exclude_source="ChEMBL"):
    rows, columns, n = [], {"Ki (nM)", "Kd (nM)", "Ligand SMILES"}, 0
    drop = dict(no_affinity=0, no_sequence=0, excluded_source=0, unreadable_structure=0)
    for mol, rec in records(src):
        n += 1
        if n % 200_000 == 0:
            print(f"{n} records read, {len(rows)} kept", file=sys.stderr, flush=True)
        if not any(v.strip() for k, v in rec.items() if k.lower() in ("ki (nm)", "kd (nm)")):
            drop["no_affinity"] += 1
            continue
        if not any(v.strip() for k, v in rec.items() if "chain sequence" in k.lower()):
            drop["no_sequence"] += 1
            continue
        if exclude_source and exclude_source.lower() in rec.get("Curation/DataSource", "").lower():
            drop["excluded_source"] += 1
            continue
        smi = rec.get("Ligand SMILES", "").strip() or smiles_from_molfile(mol)
        if not smi:
            drop["unreadable_structure"] += 1
            continue
        rec["Ligand SMILES"] = smi
        rows.append(rec)
        columns.update(rec)
    cols = sorted(columns)
    with open(dst, "w", encoding="utf-8") as out:
        out.write("\t".join(cols) + "\n")
        for rec in rows:
            out.write("\t".join(rec.get(c, "").replace("\t", " ") for c in cols) + "\n")
    print(f"{n} records read, {len(rows)} written to {dst}")
    print("dropped:", drop)
    print("columns:", cols)
    return n, len(rows), drop


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sdf")
    ap.add_argument("tsv")
    ap.add_argument("--exclude-source", default="ChEMBL",
                    help="skip records whose Curation/DataSource contains this ('' keeps every source)")
    a = ap.parse_args()
    convert(a.sdf, a.tsv, a.exclude_source)


if __name__ == "__main__":
    main()

