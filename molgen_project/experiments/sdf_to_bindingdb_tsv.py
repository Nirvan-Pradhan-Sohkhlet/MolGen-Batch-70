"""Convert a BindingDB SDF download into the tab-separated layout that
experiments/make_external_test.py reads. The ligand SMILES is made from each record's molfile block."""
import sys

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

FIELDS = {  # SDF field name (lowercase) -> output column
    "bindingdb target chain 1 sequence": "BindingDB Target Chain Sequence",
    "target name": "Target Name",
    "target source organism according to curator or datasource":
        "Target Source Organism According to Curator or DataSource",
    "ki (nm)": "Ki (nM)",
    "kd (nm)": "Kd (nM)",
    "curation/datasource": "Curation/DataSource",
}
CHAINS_PREFIX = "number of protein chains"
CHAINS_COL = "Number of Protein Chains in Target (bigger than 1 implies a multichain complex)"
COLS = ["Ligand SMILES"] + list(FIELDS.values()) + [CHAINS_COL]


def records(path):
    mol, props, field = [], {}, None
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\r\n")
            if line.startswith("$$$$"):
                yield "\n".join(mol), props
                mol, props, field = [], {}, None
                continue
            if line.startswith("> "):
                name = line[line.find("<") + 1:line.rfind(">")]
                low = name.lower()
                if low in FIELDS:
                    field = FIELDS[low]
                elif low.startswith(CHAINS_PREFIX):
                    field = CHAINS_COL
                else:
                    field = None
                if field:
                    props[field] = ""
            elif field is not None:
                if line == "":
                    field = None
                else:
                    props[field] = (props[field] + " " + line).strip()
            elif not props and not any(l.startswith("> ") for l in mol[-1:]):
                mol.append(line)  # molfile block (before the first field)


def main(src, dst):
    n = kept = nosmi = 0
    with open(dst, "w", encoding="utf-8") as out:
        out.write("\t".join(COLS) + "\n")
        for molblock, p in records(src):
            n += 1
            if n % 200_000 == 0:
                print(f"{n} records read, {kept} kept", file=sys.stderr, flush=True)
            if not (p.get("Ki (nM)", "").strip() or p.get("Kd (nM)", "").strip()):
                continue
            if not p.get("BindingDB Target Chain Sequence", "").strip():
                continue
            p["BindingDB Target Chain Sequence"] = "".join(p["BindingDB Target Chain Sequence"].split())    
            m = Chem.MolFromMolBlock(molblock, sanitize=True)
            if m is None:
                nosmi += 1
                continue
            p["Ligand SMILES"] = Chem.MolToSmiles(m)
            out.write("\t".join(p.get(c, "").replace("\t", " ") for c in COLS) + "\n")
            kept += 1
    print(f"{n} records read, {kept} written to {dst}, {nosmi} skipped (structure unreadable)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])


