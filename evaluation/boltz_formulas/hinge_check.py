"""Does the Boltz-2 pose put a ligand N/O near the HER2 hinge (Met801 backbone)?

python -m evaluation.boltz_formulas.hinge_check OUT.csv BOLTZ.csv WORKDIR [WORKDIR ...] 

Reads the saved predictions (`boltz2_<id>/inputs/m<k>.yaml` + `.../predictions/m<k>/m<k>_model_0.cif`),
matches molecules by SMILES, and per molecule reports the shortest distance between a ligand N or O
and the backbone N / O of Leu800 / Met801 (hinge) and Gln799 O, plus pocket-contact checks. The kinase domain
of the input sequence starts at residue 706, so label_seq_id i is residue 705 + i (Met801 = 96).
"""
import csv, glob, math, os, re, sys

HINGE = {94: "Q799", 95: "L800", 96: "M801"}
HBOND = 3.5


def read_cif(path):
    cols, rows, ligand = [], [], []
    for line in open(path):
        if line.startswith("_atom_site."):
            cols.append(line.strip().split(".")[1])
        elif line.startswith(("ATOM", "HETATM")):
            f = line.split()
            d = dict(zip(cols, f))
            xyz = (float(d["Cartn_x"]), float(d["Cartn_y"]), float(d["Cartn_z"]))
            rec = (d["group_PDB"], d["label_atom_id"], d["type_symbol"], d["label_comp_id"], d["label_seq_id"], xyz)
            (ligand if d["label_comp_id"].startswith("LIG") else rows).append(rec)
    return rows, ligand


def dist(a, b):
    return math.dist(a, b)


def analyse(cif):
    prot, lig = read_cif(cif)
    heavy = [a for a in lig if a[2] != "H"]
    def nbrs(a):
        return sum(1 for b in heavy if b is not a and dist(a[5], b[5]) < 1.75)
    out = {"hinge_hbond": 0, "hinge_best": 99.0, "hinge_atom": "", "hinge_with": "", "met801_any": 99.0,
           "lys753_nz": 99.0, "cys805_sg": 99.0}
    for a in heavy:
        if a[2] not in ("N", "O"):
            continue
        for p in prot:
            if p[1] not in ("N", "O") or not p[4].isdigit() or int(p[4]) not in HINGE:
                continue
            d = dist(a[5], p[5])
            if d < out["hinge_best"]:
                out["hinge_best"] = round(d, 2)
                out["hinge_atom"] = f"{a[2]}{nbrs(a)}"
                out["hinge_with"] = f"{HINGE[int(p[4])]}.{p[1]}"
    out["hinge_hbond"] = int(out["hinge_best"] <= HBOND)
    for p in prot:
        if p[4] == "96":
            out["met801_any"] = min(out["met801_any"], round(min(dist(a[5], p[5]) for a in heavy), 2))
    # catalytic Lys753 (index 48) NZ and Cys805 (100) SG
    for p in prot:
        if p[4] == "48" and p[1] == "NZ":
            out["lys753_nz"] = round(min(dist(a[5], p[5]) for a in heavy), 2)
        if p[4] == "100" and p[1] == "SG":
            out["cys805_sg"] = round(min(dist(a[5], p[5]) for a in heavy), 2)
    return out


def main(out_csv, boltz_csv, *workdirs):
    prob = {r["smiles"]: r for r in csv.DictReader(open(boltz_csv))}
    rows = []
    for w in workdirs:
        for y in sorted(glob.glob(os.path.join(w, "boltz2_*", "inputs", "m*.yaml"))):
            smi = re.search(r"smiles: '?([^'\n]+)'?", open(y).read()).group(1)
            k = re.search(r"m(\d+)\.yaml", y).group(1)
            base = os.path.dirname(os.path.dirname(y))
            cif = os.path.join(base, "boltz", "boltz_results_inputs", "predictions", f"m{k}", f"m{k}_model_0.cif")
            if not os.path.exists(cif) or smi not in prob:
                continue
            r = {"smiles": smi, "boltz2_prob": prob[smi].get("boltz2_prob", "")}
            r.update(analyse(cif))
            rows.append(r)
    with open(out_csv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)
    print(len(rows), "molecules ->", out_csv)


if __name__ == "__main__":
    main(*sys.argv[1:])
