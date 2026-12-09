"""Aggregate statistics for the ABraOM/SABE dataset (no individual-level output).

Reads an ABraOM delivery (genotype VCF + phenotype and ancestry spreadsheets)
and writes one JSON file per table, each ``{"rows": [...], "meta": [...]}``.
These files feed the dashboard page in ``dashboard.html`` (see README.md).

Only aggregated counts and summary statistics are written: no sample IDs and
no per-individual values leave the input files.

Usage:
    python3 scripts/experiments/abraom_dataset_stats/abraom_stats.py \
        [--data-dir data/abraom] [--out-dir results/abraom_dataset_stats]

Requires the project's ``stats`` extra (pandas + openpyxl):  pip install -e '.[stats]'
"""
import argparse
import json
import math
import statistics as st
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

def read_xlsx(path):
    """Return {sheet_name: [[cell, ...], ...]} with every cell as text ('' for empty cells)."""
    sheets = pd.read_excel(path, sheet_name=None, header=None, dtype=str)
    out = {}
    for name, df in sheets.items():
        rows = [["" if pd.isna(v) else str(v) for v in row] for row in df.itertuples(index=False)]
        while rows and not any(rows[-1]):
            rows.pop()
        out[name] = rows
    return out


def _pick(data_dir, explicit, pattern, what):
    if explicit:
        return explicit
    found = sorted(data_dir.glob(pattern))
    if len(found) != 1:
        sys.exit(f"Expected exactly one {what} matching {pattern!r} in {data_dir}, found {len(found)}; "
                 f"pass it explicitly.")
    return found[0]


_ap = argparse.ArgumentParser(description="Aggregate statistics for the ABraOM/SABE dataset.")
_ap.add_argument("--data-dir", type=Path, default=Path("data/abraom"), help="folder with the ABraOM delivery")
_ap.add_argument("--out-dir", type=Path, default=Path("results/abraom_dataset_stats"),
                 help="where to write the JSON tables (keep it outside Git)")
_ap.add_argument("--vcf", type=Path, help="genotype VCF (default: the single *.vcf in --data-dir)")
_ap.add_argument("--phenotypes", type=Path, help="phenotype .xlsx (default: FENOTIPOS*.xlsx)")
_ap.add_argument("--ancestry", type=Path, help="ancestry .xlsx (default: Ancestr*.xlsx)")
_ap.add_argument("--phenotype-sheet", default="Plan1")
_ap.add_argument("--ancestry-sheet", default="Sheet2", help="sheet with ID, Self, dense-Eng, EUR, AFR, EAS, NAM")
_ap.add_argument("--demography-sheet", default="Sheet3", help="sheet with ID, age, sex, self-description")
ARGS = _ap.parse_args()
DATA, OUT = ARGS.data_dir, ARGS.out_dir
VCF = _pick(DATA, ARGS.vcf, "*.vcf", "VCF")
PHEN_XLSX = _pick(DATA, ARGS.phenotypes, "FENOTIPOS*.xlsx", "phenotype spreadsheet")
ANC_XLSX = _pick(DATA, ARGS.ancestry, "Ancestr*.xlsx", "ancestry spreadsheet")
OUT.mkdir(parents=True, exist_ok=True)
CODE = Path(__file__).read_text(encoding="utf-8")
ANC = read_xlsx(ANC_XLSX)
PHEN = read_xlsx(PHEN_XLSX)


def num(v):
    if v in ("", "na", "x", None):
        return None
    try:
        f = float(v)
    except ValueError:
        return None
    return f if math.isfinite(f) else None


def q(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def r(x, d=3):
    return None if x is None else round(x, d)


def save(name, rows, inputs):
    meta = [{"label": "abraom_stats.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": inputs}]
    with open(OUT / f"{name}.json", "w", encoding="utf-8") as fh:
        json.dump({"rows": rows, "meta": meta}, fh, ensure_ascii=False)
    print(name, len(rows))


# ---------------- VCF ----------------
samples, sites = [], []
with open(VCF, encoding="utf-8") as fh:
    for line in fh:
        if line.startswith("##"):
            continue
        f = line.rstrip("\n").split("\t")
        if line.startswith("#CHROM"):
            samples = [s.split("_")[0] for s in f[9:]]
            continue
        ac = an = miss = 0
        for g in f[9:]:
            if g == "./.":
                miss += 1
                continue
            an += 2
            ac += (g == "0/1") + 2 * (g == "1/1")
        af = ac / an if an else 0.0
        maf = min(af, 1 - af)
        mac = min(ac, an - ac)
        sites.append({"pos": int(f[1]), "rs": f[2].startswith("rs"),
                      "tipo": "SNV" if len(f[3]) == 1 and len(f[4]) == 1 else "Indel",
                      "mac": mac, "maf": maf, "miss": miss})
vcf_ids = set(samples)
n_gt = len(sites) * len(samples)


def af_class(s):
    if s["mac"] == 0:
        return "Monomórfica (MAC = 0)"
    if s["mac"] == 1:
        return "Singleton (MAC = 1)"
    if s["maf"] < 0.01:
        return "Rara (MAF < 1%)"
    if s["maf"] < 0.05:
        return "Baixa frequência (1–5%)"
    return "Comum (MAF ≥ 5%)"


CLASSES = ["Monomórfica (MAC = 0)", "Singleton (MAC = 1)", "Rara (MAF < 1%)",
           "Baixa frequência (1–5%)", "Comum (MAF ≥ 5%)"]
cnt = Counter((af_class(s), s["tipo"]) for s in sites)
save("variant_classes", [{"ordem": i, "classe": c, "SNV": cnt[(c, "SNV")], "Indel": cnt[(c, "Indel")],
                          "total": cnt[(c, "SNV")] + cnt[(c, "Indel")]} for i, c in enumerate(CLASSES)], VCF.name)

lo = min(s["pos"] for s in sites) // 5000 * 5000
hi = max(s["pos"] for s in sites) // 5000 * 5000
dens = []
for b in range(lo, hi + 1, 5000):
    inb = [s for s in sites if b <= s["pos"] < b + 5000]
    dens.append({"inicio": b, "fim": b + 5000, "SNV": sum(s["tipo"] == "SNV" for s in inb),
                 "Indel": sum(s["tipo"] == "Indel" for s in inb),
                 "polimorficas": sum(s["mac"] > 0 for s in inb)})
save("variant_density", dens, VCF.name)

# ---------------- Ancestry ----------------
s2 = [x for x in ANC[ARGS.ancestry_sheet][1:] if x and x[0]]
s3 = {x[0]: x for x in ANC[ARGS.demography_sheet][2:] if x and x[0]}
PT = {"White": "Branco", "Mixed": "Pardo / misto", "Black": "Preto", "Asian": "Asiático",
      "Native-American": "Indígena", "Not available": "Sem informação"}
COMP = ["EUR", "AFR", "NAM", "EAS"]
anc = [{"id": x[0], "grupo": PT.get(x[4], x[4]), "raw": x[1],
        **{c: float(x[5 + ["EUR", "AFR", "EAS", "NAM"].index(c)]) for c in COMP}}
       for x in s2 if x[0] in vcf_ids]
groups = Counter(a["grupo"] for a in anc)
save("self_reported", [{"grupo": g, "n": n, "pct": r(n / len(anc) * 100, 1),
                        **{c: r(st.mean(a[c] for a in anc if a["grupo"] == g), 4) for c in COMP}}
                       for g, n in groups.most_common()], f"{ANC_XLSX.name} ({ARGS.ancestry_sheet})")
raw = Counter(a["raw"] for a in anc)
save("self_reported_raw", [{"resposta": k, "n": v} for k, v in raw.most_common()],
     f"{ANC_XLSX.name} ({ARGS.ancestry_sheet}, coluna Self)")
save("ancestry_summary", [{"componente": c, "media": r(st.mean(a[c] for a in anc), 4),
                           "mediana": r(q([a[c] for a in anc], .5), 4), "p25": r(q([a[c] for a in anc], .25), 4),
                           "p75": r(q([a[c] for a in anc], .75), 4),
                           "n_acima_50": sum(a[c] > .5 for a in anc), "n": len(anc)} for c in COMP],
     f"{ANC_XLSX.name} ({ARGS.ancestry_sheet})")
hist = []
for c in COMP:
    for b in range(20):
        hist.append({"componente": c, "x0": b / 20, "x1": (b + 1) / 20,
                     "n": sum(b / 20 <= a[c] < (b + 1) / 20 or (b == 19 and a[c] >= 1) for a in anc)})
save("ancestry_hist", hist, f"{ANC_XLSX.name} ({ARGS.ancestry_sheet})")

# ---------------- Phenotypes ----------------
ph = PHEN[ARGS.phenotype_sheet]
hdr = ph[2]
# The phenotype sheet has duplicated names (Gluc, Creatinine in blood and urine), so columns are read by
# position. Stop if a new delivery moved any of them instead of silently reading the wrong column.
EXPECTED_COLUMNS = {
    0: "HLI-internal", 2: "Gender", 3: "Age-at-blood-collection", 5: "Cohort", 8: "BMI-calc-2010",
    11: "c08-CardioEventsScore", 24: "c09-Strokes_score", 37: "c04-Hypertension_score", 50: "c05-Diabetes_Score",
    96: "Alcohol_score", 107: "SMOKING-SCORE", 108: "c06-CANCER_SCORE", 119: "LowPhysical-activity-2010",
    120: "Reduced-HandGrip-Strength-2010", 121: "Reduced-gait-speed-2010", 122: "Weight-Loss-2010",
    123: "Fatigue-2010", 124: "Number-of-Frailty-components-2010", 125: "Frailty-category-2010",
    126: "c07_-_PULM_SCORE", 136: "b09t", 137: "Cognitive_Score", 141: "Score", 143: "Sist1", 144: "Dias1",
    145: "Sist2", 146: "Dias2", 147: "Sist3", 148: "Dias3", 151: "Hemoglobin", 153: "Leuc-count",
    154: "Platelet", 155: "Cholest", 156: "Hdlc", 157: "Ldl", 158: "Triglic", 159: "Gluc", 160: "Urea",
    161: "Creatinine", 165: "Albumin", 166: "Uric acid", 167: "CRP", 168: "Hb_glyc", 169: "Tsh", 175: "Ferritin",
}
_moved = {i: (name, hdr[i] if i < len(hdr) else None) for i, name in EXPECTED_COLUMNS.items()
          if i >= len(hdr) or hdr[i] != name}
if _moved:
    sys.exit("Phenotype columns changed (index: expected, found): %s. Update EXPECTED_COLUMNS and the "
             "NUMVARS/BINVARS/CATS indexes below." % _moved)
P = [x + [""] * (len(hdr) - len(x)) for x in ph[3:] if x and x[0]]
SUB = {"todos": P, "vcf": [x for x in P if x[0] in vcf_ids]}

sex_vcf = Counter(s3[i][2] for i in samples if i in s3)
SEXPT = {"F": "Feminino", "M": "Masculino"}
sex_rows = [{"conjunto": "Genotipados (VCF)", "sexo": SEXPT.get(k, "Sem informação"), "n": v}
            for k, v in sorted(sex_vcf.items())]
sex_rows += [{"conjunto": "Fenotipados", "sexo": SEXPT.get(k, "Sem informação"), "n": v}
             for k, v in sorted(Counter(x[2] for x in P).items())]
save("sex", sex_rows, f"{ANC_XLSX.name} ({ARGS.demography_sheet}) + {PHEN_XLSX.name}")

ages_vcf = [float(s3[i][1]) for i in samples if i in s3 and num(s3[i][1]) is not None]

COH = ["A-00", "B-06", "C-10", "80plus"]
save("pheno_cohort", [{"coorte": c, "sexo": SEXPT.get(sx, "Sem informação"),
                       "n_fenotipo": sum(x[5] == c and x[2] == sx for x in P),
                       "n_com_vcf": sum(x[5] == c and x[2] == sx for x in SUB["vcf"])}
                      for c in COH for sx in ("F", "M", "na")
                      if sum(x[5] == c and x[2] == sx for x in P)], PHEN_XLSX.name)

overview = {"amostras_vcf": len(samples), "variantes": len(sites),
            "snv": sum(s["tipo"] == "SNV" for s in sites), "indel": sum(s["tipo"] == "Indel" for s in sites),
            "com_rsid": sum(s["rs"] for s in sites), "polimorficas": sum(s["mac"] > 0 for s in sites),
            "regiao_inicio": min(s["pos"] for s in sites), "regiao_fim": max(s["pos"] for s in sites),
            "genotipos_faltantes_pct": r(sum(s["miss"] for s in sites) / n_gt * 100, 2),
            "fenotipados": len(P), "fenotipados_com_vcf": len(SUB["vcf"]),
            "vcf_sem_fenotipo": len(vcf_ids - {x[0] for x in P}),
            "fenotipados_sem_vcf": len(P) - len(SUB["vcf"]),
            "idade_mediana_vcf": r(q(ages_vcf, .5), 1),
            "eur_media_pct": r(st.mean(a["EUR"] for a in anc) * 100, 1)}
save("overview", [overview], f"{VCF.name} + {ANC_XLSX.name} + {PHEN_XLSX.name}")

# column index -> (key, label, unit, domain); indexes avoid the duplicated names (Gluc, Creatinine)
NUMVARS = [
    (3, "idade", "Idade na coleta", "anos", "Demografia"),
    (8, "imc2010", "IMC (2010)", "kg/m²", "Antropometria"),
    ("sist", "pas", "Pressão sistólica (média de 3)", "mmHg", "Pressão arterial"),
    ("dias", "pad", "Pressão diastólica (média de 3)", "mmHg", "Pressão arterial"),
    (151, "hb", "Hemoglobina", "g/dL", "Hemograma"),
    (153, "leuco", "Leucócitos", "/mm³", "Hemograma"),
    (154, "plaq", "Plaquetas", "/mm³", "Hemograma"),
    (155, "colt", "Colesterol total", "mg/dL", "Lipídios"),
    (156, "hdl", "HDL", "mg/dL", "Lipídios"),
    (157, "ldl", "LDL", "mg/dL", "Lipídios"),
    (158, "tg", "Triglicerídeos", "mg/dL", "Lipídios"),
    (159, "gli", "Glicemia", "mg/dL", "Glicemia"),
    (168, "hba1c", "Hemoglobina glicada", "%", "Glicemia"),
    (161, "creat", "Creatinina", "mg/dL", "Função renal"),
    (160, "ureia", "Ureia", "mg/dL", "Função renal"),
    (166, "urico", "Ácido úrico", "mg/dL", "Função renal"),
    (167, "pcr", "Proteína C reativa", "", "Inflamação"),
    (175, "ferritina", "Ferritina", "", "Outros"),
    (169, "tsh", "TSH", "", "Outros"),
    (165, "albumina", "Albumina", "g/dL", "Outros"),
    (136, "mmse", "mMEEM (b09t)", "pontos", "Cognição"),
    (141, "carga", "Escore de carga de saúde (0–14)", "pontos", "Escores"),
]


def getnum(x, col):
    if col == "sist":
        v = [num(x[i]) for i in (143, 145, 147)]
    elif col == "dias":
        v = [num(x[i]) for i in (144, 146, 148)]
    else:
        return num(x[col])
    v = [a for a in v if a is not None]
    return st.mean(v) if v else None


numrows, histrows = [], []
for sub, rows in SUB.items():
    for col, key, label, unit, dom in NUMVARS:
        xs = [v for v in (getnum(x, col) for x in rows) if v is not None]
        numrows.append({"subset": sub, "var": key, "variavel": label, "unidade": unit, "dominio": dom,
                        "n": len(xs), "faltantes": len(rows) - len(xs),
                        "media": r(st.mean(xs)), "dp": r(st.stdev(xs)), "min": r(min(xs)),
                        "p25": r(q(xs, .25)), "mediana": r(q(xs, .5)), "p75": r(q(xs, .75)), "max": r(max(xs))})
        a, b = q(xs, .01), q(xs, .99)
        if b == a:
            b = a + 1
        nb = 20
        w = (b - a) / nb
        counts = [0] * nb
        for v in xs:
            counts[min(nb - 1, max(0, int((v - a) / w)))] += 1
        for i, c in enumerate(counts):
            histrows.append({"subset": sub, "var": key, "x0": r(a + i * w), "x1": r(a + (i + 1) * w), "n": c})
save("pheno_numeric", numrows, f"{PHEN_XLSX.name} ({ARGS.phenotype_sheet})")
save("pheno_hist", histrows, f"{PHEN_XLSX.name} ({ARGS.phenotype_sheet})")

BINVARS = [
    (37, "Hipertensão (C.4)", "Doenças autorreferidas"),
    (50, "Diabetes (C.5)", "Doenças autorreferidas"),
    (11, "Evento cardiovascular (C.8)", "Doenças autorreferidas"),
    (24, "AVC (C.9)", "Doenças autorreferidas"),
    (126, "Doença pulmonar (C.7)", "Doenças autorreferidas"),
    (108, "Câncer (C.6)", "Doenças autorreferidas"),
    (107, "Escore de tabagismo (C.24)", "Hábitos"),
    (96, "Escore de álcool (C.23)", "Hábitos"),
    (137, "Escore cognitivo (mMEEM)", "Cognição"),
    (119, "Baixa atividade física", "Fragilidade (2010)"),
    (120, "Força de preensão reduzida", "Fragilidade (2010)"),
    (121, "Marcha lenta", "Fragilidade (2010)"),
    (123, "Fadiga", "Fragilidade (2010)"),
    (122, "Perda de peso", "Fragilidade (2010)"),
]
binrows = []
for sub, rows in SUB.items():
    for col, label, dom in BINVARS:
        vals = [x[col] for x in rows if x[col] in ("0", "1")]
        binrows.append({"subset": sub, "var": hdr[col], "variavel": label, "dominio": dom,
                        "n_validos": len(vals), "n_sim": vals.count("1"),
                        "prevalencia": r(vals.count("1") / len(vals) * 100, 1) if vals else None})
save("pheno_binary", binrows, f"{PHEN_XLSX.name} ({ARGS.phenotype_sheet})")

CATS = [(125, "Categoria de fragilidade (Fried, 2010)", {"0": "Robusto", "1": "Pré-frágil", "2": "Frágil"}),
        (124, "Nº de componentes de fragilidade", None),
        (141, "Escore de carga de saúde", None)]
catrows = []
for sub, rows in SUB.items():
    for col, label, lab in CATS:
        c = Counter(x[col] for x in rows if num(x[col]) is not None)
        for k in sorted(c, key=float):
            catrows.append({"subset": sub, "var": hdr[col], "variavel": label,
                            "nivel": lab[k] if lab else str(int(float(k))), "ordem": float(k), "n": c[k]})
save("pheno_categorical", catrows, f"{PHEN_XLSX.name} ({ARGS.phenotype_sheet})")
