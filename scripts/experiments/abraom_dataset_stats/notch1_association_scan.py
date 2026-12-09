"""Single-variant association scan of every clinical trait against the ABraOM genotype VCF.

For each trait and each variant (additive ALT dosage 0/1/2), with statsmodels:
  * continuous traits: rank-based inverse-normal transform (INT), then OLS
        y_INT ~ g + covariates                 -> t test of the genotype coefficient
  * binary traits: logistic regression
        logit P(y = 1) ~ g + covariates        -> Wald test, odds ratio per ALT allele
Three covariate models show what each adjustment does:
  raw    intercept only
  demo   + age, sex, SABE cohort wave
  full   + global ancestry proportions AFR, NAM, EAS (EUR is the reference)
Plus a gene-based burden test: number of rare (MAF < 1%) alleles a person carries inside the
NOTCH1 gene body.

Multiple testing: effective number of independent variants M_eff from the eigenvalues of the
genotype correlation matrix (Li & Ji 2005), Bonferroni over M_eff x traits, and
Benjamini-Hochberg FDR over all full-model tests.

Output is aggregate only (one row per variant x trait x model): no sample IDs.
Requires the project's ``stats`` extra:  pip install -e '.[stats]'

Input VCF: data/abraom/phased/*.fixed.unphased.vcf.gz from phase_region.py, i.e. the ABraOM
genotypes with REF/ALT fixed against hg38 (observed genotypes only, not the phased/imputed ones).

Usage:
    .venv/bin/python scripts/experiments/abraom_dataset_stats/notch1_association_scan.py \\
        [--data-dir data/abraom] [--out-dir results/abraom_notch1_assoc]
"""
import argparse
import gzip
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import ConvergenceWarning, PerfectSeparationWarning

NOTCH1 = (136494433, 136546048)  # GRCh38 gene body, Ensembl ENSG00000148400
CONTINUOUS = {  # trait label -> phenotype column (pandas renames repeated names: blood Gluc/Creatinine come first)
    "IMC 2010": "BMI-calc-2010", "Pressão sistólica": "SIST_MEAN", "Pressão diastólica": "DIAS_MEAN",
    "RDW": "Red-cell-distribution-width", "Eritrócitos": "Erythro-count", "Hemoglobina": "Hemoglobin",
    "Hematócrito": "Hematocrit", "Leucócitos": "Leuc-count", "Plaquetas": "Platelet", "Colesterol total": "Cholest",
    "HDL": "Hdlc", "LDL": "Ldl", "Triglicerídeos": "Triglic", "Glicemia": "Gluc", "Ureia": "Urea",
    "Creatinina": "Creatinine", "Cálcio": "Calcium", "Fósforo": "Phosph", "Ferro": "Iron", "Albumina": "Albumin",
    "Ácido úrico": "Uric acid", "PCR": "CRP", "HbA1c": "Hb_glyc", "TSH": "Tsh", "T4 livre": "T4l", "FSH": "Fsh",
    "LH": "Lh", "Fibrinogênio": "Fibri", "Testosterona": "Testo", "Ferritina": "Ferritin", "mMEEM": "b09t",
    "Nº componentes de fragilidade": "Number-of-Frailty-components-2010", "Carga de saúde": "Score",
}
BINARY = {  # trait label -> (column, values coded 1, values coded 0)
    "Hipertensão (C.4)": ("c04-Hypertension_score", {"1"}, {"0"}),
    "Diabetes (C.5)": ("c05-Diabetes_Score", {"1"}, {"0"}),
    "Evento cardiovascular (C.8)": ("c08-CardioEventsScore", {"1"}, {"0"}),
    "AVC (C.9)": ("c09-Strokes_score", {"1"}, {"0"}),
    "Doença pulmonar (C.7)": ("c07_-_PULM_SCORE", {"1"}, {"0"}),
    "Câncer (C.6)": ("c06-CANCER_SCORE", {"1"}, {"0"}),
    "Tabagismo (escore)": ("SMOKING-SCORE", {"1"}, {"0"}),
    "Álcool (escore)": ("Alcohol_score", {"1"}, {"0"}),
    "Cognição (escore)": ("Cognitive_Score", {"1"}, {"0"}),
    "Baixa atividade física": ("LowPhysical-activity-2010", {"1"}, {"0"}),
    "Força de preensão reduzida": ("Reduced-HandGrip-Strength-2010", {"1"}, {"0"}),
    "Marcha lenta": ("Reduced-gait-speed-2010", {"1"}, {"0"}),
    "Fadiga": ("Fatigue-2010", {"1"}, {"0"}),
    "Perda de peso": ("Weight-Loss-2010", {"1"}, {"0"}),
    "Pré-frágil/frágil vs robusto": ("Frailty-category-2010", {"1", "2"}, {"0"}),
    "Frágil vs robusto": ("Frailty-category-2010", {"2"}, {"0"}),
}
CARDIO_SUBTYPES = ("Arrhythmia", "Infarction", "EnlargedHeart")
MODELS = {
    "raw": [],
    "demo": ["age10", "male", "cohort_B-06", "cohort_C-10"],
    "full": ["age10", "male", "cohort_B-06", "cohort_C-10", "AFR", "NAM", "EAS"],
}


def pick(data_dir, explicit, pattern, what):
    if explicit:
        return explicit
    found = sorted(data_dir.glob(pattern))
    if len(found) != 1:
        sys.exit(f"Expected exactly one {what} matching {pattern!r} in {data_dir}, found {len(found)}.")
    return found[0]


def read_vcf(path):
    """Variant table and a samples x variants ALT-dosage DataFrame with NaN for missing calls."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        n_meta = sum(1 for line in fh if line.startswith("##"))
    vcf = pd.read_csv(path, sep="\t", skiprows=n_meta, dtype=str)
    gt_cols = vcf.columns[9:]
    code = {"0/0": 0.0, "0/1": 1.0, "1/0": 1.0, "1/1": 2.0}
    dosage = vcf[gt_cols].apply(lambda c: c.map(code)).to_numpy(dtype=float).T
    samples = [c.split("_")[0] for c in gt_cols]
    info = vcf[["#CHROM", "POS", "ID", "REF", "ALT"]].rename(columns={"#CHROM": "chrom"})
    info["POS"] = info["POS"].astype(int)
    return info, pd.DataFrame(dosage, index=samples)


def load_people(phen_path, anc_path):
    ph = pd.read_excel(phen_path, sheet_name="Plan1", header=2, dtype=str)
    ph = ph[ph["HLI-internal"].notna()].set_index("HLI-internal")
    num = lambda c: pd.to_numeric(ph[c], errors="coerce")  # noqa: E731  ('na', 'x' -> NaN)
    df = pd.DataFrame(index=ph.index)
    df["age10"] = num("Age-at-blood-collection") / 10.0
    df["male"] = ph["Gender"].map({"M": 1.0, "F": 0.0})
    df["cohort"] = ph["Cohort"]
    for c in ("B-06", "C-10"):
        df[f"cohort_{c}"] = (ph["Cohort"] == c).astype(float)
    df["SIST_MEAN"] = pd.concat([num(c) for c in ("Sist1", "Sist2", "Sist3")], axis=1).mean(axis=1)
    df["DIAS_MEAN"] = pd.concat([num(c) for c in ("Dias1", "Dias2", "Dias3")], axis=1).mean(axis=1)
    for col in CONTINUOUS.values():
        if col not in df:
            df[col] = num(col)
    for label, (col, one, zero) in BINARY.items():
        df[label] = ph[col].map(lambda v: 1.0 if v in one else 0.0 if v in zero else np.nan)
    for sub in CARDIO_SUBTYPES:
        df[f"Cardio: {sub}"] = np.where(ph["c08qual"] == sub, 1.0,
                                        np.where(ph["c08-CardioEventsScore"] == "0", 0.0, np.nan))
    anc = pd.read_excel(anc_path, sheet_name="Sheet2", dtype={"ID": str}).set_index("ID")
    return df.join(anc[["EUR", "AFR", "NAM", "EAS"]], how="inner")


def inverse_normal(y):
    """Rank-based inverse-normal transform."""
    return stats.norm.ppf((stats.rankdata(y) - 0.5) / len(y))


def li_ji_meff(G):
    """Effective number of independent tests from the eigenvalues of the correlation matrix (Li & Ji 2005)."""
    lam = np.abs(np.linalg.eigvalsh(np.corrcoef(G, rowvar=False)))
    return int(np.sum((lam >= 1).astype(float) + (lam - np.floor(lam))))


def scan_trait(job):
    label, kind, y, covars, G, vinfo, min_mac = job
    warnings.simplefilter("ignore", (ConvergenceWarning, PerfectSeparationWarning, RuntimeWarning))
    n = len(y)
    if kind == "continuous":
        y = inverse_normal(y)
    out = []
    for model, cols in MODELS.items():
        C = covars[cols].to_numpy(dtype=float)
        keep = [j for j in range(C.shape[1]) if np.ptp(C[:, j]) > 0]   # e.g. sex for FSH/LH
        base = np.column_stack([np.ones(n), C[:, keep]])
        for j in range(G.shape[1]):
            g = G[:, j]
            mac = min(g.sum(), 2 * n - g.sum())
            if vinfo[j]["kind"] == "single" and mac < min_mac:
                continue
            X = np.column_stack([base, g])
            try:
                if kind == "continuous":
                    fit = sm.OLS(y, X).fit()
                else:
                    fit = sm.Logit(y, X).fit(disp=0, maxiter=100)
            except (np.linalg.LinAlgError, ValueError):
                continue
            beta, se, p = fit.params[-1], fit.bse[-1], fit.pvalues[-1]
            if not np.isfinite(p):
                continue
            out.append({"trait": label, "type": kind, "model": model, "n": n,
                        "n_cases": int(y.sum()) if kind == "binary" else None,
                        **{k: vinfo[j][k] for k in ("variant", "chrom", "pos", "ref", "alt")},
                        "alt_freq": g.mean() / 2, "mac": mac, "beta": beta, "se": se, "p": p})
    return out


def main():
    ap = argparse.ArgumentParser(description="NOTCH1 region association scan for ABraOM clinical traits.")
    ap.add_argument("--data-dir", type=Path, default=Path("data/abraom"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/abraom_notch1_assoc"))
    ap.add_argument("--vcf", type=Path)
    ap.add_argument("--phenotypes", type=Path)
    ap.add_argument("--ancestry", type=Path)
    ap.add_argument("--min-maf", type=float, default=0.01)
    ap.add_argument("--min-mac", type=int, default=10, help="minimum minor allele count in the analysed sample")
    ap.add_argument("--min-cases", type=int, default=50, help="binary traits need this many cases and controls")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    # REF/ALT must follow hg38: the raw PLINK export swaps them where REF is the minor allele,
    # so read the corrected (still unphased, missing calls kept) VCF written by phase_region.py
    vcf = pick(args.data_dir / "phased", args.vcf, "*.fixed.unphased.vcf.gz",
               "REF/ALT-corrected VCF (run phase_region.py first)")
    phen = pick(args.data_dir, args.phenotypes, "FENOTIPOS*.xlsx", "phenotype spreadsheet")
    anc = pick(args.data_dir, args.ancestry, "Ancestr*.xlsx", "ancestry spreadsheet")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    info, dosage = read_vcf(vcf)
    people = load_people(phen, anc)
    people = people[people.index.isin(dosage.index) & people[["age10", "male"]].notna().all(axis=1)]
    print(f"{len(people)} people with genotype, ancestry, age and sex; cohorts {sorted(people['cohort'].unique())}")

    # variants: common single variants + one burden score of rare alleles inside the NOTCH1 gene body
    D = dosage.loc[people.index]
    af = (D.mean() / 2).to_numpy()
    maf = np.minimum(af, 1 - af)
    common = np.where(maf >= args.min_maf)[0]
    rare = np.where((maf > 0) & (maf < args.min_maf) & info["POS"].between(*NOTCH1).to_numpy())[0]
    Dm = D.fillna(D.mean()).to_numpy()                     # mean-impute the few missing calls (0.4%)
    minor_count = np.where(af > 0.5, 2 - Dm, Dm)
    G = np.column_stack([Dm[:, common], minor_count[:, rare].sum(axis=1)])
    vinfo = [{"kind": "single", "variant": info.at[j, "ID"], "chrom": info.at[j, "chrom"],
              "pos": int(info.at[j, "POS"]), "ref": info.at[j, "REF"], "alt": info.at[j, "ALT"]} for j in common]
    vinfo.append({"kind": "burden", "variant": f"BURDEN_NOTCH1_rare({len(rare)})", "chrom": "9", "pos": NOTCH1[0],
                  "ref": "-", "alt": "rare"})
    m_eff = li_ji_meff(Dm[:, common]) + 1
    print(f"{len(common)} common variants, burden over {len(rare)} rare NOTCH1 variants, M_eff per trait = {m_eff}")

    traits = [(lab, "continuous", col) for lab, col in CONTINUOUS.items()]
    traits += [(lab, "binary", lab) for lab in list(BINARY) + [f"Cardio: {s}" for s in CARDIO_SUBTYPES]]
    jobs = []
    for label, kind, col in traits:
        ok = people[col].notna().to_numpy()
        y = people[col].to_numpy(dtype=float)[ok]
        if kind == "binary" and min(y.sum(), len(y) - y.sum()) < args.min_cases:
            print(f"skip {label}: {int(y.sum())} cases / {len(y)}")
            continue
        jobs.append((label, kind, y, people.loc[ok, MODELS["full"]], G[ok], vinfo, args.min_mac))

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = pd.DataFrame([r for part in ex.map(scan_trait, jobs) for r in part])

    full = res["model"] == "full"
    res.loc[full, "q_bh"] = multipletests(res.loc[full, "p"], method="fdr_bh")[1]
    n_traits = res["trait"].nunique()
    res["p_bonf_study"] = np.minimum(res["p"] * m_eff * n_traits, 1.0)
    res.to_csv(args.out_dir / "association_results.tsv", sep="\t", index=False)
    pd.Series({"people": len(people), "common_variants": len(common), "burden_variants": len(rare),
               "m_eff_per_trait": m_eff, "traits": n_traits,
               "bonferroni_study_threshold": 0.05 / (m_eff * n_traits)}).to_csv(
        args.out_dir / "scan_info.tsv", sep="\t", header=False)
    print(f"{len(res)} tests -> {args.out_dir}")


if __name__ == "__main__":
    main()
