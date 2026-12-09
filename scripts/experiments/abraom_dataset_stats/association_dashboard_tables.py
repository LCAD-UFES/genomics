"""Aggregate tables for the "NOTCH1 association scan" dashboard.

Reads the output of notch1_association_scan.py (already aggregate: one row per variant x trait x
model, no sample IDs) and writes small JSON tables ``{"rows": [...], "meta": [...]}`` for the
dashboard page in association_dashboard.html.

Usage:
    .venv/bin/python scripts/experiments/abraom_dataset_stats/association_dashboard_tables.py \\
        [--scan-dir results/abraom_notch1_assoc] [--out-dir results/abraom_notch1_assoc/dashboard]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_LABEL = {"raw": "Sem ajuste", "demo": "Idade + sexo + coorte", "full": "+ ancestralidade"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scan-dir", type=Path, default=Path("results/abraom_notch1_assoc"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/abraom_notch1_assoc/dashboard"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).read_text(encoding="utf-8")
    src = "association_results.tsv + scan_info.tsv (notch1_association_scan.py)"

    def save(name, df):
        rows = json.loads(df.to_json(orient="records", force_ascii=False))
        meta = [{"label": Path(__file__).name, "value": code, "type": "code", "lang": "python"},
                {"label": "Input", "value": src}]
        with open(args.out_dir / f"{name}.json", "w", encoding="utf-8") as fh:
            json.dump({"rows": rows, "meta": meta}, fh, ensure_ascii=False)
        print(name, len(rows))

    d = pd.read_csv(args.scan_dir / "association_results.tsv", sep="\t")
    info = pd.read_csv(args.scan_dir / "scan_info.tsv", sep="\t", header=None, index_col=0)[1]
    m_eff, n_traits = int(info["m_eff_per_trait"]), int(info["traits"])
    thr_study = 0.05 / (m_eff * n_traits)
    thr_trait = 0.05 / m_eff
    full = d[d["model"] == "full"].copy()
    full["is_burden"] = full["variant"].str.startswith("BURDEN")

    save("scan_info", pd.DataFrame([{
        "pessoas": int(info["people"]), "variantes_comuns": int(info["common_variants"]),
        "variantes_burden": int(info["burden_variants"]), "m_eff": m_eff, "caracteristicas": n_traits,
        "limiar_estudo": thr_study, "limiar_por_caracteristica": thr_trait,
        "testes_full": int(len(full)), "min_q_full": float(full["q_bh"].min()),
        "n_q05_full": int((full["q_bh"] < 0.05).sum()),
        "n_estudo_full": int((full["p"] < thr_study).sum()),
        "n_por_caract_full": int((full["p"] < thr_trait).sum()),
        "esperado_por_caract": round(n_traits * 0.05, 1),
    }]))

    rows = []
    for i, (m, lab) in enumerate(MODEL_LABEL.items()):
        x = d[d["model"] == m]
        rows.append({"ordem": i, "modelo": m, "rotulo": lab, "testes": len(x),
                     "p_menor_1e3": int((x["p"] < 1e-3).sum()), "esperado_1e3": round(len(x) * 1e-3, 1),
                     "p_por_caract": int((x["p"] < thr_trait).sum()), "p_estudo": int((x["p"] < thr_study).sum()),
                     "mediana_p": round(float(x["p"].median()), 3)})
    save("by_model", pd.DataFrame(rows))

    # Q-Q: observed vs expected -log10 p per model; keep the tail whole, thin the bulk
    qq = []
    for m in MODEL_LABEL:
        p = np.sort(d.loc[d["model"] == m, "p"].to_numpy())
        n = len(p)
        exp = -np.log10((np.arange(1, n + 1) - 0.5) / n)
        idx = np.unique(np.concatenate([np.arange(min(300, n)), np.linspace(0, n - 1, 300).astype(int)]))
        for k in idx:
            qq.append({"modelo": m, "esperado": round(float(exp[k]), 4), "observado": round(float(-np.log10(p[k])), 4)})
    save("qq", pd.DataFrame(qq))

    top = full.loc[full.groupby("trait")["p"].idxmin()].copy()
    top["p_bonf_caract"] = np.minimum(top["p"] * m_eff, 1.0)
    top["efeito"] = np.where(top["type"] == "binary", np.exp(top["beta"]), top["beta"])
    top = top.sort_values("p")
    save("top_by_trait", top[["trait", "type", "n", "n_cases", "variant", "pos", "alt_freq", "efeito", "se", "p",
                              "p_bonf_caract", "q_bh"]].rename(columns={"trait": "caracteristica", "type": "tipo",
                                                                       "n_cases": "casos", "variant": "variante",
                                                                       "alt_freq": "freq_alt"}).round(
        {"freq_alt": 4, "efeito": 3, "se": 3}))

    # regional plot data, wide: one row per variant, one -log10(p) column per trait (full model)
    reg = full[~full["is_burden"]].copy()
    reg["mlog10p"] = (-np.log10(reg["p"])).round(3)
    wide = reg.pivot_table(index=["variant", "pos"], columns="trait", values="mlog10p").reset_index()
    freq = full[~full["is_burden"]].groupby("variant")["alt_freq"].mean().round(4)
    wide.insert(2, "freq_alt", wide["variant"].map(freq))
    wide.columns.name = None
    save("regional", wide.rename(columns={"variant": "variante"}).sort_values("pos"))
    save("traits", pd.DataFrame({"caracteristica": top.sort_values("trait")["trait"].tolist()}).assign(
        tipo=top.sort_values("trait")["type"].map({"continuous": "contínua", "binary": "binária"}).tolist()))

    piv = d.pivot_table(index=["trait", "variant"], columns="model", values="p").reset_index()
    conf = piv[piv["raw"] < 1e-3].sort_values("raw").head(15)
    save("confounding", conf.rename(columns={"trait": "caracteristica", "variant": "variante", "raw": "p_raw",
                                             "demo": "p_demo", "full": "p_full"})
         [["caracteristica", "variante", "p_raw", "p_demo", "p_full"]])

    bur = full[full["is_burden"]][["trait", "beta", "se", "p"]].sort_values("p")
    bur["mlog10p"] = (-np.log10(bur["p"])).round(3)
    save("burden", bur.rename(columns={"trait": "caracteristica"}).round({"beta": 4, "se": 4}))


if __name__ == "__main__":
    main()
