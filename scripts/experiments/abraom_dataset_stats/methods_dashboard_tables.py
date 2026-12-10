#!/usr/bin/env python3
"""Aggregate tables for the dashboard "ABraOM / SABE -- o AlphaGenome contribui? Métodos e resultados".

Reads, under the repository root (run it there, on the machine with the data):

* ``data/abraom/phased/phasing_info.json`` and the NOTCH1 dataset (``data/abraom/notch1_dataset``);
* the training configs (``data/abraom/training_configs/*.yaml``, from make_training_configs.py) and,
  for each, its run directory: ``val_best_accuracy_results.json``, ``covariate_baseline.json``,
  ``stratified_evaluation.json``, ``residualized_target.json``, ``covariate_controls.json``;
* the paired comparisons (``data/abraom/comparisons/*.json``, from run_training_suite.py).

Writes JSON files ``{"rows": [...]}`` to --out-dir (default ``data/abraom/methods_dashboard``):
``pipeline``, ``arms``, ``targets``, ``experiments`` and ``comparisons``. Everything is aggregate:
counts, metrics and settings, no sample id and no individual value.

    python scripts/experiments/abraom_dataset_stats/methods_dashboard_tables.py
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ARM_INFO = {  # arm prefix -> (label, input, uses AlphaGenome)
    "genotype": ("Só genótipo", "máscaras de variante: inserção, deleção, validade e SNP (o alelo de cada haplótipo)", False),
    "onehot+masks": ("Sequência + genótipo", "sequência do haplótipo em one-hot A/C/G/T + máscaras de variante", False),
    "rna_seq": ("AlphaGenome RNA-seq", "trilhas de RNA-seq previstas pelo AlphaGenome 2", True),
    "rna_seq+masks": ("AlphaGenome RNA-seq + genótipo", "trilhas de RNA-seq + máscaras de variante", True),
    "dnase": ("AlphaGenome DNase", "trilhas de DNase (acessibilidade) previstas", True),
    "dnase+masks": ("AlphaGenome DNase + genótipo", "trilhas de DNase + máscaras de variante", True),
    "chip_histone": ("AlphaGenome histonas", "trilhas de ChIP de histonas previstas", True),
    "chip_histone+masks": ("AlphaGenome histonas + genótipo", "trilhas de histonas + máscaras de variante", True),
}
ARM_ORDER = list(ARM_INFO)
VARIANTS = {
    "plain": ("Sem controle", "a rede como está; as opções 1 e 4 são análises das suas predições"),
    "covin": ("Covariáveis na entrada", "opção 3: idade, sexo, coorte e ancestralidade somadas aos logits"),
    "adv": ("Adversário de ancestralidade", "opção 5: gradient reversal contra as frações AFR/NAM/EAS no embedding"),
    "strat": ("Split estratificado", "opção 4: coorte e tercil de ancestralidade em proporções iguais nos splits"),
    "negctl": ("Controle negativo", "só a condição melanócito, sem relação esperada com o alvo"),
}
TARGETS = {"hipertensao": ("Hipertensão (C.4)", "binária", "hipertensao_c_4"),
           "ureia_resid": ("Ureia residualizada", "alta/baixa", "ureia")}


def clean(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def split_stem(stem: str):
    for t in TARGETS:
        i = stem.find(f"_{t}_")
        if i >= 0:
            return stem[:i], t, stem[i + len(t) + 2:]
    return None, None, None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("data/abraom"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/abraom/methods_dashboard"))
    args = ap.parse_args()
    d = args.data_dir
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from genomics.predictors.genotype_based.config import generate_experiment_name, get_experiment_runs_dir, load_config

    # ---------------------------------------------------------------- pipeline facts
    meta = load_json(d / "notch1_dataset" / "dataset_metadata.json") or {}
    window = (meta.get("window_catalog") or {})
    phasing = load_json(d / "phased" / "phasing_info.json") or {}
    p1k = (phasing.get("panels") or {}).get("1kgp", {})
    pipeline = [
        {"etapa": "dados", "chave": "pessoas", "rotulo": "Pessoas no VCF do ABraOM", "valor": phasing.get("abraom_samples")},
        {"etapa": "dados", "chave": "variantes", "rotulo": "Variantes na região de NOTCH1 (±50 kb)", "valor": phasing.get("markers")},
        {"etapa": "dados", "chave": "ref_alt", "rotulo": "Variantes com REF/ALT corrigidos contra o hg38", "valor": phasing.get("ref_alt_fixed")},
        {"etapa": "phasing", "chave": "switch", "rotulo": "Switch error do phasing (trios do 1000 Genomes)",
         "valor": clean((p1k.get("validation") or {}).get("switch_error_rate"))},
        {"etapa": "phasing", "chave": "imputadas", "rotulo": "Chamadas ausentes imputadas pelo Beagle", "valor": p1k.get("missing_calls_imputed")},
        {"etapa": "janela", "chave": "janela", "rotulo": "Tamanho da janela centrada em NOTCH1 (pb)", "valor": meta.get("window_size")},
    ]
    configs = sorted((d / "training_configs").glob("*.yaml"))
    rows_by_arm = {}
    first = None
    for cfg_path in configs:
        cfg = load_config(cfg_path)
        first = first or cfg
        arm, _, _ = split_stem(cfg_path.stem)
        if arm and arm not in rows_by_arm:
            rows_by_arm[arm] = cfg.model.cnn2.kernel_stage1[0]
    if first is not None:
        pipeline += [
            {"etapa": "tensor", "chave": "centro", "rotulo": "Recorte central que a rede vê (pb)", "valor": first.dataset_input.window_center_size},
            {"etapa": "alphagenome", "chave": "condicoes", "rotulo": "Tecidos e tipos celulares do AlphaGenome 2", "valor": len(first.dataset_input.ontology_terms or [])},
        ]
    pred_dirs = list((d / "notch1_dataset" / "individuals").glob("*/windows/NOTCH1/predictions_H1_v2"))
    pipeline.append({"etapa": "alphagenome", "chave": "janelas", "rotulo": "Pessoas com predições AlphaGenome 2", "valor": len(pred_dirs)})
    pipeline.append({"etapa": "treino", "chave": "configs", "rotulo": "Experimentos planejados", "valor": len(configs)})

    # ---------------------------------------------------------------- arms
    arms = [{"arm": a, "nome": ARM_INFO[a][0], "entrada": ARM_INFO[a][1], "usa_alphagenome": ARM_INFO[a][2],
             "linhas_por_haplotipo": rows_by_arm.get(a), "ordem": i}
            for i, a in enumerate(ARM_ORDER) if a in rows_by_arm]

    # ---------------------------------------------------------------- experiments
    experiments = []
    resid_info = None
    for cfg_path in configs:
        cfg = load_config(cfg_path)
        arm, target, variant = split_stem(cfg_path.stem)
        run_dir = Path(get_experiment_runs_dir(cfg)) / generate_experiment_name(cfg)
        base = load_json(run_dir / "covariate_baseline.json")
        strat = load_json(run_dir / "stratified_evaluation.json")
        val = load_json(run_dir / "val_best_accuracy_results.json")
        if base:
            status = "concluído"
        elif val:
            status = "treinado"
        elif run_dir.exists():
            status = "em andamento"
        else:
            status = "pendente"
        if target == "ureia_resid" and resid_info is None:
            resid_info = load_json(run_dir / "residualized_target.json")
        row = {"config": cfg_path.stem, "arm": arm, "alvo": target, "variante": variant, "status": status,
               "ordem_arm": ARM_ORDER.index(arm) if arm in ARM_ORDER else 99,
               "ordem_variante": list(VARIANTS).index(variant) if variant in VARIANTS else 99}
        if val:
            row["acc_val"] = clean(val.get("accuracy"))
        if base:
            inc = (base.get("increment") or {}).get("auc") or {}
            ci = inc.get("ci95") or [None, None]
            row.update({
                "n_teste": (base.get("covariates_only") or {}).get("n"),
                "auc_covariaveis": clean((base.get("covariates_only") or {}).get("auc")),
                "auc_genetico": clean((base.get("genetic_only") or {}).get("auc")),
                "auc_cov_mais_genetico": clean((base.get("covariates_plus_genetic") or {}).get("auc")),
                "delta_auc": clean(inc.get("estimate")), "delta_ic_inf": clean(ci[0]), "delta_ic_sup": clean(ci[1]),
                "delta_p": clean(inc.get("permutation_p")),
            })
        if strat:
            perm = strat.get("within_strata_permutation") or {}
            row.update({"auc_estratificada": clean(strat.get("stratified_auc")),
                        "auc_nula_estratos": clean(perm.get("null_auc_mean")), "p_estratos": clean(perm.get("p_value"))})
        experiments.append(row)

    # ---------------------------------------------------------------- targets
    ped = meta.get("individuals_pedigree") or {}
    targets = []
    for key, (label, kind, field) in TARGETS.items():
        values = [r.get(field) for r in ped.values()]
        present = [v for v in values if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v))]
        row = {"alvo": key, "nome": label, "tipo": kind, "n_com_valor": len(present)}
        if key == "hipertensao":
            row["n_positivos"] = sum(1 for v in present if v == 1)
            row["prevalencia"] = row["n_positivos"] / len(present) if present else None
        if key == "ureia_resid" and resid_info:
            row.update({"r2_covariaveis_treino": clean(resid_info.get("r2_train")), "n_treino_ajuste": resid_info.get("n_train")})
        targets.append(row)

    # ---------------------------------------------------------------- comparisons
    comparisons = []
    for path in sorted((d / "comparisons").glob("*__vs__*.json")):
        c = load_json(path)
        if not c:
            continue
        a, b = path.stem.split("__vs__")
        arm_a, target, variant = split_stem(a)
        arm_b, _, _ = split_stem(b)
        for kind in ("raw", "adjusted"):
            if kind not in c:
                continue
            delta = c[kind]["a_minus_b"]["auc"]
            ci = delta.get("ci95") or [None, None]
            comparisons.append({
                "id": f"{a}__vs__{b}__{kind}", "a": a, "b": b, "arm_a": arm_a, "arm_b": arm_b, "alvo": target,
                "variante": variant, "tipo": "ajustada" if kind == "adjusted" else "bruta",
                "n": c[kind].get("n"), "auc_a": clean(c[kind]["a"].get("auc")), "auc_b": clean(c[kind]["b"].get("auc")),
                "delta_auc": clean(delta.get("estimate")), "ic_inf": clean(ci[0]), "ic_sup": clean(ci[1]),
                "p": clean(delta.get("permutation_p")),
            })

    variants = [{"variante": k, "nome": v[0], "descricao": v[1], "ordem": i} for i, (k, v) in enumerate(VARIANTS.items())]
    for name, rows in (("pipeline", pipeline), ("arms", arms), ("targets", targets), ("experiments", experiments),
                       ("comparisons", comparisons), ("variants", variants)):
        (args.out_dir / f"{name}.json").write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
