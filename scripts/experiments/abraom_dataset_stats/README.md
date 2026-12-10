# Estatísticas do dataset ABraOM / SABE

Gera as tabelas agregadas do dashboard "ABraOM / SABE — estatísticas do dataset" a partir de uma entrega do ABraOM:

- distribuição de sexo;
- ancestralidade autodeclarada e genética;
- número e frequência das variantes;
- populações e distribuições dos dados clínicos.

**Este diretório só tem código. Nenhum dado de participante entra no Git.**

| Arquivo | O que é |
|---|---|
| `abraom_stats.py` | Lê o VCF e as planilhas e escreve uma tabela JSON agregada por dataset do dashboard. |
| `notch1_association_scan.py` | Varredura de associação variante a variante (statsmodels) de todas as variáveis clínicas na região do VCF, com três modelos de covariáveis e correção para múltiplos testes. |
| `association_dashboard_tables.py` | Gera as tabelas agregadas do dashboard de associação a partir da saída da varredura. |
| `phase_region.py` | Corrige REF/ALT contra o hg38 e faz o phasing da região com Beagle 5.5 contra os painéis do 1000 Genomes e HGDP + 1000 Genomes, com validação em trios. |
| `build_notch1_dataset.py` | Monta o dataset do ABraOM no layout canônico (`vcf-import`): uma janela de 524 kb centrada em NOTCH1 a partir do VCF faseado (fora dos ~160 kb do VCF a sequência é a de referência), com idade, sexo, coorte, ancestralidade e variáveis clínicas como metadados por amostra. Saída em `data/abraom/notch1_dataset/`. |
| `make_training_configs.py` | Escreve as configs do preditor genotípico (CNN2 sobre as trilhas AlphaGenome 2 da janela de NOTCH1): alvos `hipertensao_c_4` e `ureia_resid` (ureia residualizada, opção 2) × variantes `plain`, `covin` (opção 3), `adv` (opção 5), `strat` (opção 4) e `negctl` (só melanócito), em três arms da mesma rede: `<saída>_*` (só AlphaGenome), `<saída>+masks_*` (AlphaGenome + máscaras de variante) `genotype_*` (só máscaras: o baseline neural sem AlphaGenome) e `onehot+masks_*` (a sequência do haplótipo em one-hot + máscaras: o controle só de sequência). Lê dos metadados quantas trilhas cada haplótipo tem e ajusta o kernel. Saída em `data/abraom/training_configs/`. |
| `run_training_suite.py` | Treina cada config, avalia o melhor checkpoint no teste e roda `covariate_baseline` (opção 1) e `stratified_evaluation` (opção 4); depois compara cada arm AlphaGenome com os arms só genótipo e só sequência (e o de sequência com o de genótipo) de mesmo alvo e variante (`compare_models`, bruto e ajustado por covariáveis). Resume em `data/abraom/training_summary.tsv` e `data/abraom/model_comparisons.tsv`. Retoma do ponto onde parou. |
| `methods_dashboard_tables.py` | Gera as tabelas agregadas do painel de métodos e resultados (pipeline, braços, alvos, experimentos com status e métricas, comparações pareadas) em `data/abraom/methods_dashboard/`. |
| `methods_dashboard.html` | Página do painel "ABraOM / SABE — o AlphaGenome contribui? Métodos e resultados" (https://claude.ai/artifact/DHR2YVhUgsFqHWtJSzsBvW). Não contém números: tudo vem das tabelas. |
| `alphagenome2_conditions.py` | Baixa os metadados do AlphaGenome 2 (trilhas observadas e condições suportadas, com o modo de imputação) e confere os tecidos recomendados. Precisa de `ALPHAGENOME_API_KEY` no `.env` do projeto (ignorado pelo Git) ou em `~/.env`. Saída em `results/alphagenome_metadata/`. |
| `association_dashboard.html` | Página do dashboard de associação, com explicações e referências. |
| `dashboard.html` | Página do dashboard (tipo "Data" dos artefatos do Claude). Não contém números: tudo é desenhado a partir das tabelas. |
| `datasets.json` | Id, arquivo, título e descrição de cada tabela que a página lê. |

## Regras de privacidade

- **Entrada:** os dados brutos ficam em `data/`, que está no `.gitignore` (`/data/`).
- **Saída:** as tabelas geradas vão para `results/`, que também está no `.gitignore`.
- **O que sai do script:** só contagens e estatísticas agregadas (médias, quantis, histogramas). Nenhum ID de amostra nem valor individual.
- **Grupos pequenos:** algumas categorias têm poucos indivíduos (por exemplo, 3 autodeclarados indígenas). Revise isso antes de compartilhar o dashboard fora do grupo.
- **Antes de commitar:** confira com `git status` que nada de `data/` ou `results/` aparece.

## Ambiente

Use o ambiente do projeto com o extra `stats` (numpy, pandas, pysam, scipy, statsmodels, openpyxl):

```bash
scripts/env/install.sh --no-conda
```

```bash
.venv/bin/python -m pip install -e ".[stats]"
```

## Como rodar

Coloque a entrega em `data/abraom/`, com um único `*.vcf`, um `FENOTIPOS*.xlsx` e um `Ancestr*.xlsx`. Depois rode, na raiz do repositório:

```bash
.venv/bin/python scripts/experiments/abraom_dataset_stats/abraom_stats.py --data-dir data/abraom --out-dir results/abraom_dataset_stats
```

**Nomes ou abas diferentes:** se uma entrega nova vier com outros nomes de arquivo ou de aba, use `--vcf`, `--phenotypes`, `--ancestry`, `--phenotype-sheet`, `--ancestry-sheet` e `--demography-sheet`.

**Colunas de fenótipo:** as colunas são lidas por posição, porque `Gluc` e `Creatinine` se repetem entre sangue e urina. Se alguma coluna mudar de lugar, o script para e lista as diferenças. Nesse caso, atualize `EXPECTED_COLUMNS` e os índices em `NUMVARS`, `BINVARS` e `CATS`.

Varredura de associação (saída agregada em `results/abraom_notch1_assoc/`). Ela lê `data/abraom/phased/*.fixed.unphased.vcf.gz`, o VCF com REF/ALT corrigidos contra o hg38; rode `phase_region.py` antes (veja "Phasing da região"):

```bash
.venv/bin/python scripts/experiments/abraom_dataset_stats/notch1_association_scan.py
```

Ela gera `association_results.tsv` (uma linha por variante × característica × modelo `raw`/`demo`/`full`, com beta, EP, p, q de Benjamini-Hochberg e p de Bonferroni sobre M_eff × características) e `scan_info.tsv`.

Tabelas do dashboard de associação (em `results/abraom_notch1_assoc/dashboard/`):

```bash
.venv/bin/python scripts/experiments/abraom_dataset_stats/association_dashboard_tables.py
```

## Phasing da região

O VCF do ABraOM vem do PLINK 1.9: sem fase, com contig `9` e com REF/ALT trocados onde o alelo de referência é o menor (130 das 4103 variantes na entrega de 2026). O pipeline do AlphaGenome precisa de uma sequência por haplótipo, então a região é faseada antes.

Recursos públicos em `data/external/` (ignorado pelo Git, como todo `data/`):

| Arquivo | Origem |
|---|---|
| `beagle/beagle.27Feb25.75f.jar` | https://faculty.washington.edu/browning/beagle/ (Beagle 5.5; requer Java) |
| `genetic_map/chr_in_chrom_field/plink.chrchr9.GRCh38.map` | `plink.GRCh38.map.zip` em https://bochet.gcc.biostat.washington.edu/beagle/genetic_maps/ |
| `1kgp/1kgp_chr9_136.3-136.7Mb.vcf.gz` | Painel faseado do 1000 Genomes de alta cobertura (3202 amostras): `1kGP_high_coverage_Illumina.chr9.filtered.SNV_INDEL_SV_phased_panel.vcf.gz` em `https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV/` |
| `hgdp1kgp/hgdp1kgp_chr9_136.3-136.7Mb.vcf.gz` | Painel HGDP + 1000 Genomes do gnomAD, faseado com SHAPEIT5 (4091 amostras, 925 do HGDP, incluindo Karitiana e Suruí): `https://gnomad-public-us-east-1.s3.amazonaws.com/resources/hgdp_1kg/phased_haplotypes_v2/hgdp1kgp_chr9.filtered.SNV_INDEL.phased.shapeit5.bcf` |
| `1kgp/20130606_g1k_3202_samples_ped_population.txt` | Pedigree do 1000 Genomes (`.../1000G_2504_high_coverage/` no mesmo FTP) |
| `hg38/chr9_136440001_136600100.txt` | `https://rest.ensembl.org/sequence/region/human/9:136440001..136600100:1?content-type=text/plain` |

Os dois painéis são lidos só na região chr9:136340000-136700000, remotamente: `pysam.VariantFile(url).fetch("chr9", 136340000, 136700000)`, gravando o resultado com `pysam.VariantFile(..., "wz")` e indexando com `pysam.tabix_index`.

```bash
.venv/bin/python scripts/experiments/abraom_dataset_stats/phase_region.py            # os dois painéis
.venv/bin/python scripts/experiments/abraom_dataset_stats/phase_region.py --panels 1kgp
```

O script:

1. corrige REF/ALT contra o hg38;
2. para cada painel, monta a referência só nos marcadores do ABraOM, escrevendo `0|0` onde o painel não tem o alelo. Sem isso, o Beagle descartaria os cerca de 1900 marcadores (quase todos raros) que só existem no ABraOM;
3. valida: fasa os 602 filhos de trios do 1000 Genomes sem fase, com filhos e pais fora do painel, e compara com a fase informada pelos trios do painel do 1000 Genomes (mesmo gabarito e mesmas crianças para os dois painéis);
4. fasa o ABraOM contra o painel completo e confere que nenhum genótipo observado mudou;
5. mede a discordância de fase do ABraOM entre os dois painéis.

Saída em `data/abraom/phased/`:

- `abraom_notch1.fixed.unphased.vcf.gz`: genótipos observados, REF/ALT corrigidos, sem fase (é o que a varredura de associação lê);
- `<painel>/abraom_notch1.phased.vcf.gz`: faseado, contig `chr9`, REF/ALT corrigidos;
- `validation_switch_error.tsv` e `phasing_info.json`.

Resultado na entrega de 2026 (switch error por par de heterozigotos consecutivos nos filhos de trios):

| Painel | Amostras na validação | Marcadores do ABraOM no painel | Switch error | Crianças sem troca |
|---|---|---|---|---|
| 1000 Genomes | 1409 | 2179 | 0,92% | 348 / 602 |
| HGDP + 1000 Genomes | 2320 | 2284 | 1,02% | 320 / 602 |

A diferença está dentro do ruído: por população, cada painel ganha em algumas (PEL 1,42% vs 1,49%; PUR 0,86% vs 0,68%). O gabarito vem do próprio painel do 1000 Genomes, o que favorece um pouco esse painel, e nenhuma criança de trio tem ancestralidade indígena brasileira, então a vantagem esperada do HGDP para haplótipos NAM não pode ser medida aqui. Os dois resultados do ABraOM discordam em 0,63% dos pares de heterozigotos. Nos dois, 0 genótipos alterados e 19623 chamadas ausentes (0,4%) imputadas pelo Beagle. A validação só cobre marcadores presentes nos painéis; a fase das variantes exclusivas do ABraOM não tem gabarito.

## Como atualizar os dashboards

- Estatísticas do dataset: https://claude.ai/artifact/R2Sd4YWBuyNGZ7KhCfRBsD (página `dashboard.html`, tabelas de `abraom_stats.py`).
- Associação na região de NOTCH1: https://claude.ai/artifact/2hX3FQV8AvuFqY234HcUZQ (página `association_dashboard.html`, tabelas de `association_dashboard_tables.py`).

Depois de gerar as tabelas novas, peça ao Claude para:

1. **Trocar os arquivos:** substituir os arquivos de cada dataset pelos JSON novos (`results/abraom_dataset_stats/` ou `results/abraom_notch1_assoc/dashboard/`), usando como id o nome de cada arquivo sem `.json` (os do dataset estão em `datasets.json`).
2. **Atualizar a página, se precisar:** gravar o `.html` correspondente como `index.html` do dashboard, caso a página tenha mudado.

Para criar um dashboard novo a partir do zero, use o tipo "Data". Cada tabela vira um dataset `{kind: "file", format: "json", fixed: true}` com os títulos de `datasets.json`, e a página é o `dashboard.html`.

## Painel de métodos e resultados

A cada lote de experimentos concluídos, no servidor:

```bash
PYTHONPATH=src python scripts/experiments/abraom_dataset_stats/methods_dashboard_tables.py
```

Depois, reenvie os JSON de `data/abraom/methods_dashboard/` como arquivos do painel e atualize o `updated` de cada tabela. As tabelas são agregadas, sem IDs nem valores individuais; quem abre o painel pode ler os arquivos inteiros.

## Ressalvas conhecidas


- **Escores de tabagismo, álcool e cognição:** a página mostra a porcentagem com valor 1. O significado desse valor segue a codificação da planilha e não foi conferido no questionário C2010.
- **Unidades:** as de PCR, TSH e ferritina não estão documentadas na planilha, então ficam em branco.
- **Pressão arterial:** é a média das três medidas disponíveis.
