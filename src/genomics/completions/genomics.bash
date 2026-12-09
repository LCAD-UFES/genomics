# bash completion for genomics
_genomics_completion()
{
    local cur prev words cword
    if declare -F _init_completion >/dev/null 2>&1; then
        _init_completion -n : || return
    else
        COMPREPLY=()
        cur="${COMP_WORDS[COMP_CWORD]}"
        prev="${COMP_WORDS[COMP_CWORD-1]}"
        words=("${COMP_WORDS[@]}")
        cword=$COMP_CWORD
    fi

    local commands="visualize doctor audit-configs audit-data data config convert snp-ancestry genomes-analyzer dataset-builders alphagenome genotype variant discovery references completion"
    local config="describe schema validate"
    local genotype="prepare-cache split train test search stability confidence-intervals evaluate pca-variance compare-aligned-signals workbench sync-bcftools-artifacts single-gene-screen"
    local variant="materialize train evaluate analyze-counts"
    local convert="vcf-to-23andme"
    local snp="run markers prune train-ml ablate plot"
    local genomes_analyzer="run"
    local dataset_builders="non-longevous vcf-import"
    local non_longevous="build build-window visualize"
    local alphagenome="analyze integrate tracks chr15-local predict-dataset catalog server"
    local completion="bash"
    local references="ensure-grch38"
    local data="ensure-1kg-vcf"
    local discovery="prepare simulate verify baseline agent schema hallmarks"

    _genomics_filedir()
    {
        if declare -F _filedir >/dev/null 2>&1; then
            _filedir "$@"
        else
            COMPREPLY=( $(compgen -f -- "$cur") )
        fi
    }

    _genomics_yaml_configs()
    {
        local item matches=()
        while IFS= read -r item; do
            matches+=("$item/")
        done < <(compgen -d -- "$cur")
        while IFS= read -r item; do
            case "$item" in
                *.yaml|*.yml) matches+=("$item") ;;
            esac
        done < <(compgen -f -- "$cur")
        COMPREPLY=("${matches[@]}")
    }

    if [[ ${cword} -eq 1 ]]; then
        COMPREPLY=( $(compgen -W "$commands" -- "$cur") )
        return
    fi

    case "${words[1]}" in
        visualize)
            case "$prev" in
                --dataset|--annotations|--consensus-dataset-dir|--runs-root|--gtf|--cache-dir|--jobs-dir|--pigmentation-config|--alphagenome-ca-cert|--alphagenome-server-dir|--alphagenome-server-python) _genomics_filedir; return ;;
                --dataset-id) COMPREPLY=( $(compgen -W "1kg_high_coverage legacy_top3_1kg_high_coverage variant_transformer_superpopulation variant_transformer_superpopulation_32k variant_transformer_pigmentation_binary" -- "$cur") ); return ;;
            esac
            COMPREPLY=( $(compgen -W "--dataset --dataset-id --annotations --consensus-dataset-dir --runs-root --gtf --cache-dir --no-disk-cache --memory-mb --workers --model-window --jobs-dir --no-jobs --pigmentation-config --alphagenome-address --alphagenome-ca-cert --alphagenome-server-dir --alphagenome-server-python --alphagenome-server-port --host --port --open --no-add-datasets --no-remote --verbose" -- "$cur") )
            return
            ;;
        genotype)
            if [[ ${cword} -eq 2 ]]; then COMPREPLY=( $(compgen -W "$genotype" -- "$cur") ); return; fi
            case "${words[2]}" in
                prepare-cache|split|train|test|search|stability|confidence-intervals|evaluate|pca-variance|compare-aligned-signals|single-gene-screen) _genomics_yaml_configs; return ;;
                workbench|sync-bcftools-artifacts) _genomics_filedir; return ;;
            esac
            ;;
        variant)
            if [[ ${cword} -eq 2 ]]; then COMPREPLY=( $(compgen -W "$variant" -- "$cur") ); return; fi
            case "${words[2]}" in
                train|evaluate) _genomics_yaml_configs; return ;;
                materialize|analyze-counts) _genomics_filedir; return ;;
            esac
            ;;
        discovery)
            if [[ ${cword} -eq 2 ]]; then COMPREPLY=( $(compgen -W "$discovery" -- "$cur") ); return; fi
            case "${prev}" in
                --config) _genomics_yaml_configs; return ;;
                --vcf-dir) _genomics_filedir -d; return ;;
            esac
            case "${words[2]}" in
                prepare|simulate) COMPREPLY=( $(compgen -W "--config --vcf-dir --force" -- "$cur") ); return ;;
                verify) if [[ ${cur} == -* ]]; then COMPREPLY=( $(compgen -W "--config --no-statistics" -- "$cur") ); else _genomics_filedir; fi; return ;;
                baseline) COMPREPLY=( $(compgen -W "--config" -- "$cur") ); return ;;
                agent) COMPREPLY=( $(compgen -W "--config --base-url --model --episodes --parallel" -- "$cur") ); return ;;
            esac
            ;;
        config)
            if [[ ${cword} -eq 2 ]]; then COMPREPLY=( $(compgen -W "$config" -- "$cur") ); return; fi
            case "${words[2]}" in
                describe|schema) COMPREPLY=( $(compgen -W "discovery genotype variant" -- "$cur") ); return ;;
                validate) _genomics_yaml_configs; return ;;
            esac
            ;;
        convert)
            if [[ ${cword} -eq 2 ]]; then COMPREPLY=( $(compgen -W "$convert" -- "$cur") ); return; fi
            _genomics_filedir; return ;;
        snp-ancestry)
            if [[ ${cword} -eq 2 ]]; then COMPREPLY=( $(compgen -W "$snp" -- "$cur") ); return; fi
            _genomics_yaml_configs; return ;;
        genomes-analyzer)
            if [[ ${cword} -eq 2 ]]; then COMPREPLY=( $(compgen -W "$genomes_analyzer" -- "$cur") ); return; fi
            _genomics_yaml_configs; return ;;
        dataset-builders)
            if [[ ${cword} -eq 2 ]]; then COMPREPLY=( $(compgen -W "$dataset_builders" -- "$cur") ); return; fi
            if [[ ${words[2]} == non-longevous && ${cword} -eq 3 ]]; then COMPREPLY=( $(compgen -W "$non_longevous" -- "$cur") ); return; fi
            if [[ ${words[2]} == non-longevous ]]; then _genomics_yaml_configs; return; fi
            if [[ ${words[2]} == vcf-import ]]; then
                if [[ ${prev} == --spec ]]; then _genomics_filedir; return; fi
                COMPREPLY=( $(compgen -W "--spec --workers --inspect" -- "$cur") ); return
            fi
            ;;
        alphagenome)
            if [[ ${cword} -eq 2 ]]; then COMPREPLY=( $(compgen -W "$alphagenome" -- "$cur") ); return; fi
            if [[ ${words[2]} == chr15-local ]]; then _genomics_yaml_configs; return; fi
            if [[ ${words[2]} == predict-dataset && ${cur} == -* ]]; then
                COMPREPLY=( $(compgen -W "--outputs --ontology --all-tissues --genes --samples --samples-file --haplotypes --overwrite --timeout --max-attempts --rate-limit-delay --api-version --track-filter --track-order --predictions-suffix --expect-tracks --no-resolve-conditions --allow-inplace --min-free-gb" -- "$cur") ); return
            fi
            if [[ ${words[2]} == catalog && ${cur} == -* ]]; then
                COMPREPLY=( $(compgen -W "--output --csv" -- "$cur") ); return
            fi
            if [[ ${words[2]} == server ]]; then
                if [[ ${cword} -eq 3 ]]; then COMPREPLY=( $(compgen -W "setup start check" -- "$cur") ); return; fi
                if [[ ${cur} == -* ]]; then
                    case "${words[3]}" in
                        setup) COMPREPLY=( $(compgen -W "--dir --python --conda-env --jax --download-weights --update --reinstall --dry-run" -- "$cur") ) ;;
                        start) COMPREPLY=( $(compgen -W "--dir --python --host --port --model-version --checkpoint --plaintext --allow-cpu" -- "$cur") ) ;;
                        check) COMPREPLY=( $(compgen -W "--dir --python --address --port --predict" -- "$cur") ) ;;
                    esac
                    return
                fi
            fi
            _genomics_filedir; return ;;
        references)
            if [[ ${cword} -eq 2 ]]; then COMPREPLY=( $(compgen -W "$references" -- "$cur") ); return; fi
            _genomics_filedir; return ;;
        data)
            if [[ ${cword} -eq 2 ]]; then COMPREPLY=( $(compgen -W "$data" -- "$cur") ); return; fi
            _genomics_filedir; return ;;
        completion)
            if [[ ${cword} -eq 2 ]]; then COMPREPLY=( $(compgen -W "$completion" -- "$cur") ); return; fi
            ;;
    esac

    case "$prev" in
        --config|-c|config|validate|--output|--json-output|--dataset-dir|--processed-dir|--results-dir|--checkpoint)
            _genomics_filedir
            return
            ;;
    esac
}
complete -F _genomics_completion genomics
