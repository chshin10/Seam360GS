#!/usr/bin/env bash
set -euo pipefail
dataset=$1
shift
root=${1:?Supply the dataset directory}
out=${2:?Supply an output directory}
steps=${3:-32000}
case "$dataset" in
    ricoh360) scenes=(bricks bridge bridge_under cat_tower center farm flower gallery_chair gallery_pillar garden poster) ;;
    360roam) scenes=(bar base cafe canteen center corridor innovation lab library office) ;;
    *) echo "Unknown dataset $dataset" >&2; exit 1 ;;
esac
for scene in "${scenes[@]}"; do
    [[ -d "$root/$scene" ]] || { echo "Missing $root/$scene" >&2; exit 1; }
done
results=()
for scene in "${scenes[@]}"; do
    source_dir="$root/$scene"
    run="$out/$scene"
    checkpoint="$run/model_${steps}.pt"
    evaluation="$run/eval$steps"
    if [[ -e "$checkpoint" || -d "$evaluation" ]]; then
        python -m seam360gs.validate_run "$dataset" "$source_dir" "$run" "$steps"
    fi
    if [[ ! -f "$checkpoint" ]]; then
        python train.py --dataset "$dataset" -s "$source_dir" -m "$run" --iterations "$steps"
    fi
    if [[ ! -f "$evaluation/results.json" ]]; then
        python metrics.py -s "$source_dir" --checkpoint "$checkpoint" -m "$evaluation"
    fi
    results+=("$evaluation/results.json")
done
python scripts/summarize_results.py "${results[@]}" | tee "$out/summary_$steps.json"
