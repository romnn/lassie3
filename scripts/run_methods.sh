#!/usr/bin/env bash
# Every run that compare_methods.py and plot_methods.py read, one after the
# other. Runs that exist are skipped, so it can be interrupted and restarted.
#
# Needs `task all` and `task ssst` first, and an activated environment:
#     source .venv/bin/activate
#     bash scripts/run_methods.sh          # or: bash scripts/run_methods.sh --dry-run
set -euo pipefail
cd "$(dirname "$0")/.."

terms=results/ssst/eger-2024-03-20/terms.json
dry=${1:-}

run() { # results folder, tag, command and options
  local where=$1 tag=$2; shift 2
  local kind=lassie end=.turd/inputs.json
  [[ $* == *run-qseek* ]] && kind=qseek end=/inputs.json
  if [[ -e $where/$kind/eger-2024-03-20${tag:+-$tag}$end ]]; then
    echo "exists: $where $kind $tag"
    return
  fi
  echo "lassie3 --results-dir $where --tag '$tag' $*"
  [[ $dry == --dry-run ]] || lassie3 --results-dir "$where" --tag "$tag" "$@"
}

[[ -d results/shifted/_stage/2024-03-20 || $dry == --dry-run ]] || python scripts/shift_stations.py

for where in results results/shifted; do
  for signal in classic phasenet combined; do
    # An explicit threshold saves Lassie the calibration pass. It has to be low,
    # but its value does not matter: the comparison uses the image function.
    case $signal in
      classic) cf=(--lassie-cf classic) low=60 ;;
      phasenet) cf=(--lassie-cf phasenet) low=0.5 ;;
      combined) cf=(--lassie-cf combined --lassie-phasenet-weight 22.9) low=65 ;;
    esac
    # On the real day, the original signals' plain runs come from the tasks.
    if [[ $where != results || $signal != classic ]]; then
      run $where $signal "${cf[@]}" run-lassie --lassie-threshold $low --force
      run $where $signal-ssst "${cf[@]}" --station-terms $terms run-lassie --lassie-threshold $low --force
    fi
    run $where $signal-octree "${cf[@]}" --lassie-refine 250 run-lassie --force
    run $where $signal-ssst-octree "${cf[@]}" --lassie-refine 250 --station-terms $terms run-lassie --force
    if [[ $where == results && $signal != classic ]]; then
      run $where $signal-1km "${cf[@]}" --lassie-spacing 1000 run-lassie --lassie-threshold $low --force
      run $where $signal-1km-ssst "${cf[@]}" --lassie-spacing 1000 --station-terms $terms \
        run-lassie --lassie-threshold $low --force
    fi
  done
  run $where "" run-qseek --force
  run $where ssst --station-terms $terms run-qseek --force
done
