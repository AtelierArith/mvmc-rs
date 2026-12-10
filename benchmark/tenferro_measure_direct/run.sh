#!/usr/bin/env bash
# Interleaved before/after timing of the tenferro measurement stages (L32 Hubbard chain).
set -euo pipefail
D=$1; root=$2; reps=${3:-3}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
export MVMC_RS_INNER_THREADS=1 MVMC_RS_TENFERRO_THREADS=1
unset MVMC_RS_SR_BACKEND MVMC_RS_MEASURE_BATCH
printf 'workload\tconfig\tbinary\trep\twall_s\tload1\n' > "$D/timings.tsv"
for ((rep = 1; rep <= reps; rep++)); do
  for workload in physcal opt; do
    for config in pf-tenferro measure-tenferro; do
      for bin in before after; do
        dir="$D/run/$workload-$config-$bin-$rep"; rm -rf "$dir"; mkdir -p "$D/run"
        if [[ $workload = physcal ]]; then
          args=("$root/benchmark/physcal/inputs/hubbard_chain_L32/namelist.def"
                --physcal "$root/benchmark/physcal/inputs/hubbard_chain_L32/zqp_opt.dat")
        else
          args=("$root/benchmark/hubbard_chain/inputs/hubbard_chain_L32/namelist.def"
                --nsteps 20 --nsmp 10 --initial-def none)
        fi
        if [[ $config = pf-tenferro ]]; then envs=(MVMC_RS_MEASURE_PF_BACKEND=tenferro)
        else envs=(MVMC_RS_MEASURE_BACKEND=tenferro MVMC_RS_MEASURE_PF_BACKEND=tenferro); fi
        load=$(cut -d' ' -f1 /proc/loadavg)
        start=$(date +%s.%N)
        env "${envs[@]}" taskset -c 4 "$D/$bin" "${args[@]}" --out-dir "$dir" > "$dir.log" 2>&1
        end=$(date +%s.%N)
        printf '%s\t%s\t%s\t%s\t%.3f\t%s\n' "$workload" "$config" "$bin" "$rep" \
          "$(echo "$end - $start" | bc)" "$load" >> "$D/timings.tsv"
      done
    done
  done
done
