#!/usr/bin/env bash
# Exercise inventory rejection without compiling Rust or starting MPI ranks.
set -euo pipefail
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
export FAKE_TEST_BINARY="$scratch/test binary"
printf '#!/bin/sh\nexit 0\n' > "$FAKE_TEST_BINARY"
cat > "$scratch/mpi launcher" <<'LAUNCHER'
#!/bin/sh
if test "$1" = --version; then exit 0; fi
printf '%s\n' "$*" >> "$FAKE_LAUNCHES"
LAUNCHER
cat > "$scratch/cargo" <<'CARGO'
#!/usr/bin/env bash
set -euo pipefail
while [[ $# -gt 0 ]]; do
  if [[ $1 == --lib ]]; then
    shift
    [[ $FAKE_INVENTORY != missing_lib ]] || continue
    jq -nc --arg bin "$FAKE_TEST_BINARY" --arg scenario "$FAKE_INVENTORY" '
      { "package-name": "mvmc-core", "binary-name": "mvmc_core", "binary-path": $bin,
        "kind": "lib", "testcases": {
          "run::mpi_runtime_tests::negative_clock_and_asymmetric_runner_failures": {"ignored":true},
          "run::mpi_runtime_tests::cg_callback_rejects_rank_local_active_set_changes":
            {"ignored":($scenario != "unignored")},
          "run::sr_output_tests::buffered_sr_errors_agree_before_reusing_the_communicator":
            {"ignored":true},
          "run::mpi_runtime_tests::mixed_output_directories_preserve_rank_local_paths":
            {"ignored":true},
          "run::mpi_runtime_tests::skip_sr_mismatch_stops_before_sampling":
            {"ignored":($scenario != "unignored_skip_sr")},
          "run::mpi_runtime_tests::nsteps_mismatch_stops_before_sampling":
            {"ignored":($scenario != "unignored_nsteps")},
          "threading::tests::saved_sample_team_child": {"ignored":true}
        } }
      | if $scenario == "missing_case" then
          del(.testcases["run::sr_output_tests::buffered_sr_errors_agree_before_reusing_the_communicator"])
        elif $scenario == "missing_path_case" then
          del(.testcases["run::mpi_runtime_tests::mixed_output_directories_preserve_rank_local_paths"])
        elif $scenario == "duplicate" then ., .
        else . end'
    continue
  fi
  if [[ $1 != --test ]]; then shift; continue; fi
  name=$2
  shift 2
  package=mvmc-core
  case "$name" in
    runtime_contract|issue348_multidef|issue743_sampler_drift) package=mvmc-cli ;;
  esac
  case "$FAKE_INVENTORY:$name" in
    missing:mpi_issue178_support_matrix) continue ;;
    empty:runtime_contract) testcases='{}' ;;
    *) testcases='{"fixture_exists":{"ignored":true}}' ;;
  esac
  jq -nc --arg package "$package" --arg name "$name" --arg bin "$FAKE_TEST_BINARY" \
    --argjson tests "$testcases" \
    '{ "package-name": $package, "binary-name": $name, "binary-path": $bin,
       "kind": "test", "testcases": $tests }'
done | jq -s '{"rust-suites": .}'
CARGO
chmod +x "$scratch/cargo" "$scratch/mpi launcher" "$FAKE_TEST_BINARY"
export FAKE_LAUNCHES="$scratch/launches"

reject_inventory() {
  local scenario=$1 error=$2 rc=0
  PATH="$scratch:$PATH" MPIEXEC="$scratch/mpi launcher" FAKE_INVENTORY="$scenario" \
    scripts/run_explicit_mpi_gates.sh "$scratch/$scenario" \
    > "$scratch/$scenario.log" 2>&1 || rc=$?
  if [[ $rc -ne 2 ]] || ! grep -Fq "$error" "$scratch/$scenario.log" \
      || [[ -s $scratch/$scenario/cells.txt || -s $FAKE_LAUNCHES ]]; then
    cat "$scratch/$scenario.log" >&2
    printf 'expected the %s inventory to fail before MPI execution, got rc=%s\n' "$scenario" "$rc" >&2
    exit 1
  fi
}
reject_inventory missing "missing or ambiguous test binary: mvmc-core::mpi_issue178_support_matrix"
reject_inventory empty "no ignored tests: mvmc-cli::runtime_contract"
reject_inventory missing_lib "missing or ambiguous test binary: mvmc-core::mvmc_core"
reject_inventory duplicate "missing or ambiguous test binary: mvmc-core::mvmc_core"
reject_inventory missing_case "missing ignored MPI test: run::sr_output_tests::buffered_sr_errors"
reject_inventory unignored "missing ignored MPI test: run::mpi_runtime_tests::cg_callback_rejects"
reject_inventory missing_path_case "missing ignored MPI test: run::mpi_runtime_tests::mixed_output_directories"
reject_inventory unignored_skip_sr "missing ignored MPI test: run::mpi_runtime_tests::skip_sr_mismatch"
reject_inventory unignored_nsteps "missing ignored MPI test: run::mpi_runtime_tests::nsteps_mismatch"

# Only the six named tests are MPI programs in this library fixture.
PATH="$scratch:$PATH" MPIEXEC="$scratch/mpi launcher" FAKE_INVENTORY=valid \
  MVMC_MIN_MPI_GATE_CELLS=1 scripts/run_explicit_mpi_gates.sh "$scratch/valid" \
  > "$scratch/valid.log" 2>&1
for ranks in 2 4; do
  [[ $(grep -c "^-n $ranks .* --exact run::" "$FAKE_LAUNCHES") == 6 ]]
done
if grep -q saved_sample_team_child "$FAKE_LAUNCHES"; then
  echo "launched an unrelated library helper under MPI" >&2
  exit 1
fi
