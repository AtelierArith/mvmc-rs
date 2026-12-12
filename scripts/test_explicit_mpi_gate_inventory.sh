#!/usr/bin/env bash
# Exercise inventory rejection without compiling Rust or starting MPI ranks.
set -euo pipefail
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
export FAKE_TEST_BINARY="$scratch/test binary"
printf '#!/bin/sh\nexit 99\n' > "$FAKE_TEST_BINARY"
cat > "$scratch/mpi launcher" <<'LAUNCHER'
#!/bin/sh
test "$1" = --version
LAUNCHER
cat > "$scratch/cargo" <<'CARGO'
#!/usr/bin/env bash
set -euo pipefail
while [[ $# -gt 0 ]]; do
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

reject_inventory() {
  local scenario=$1 error=$2 rc=0
  PATH="$scratch:$PATH" MPIEXEC="$scratch/mpi launcher" FAKE_INVENTORY="$scenario" \
    scripts/run_explicit_mpi_gates.sh "$scratch/$scenario" \
    > "$scratch/$scenario.log" 2>&1 || rc=$?
  if [[ $rc -ne 2 ]] || ! grep -Fq "$error" "$scratch/$scenario.log" \
    || [[ -s $scratch/$scenario/cells.txt ]]; then
    cat "$scratch/$scenario.log" >&2
    printf 'expected the %s inventory to fail before MPI execution, got rc=%s\n' "$scenario" "$rc" >&2
    exit 1
  fi
}
reject_inventory missing "missing or ambiguous test binary: mvmc-core::mpi_issue178_support_matrix"
reject_inventory empty "no ignored tests: mvmc-cli::runtime_contract"
