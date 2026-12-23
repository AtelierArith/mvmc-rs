#!/usr/bin/env bash
# Check tracked application files without compiling Rust or opening a GPU.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

# Independent experiments, reference fixtures and vendored dependencies are
# outside the application. Keep the adapted gpu/tenferro-ext in scope.
exclude=()
for dir in examples experiments tests/fixtures third_party vendor; do
  exclude+=(":(exclude,glob)**/$dir/**")
done

native=()
for ext in c cc cpp cxx h hh hpp hxx f for f90 f95 f03 f08 cu cuh ptx cubin fatbin; do
  native+=(":(icase)crates/*.$ext" ":(icase)gpu/*.$ext")
done
files=$(git ls-files -- "${native[@]}" "${exclude[@]}")
if [[ -n "$files" ]]; then
  printf 'Unexpected native source or prebuilt device image:\n%s\n' "$files" >&2
  exit 1
fi

# Catch embedded kernels and compiler calls, while allowing driver bindings,
# NVRTC version queries and comments explaining the Rust port.
markers='__global__|__device__|__shared__|nvrtcCompileProgram|nvrtcCreateProgram'
markers+='|compile_nvrtc|compile_ptx(_with_opts)?|nvrtc::(result::)?compile_program'
# Literal includes can import a kernel from outside the checked directories.
# The application embeds its own generated PTX from OUT_DIR.
includes='include_(str|bytes)![[:space:]]*\([[:space:]]*"[^"]+\.(cu|cuh|ptx|cubin|fatbin)"'
if git grep -nIE \( -e "(^|[^[:alnum:]_])($markers)([^[:alnum:]_]|$)" \
    -e "$includes" -e 'Command::new\("([^"]*/)?nvcc"\)' \) \
    --and --not -e '^[[:space:]]*(//|/\*|\*)' \
    -- 'crates/*.rs' 'gpu/*.rs' "${exclude[@]}"; then
  echo 'Implement device kernels in Rust under gpu/mvmc-gpu-cuda/device.' >&2
  exit 1
else
  # Git returns 1 for a clean search. Propagate actual errors.
  status=$?
  ((status == 1)) || exit "$status"
fi
