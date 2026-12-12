#!/bin/bash
# Build the mVMC v1.5.0 Fortran tool from a separate checkout.
set -euo pipefail
out=${1:?output directory}
src=${2:?path to mVMC v1.5.0}/tool/greenr2k.F90
echo "f72317f42d6f5449e6d82b0fb3625083d7d09801942466688388f369eab6a9fb  $src" | sha256sum --check
mkdir -p "$out"
gfortran -O2 -J "$out" "$src" -llapack -lblas -o "$out/greenr2k"
gfortran --version | head -1
