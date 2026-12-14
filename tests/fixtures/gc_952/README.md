# General GC with simultaneous real DH2 and DH4 projections

The input derives from [the general GC case](../gc_811/README.md).
Each of four sites is a center, with its two ring neighbors in DH2.
DH4 adds the opposite site twice. Insert 16 active real parameters
with values 0.009 times (index minus six) ahead of the orbital block.

Use the serial C 1.5.0 GCC build and state probe described in the
linked reference (Linux x86_64, OpenBLAS, one thread, fbe4d1da).
In separate clean directories with the input definitions, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
MVMC_GC_STATE_DUMP=state vmc.out -e namelist.def initial.def
# Repeat in the second directory
MVMC_GC_STATE_DUMP=state vmc.out -e namelist_opt.def initial.def
```

Keep state.rank0 as expected/state.txt and the draws and next624 lines
from the PhysCal probe state_dump_000.txt as expected/rng.txt. Both
production runs gave the same state dump. Copy zvo_gc.dat, output/zvo_out_001.dat
and the indexed cisajs* files or optimized zqp_opt.dat into expected/
or expected_opt/, stripping blank lines and trailing spaces. The probe
and production PhysCal files agreed before whitespace cleanup.
