# General-orbital GC proposal and acceptance fixtures

Issue #822. The reference is C mVMC v1.5.0 commit
`fbe4d1daeb152874e498d52a53259f3c6c0b290c`. The generator extracts
`GCMoveClassProbability`, `GCSelectMoveClass`, and `GCSelectTwoDistinct`
from `vmcmake_gc.c`, lines 197–225 and 397–412. It uses the full upstream `gc_config.c` and
`gc_antiparallel.c` for unordered pair ratios, occupation mutation and
the common log acceptance rule. The local driver supplies fixed four-word
tapes to the general-orbital branch of `GCMakeOneStep` and controlled endpoint
log amplitudes to isolate proposal and commit behavior. It canonicalizes the
unused ordered suffix to -1. This comparison does not evaluate wave-function
endpoints, projected quantities, or spin-constrained proposal classes.

| Source relative to `src/mVMC` | SHA-256 |
| --- | --- |
| `vmcmake_gc.c` | `8e0ff8b5581d055bd3de77400dfde4e0da8a411922c8056580899fd777d0ba62` |
| `gc_config.c` | `4b26fe75a1adbd1f09c91cdf1c971668fc1ef32be447af285ec0152780647ab5` |
| `gc_antiparallel.c` | `8389e752ccf07d25b0b38206b690c81c87888a5a5b0a77a902b499e99b68e150` |
| `include/gc_config.h` | `7e13749983407a9b302859149d25aff3bb8c97a7444cf67df59642455012496a` |
| `include/gc_antiparallel.h` | `4f1a5785de2b61cdea198cf436b444472318d9e868aa40496fc07b116a63acb2` |

The checked-in fixture was generated on Linux x86_64 with Ubuntu GCC 13.3.0
at `-std=c11 -O2 -ffp-contract=off`. The probe needs neither MPI nor BLAS.
Rust tests read the fixture without invoking the C tools.

```bash
c_toolbox/gc_822/generate.sh /path/to/mVMC-v1.5.0 \
  > tests/fixtures/gc_822/general_proposals.txt
```
