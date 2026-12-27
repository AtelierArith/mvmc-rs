# Shared direct SR scheduling (#1566)

Linux x86_64, Rust 1.101.0 release, tenferro 0.17, RTX 3060, driver
580.196.07, NVRTC 12.8, cuBLAS 12.8.4, cuSOLVER 11.7.3. No Julia
process. Compare 4eaf7dbd (before the CPU layout series) to the shared
schedule. This includes parsing, initial sampling, three optimization
steps and result retrieval. The worker excludes writing the receipt.
Each revision used a fresh process with one cold and three warm calls.

```sh
cargo build --locked --release --manifest-path gpu/mvmc-gpu-cuda/Cargo.toml --example resident_opt_worker
printf '0\n1\n2\n3\nquit\n' | CUDA_VISIBLE_DEVICES=0 \
  gpu/mvmc-gpu-cuda/target/release/examples/resident_opt_worker \
  "$PWD/benchmark/hubbard_chain/inputs/hubbard_chain_L64/namelist.def" \
  "$(mktemp -d)" 32 3 8 8
```

| Per call | Before | Shared schedule |
|---|---:|---:|
| Warm median (ms) | 42.34 | 41.16 |
| Upload calls | 21 | 21 |
| Upload bytes | 5705572 | 5705572 |
| Download calls | 4 | 4 |
| Download bytes | 3136 | 3136 |
| Stream synchronizations | 11 | 11 |
| Raw scopes | 8 | 8 |

All four pairs of receipts agreed for three energies and 388 parameters
(maximum absolute difference 0, checked within one epsilon scaled by
max(1, absolute reference) for unchanged operations). No speedup inferred
from this short series. The raw counters include setup and publication.
The device update consumes both factor and solve status words before
any reporting. Separate hardware tests select the tensor products using
cuTENSOR 2.8.1 and check GC, SR products and failure handling.
