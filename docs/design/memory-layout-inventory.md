# Memory-layout inventory (issue #754)

This inventory tracks the dense storage and consumers covered by #754.
Shapes list the fastest axis first. For example, a compact plane of side
`n` in a batch of walkers uses `i + n*(j + n*(qp + NQP*walker))`.
The CPU inverse reserves one extra element after each square plane.

- Initial snapshot: `main` at `d3806087` (2026-12-09). The Lanczos entries
  record the later conversion to column-major storage.
- The device entries now point to the Rust kernels in
  [`gpu/mvmc-gpu-cuda/device/src`](../../gpu/mvmc-gpu-cuda/device/src)
  after #1463. The measurements below retain their original revisions.
- Method: static reading. A row's layout was decided from the indexing expression in the
  code, not from the comment next to it. Rows are keyed by path and type or function name,
  because line numbers go stale.
- Searches used (no `rg` on the inventory host):
  - `grep -rniE "row[- ]major|col(umn)?[- ]major|InputLayout::|transpose"` over `crates/`,
    `gpu/mvmc-gpu-cuda/src` and `gpu/tenferro-ext/src`;
  - two-index arithmetic, `grep -rnoE "\[[a-z_.0-9]+ \* [a-z_.0-9()]+ \+ [a-z_.0-9]+\]"` and
    the `a + b * n` form, over `crates/` (tests and examples excluded);
  - `ndarray` (`Array2`, `Array3`): no production use.

Naming: "row-major `(r, c)`" means element `(r, c)` of an `R x C` matrix sits at `r * C + c`;
"column-major" means it sits at `r + c * R`. "C order" elsewhere in this repository is the
operation order of C mVMC, not a memory layout.

## 1. Sampler, derivatives and projection tables

| Path | Object | Layout today | Consumers / notes |
|---|---|---|---|
| `crates/mvmc-core/src/state.rs` | `SlaterElmFlat<T>` | column-major `[2L, 2L, NQP]` (#1316) | `slater_update.rs` stores each signed value directly. BackFlow, sampler and measurement readers use `row + 2L * (col + 2L * qp)`. |
| `crates/mvmc-core/src/backflow.rs`, `backflow/fsz.rs` | BackFlow `ProposalBlocks` | `[n, n, local QP]` at `i + n * (j + n * (qp - first_qp))` | The normal block stores up rows and down columns with `n = Ne`. A skew trial embeds this block in the upper right of a matrix with leading dimension `2 * Ne`. FSZ forms both triangles over all occupied slots. |
| `gpu/mvmc-gpu-cuda/src/opt/model.rs`, `gpu/mvmc-gpu-cuda/device/src/resident/backflow.rs` | BackFlow orbital indices and signs | `[2, width, width, NQP]` after the header, site offsets and three-field bond records | `ResidentBackflow` reads a pair at `2 * (u + width * (v + width * qp))` relative to the first orbital. The width is `Nsite` in normal mode and `2 * Nsite` in FSZ. |
| `crates/mvmc-core/src/sampling/updates.rs`, `sampling/driver.rs` | rank-one and rank-two updates | `InvMColMajor::qp_stride()` gives the leading dimension of the packed tenferro tensor. | `msj + n_size * msi` addresses row `msj` of column `msi`. See the type in `state.rs` for the inverse sign convention. |
| `crates/mvmc-core/src/pfaffian.rs`, `crates/pfapack/src/faer_pfaffian.rs` | colmat rebuild input | Column-major scratch with strict lower entries derived from C’s strict upper triangle of M | Ordinary sampling gathers directly from Slater columns. FSZ and real measurement batches call the workspace method `rebuild_upper`. Both use colmat’s `pfaffian_inverse` (#1321). See [signs and failure handling](faer-pfaffian-migration.md#call-path-audit). |
| `crates/mvmc-core/src/gc/wave.rs` | GC occupied matrix, inverse residual and Pfaffian cofactors (#1324) | Column-major `[ncur, ncur]` throughout, using `i + ncur * j`. | Keep the occupied label order. The tenferro scaling and signed-minor paths write the same orientation. `gradient` visits row `i` then column `j` in C order for repeated orbital indices. |
| `crates/mvmc-core/src/slater_derivative.rs` | `TransOrbTables::{trans_orb_idx, trans_orb_sgn}` | column-major `[msi, msj, translation]` with `msi + n_size * (msj + n_size * translation)` (#1315), including FSZ | `slater_derivative.rs` (derivative loops), `tenferro_measurement.rs` (tenferro measurement). Integer tables, but they drive the numeric gather. |
| `crates/mvmc-core/src/sampling/projection.rs` | Jastrow index table `jast` | column-major `jast[a + n_site * b]` | Copies the canonical upper triangle and leaves missing slots at −1. |

## 2. Expert index tables (#1319)

The parser owns one flat `IndexTable` per square map. Its logical row iterator
keeps the C order when selecting representative pairs and checking file records.

| Path | Object | Layout and consumers |
|---|---|---|
| `crates/mvmc-expert-parsers/src/parsers/jastrow.rs`, `types.rs` | `JastrowSection::idx_matrix`, `ExpertModeData::jastrow_idx` | Column-major `ri + Nsite * rj`. SpinJastrow takes ownership of the same flat storage. GPU Opt narrows slots in storage order. GC endpoints and CPU projection use logical site pairs. |
| `crates/mvmc-expert-parsers/src/types.rs` | `orbital_idx_matrix`, `orbital_sgn_matrix` | Column-major `ri + width * rj` where width is Nsite for normal orbitals and twice Nsite for general orbitals. Slater updates, translated derivatives, BackFlow, GC, GPU Opt and GC SR preserve directed lookup and sign. |
| `crates/mvmc-expert-parsers/src/{index_table,parsers/orbital,parsers/backflow}.rs` | Directed pair validation | The same `pair_slot` indexes lookup tables and duplicate masks. BackFlow numbers a bond by `neighbor_slot + range * center` before pairing two bonds. |
| `crates/mvmc-expert-parsers/src/{parsers/qptrans,lattice_twist}.rs` | Input coverage masks | The forward and inverse checks use `[site, translation]`. Twist checks use `[site, spin, operator]`. |
| `crates/mvmc-expert-parsers/src/utils/qp_weight.rs` | Fixed and full projection weights | `leg + n_leg * translation`, then `fix + nqp_fix * opt_trans`. |

## 3. Column-major storage and trailing batches

| Path | Object | Layout |
|---|---|---|
| `crates/mvmc-stdface/src/wannier90/reader.rs`, `wannier90.rs` (#1326) | Wannier90 cell blocks, duplicate-pair mask, initial density | Each `vals::Square` stores `i + size * j`. The mask covers all file bands, each retained block covers the requested site prefix and initial density covers all lattice sites. Translation vectors select blocks in file order or by sparse density lookup. |
| `crates/mvmc-stdface/src/{model_util,stdface_main}.rs` (#1326) | Symmetry maps and phases, orbital classes and signs, cell visitation, general orbitals and Jastrow classes | Column-major `symmetry + Nsite * site`, `i + Nsite * j` or `i + Ncell * j`. Only uniform replacements and counts scan raw storage. C loops still determine representatives, class numbers and output order. |
| `crates/mvmc-uhf/src/{hf,lib,linalg,output}.rs` | UHF Hamiltonian, Green function, eigensolver work matrices, occupied eigenvectors and orbital output scratch | column-major `row + col * leading_dimension`; tenferro consumes this layout directly. C observable and orbital files retain their existing record order. |
| `crates/mvmc-uhf/src/{definition,output}.rs` | UHF `OrbitalIdx` and `OrbitalSgn` | column-major `row + col * (2*Nsite)`; the output accumulation follows C file record order. |
| `crates/mvmc-core/src/state.rs` | `InvMColMajor<T>` (`inv_m`, `inv_m_real`) | `[n_size² + 1, NQP]` with offset `row + col * n_size + qp * qp_stride()`. Sampling works directly in these padded planes. Removed the unused unpadded real and complex tables and their companion Pfaffian vectors from `SamplingWorkspace`. |
| `crates/mvmc-core/src/gc/wave.rs`, `gpu/mvmc-gpu-cuda/src/grand_canonical/sr.rs` | Orbital spin factors | Both GC gradients use `orbital_spin_factors` with `spin(a) + 2 * spin(b)`. The two off-diagonal coefficients have different signs. |
| `crates/mvmc-core/src/state.rs` | `ElectronConfiguration` saved samples | `ele_idx` and FSZ `ele_spn` use `[electron slot, sample]`. In normal mode the slot is `mi + n_elec * spin`. `ele_cfg` and `ele_num` use `[site, spin, sample]`, `ele_proj_cnt` uses `[projection, sample]` and `sampled_rbm` uses `[field, sample]`. The burn-in and temporary buffers hold one configuration each. |
| `crates/mvmc-core/src/sampling/initial.rs`, `sampling/projection.rs`, `observables/green_measurements.rs` | per-walker views of the buffers above | `ele_idx[mi + si * n_elec]`, `ele_cfg[ri + si * n_site]`, `ele_num[r + s * n_site]` |
| `crates/mvmc-expert-parsers/src/{lib,types}.rs`, `crates/mvmc-core/src/sampling/projection.rs` | SpinJastrow site-pair classes | column-major `i + j*Nsite`; the shared Jastrow parser validates records first and projection counts use the canonical upper triangle in C loop order. |
| `crates/mvmc-core/src/state.rs` | `SROptData::{sr_opt_o_store, sr_opt_o_store_real}` | column-major `[component, sample]` (`o[i + sample * n]`) |
| `crates/mvmc-core/src/state.rs`, `observables.rs` | `DirectProjectionTables::jastrow` | column-major `row + col*Nsite`; the symmetric matrix lets real Transfer read contiguous columns in site order. |
| `crates/mvmc-core/src/state.rs` | `SROptData::{sr_opt_oo, sr_opt_oo_real}` | Sampled CG stores just two columns of width `d` (`NPara + 1` in real mode, twice that in complex mode). `OO[..d]` holds first moments and `OO[d..2*d]` holds diagonal second moments. Direct SR uses the full column-major matrix `sr_opt_oo[col * d + row]` in C's orientation `OO[i + j n] = sum_s O[i,s] conj(O[j,s])`. `observables::finalize_oo_store` copies the column-major Gram as is (#759; it used to store the transpose). |
| `crates/mvmc-core/src/slater_derivative.rs` | `qp_orbital_real` / `qp_orbital` buffers | `[n_slater, NQP]` (`buf[qp * n_slater + orb]`) |
| `crates/mvmc-core/src/slater_derivative.rs`, `tenferro_measurement.rs` | reads of an `inv_m` plane at `inv_plane[msj + msi * n_size]` | reads element `(msj, msi)` of the column-major plane, the C kernel's index; documented at the read site in `tenferro_measurement.rs` |
| `crates/mvmc-core/src/sampling/projection.rs`, `gpu/mvmc-gpu-cuda/src/{interval.rs,opt/model.rs}`, `gpu/mvmc-gpu-cuda/device/src/{interval/projection,opt/moves}.rs` | Jastrow class maps | For sites `a < b`, the CPU reads `a + Nsite*b` in separate charge and spin tables. The packed GPU table keeps charge there and stores the optional spin class at `b + Nsite*a`. |
| `crates/mvmc-core/src/measurement_batch.rs`, `batched_pfaffian.rs` | per-sample CPU slots `[n*n + 1, NQP]`; Pfaffian/inverse planes `[n, n, planes]` | column-major, batch trailing |
| `crates/mvmc-core/src/tenferro_measurement.rs` | `TransferScratch` | For multiple outputs, CalH1 gathers inverse and Slater entries and accumulates their products directly into `[term, QP]` in electron order. A `[2, term]` table holds offsets shared by multiple QPs. A single output uses a tenferro `PreparedDot` on contiguous `[n_size, 1, 1]` operands. |
| `crates/mvmc-core/src/tenferro_measurement.rs` | Slater derivative | Weights `[4, sp, sector]` contract with a borrowed inverse view `[sp, n_size², sector]` to give `[4, n_size², sector]`. With `stride = n_size² + 1`, view strides `[stride, 1, sp * stride]` address the padded `[stride, NQP]` storage directly. |
| `crates/mvmc-core/src/sr/{tenferro,cg,observer}.rs`, `sr.rs` | SR stores, Gram, S, Cholesky input | The feature index is contiguous within each sample. Gram, S and the captured Cholesky input use `row + leading_dimension * col`. |
| `crates/mvmc-core/src/lanczos/second.rs` | 4×4 moment and basis transform, 3×3 overlap, Hamiltonian and H² | column-major through accumulation, reduction and the colmat generalized eigenproblem. The moment writer emits the C header's row order. |
| `crates/mvmc-core/src/lanczos/support.rs`, `state.rs` | Lanczos power samples and support sums | Each sample has one vector of local powers and a weight. CPU and device block sums share `[moment, block]` order. Each block contains M02 and M11, followed by M03 and M12 for the second step. |
| `crates/mvmc-core/src/gc/stabilized/refinement.rs` | Exact occupied Slater matrix (#1325) | Column-major `row + n * col` in label order. C 1.5.0 tests both directions for exact skew symmetry before pivoting. Complex rational arithmetic preserves binary64 inputs and cancellations during the acceptance decision. |
| `crates/mvmc-core/src/observables/lanczos_nodal.rs` | nodal inverse and small skew matrix | The inverse uses the existing `InvMColMajor` plane. The small matrix writes both triangles in the orientation C passes to `DSKPFA`, with an explicit sign for the authoritative upper triangle. |
| `crates/mvmc-core/src/{lanczos,state,observables,io}.rs` | First-step QQQQ and QPhysQ | `accumulate_lanczos_qqqq` uses `rj + 2 * (ri + 2 * (rp + 2 * rq))`. The local `lslca` table is `[operator, sector]`. One-body and both two-body outputs use `index + nphys * (rp + 2 * rq)` with the count for each operator list. File writers preserve these block numbers. |
| `crates/mvmc-core/src/lanczos/stabilized/canonical.rs` | Occupied Pfaffian input | Each QP reuses one `[n, n]` matrix. The outer loop selects column `j` and the inner loop writes `-Slater(qp, x[i], x[j])` at `i + n * j`. |
| `crates/mvmc-core/src/lanczos/stabilized.rs`, `stabilized/products.rs` | Compensated Krylov products | `[n, n, 3, blocks]` at `j + n * (k + n * (matrix + 3 * block))`. Each block holds basis–basis, basis–image and image–image products in that order. The local correction is folded into each sum before reduction. |
| `crates/mvmc-core/src/gc/stabilized.rs` | Number moments in `Numbers::blocks` | The count, sum of particle numbers and sum of their squares are consecutive within each block. The MPI reduction reads `[3, blocks]` at `moment + 3 * block`. |
| `crates/pfapack/src/{mat,ltl,utu2,backend}.rs` | `SqMat` and factorization work matrices | `row + lda * col`. `SqMat::new` uses `lda = n`. The padded view accepts `lda >= n` with unit row stride. |
| `crates/mvmc-gpu/src/*` | `[n, n, NQP, B]` planes, testkit matrices | column-major, plane `p = q + NQP * b` |
| `gpu/mvmc-gpu-cuda/device/src/pfaffian/{dense,batched}.rs` | Resident matrices and batched Pfaffian planes | Real and complex entries use `r + n*c` within a plane. `Plane::at_block` advances by `n*n` entries per batch plane. |
| `gpu/mvmc-gpu-cuda/device/src/{opt/setup,interval,interval/delayed,pfaffian/dense}.rs` | Ordinary and GC Slater planes (#1316) | Both spin sectors use the host layout `row + 2L * (column + 2L * qp)`. At occupied position `(i,j)`, `resident_gather` reads the reversed orbital pair and negates the value. |
| `gpu/mvmc-gpu-cuda/src/grand_canonical/sr.rs`, `gpu/mvmc-gpu-cuda/device/src/gc/sr.rs` | GC orbital indices and derivative scales (#1314) | Column-major `[2L, 2L, NQP]` for both i32 and f64 maps. The device uses `a + 2L * (b + 2L * q)` for each ordered pair. |
| `gpu/mvmc-gpu-cuda/src/grand_canonical/sr.rs`, `sr/split.rs` | GC derivatives and local energies (#1301) | Column-major `[dim, 2 * samples]` and `[2 * samples, 1]`. Both real and imaginary stacks retain global sample order through the gather and tenferro products. |
| `gpu/mvmc-gpu-cuda/device/src/{resident,interval/moves,gc/endpoints}.rs` | Two-device proposal packets | Each rank owns a contiguous slice `[local QP, walker]` for real or complex fixed-particle proposals, or `[endpoint, local QP, walker]` for GC. Both devices consume the two slices in global QP order. |
| `gpu/mvmc-gpu-cuda/device/src/opt/physcal/{lanczos,corrected,third_power,second_moments}.rs` | Resident Lanczos powers | One walker owns a contiguous column of two powers in step one or three powers in step two. Complex scalars use adjacent real and imaginary lanes. Corrected Green functions use step one only. The 4×4 shift transform uses `k + 4*j`. |
| `gpu/mvmc-gpu-cuda/src/stabilized.rs`, `gpu/mvmc-gpu-cuda/device/src/stabilized/amplitudes.rs` | Canonical and GC stabilized Slater batches (#1103) | `pack_planes` writes complex column-major `[2L, 2L, NQP]` followed by `NQP` complex weights. `PlaneScratch::visit` reads `row + 2L * (column + 2L * qp)` in compact and streamed runs. |
| `gpu/tenferro-ext/src/raw_exec.rs`, `raw_exec/f64_linalg.rs` | Typed vectors and cuBLAS GEMM operands | Full transfers preserve column-major FP32, FP64 or i32 storage. Complex values use adjacent real and imaginary lanes. FP64 GEMM takes transpose flags and leading dimensions directly. |

## 4. Fixed matrices, I/O records and kernel scratch

| Path | Object | Reason |
|---|---|---|
| `gpu/mvmc-gpu-cuda/device/src/pfaffian/panel.rs` | `B = L^-1` scratch reusing `A` | `panel_inverse` uses row-major scratch at `col + row*n` for coalesced accesses. It restores the original indices and writes the inverse in column-major order at `r + c*n`. |
| `crates/mvmc-core/src/backflow.rs` | Sparse BackFlow groups and coefficient numbering | `Counts::group` addresses the offset table at `channel + 4 * (spin + 2 * site)`, with a final sentinel. The one-dimensional `parameter_index` preserves C's `BFSetupIndex` numbering of unordered pairs. |
| `gpu/mvmc-gpu-cuda/device/src/pfaffian/wide.rs` | 4×4 register tile | `tiled_product` accumulates entry `(p, q)` in `g[q][p]`. `scatter` maps the indices back to the original order and writes both signs of each off-diagonal pair. |
| `crates/mvmc-stdface/src` (#1326) | Wannier90 records and generated Expert text | Read printed orbital pairs in any order. Emit records in C order, including directed pairs and conjugates. Coordinate triples and variable lists of fixed-arity interaction records keep their field order. |
| `crates/mvmc-stdface/src/vals.rs` (#1340, #1341) | Fixed 3×3 geometry, supercell, spin coupling and Wannier cutoff matrices | `Mat3<T>` stores `row + 3 * column`. Input keywords and output formulas retain logical indices. The Wannier inverse keeps the C cofactor and summation order. |
| `crates/mvmc-expert-parsers/src/parsers/doublon_holon.rs` | `(definition, site)` seen matrix | already column-major, mirrors Julia's `findfirst` order |
| `crates/mvmc-greenr2k/src/lib.rs` (#1339) | Direct, reciprocal and supercell matrices | Column-major `[component, vector]` with each vector contiguous. The reciprocal basis uses tenferro `transpose_view([1, 0])` followed by `inv`. Nearest images and Fourier paths read components in the original summation order. |
| `crates/mvmc-greenr2k/src/lib.rs`, `src/bin/respack2wan90.rs` | Correlator indices, Fourier tables and Wannier records | `Indx` uses `[nr, 8, l, r]` and `Cor` uses `[nr, 6, jo, io, w]`. The path stores `[npath, 6, jo, io, w]` for both charged and neutral channels. The FermiSurfer grid contracts only the charged diagonal `jo = io` into `[ngrid, 2, orb, w]`. Both use tenferro on the leading cell axis. Wannier matrix records use `(i-1) + n*(j-1)`. |
| `crates/sfmt19937`, `threading.rs` (`GAP_COUNTS`), parser `qptrans.rs`, `opt_flag.rs`, `rbm.rs` (`2 * index + 1`) | interleaved real/imag pairs, RNG blocks, counters | not matrices |

## 5. Findings for the conversion steps

1. Walker buffers have a trailing sample axis. The measurement batch reads
   each sample's padded inverse slots in place, with the same column stride
   and QP order as the sampler. No reorder is needed at the boundary.
2. Lanczos now stores the nodal skew matrix and second-step moments and pencil
   directly in the column-major orientation used by the solvers. The nodal builder
   writes the two triangle entries with explicit opposite signs. The second step
   writes the C moment table in its existing row order.
3. `sr_opt_oo` was filled with a transpose copy of the Gram, i.e. `conj(G)`, while C
   (`calculateOO_Store`, `ZGEMM('N', 'C', ...)`, and the per-sample `calculateOO`) and the
   Rust non-store path store `G`. Every consumer reads only the real part, so no result
   changed; #759 made the store path a plain copy in C's orientation.
4. #1316 supersedes the layout decision in #762. Host and device consumers read
   logical Slater entries. For verified skew planes, real proposals contract
   the opposite column with an explicit sign (#1346). The uncontracted
   exchange entry retains its original zero sign. Fixture readers
   convert serialized C rows on input. The GC upload uses the host layout.
   For #1321 the ordinary sampler reads `-M[col,row] = Slater[site(row),site(col)]`
   directly for `row > col` into column-major scratch. FSZ and batch paths copy
   the skew counterpart from the strict upper triangle of an assembled M plane
   without conjugation. Colmat computes `Pf(A)` and `A^-1` together. The sampler
   explicitly negates the inverse on success. The batched factorization returns
   the true inverse and stage A negates it when writing each padded slot.
5. The sampler updates and Lanczos nodal inverse use C names for indices into
   column-major `InvM` bytes. Both read the existing plane directly. UHF matrices
   and orbital lookup tables are column-major. Expert index tables follow the
   same convention (#1319).
6. The old `accel_validation.rs` pair enumeration disappeared with the
   stage backend in #788. It has no remaining dense storage.

### How to check the layout

The checks distinguish data movement from arithmetic, following
[the project comparison policy](../NUMERICAL_COMPARISONS.md#comparison-rules).

- `sampler_and_measurement_exchange_padded_planes_without_reordering`
  checks the allocation addresses of both inverse and Pfaffian tables
  after repeated exchanges. The real-to-complex FSZ copy carries literal
  negative zero, a subnormal and a NaN payload through three different QPs.
- `stage_a_rebuilds_only_active_matrices_and_preserves_each_qp_pad`
  checks opaque pad bits in both active and skipped slots during a rebuild.
- `transfer_panels_keep_qp_last_and_preserve_the_electron_reduction`
  checks gather offsets, cancellation and scratch reuse across panel sizes.
  It exercises both ways of initializing the sum, starting from zero at 15
  outputs and from the first product at 16.
- `weighted_device_columns_keep_four_moments_across_five_blocks`
  checks unequal block weights and distinct real moments without
  reconstructing a second copy of the device table.
- `split_candidates_store_plane_then_walker_within_each_rank` and
  `split_endpoint_pairs_keep_each_walkers_planes_together` inspect the
  CUDA packets before reduction. For `B` walkers, the plane at global
  index `q` in a rank's range `[first, end)` occupies
  `first*B + (q-first) + (end-first)*walker`. GC stores two endpoints
  at each such position. The rank offset and transfer length are unchanged.
- The existing C, supplied-tape and RNG tests check the numerical signs,
  proposal order, decisions and saved samples. Computed values keep the
  original error bounds. The storage tests do not use calculated
  floating-point values as bitwise references.

## Rank-one sampler timing (#1316)

The synthetic eight-plane real update resets the inverse before timing
each call. The benchmark initializes the same logical entries on both
revisions. On witch (Linux x86_64, Xeon E5-2699 v3, rustc 1.99.1), the
medians of nine runs per revision were as follows. These measurements
cover the update in isolation.

| Size | 2ab8dbfa ns/call | 8e8cca63 ns/call |
| ---: | ---: | ---: |
| 16 | 5294.736 | 4665.837 |
| 32 | 16756.159 | 14672.986 |
| 64 | 65725.955 | 57593.744 |
| 128 | 264456.786 | 230238.891 |
| 256 | 1113465.396 | 991365.949 |

Build in each checkout and alternate the executables in ABBA order four
times, then AB once, for each size.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MVMC_RS_INNER_THREADS=1
cargo build --locked --profile test-fast -p mvmc-core --example rank_one_update_benchmark
for n in 16 32 64 128 256; do
    taskset -c 11 target/test-fast/examples/rank_one_update_benchmark "$n" "$((15000000/n/n+300))"
done
```

## Real sampler move timings (#1342)

The [sampler_moves example](../../crates/mvmc-core/examples/sampler_moves.rs)
times single-hop proposals, fused single-hop overlap, exchange proposals
and both accepted updates independently. It uses eight QP planes and
half-filled configurations. The occupied up/down block is identity plus
a constant matrix on each plane. Moving the up electron scales its row
by 5/4. An exchange also scales the down column by 3/4. This allows
checking the Pfaffians, weighted overlap and all updated inverse entries
analytically, without invoking the different rebuild implementations.
Each update resets the inverse and Pfaffians outside the timed region.

Each cell gives the median nanoseconds per call before / after conversion
(`2ab8dbfa` / `c5ba38c5`), rounded to the nearest ns. On witch, Linux
x86_64, Xeon E5-2699 v3, rustc 1.99.1, each process warmed each operation
100 times, then reported its mean time. Nine processes ran per revision
and size on the same logical CPU, alternating ABBA four times then AB.

| Size | Hop proposal | Fused overlap | Exchange proposal | Accepted hop | Accepted exchange |
|---:|---:|---:|---:|---:|---:|
| 16 | 277 / 311 | 201 / 264 | 4541 / 4588 | 5554 / 4770 | 22286 / 23059 |
| 32 | 350 / 513 | 290 / 491 | 10419 / 10195 | 17841 / 14421 | 80631 / 81589 |
| 64 | 573 / 1576 | 507 / 1549 | 28009 / 31466 | 70154 / 55595 | 313798 / 317211 |
| 128 | 906 / 2950 | 866 / 2956 | 84062 / 92018 | 281175 / 228348 | 1254923 / 1270372 |
| 256 | 1897 / 19623 | 1863 / 19661 | 305027 / 376611 | 1217243 / 1007349 | 5062913 / 5693569 |

The accepted hop got faster at every size. Both single-hop proposal
paths regressed in all nine paired runs at each size from 64 to 256.
At 256 the proposal and fused overlap each took over ten times as long.
In `sampling/updates.rs`, `slater_row_offsets` now gathers a fixed row
at a stride of `2*n` doubles between consecutive sites (4096 bytes at
256). At 256 the offsets also exceed the 128-slot stack buffer, but
the slowdown is already visible at 64 and 128. Exchange proposals and
updates both gather two such rows in `fill_vecs_normal_real` and also
perform quadratic work. The host was shared, so small differences are
inconclusive. This isolated real benchmark leaves the sampler performance
criterion of #754 open. It does not measure FSZ, complex inputs or whole
Monte Carlo trajectories.

To reproduce, set A and B to separate checkouts of the two revisions
and run from a checkout containing the example.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MVMC_RS_INNER_THREADS=1
src=crates/mvmc-core/examples/sampler_moves.rs
for dir in "$A" "$B"; do
    cp "$src" "$dir/$src"
    (cd "$dir" && cargo build --locked --profile test-fast -p mvmc-core --example sampler_moves)
done
for n in 16 32 64 128 256; do
    for dir in "$A" "$B" "$B" "$A" "$A" "$B" "$B" "$A" "$A" "$B" "$B" "$A" "$A" "$B" "$B" "$A" "$A" "$B"; do
        echo "$dir"
        taskset -c 11 "$dir/target/test-fast/examples/sampler_moves" "$n" "$((15000000/n/n+300))"
    done
done
```

## Real sampler column reads (#1346)

The same harness and ABBA schedule on witch gave the following medians
in ns/call for `2ab8dbfa` / `86dc8641`. Run the reproduction above with
these two revisions. Skip the copy when the example is already present.

| Size | Hop proposal | Fused overlap | Exchange proposal | Accepted hop | Accepted exchange |
|---:|---:|---:|---:|---:|---:|
| 16 | 282 / 319 | 204 / 247 | 4798 / 2350 | 5549 / 4857 | 22912 / 11046 |
| 32 | 348 / 388 | 285 / 321 | 10104 / 5586 | 17813 / 15086 | 80147 / 35903 |
| 64 | 584 / 570 | 512 / 498 | 27915 / 19152 | 69501 / 58466 | 307335 / 134647 |
| 128 | 958 / 924 | 895 / 866 | 80041 / 64757 | 278519 / 234130 | 1211151 / 532785 |
| 256 | 1794 / 1675 | 1762 / 1589 | 263119 / 236416 | 1141131 / 982601 | 4833907 / 2150187 |

After each mutable borrow, the next real proposal or exchange checks
the Slater planes for finite, exactly skew entries. A successful check
allows a contiguous column read with an explicit sign in the contraction.
An uncontracted exchange entry keeps the original zero sign. Arbitrary
tables use direct row reads. Both paths borrow tenferro host storage.
In tenferro 0.14, `gather_read` writes a separate output and
`dot_general` does not guarantee the serial C addition order.

Warmup excludes the initial check, which costs O(NQP × sites²) in
the skew case. The results cover repeated calls between table changes.
Exchange and accepted updates improved at every size. Single-electron
proposals and fused overlap still took longer at 16 and 32.

### Smaller offset buffers

At `7d6801f3` the proposal setup initializes 32 offsets for up to 32
electrons and prepares occupied labels in one pass. With the same
baseline, machine, repetitions and alternating order as above, the
median ns/call were as follows.

| Size | Hop proposal | Fused overlap | Exchange proposal | Accepted hop | Accepted exchange |
|---:|---:|---:|---:|---:|---:|
| 16 | 275 / 268 | 203 / 201 | 4509 / 2431 | 5504 / 4625 | 21942 / 10449 |
| 32 | 351 / 341 | 283 / 282 | 10065 / 6106 | 17637 / 14249 | 80003 / 35945 |
| 64 | 573 / 591 | 506 / 526 | 27552 / 19910 | 68624 / 55410 | 313282 / 137531 |
| 128 | 950 / 937 | 896 / 890 | 79698 / 64018 | 284246 / 228127 | 1221592 / 541171 |
| 256 | 1780 / 1757 | 1828 / 1732 | 270565 / 233584 | 1152144 / 968973 | 4913491 / 2176772 |

The large regression from strided reads is gone. At 64 electrons the
hop and fused medians were still 3–4% higher. A follow-up using only
`hop` and `fused` in the example loop and `15000000/n` repetitions
also measured a gap there (629 / 646 and 548 / 570 ns), and at 32
for fused overlap (300 / 313 ns). The shared host and different
repetition counts limit precision. These measurements do not establish
a speedup for every sampler loop in #754.

### Bulk label preparation (#1350)

Keep the occupied labels as i64 through the copy, patch the virtual
hop once, and shift the down-spin half by the site count. Only the
index into the tenferro storage needs a conversion to usize. This
leaves the floating-point loop and the order of all QPs unchanged.

The same nine paired runs on witch gave these medians in ns/call
for `2ab8dbfa` / `29d5443c` (the test and comment in the latter
commit have no effect on the timed example).

| Size | Hop proposal | Fused overlap | Exchange proposal | Accepted hop | Accepted exchange |
|---:|---:|---:|---:|---:|---:|
| 16 | 282 / 275 | 202 / 204 | 4564 / 2275 | 5510 / 4843 | 22470 / 10708 |
| 32 | 372 / 352 | 300 / 287 | 10779 / 5624 | 17790 / 14969 | 83767 / 37345 |
| 64 | 602 / 549 | 523 / 486 | 28289 / 19735 | 69374 / 58093 | 319297 / 143250 |
| 128 | 979 / 950 | 930 / 887 | 84879 / 67668 | 277527 / 234741 | 1310767 / 580022 |
| 256 | 1762 / 1605 | 1802 / 1609 | 268371 / 234319 | 1146151 / 970861 | 4884784 / 2144291 |

The proposal-only repeat with `15000000/n` calls also improved both
medians at 32 (357 / 346 and 284 / 276) and 64 (624 / 578 and
541 / 495). The 16-electron fused overlap was close in both runs
(202 / 204 and 200 / 202). Four of nine pairs in the first run
favored the new code and five favored the baseline. There is no
demonstrated improvement in that case.

### Direct weighted accumulation (#1350)

At `a1e096e8`, full four-QP blocks and the scalar remainder accumulate
the weighted values directly, in QP order, up to the smaller of the
Pfaffian and weight counts. The arithmetic within each QP is unchanged.
The same nine paired processes on witch measured the following median
ns/call against `2ab8dbfa`.

| Size | Hop proposal | Fused overlap | Exchange proposal | Accepted hop | Accepted exchange |
|---:|---:|---:|---:|---:|---:|
| 16 | 283 / 280 | 197 / 189 | 4419 / 2352 | 5092 / 4339 | 20867 / 10136 |
| 32 | 332 / 330 | 270 / 253 | 8909 / 5541 | 15994 / 12903 | 70305 / 31808 |
| 64 | 572 / 519 | 510 / 454 | 24781 / 18107 | 63625 / 51838 | 274037 / 123281 |
| 128 | 924 / 899 | 897 / 816 | 79412 / 77043 | 271844 / 218916 | 1113704 / 497055 |
| 256 | 1784 / 1605 | 1728 / 1579 | 290025 / 285764 | 1078925 / 912453 | 4397526 / 1936292 |

All 25 medians were at or below the corresponding baseline. In the
proposal-only run the fused medians at 16, 32 and 64 were 176 / 174,
251 / 234 and 460 / 430. Small differences on this shared host should
be treated as comparable performance. Both runs exclude the initial
skew check and cover real normal-mode sampling.

### Sampler check after the layout audit (#754)

The real normal-mode benchmark above was repeated on witch (Linux x86_64,
Xeon E5-2699 v3, rustc 1.99.1, `test-fast`, CPU 11, one inner worker).
The baseline is `2ab8dbfa`. To reconstruct the candidate CPU sources,
merge `7f6537c3` into `1ccd5b1c` in a separate checkout. Its `crates`
tree is `de223313a3ed9fd4aca2da31280daaefa87d2c2a`. The subsequent
Clippy edit enumerates the same occupied sites in the measurement stage.
This benchmark times proposals and accepted updates between Slater changes.

A preliminary nine-pair run on this shared host had mixed results for
hop proposals at 32 and 128 electrons (+4.5% and +0.7% by medians).
For the integration run we repeated the complete schedule above three
times at **every** size. Each entry gives the baseline / candidate
median in ns per call over those 27 pairs. Each process uses
`15000000/n/n + 300` iterations and the same example source.

| Size | Hop proposal | Fused overlap | Exchange proposal | Accepted hop | Accepted exchange |
|---:|---:|---:|---:|---:|---:|
| 16 | 283 / 279 | 208 / 198 | 4688 / 2295 | 5477 / 4743 | 23310 / 11132 |
| 32 | 362 / 359 | 298 / 275 | 10765 / 5794 | 18005 / 15144 | 85705 / 38735 |
| 64 | 607 / 587 | 541 / 500 | 28812 / 19810 | 69390 / 57910 | 330512 / 147502 |
| 128 | 964 / 945 | 927 / 833 | 82985 / 65266 | 290260 / 243931 | 1308230 / 565928 |
| 256 | 1850 / 1666 | 1827 / 1585 | 275331 / 239176 | 1156532 / 1025933 | 5007376 / 2278066 |

All 25 candidate medians were at or below baseline. Each cell also had
at least 18 of 27 pairs at or below baseline. Small differences, including
the 32-electron hop, are comparable performance on this host. These
measurements exclude the initial skew check and do not cover FSZ,
complex proposals or an entire optimization run.

### Accepted real hops in optimized builds (#1397)

The `test-fast` results above use the project's checked kernel profile.
With `--release` the same benchmark exposed slower accepted hops at all
five sizes. The other four operations improved. The first column below
reproduces that result on the merged CUDA head. The next two columns
isolate the two changes. Each percentage is the change in the accepted
hop median against `2ab8dbfa`, from nine alternating pairs.

| N | Before (`b02a217c`) | Reuse proposal gather | Gather and AVX2 blocks |
|---:|---:|---:|---:|
| 16 | +1.10% | +2.79% | −8.10% |
| 32 | +7.26% | +3.05% | −9.11% |
| 64 | +4.77% | +0.31% | −9.69% |
| 128 | +5.08% | −1.80% | −10.21% |
| 256 | +2.73% | −3.24% | −14.24% |

For an accepted hop the previous gather always read a strided Slater
row. At N=256 the stride between consecutive sites in that row is
4,096 bytes. When the existing skew check succeeds, the negated opposite
column gives the same contributions with a stride of eight bytes. Each
coefficient enters a sum starting at positive zero. The exchange path
still reads its uncontracted entry directly. A mutable borrow invalidates
the skew check and arbitrary tables retain direct row reads.

The AVX2 contraction accumulates up to 32 independent rows per pass
through the columns. Four inverse columns share each pair of vector
loads in the update. Each element retains the C multiply, subtract and
add order. The row correction still precedes the column correction.
Short blocks finish with the same indexed expressions. This is an
in-place update of a padded plane. A general matrix product could
reassociate the ordered sum, and a separate tensor gather would
materialize the irregular site selection on every accepted move.
The scalar implementation remains the portable fallback.

#### Matched measurements

Use the `sampler_moves` source from `b151fb84` in both checkouts.
The baseline is `2ab8dbfa` and the candidate is `b151fb84`.
Run the command sequence under [real sampler move timings](#real-sampler-move-timings-1342)
in each profile on witch (Linux x86_64, Xeon E5-2699 v3, rustc 1.99.1).
For the optimized run, replace `--profile test-fast` with `--release`
and use `target/release/examples/sampler_moves`. Use CPU 11 and one inner,
OpenBLAS and OpenMP thread. Repeat the full ABBA × 4 followed by AB
sequence three times for each size, with `15000000/n/n+300` iterations
per process. Each cell gives the baseline / candidate median over the
27 pairs in ns per call, rounded for display.

**Test-fast profile**

| N | Hop proposal | Fused overlap | Exchange proposal | Accepted hop | Accepted exchange |
|---:|---:|---:|---:|---:|---:|
| 16 | 274 / 266 | 199 / 185 | 4472 / 2242 | 5524 / 4046 | 21833 / 10473 |
| 32 | 344 / 340 | 282 / 260 | 10054 / 5541 | 17841 / 11120 | 80457 / 36102 |
| 64 | 600 / 572 | 536 / 499 | 28890 / 20181 | 70668 / 43201 | 326348 / 144737 |
| 128 | 929 / 905 | 891 / 830 | 79798 / 63619 | 280216 / 167584 | 1220716 / 539719 |
| 256 | 1809 / 1715 | 1830 / 1673 | 267325 / 237830 | 1156472 / 745663 | 4912124 / 2223526 |

**Release profile**

| N | Hop proposal | Fused overlap | Exchange proposal | Accepted hop | Accepted exchange |
|---:|---:|---:|---:|---:|---:|
| 16 | 267 / 243 | 204 / 175 | 2729 / 2093 | 1986 / 1778 | 15824 / 10570 |
| 32 | 351 / 318 | 296 / 246 | 7033 / 5346 | 6433 / 5714 | 56890 / 38486 |
| 64 | 577 / 549 | 549 / 455 | 21168 / 18017 | 27175 / 24635 | 224471 / 147960 |
| 128 | 935 / 860 | 951 / 750 | 67218 / 60418 | 110210 / 99658 | 887494 / 580416 |
| 256 | 1724 / 1625 | 1731 / 1480 | 234331 / 220985 | 547005 / 471107 | 3522661 / 2318584 |

Both profiles have lower candidate medians in all 25 cells. For accepted
hops the reduction ranges from 26.77% to 40.19% in `test-fast` and from
9.35% to 13.88% in `release`. Every accepted-hop size had at least 24 of
27 pairs at or below baseline in the optimized run. Small differences in
other cells are comparable performance on this shared host. As above,
the tests cover real normal-mode moves after the first skew check.
