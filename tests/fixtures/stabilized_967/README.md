# Indexed stabilized Lanczos bins

Serial C mVMC 1.5.0 fbe4d1da on Linux x86_64, GCC 13.3.0, OpenBLAS
and OpenMP with one thread. Use the [GC build](../gc_811/README.md)
without refinement. In three separate directories copy the definitions
and restart from the cases below. Set NDataQtySmp to 2 and leave
NDataIdxStart at 1.

* For [real order two](../lanczos2_809/real), append NLanczosEstimatorMode 1
  in modpara.def. Run `vmc.out -e namelist.def zqp_opt.dat` and keep
  output/zvo_pl_out_002.dat as real_002.dat. The first bin uses
  [real2.dat](../stabilized_809/real2.dat).
* For gc_811/general and gc_811/ap edit modpara_pl.def and run
  `vmc.out -e namelist_pl.def initial.def`. Each first bin agrees with
  that case's expected_pl tables. The general case produced both 002 files
  here. AP fails in bin two at the anti-Hermitian effect-size guard.
  C opened an empty second energy file before the failure. The CUDA CLI
  only creates files for completed reports.

The indexed CLI tests compare headers, discrete rows and all numeric
columns using the established 2e-12 absolute and 2e-13 relative bounds.
