# C 1.5.0 direct SR diagnostic

The native GC AP optimization that generated the [binary records](../gc_1358/README.md)
also writes this unindexed diagnostic. Use that exact Linux x86_64 command,
pinned source, compiler options, input and BLAS settings, then copy
`output/zvo_SRinfo.dat` after the three-step optimization. C writes the
header in `src/mVMC/initfile.c` and each direct row in
`src/mVMC/stcopt.c` lines 149–158. SHA-256 of the file is
`b94124af27941d9c05aeda654fc37b931c147a18891489a895c8a1c577c63dd6`.
