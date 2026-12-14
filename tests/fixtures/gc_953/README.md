# Factored and direct Green functions

Run the serial Linux x86_64 C mVMC 1.5.0 binary from the
[general GC reference](../gc_811/README.md) at fbe4d1da with OpenBLAS
and OpenMP set to one thread. Copy the general input definitions and
greentwoex.def here to an empty directory. Append
`TwoBodyGEx greentwoex.def` to the general namelist.def and run
`vmc.out -e namelist.def initial.def`. Keep zvo_gc.dat and the indexed
out and cisajs* files from output/ with trailing spaces and blank lines
removed. The checked-in namelist supplies the same inputs by relative path.

The second operator in each row is reversed by the parser. The first
eight one-body rows expand to twelve. The GPU multiplies each local value
by the conjugate of its partner before averaging, preserving the two
nonzero complex products and two zero products in this fixture.
