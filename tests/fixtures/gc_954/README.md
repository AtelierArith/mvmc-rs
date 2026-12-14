# Grand-canonical Twist

Use the serial Linux x86_64 mVMC 1.5.0 GCC build and one-thread OpenBLAS
settings from [the GC reference](../gc_811/README.md), commit fbe4d1da.
Copy gc_811/general/*.def and the lattice.def and twist.def here into
an empty directory. Append Lattice lattice.def and Twist twist.def to
the general namelist on separate lines. Run
`vmc.out -e namelist.def initial.def` and strip trailing spaces from
output/zvo_twist_001.dat. The checked namelist uses relative input paths.
The two rows weight the down-spin x coordinate by 0.2 and -0.125 turns
respectively. Both use 0.2 for up spin. Other tables use the unchanged
general reference as the sampling inputs are identical.
