/^int VMCParaOpt(MPI_Comm comm_parent, MPI_Comm comm_child1, MPI_Comm comm_child2);$/i\
static void mvmc_dump_state(int ismp);
/^    ReduceCounter(comm_child2);$/ {
  N
  /\n    StopTimer(21);$/s/\n/\n    if(rank==0) mvmc_dump_state(step);\n/
}
