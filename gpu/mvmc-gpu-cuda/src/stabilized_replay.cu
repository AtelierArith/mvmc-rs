// Test evaluator only. The four-site C run visits all 36 configurations.
// Supplying its log densities isolates stream and decision parity.
__device__ int mask4(const int* occ) {
  int word = 0;
  for (int k=0; k<8; ++k) word |= occ[k] << k;
  return word;
}

extern "C" __global__ void replay_stabilized(const double* weights, unsigned long long* trace) {
  using Word = StabilizedRng::Word;
  const Word seed = (2468ULL << 32) ^ 2 ^ 0x504c534c494d5631ULL;
  StabilizedRng bootstrap(seed, 0, 0x504c424f4f545354ULL);
  StabilizedRng coeff(seed, 0, 0x504c434f45464631ULL);
  StabilizedRng final_rng(seed, 0, 0x504c46494e414c31ULL);
  const StabilizedSector sector{4,2,false};
  int occ[8], trial[8];
  sector.initial(bootstrap, occ);
  for (int phase=0; phase<3; ++phase) {
    auto& rng = phase==2 ? final_rng : coeff;
    if (phase==2) sector.initial(rng, occ);
    const double* table = weights + phase*256;
    for (int step=1; step<=128+(phase ? 1024 : 256); ++step) {
      double u = sector.propose(rng, occ, trial);
      sector.commit(occ, trial, u, table[mask4(occ)], table[mask4(trial)]);
      if (phase && step>128 && step%4==0) {
        *trace++ = mask4(occ);
        *trace++ = rng.state;
        *trace++ = rng.draws;
      }
    }
  }
}
