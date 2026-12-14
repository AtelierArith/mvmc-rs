// C sector_projection.h, IsSectorStateAllowed. Call after all pairs
// belonging to a single operator have acted, including spin exchanges.
__device__ inline bool opt_sector_site(int path, int up, int down) {
  return path == 6 ? up == down : !path || !(up && down);
}
