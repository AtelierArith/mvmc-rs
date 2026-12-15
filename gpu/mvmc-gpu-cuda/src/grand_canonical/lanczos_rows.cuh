using GcMask = unsigned long long;
// Metadata after the last Slater plane, built by lanczos/rows.rs.
struct GcRow {
  double projection, diagonal;
  bool forbidden;
  GcMask source;
  const double *onsite, *cursor;
  int nsite_terms, remaining;

  __device__ GcRow(const double *metadata, int ns, GcMask key) : source(key) {
    const int spin = int(metadata[0]);
    const GcMask full = (1ULL << ns) - 1, up = key & full, down = key >> ns;
    const int count = __popcll(key);
    // This masks the base amplitude only. H psi may be nonzero at a node.
    forbidden = (count & 1) || (metadata[2] && (!count || count == 2*ns))
              || (spin != -2 && __popcll(up) != __popcll(down))
              || (spin >= 0 && metadata[1] && ((count/2 ^ spin) & 1))
              || (spin > 0 && __popcll(up ^ down) < 2*spin);
    nsite_terms = int(metadata[3]);
    remaining = int(metadata[4]);
    onsite = metadata + 5;
    cursor = onsite + 3ULL*nsite_terms;
    streamed_potential(cursor + 4*remaining, ns, key, projection, diagonal);
  }

  __device__ bool next(GcMask &target, rcx &weight) {
    while (remaining > 0) {
      const double *p = cursor;
      cursor += 4;
      --remaining;
      const GcMask from = GcMask(p[0]), to = GcMask(p[1]), flip = from | to;
      if ((source & flip) != from) continue;
      target = source ^ flip;
      if (!flip) {
        weight = rc(diagonal,0.);
        const double *q = onsite;
        for (int i = 0; i < nsite_terms; ++i, q += 3)
          if (source & GcMask(q[0])) weight = rc_add(weight, rc(q[1],q[2]));
        if (rc_zero(weight)) continue;
      } else {
        // Only occupied labels strictly between the endpoints change parity.
        const GcMask between = to > from ? to - 2*from : from - 2*to;
        weight = rc(p[2],p[3]);
        if (__popcll(source & between) & 1) weight = rc_neg(weight);
      }
      return true;
    }
    return false;
  }
};
