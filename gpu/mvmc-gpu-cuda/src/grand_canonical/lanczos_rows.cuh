using GcMask = Occupation<gc_side>;
// Metadata after the Slater batch and its QP weights, built by lanczos/rows.rs.
struct GcRow {
  double projection, diagonal;
  bool forbidden;
  GcMask source;
  const double *onsite, *cursor;
  int nsite_terms, remaining;

  __device__ GcRow(const double *metadata, int ns, GcMask key) : source(key) {
    const int spin = int(metadata[0]);
    const int count = key.count();
    int singles = 0;
    if (spin > 0) for (int i = 0; i < ns; ++i)
      singles += key.occupied(i) != key.occupied(i+ns);
    // This masks the base amplitude only. H psi may be nonzero at a node.
    forbidden = (count & 1) || (metadata[2] && (!count || count == 2*ns))
              || (spin != -2 && 2*key.below(ns) != count)
              || (spin >= 0 && metadata[1] && ((count/2 ^ spin) & 1))
              || (spin > 0 && singles < 2*spin);
    nsite_terms = int(metadata[3]);
    remaining = int(metadata[4]);
    onsite = metadata + 5;
    cursor = onsite + 3ULL*nsite_terms;
    streamed_potential_words(cursor + 4*remaining, ns, key.word, projection, diagonal);
  }

  __device__ bool next(GcMask &target, rcx &weight) {
    while (remaining > 0) {
      const double *p = cursor;
      cursor += 4;
      --remaining;
      target = source;
      if (!p[0]) {
        weight = rc(diagonal,0.);
        const double *q = onsite;
        for (int i = 0; i < nsite_terms; ++i, q += 3)
          if (source.occupied(int(q[0])-1)) weight = rc_add(weight, rc(q[1],q[2]));
        if (rc_zero(weight)) continue;
      } else {
        int parity = 0;
        if (!target.move(int(p[0])-1, int(p[1])-1, parity)) continue;
        weight = rc(p[2],p[3]);
        if (parity & 1) weight = rc_neg(weight);
      }
      return true;
    }
    return false;
  }
};
