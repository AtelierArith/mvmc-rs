/^  pilot_warm_up = input->warm_up/i\
  /* Four-site, two-up, two-down canonical fixture only. */\
  if (word_count != 1 || model->site_count != 4 || gc != NULL) abort();\
  for (uint64_t key = 0; key < 256; ++key) {\
    if (__builtin_popcount(key & 15) != 2 || __builtin_popcount(key >> 4) != 2) continue;\
    MVMCKrylovPositiveSamplerSnapshot probe;\
    if (mvmc_krylov_positive_sampler_initialize(workspace, &guide, &key, 1, amplitude, amplitude_context, &probe)) abort();\
    fprintf(stderr, "amplitude %llu", (unsigned long long)key);\
    for (size_t k = 0; k <= dimension; ++k) {\
      const MVMCScaledComplex z = probe.krylov.value[k];\
      fprintf(stderr, " %.17g %.17g %.17g", creal(z.phase), cimag(z.phase), z.log_abs);\
    }\
    fprintf(stderr, "\\n");\
  }
/^    \/\* E_coeff with the GEVP/i\
    fprintf(stderr, "scales");\
    for (size_t k = 0; k <= dimension; ++k) fprintf(stderr, " %.17g", guide.log_basis_scale[k]);\
    fprintf(stderr, "\\ncoeff");\
    for (size_t k = 0; k < dimension; ++k) fprintf(stderr, " %.17g %.17g", creal(gevp.coefficient[k]), cimag(gevp.coefficient[k]));\
    fprintf(stderr, "\\n");\
    for (size_t k = 0; k < upper_count; ++k) {\
      double complex z[] = {matrix_total.overlap[k], matrix_total.hamiltonian[k], matrix_total.hamiltonian_adjoint[k], matrix_total.hamiltonian_squared[k]};\
      fprintf(stderr, "moment");\
      for (size_t j = 0; j < 4; ++j) fprintf(stderr, " %.17g %.17g", creal(z[j]), cimag(z[j]));\
      fprintf(stderr, "\\n");\
    }
