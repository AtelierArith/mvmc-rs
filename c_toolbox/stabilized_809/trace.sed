/status = mvmc_krylov_matrix_measurement_accumulator_add_sample(/i\
      fprintf(stderr,"trace");\
      for (size_t w = 0; w < word_count; ++w) fprintf(stderr, " %llu", (unsigned long long)words[w]);\
      fprintf(stderr," %llu %llu\\n", (unsigned long long)coefficient_rng.state, (unsigned long long)coefficient_rng.draws);
 /energy_series\[sample\] = creal(local_energy);/i\
      fprintf(stderr,"trace");\
      for (size_t w = 0; w < word_count; ++w) fprintf(stderr, " %llu", (unsigned long long)words[w]);\
      fprintf(stderr," %llu %llu\\n", (unsigned long long)final_rng.state, (unsigned long long)final_rng.draws);
