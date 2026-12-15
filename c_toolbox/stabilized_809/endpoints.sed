/status = mvmc_krylov_matrix_measurement_accumulator_add_sample(/i\
      if (sample == 0 || sample + 1 == input->sample_count) {\
        if (gc != NULL) abort();\
        fprintf(stderr, "endpoint");\
        for (size_t w = 0; w < word_count; ++w) fprintf(stderr, " %llu", (unsigned long long)words[w]);\
        for (int k = 0; k <= coefficient_snapshot.krylov.evaluated_order; ++k) {\
          MVMCScaledComplex z = coefficient_snapshot.krylov.value[k];\
          fprintf(stderr, " %.17g %.17g %.17g", creal(z.phase), cimag(z.phase), z.log_abs);\
        }\
        fprintf(stderr, "\\n");\
      }
