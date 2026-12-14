/status = mvmc_krylov_matrix_measurement_accumulator_add_sample(/i\
      if (sample == 0 || sample + 1 == input->sample_count) {\
        if (word_count != 1 || gc != NULL) abort();\
        fprintf(stderr, "endpoint %llu", (unsigned long long)words[0]);\
        for (int k = 0; k <= coefficient_snapshot.krylov.evaluated_order; ++k) {\
          MVMCScaledComplex z = coefficient_snapshot.krylov.value[k];\
          fprintf(stderr, " %.17g %.17g %.17g", creal(z.phase), cimag(z.phase), z.log_abs);\
        }\
        fprintf(stderr, "\\n");\
      }
