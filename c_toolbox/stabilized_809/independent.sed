1i\
#include <stdio.h>
/matrix_block_add_sample(blocks + block, overlap, forward, reverse,/i\
            fprintf(stderr, "trace %llu %llu %llu\\n", (unsigned long long)words[0],\
                    (unsigned long long)coefficient_rng.state, (unsigned long long)coefficient_rng.draws);\
            if (sample == 0 || sample + 1 == input->sample_count) {\
                if (word_count != 1) abort();\
                fprintf(stderr, "endpoint %llu", (unsigned long long)words[0]);\
                for (int k = 0; k < 4; ++k) {\
                    const MVMCScaledComplex z = k < 2 ? coefficient_snapshot.amplitude.q[k]\
                                                       : coefficient_snapshot.amplitude.r[k - 2];\
                    fprintf(stderr, " %.17g %.17g %.17g", creal(z.phase), cimag(z.phase), z.log_abs);\
                }\
                fprintf(stderr, "\\n");\
            }
/if (gevp_status != MVMC_KRYLOV_GEVP_OK) return map_gevp(gevp_status);/a\
    if (omitted == SIZE_MAX) {\
        fprintf(stderr, "scales 0 0 0\\ncoeff");\
        for (int k = 0; k < 2; ++k)\
            fprintf(stderr, " %.17g %.17g", creal(result->coefficient[k]), cimag(result->coefficient[k]));\
        fprintf(stderr, "\\n");\
        for (int k = 0; k < 3; ++k) {\
            double complex z[] = {overlap[k], forward[k], reverse[k], squared[k]};\
            fprintf(stderr, "moment");\
            for (int j = 0; j < 4; ++j) fprintf(stderr, " %.17g %.17g", creal(z[j]), cimag(z[j]));\
            fprintf(stderr, "\\n");\
        }\
    }
/energy_series\[sample\] = creal(local_energy);/i\
            fprintf(stderr, "trace %llu %llu %llu\\n", (unsigned long long)words[0],\
                    (unsigned long long)final_rng.state, (unsigned long long)final_rng.draws);
