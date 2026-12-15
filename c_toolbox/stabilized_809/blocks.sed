/^    leave_one_second_moment\[block\] = creal(leave_second);/a\
    if (status == MVMC_KRYLOV_STATUS_OK && dimension == 2) {\
      const MVMCPowerLanczosMatrixBlock *p = &matrix_blocks[block];\
      fprintf(stderr, "block");\
      for (size_t k = 0; k < upper_count; k++) {\
        double complex z[] = {p->overlap[k], p->hamiltonian[k], p->hamiltonian_adjoint[k], p->hamiltonian_squared[k]};\
        for (size_t j = 0; j < 4; j++) {\
          if (cimag(z[j]) != 0.) abort();\
          fprintf(stderr, " %.17g", creal(z[j]));\
        }\
      }\
      fprintf(stderr, "\\nleave %.17g %.17g %.17g\\n", creal(leave_second), leave_gevp.condition_estimate, leave_gevp.gevp_relative_residual);\
    }
