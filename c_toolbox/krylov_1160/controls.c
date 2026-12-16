#include "krylov_final_state.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

// First order with Phi = psi - H psi, H Phi = H psi - H^2 psi.
static MVMCKrylovFinalStatePolicy policy;
static MVMCKrylovFinalStateEvaluation current;

static MVMCKrylovStatus evaluate(double a, double b, double c,
                                MVMCKrylovFinalStateEvaluation *output) {
    MVMCKrylovBoundedResult result = {.valid=1, .evaluated_order=2};
    double x[] = {a, b, c};
    for (int i = 0; i < 3; ++i) {
        if (x[i] == 0) {
            assert(mvmc_scaled_complex_make_exact_zero(result.value+i) == MVMC_PFAFFIAN_STATUS_OK);
        } else {
            assert(mvmc_scaled_complex_make_finite(copysign(1,x[i]), log(fabs(x[i])),
                        -INFINITY, result.value+i) == MVMC_PFAFFIAN_STATUS_OK);
        }
    }
    return mvmc_krylov_final_state_evaluate(&policy,&result,output);
}

static void run(const char *name, double a, double b, double c, double uniform) {
    MVMCKrylovFinalStateEvaluation trial;
    MVMCKrylovFinalStateAcceptance decision;
    assert(evaluate(a,b,c,&trial) == MVMC_KRYLOV_STATUS_OK);
    MVMCKrylovStatus code = mvmc_krylov_final_state_acceptance(
        &current,&trial,0,uniform,&decision);
    printf("%s\t%.17g\t%.17g\t%.17g\t%.17g\t%d\t%d\t%d\t%d\n",
           name,a,b,c,uniform,trial.amplitude.state,trial.hamiltonian_amplitude.state,
           code,code ? -1 : decision.accepted);
}

int main(void) {
    double complex coefficients[] = {1,-1};
    assert(mvmc_krylov_final_state_policy_create(1,MVMC_KRYLOV_FINAL_COEFFICIENT_SYNTHETIC,
            1,coefficients,2,&policy) == MVMC_KRYLOV_STATUS_OK);
    assert(evaluate(1,-1,1,&current) == MVMC_KRYLOV_STATUS_OK);
    run("absent",0,0,0,0.25);
    run("ordinary",1,-1,1,0.25);
    run("zero_energy",1,0,0,0.125);
    run("exact_cancel",1,1,1,0.25);
    run("near_cancel",1,1-0x1p-50,0,0.25);
    run("resolved",1,1-0x1p-40,0,0.25);
    run("cancel_numerator",2,1,1,0.25);
    run("invalid_draw",1,-1,1,1);
}
