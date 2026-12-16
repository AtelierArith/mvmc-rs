// Compare the GC readdef diagnostic and the public model builder independently.
#include "classic_krylov_model.h"
#include <stdio.h>
#include <stdlib.h>

static int NTransfer;
static int Transfer[6][4];
static double complex ParaTransfer[6];
#include "check.inc"

static void run(const char *name, const double values[6]) {
    MVMCClassicKrylovTransfer entries[6];
    NTransfer = 6;
    for (int i=0; i<6; i++) {
        int a = i / 3, b = 1-a;
        Transfer[i][0] = a;
        Transfer[i][2] = b;
        ParaTransfer[i] = values[i];
        entries[i] = (MVMCClassicKrylovTransfer){a,0,b,0,values[i]};
    }
    const int raw = GCLanczosTransfersHermitian();
    MVMCClassicKrylovRawModel data = {
        .site_count=4, .transfer_count=NTransfer, .transfers=entries
    };
    printf("%s",name);
    for (int i=0;i<6;i++) printf(" %.17g",values[i]);
    printf(" %d",raw);
    const MVMCKrylovConfigurationDomain domains[] = {
        MVMC_KRYLOV_DOMAIN_GC_BALANCED, MVMC_KRYLOV_DOMAIN_GC_EVEN
    };
    for (int i=0;i<2;i++) {
        MVMCClassicKrylovModelWorkspace *ws = NULL;
        MVMCKrylovStatus status = mvmc_classic_krylov_model_workspace_create_domain_from_root(
            &data, domains[i], 0, &ws);
        if (status == MVMC_KRYLOV_STATUS_NON_HERMITIAN_MODEL) {
            printf(" reject");
        } else if (status == MVMC_KRYLOV_STATUS_OK) {
            const MVMCKrylovFockModel *model = mvmc_classic_krylov_model(ws);
            if (model->term_count != 2) exit(1);
            printf(" %.17g",creal(model->terms[0].coefficient));
        } else exit(1);
        mvmc_classic_krylov_model_workspace_destroy(ws);
    }
    puts("");
}

int main(void) {
    const double b = 0x1p54;
    run("raw_only", (double[]){b,1,-b, b,0,-b});
    run("classic_only", (double[]){b,1,-b, b,-b,1});
    run("both", (double[]){b,1,-b, b,1,-b});
    run("neither", (double[]){b,1,-b, b,-b,2});
}
