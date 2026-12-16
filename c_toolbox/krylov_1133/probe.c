// Call the public C v1.5.0 model constructor with a single non-MPI rank.
#include "classic_krylov_model.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef MVMCClassicKrylovRawModel Raw;
typedef MVMCClassicKrylovTransfer Trans;
typedef MVMCClassicKrylovSiteCoupling Site;
typedef MVMCClassicKrylovPairCoupling Pair;

static const char *label(MVMCKrylovStatus status) {
    switch (status) {
    case MVMC_KRYLOV_STATUS_OK: return "ok";
    case MVMC_KRYLOV_STATUS_NON_HERMITIAN_MODEL: return "nonhermitian";
    case MVMC_KRYLOV_STATUS_INVALID_ARGUMENT: return "invalid";
    case MVMC_KRYLOV_STATUS_NONFINITE: return "nonfinite";
    case MVMC_KRYLOV_STATUS_UNSUPPORTED_MODEL: return "unsupported";
    default: fprintf(stderr,"unexpected status %d\n",status); exit(1);
    }
}

static void pairs(const char *name, const Pair *rows, int count) {
    for (int i=0; i<count; ++i)
        printf("%s %d %d %.17g\n", name, rows[i].first_site,
               rows[i].second_site, rows[i].coefficient);
}

static void run(const char *name, const char *domain, Raw raw) {
    int gc = !strcmp(domain,"gc");
    raw.site_count = 4;
    raw.up_electron_count = raw.down_electron_count = gc ? 0 : 2;
    raw.pure_spin = !strcmp(domain,"spin");
    MVMCClassicKrylovModelWorkspace *ws = NULL;
    MVMCKrylovStatus status = mvmc_classic_krylov_model_workspace_create_domain_from_root(
        &raw, gc ? MVMC_KRYLOV_DOMAIN_GC_BALANCED : MVMC_KRYLOV_DOMAIN_FIXED, 0, &ws);
    printf("case %s %s %s\n",name,domain,label(status));
    for (int i=0;i<raw.transfer_count;++i) {
        const Trans *t=&raw.transfers[i];
        printf("trans %d %d %d %d %.17g %.17g\n", t->output_site,
               t->output_spin,t->input_site,t->input_spin,
               creal(t->coefficient),cimag(t->coefficient));
    }
    for (int i=0;i<raw.coulomb_intra_count;++i)
        printf("intra %d %.17g\n",raw.coulomb_intra[i].site,
               raw.coulomb_intra[i].coefficient);
    pairs("inter",raw.coulomb_inter,raw.coulomb_inter_count);
    pairs("hund",raw.hund,raw.hund_count);
    pairs("exchange",raw.exchange,raw.exchange_count);
    if (status == MVMC_KRYLOV_STATUS_OK) {
        const MVMCKrylovFockModel *m = mvmc_classic_krylov_model(ws);
        for (size_t i=0; i<m->term_count; ++i) {
            const MVMCKrylovHamiltonianTerm *t=&m->terms[i];
            printf("term %.17g %.17g",creal(t->coefficient),cimag(t->coefficient));
            for (size_t j=0; j<t->operator_count; ++j) {
                const MVMCKrylovFermionOperator *op=&m->operators[t->operator_offset+j];
                if (op->kind != (j%2 ? MVMC_KRYLOV_FERMION_ANNIHILATE :
                                       MVMC_KRYLOV_FERMION_CREATE)) exit(1);
                printf(" %zu",op->orbital);
            }
            puts("");
        }
    }
    mvmc_classic_krylov_model_workspace_destroy(ws);
    puts("end");
}

#define COUNT(a) (sizeof(a)/sizeof((a)[0]))
#define TRANS(a) .transfers=(a),.transfer_count=COUNT(a)
#define INTRA(a) .coulomb_intra=(a),.coulomb_intra_count=COUNT(a)
#define INTER(a) .coulomb_inter=(a),.coulomb_inter_count=COUNT(a)
#define HUND(a) .hund=(a),.hund_count=COUNT(a)
#define EXCHANGE(a) .exchange=(a),.exchange_count=COUNT(a)

int main(void) {
    const double b=0x1p54;
    const Trans t[]={
        {3,0,1,0,1-2*I},{0,1,0,1,3+2*I},{1,0,3,0,b+b*I},
        {1,0,3,0,1+2*I},{1,0,3,0,-b-b*I},{0,1,0,1,-2*I},
        {2,0,2,0,7},{0,0,0,0,4},{1,1,2,1,-7},{1,1,2,1,7}
    };
    const Site u[]={{3,1},{0,b},{1,1},{0,1},{0,-b},{1,-1}};
    const Pair v[]={{3,1,b},{2,0,0.5},{1,3,1},{1,3,-b},{2,2,0.25}};
    const Pair j[]={{2,0,1.25},{0,2,-1},{3,2,1},{2,3,-1},{0,0,-0.75}};
    const Pair x[]={{2,1,0.5},{3,0,-b},{0,3,1},{3,0,b},{1,2,-0.25}};
    Raw mobile={TRANS(t),INTRA(u),INTER(v),HUND(j)};
    run("ordered","mobile",mobile);
    run("ordered_gc","gc",mobile);
    run("oriented","spin",(Raw){INTER(v),HUND(j),EXCHANGE(x)});
    const Trans exact_zero[]={{0,0,2,0,1+I},{0,0,2,0,-1-I}};
    run("zero","mobile",(Raw){TRANS(exact_zero)});
    const Trans missing[]={{0,0,1,0,1}};
    const Trans unequal[]={{0,0,1,0,1},{1,0,0,0,0x1.0000000000001p0}};
    const Trans complex_diag[]={{1,1,1,1,3+0x1p-60*I}};
    const Trans spinflip[]={{0,1,0,0,0}};
    const Trans bad[]={{4,0,1,0,0}};
    const Trans nan[]={{0,1,0,1,NAN}};
    const Site overflow[]={{1,DBL_MAX},{1,-DBL_MAX},{1,-DBL_MAX},{1,DBL_MAX}};
    const Pair inf[]={{0,1,INFINITY}};
    const Pair negative[]={{-1,2,0}};
    run("missing","mobile",(Raw){TRANS(missing)});
    run("unequal","mobile",(Raw){TRANS(unequal)});
    run("imaginary_diagonal","mobile",(Raw){TRANS(complex_diag)});
    run("spin_flip","mobile",(Raw){TRANS(spinflip)});
    run("invalid_site","mobile",(Raw){TRANS(bad)});
    run("nan_transfer","mobile",(Raw){TRANS(nan)});
    run("infinite_hund","mobile",(Raw){HUND(inf)});
    run("negative_pair_site","mobile",(Raw){INTER(negative)});
    run("sorted_overflow","mobile",(Raw){INTRA(overflow)});
    run("mobile_exchange","mobile",(Raw){EXCHANGE(x)});
    run("spin_transfer","spin",(Raw){TRANS(exact_zero)});
    run("spin_intra","spin",(Raw){INTRA(u)});
}
