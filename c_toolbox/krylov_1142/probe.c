
#include "classic_krylov_model.h"
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>

typedef MVMCClassicKrylovRawModel Raw;
typedef MVMCClassicKrylovTransfer Trans;
typedef MVMCClassicKrylovPairCoupling Pair;
#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

static void print_words(const uint64_t *words, size_t width) {
    for (size_t j = 0; j < width; ++j) printf("\t%" PRIu64, words[j]);
    putchar('\n');
}

static void pairs(const char *kind, const Pair *p, int n) {
    for (int i = 0; i < n; ++i)
        printf("%s\t%d\t%d\t%.17g\n", kind, p[i].first_site, p[i].second_site,
               p[i].coefficient);
}

static void run(Raw raw) {
    const size_t width = mvmc_krylov_fock_word_count(raw.site_count);
    uint64_t source[3] = {0};
    assert(width <= COUNT(source));
    raw.up_electron_count = raw.down_electron_count = raw.site_count / 2;
    if (raw.pure_spin) {
        for (int i = 0; i < raw.site_count; ++i)
            configuration_set_bit(source, i + (i % 2) * raw.site_count, 1);
    } else {
        source[0] = 102;
    }
    printf("case\t%s\t%d", raw.pure_spin ? "spin" : "mobile", raw.site_count);
    print_words(source, width);
    for (int i = 0; i < raw.transfer_count; ++i) {
        const Trans *t = &raw.transfers[i];
        printf("trans\t%d\t%d\t%d\t%d\t%.17g\t%.17g\n", t->output_site,
               t->output_spin, t->input_site, t->input_spin,
               creal(t->coefficient), cimag(t->coefficient));
    }
    pairs("inter", raw.coulomb_inter, raw.coulomb_inter_count);
    pairs("exchange", raw.exchange, raw.exchange_count);
    MVMCClassicKrylovModelWorkspace *classic = NULL;
    MVMCKrylovStatus status = mvmc_classic_krylov_model_workspace_create_domain_from_root(
        &raw, MVMC_KRYLOV_DOMAIN_FIXED, 0, &classic);
    assert(status == MVMC_KRYLOV_STATUS_OK);
    const MVMCKrylovFockModel *model = mvmc_classic_krylov_model(classic);
    uint64_t keys[model->term_count * width];
    MVMCBoundedNeighbor neighbors[model->term_count];
    MVMCKrylovBoundedPlan plan = {.word_count = width};
    MVMCKrylovBoundedWorkspace ws = {
        .plan = &plan, .neighbors = neighbors, .neighbor_words = keys
    };
    MVMCBoundedEvaluation evaluation = {.workspace = &ws};
    size_t n = 0;
    for (size_t i = 0; i < model->term_count; ++i) {
        const MVMCKrylovHamiltonianTerm *term = &model->terms[i];
        int applied, sign;
        status = apply_term(model, term, source, width, keys + n * width, &applied, &sign);
        assert(status == MVMC_KRYLOV_STATUS_OK);
        if (!applied) continue;
        neighbors[n] = (MVMCBoundedNeighbor){n, i, conj(term->coefficient * (double)sign)};
        ++n;
    }
    sort_neighbors(&evaluation, 0, n);
    for (size_t i = 0; i < n; ++i) {
        const uint64_t *words = neighbor_key(&ws, &neighbors[i]);
        if (i) assert(configuration_compare(neighbor_key(&ws, &neighbors[i - 1]), words, width) < 0);
        double complex weight = neighbors[i].row_weight;
        printf("row\t%.17g\t%.17g", creal(weight), cimag(weight));
        print_words(words, width);
    }
    puts("end");
    mvmc_classic_krylov_model_workspace_destroy(classic);
}

int main(void) {
    const Trans transfer[] = {
        {0, 0, 2, 0, 1 + 2*I}, {2, 0, 0, 0, 1 - 2*I},
        {3, 0, 2, 0, 2 - 3*I}, {2, 0, 3, 0, 2 + 3*I},
        {0, 1, 2, 1, -3 + 4*I}, {2, 1, 0, 1, -3 - 4*I},
        {3, 1, 1, 1, 4 + 5*I}, {1, 1, 3, 1, 4 - 5*I},
        {1, 0, 1, 0, 0.75}
    };
    run((Raw){.site_count = 4, .transfers = transfer, .transfer_count = COUNT(transfer)});
    const Pair diagonal[] = {{0, 1, 1.25}};
    const Pair exchange[] = {
        {0, 1, 1}, {1, 2, 2}, {2, 3, 3}, {0, 3, 4},
        {63, 64, 5}, {64, 65, 6}, {0, 65, 7}, {1, 64, 8}, {62, 63, 9}
    };
    for (int sites = 4; sites <= 66; sites += 62)
        run((Raw){.site_count = sites, .pure_spin = 1, .coulomb_inter = diagonal,
                  .coulomb_inter_count = 1, .exchange = exchange,
                  .exchange_count = sites == 4 ? 4 : COUNT(exchange)});
}
