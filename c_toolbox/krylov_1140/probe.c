
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>

typedef struct {
    size_t from, to;
} Hop;

static void run(size_t sites, const size_t occupied[4], const Hop *hops, size_t n) {
    const size_t width = mvmc_krylov_fock_word_count(sites);
    uint64_t source[3] = {0};
    uint64_t keys[n * width];
    MVMCBoundedNeighbor neighbors[n];
    MVMCKrylovBoundedPlan plan = {.word_count = width};
    MVMCKrylovBoundedWorkspace ws = {
        .plan = &plan, .neighbors = neighbors, .neighbor_words = keys
    };
    MVMCBoundedEvaluation evaluation = {.workspace = &ws};
    assert(width <= 3);
    for (size_t i = 0; i < 4; ++i) configuration_set_bit(source, occupied[i], 1);
    for (size_t i = 0; i < n; ++i) {
        assert(hops[i].from < 2 * sites && hops[i].to < 2 * sites);
        MVMCKrylovFermionOperator ops[] = {
            {MVMC_KRYLOV_FERMION_CREATE, hops[i].to},
            {MVMC_KRYLOV_FERMION_ANNIHILATE, hops[i].from}
        };
        MVMCKrylovHamiltonianTerm term = {.coefficient = 1., .operator_count = 2};
        MVMCKrylovFockModel model = {
            .site_count = sites, .domain = MVMC_KRYLOV_DOMAIN_GC_BALANCED,
            .operators = ops, .operator_count = 2, .terms = &term, .term_count = 1
        };
        int applied, sign;
        MVMCKrylovStatus status = apply_term(&model, &term, source, width,
                                             keys + i * width, &applied, &sign);
        assert(status == MVMC_KRYLOV_STATUS_OK && applied);
        neighbors[i] = (MVMCBoundedNeighbor){i, i, sign};
    }
    sort_neighbors(&evaluation, 0, n);
    for (size_t i = 0; i < n; ++i) {
        const Hop hop = hops[neighbors[i].key_index];
        const uint64_t *words = neighbor_key(&ws, &neighbors[i]);
        printf("%zu\t%zu\t%zu\t%d", sites, hop.from, hop.to, (int)creal(neighbors[i].row_weight));
        for (size_t j = 0; j < width; ++j) printf("\t%" PRIu64, words[j]);
        putchar('\n');
    }
}

int main(void) {
    const Hop small[] = {{1, 3}, {2, 0}, {6, 4}, {1, 1}, {2, 3},
                         {1, 0}, {5, 7}, {6, 7}, {5, 4}};
    const Hop wide[] = {{1, 63}, {1, 65}, {64, 63}, {64, 0}, {69, 127},
                        {1, 1}, {132, 127}, {132, 128}, {69, 133}, {69, 68},
                        {64, 65}, {1, 0}, {132, 68}, {64, 66}, {69, 128}};
    run(4, (size_t[]){1, 2, 5, 6}, small, sizeof small / sizeof *small);
    run(67, (size_t[]){1, 64, 69, 132}, wide, sizeof wide / sizeof *wide);
}
