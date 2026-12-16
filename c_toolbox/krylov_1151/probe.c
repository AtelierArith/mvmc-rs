// Include the complete release source for both file writers and solvers.
#include "physcal_lanczos.c"
#include <assert.h>
#include <string.h>

static void write_check(int complex_mode, size_t n, double *q, int status,
                        double energy, double var, double alpha) {
    FILE *ls = tmpfile(), *moments = tmpfile();
    assert(ls && moments);
    double complex z[16];
    for (int i = 0; i < 16; ++i) z[i] = q[i] + I;
#define ARGS NULL,NULL,NULL,2,4,0,0,NULL,NULL,0,0,NULL,1,n,ls,moments,NULL,NULL,NULL,NULL,NULL
    int code = complex_mode ? PhysCalLanczos_fcmp(z, ARGS) : PhysCalLanczos_real(q, ARGS);
#undef ARGS
    assert(code == status);
    if (code) {
        assert(ftell(ls) == 0 && ftell(moments) == 0);
    } else {
        assert(ftell(moments) > 0);
        char actual[256], expected[256];
        rewind(ls);
        assert(fgets(actual, sizeof actual, ls));
        snprintf(expected, sizeof expected, "% .18e  % .18e  % .18e  ", energy, var, alpha);
        assert(!strcmp(expected, actual));
    }
    fclose(ls);
    fclose(moments);
}

static void solve(const char *name, size_t n, double h, double u, double v,
                  double w, double k) {
    double p = NAN, ep = NAN, vp = NAN, m = NAN, em = NAN, vm = NAN;
    int code = CalculateEne(h,u,v,w,k,n,&p,&ep,&vp,&m,&em,&vm);
    int minus = ep > em;
    double e = minus ? em : ep, var = minus ? vm : vp, a = minus ? m : p;
    double q[16] = {[0]=1, [2]=h, [3]=u, [10]=v, [11]=w, [15]=k};
    for (int i = 0; i < 2; ++i) write_check(i,n,q,code,e,var,a);
    if (!strcmp(name,"tie")) assert(!code && ep == em && p != m);
    if (!strcmp(name,"zero_other")) assert(!code && ep == 0 && em < 0);
    if (!strcmp(name,"zero_selected")) assert(code && em == 0 && ep > 0);
    if (strstr(name,"fail_")) {
        double x,y;
        int bad_p = CalculateEneByAlpha(h,u,v,w,k,p,&x,&y);
        int bad_m = CalculateEneByAlpha(h,u,v,w,k,m,&x,&y);
        assert(code && isfinite(p) && isfinite(m));
        assert(!!bad_p == !!strchr(name+5,'p') && !!bad_m == !!strchr(name+5,'m'));
    }
    printf("%s\t%zu\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t",name,n,h,u,v,w,k);
    if (code) puts("err");
    else printf("ok\t%c\t%.17g\t%.17g\t%.17g\n",minus?'m':'p',a,e,var);
}

static void alpha(const char *name, double h, double u, double v, double w, double k, double a) {
    double e, var;
    int code = CalculateEneByAlpha(h,u,v,w,k,a,&e,&var);
    printf("%s\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t",name,h,u,v,w,k,a);
    if (code) puts("err");
    else printf("ok\t%.17g\t%.17g\n",e,var);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    if (!strcmp(argv[1],"alpha")) {
        alpha("regular",1,2,3,4,5,0.5);
        alpha("zero_energy",1,2,0,1,2,-1);
        alpha("zero_norm",1,1,1,1,1,-1);
        alpha("negative_norm",1,0,1,1,1,-1);
        alpha("tiny_norm",1,1+0x1p-41,1,1,1,-1);
        alpha("above_cut",1,1+0x1p-39,1,1,1,-1);
        alpha("at_cut",1e12,1,1,1,1,0);
        alpha("negative_mean",-2e12,1,1,1,1,0);
        alpha("infinite_norm",0,DBL_MAX,1,1,1,2);
        alpha("infinite_alpha",0,1,1,1,1,INFINITY);
        alpha("nan_alpha",0,1,1,1,1,NAN);
        alpha("energy_overflow",1,2,DBL_MAX,1,1,2);
        alpha("square_overflow",0,1,1e200,1,1,1);
        alpha("variance_overflow",0,1,1,1,DBL_MAX,2);
        return 0;
    }
    assert(!strcmp(argv[1],"solve"));
    const double t = DBL_EPSILON;
    solve("zero_mean",16,0,1,1,0,1);
    solve("zero_selected",16,1,2,0,1,3);
    solve("zero_other",16,-1,2,0,-1,3);
    solve("tie",16,1,2,-500*t,2-497*t,3);
    solve("negative_discriminant",16,1,2,-12*t,2-11*t,3);
    solve("zero_denominator",16,1,2,0,2,3);
    solve("rank_one",16,1,1,1,1,1);
    solve("floor",1,0x1p-8,(1+64*t)*0x1p-16,0,0x1p-24,0x1p-32);
    solve("above_floor",16,0x1p-8,(1+65*t)*0x1p-16,0,0x1p-24,0x1p-32);
    solve("above_sixteen",17,0x1p-8,(1+65*t)*0x1p-16,0,0x1p-24,0x1p-32);
    solve("one_chain",2048,1,1+0x1p-38,0,1,3);
    solve("two_chains",4096,1,1+0x1p-38,0,1,3);
    solve("fail_p",16,1,1+65*t,0,1,3);
    solve("fail_m",16,1,1+65*t,0,-1,3);
    solve("fail_pm",16,1,1+65*t,0,0,3);
    solve("nan_h1",16,NAN,1,1,0,1);
    solve("inf_h21",16,0,INFINITY,1,0,1);
    solve("nan_h22",16,0,1,NAN,0,1);
    solve("inf_h3",16,0,1,1,-INFINITY,1);
    solve("inf_h4",16,0,1,1,0,INFINITY);
    solve("square_overflow",16,1e200,1,1,0,1);
    solve("aa_overflow",16,1,1e200,1,0,1);
    solve("cc_overflow",16,1,2,2,1e160,1);
    solve("variance_overflow",16,0,0.25,0.25,0,DBL_MAX);
    solve("neg_support",32,1,1.0000000009313226,1.0000000009313226,1.0000000027939657,4);
    solve("norm_support",32,0x1p50,0x1p101,0x1p101,0,0x1p202);
}
