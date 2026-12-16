// Standalone C mVMC 1.5.0 RBMDiff input with shared and unused slots.
#include <complex.h>
#include <stdio.h>
enum {
    Nsite = 4, Nsite2 = 8,
    NneuronCharge = 4, NneuronSpin = 4, NneuronGeneral = 4,
    NChargeRBM_HiddenLayerIdx = 2, NSpinRBM_HiddenLayerIdx = 2,
    NChargeRBM_PhysHiddenIdx = 2, NSpinRBM_PhysHiddenIdx = 2,
    NRBM_PhysLayerIdx = 3, NRBM_HiddenLayerIdx = 6, NRBM = 16
};
static int ChargeRBM_HiddenLayerIdx[] = {0,0,0,1};
static int SpinRBM_HiddenLayerIdx[] = {0,0,0,1};
static int GeneralRBM_HiddenLayerIdx[] = {0,0,0,1};
static int ChargeRBM_PhysHiddenIdx[4][4], SpinRBM_PhysHiddenIdx[4][4];
static int GeneralRBM_PhysHiddenIdx[8][4];
#include "diff.inc"

int main(void) {
    int n[] = {1,1,0,0, 1,0,1,0};
    double complex fields[15] = {2,-1,3};
    double complex out[2*NRBM];
    for (int f = 0; f < 3; f++) {
        fields[3+4*f] = 30;
        fields[4+4*f] = -30;
        fields[5+4*f] = 0x1p-58;
        fields[6+4*f] = 0.25 + I*(f+1)/8;
    }
    for (int h = 0; h < 4; h++) {
        for (int r = 0; r < 4; r++) {
            ChargeRBM_PhysHiddenIdx[r][h] = h == 3 || r != (h == 2 ? 0 : 3);
            SpinRBM_PhysHiddenIdx[r][h] = h == 3 || r != (h == 2 ? 1 : 2);
        }
        for (int r = 0; r < 8; r++)
            GeneralRBM_PhysHiddenIdx[r][h] = h == 3 || r != (h == 2 ? 4 : 5 + 2*h);
    }
    RBMDiff(out, fields, n);
    for (int i = 0; i < 2*NRBM; i++)
        printf("%.17g\t%.17g\n", creal(out[i]), cimag(out[i]));
}
