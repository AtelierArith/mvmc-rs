def(){ printf '====================\n%s\n%s\n====================\n====================\n' "$2" "${3:-====================}" >"$1.def";cat >>"$1.def"; }
def loc 'NlocalSpin 0' <<'END'
0 0
1 0
END
def orbital 'NOrbitalIdx 4' 'ComplexType 0' <<'END'
0 0 0 1
0 1 1 1
1 0 2 1
1 1 3 1
0 1
1 1
2 1
3 1
END
def qp 'NQPTrans 1' <<'END'
0 1 0
0 0 0 1
0 1 1 1
END
def mod 'Model_Parameters 0' <<'END'
CDataFileHead zvo
CParaFileHead zqp
====================
NVMCCalMode 1
NLanczosMode 1
NLanczosStep 1
NLanczosEstimatorMode 1
NDataIdxStart 1
NDataQtySmp 1
Nsite 2
Ne 1
NSPGaussLeg 1
NSPStot 0
NMPTrans 1
NSROptItrStep 1
NSROptItrSmp 1
DSROptRedCut 1e-12
DSROptStaDel 0.01
DSROptStepDt 0
NVMCWarmUp 8
NVMCInterval 1
NVMCSample 64
NExUpdatePath 0
RndSeed 1
NSplitSize 1
NStore 1
NSRCG 0
2Sz 0
reweight 0
END
cat >namelist.def <<'END'
ModPara mod.def
LocSpin loc.def
OrbitalAntiParallel orbital.def
TransSym qp.def
Trans trans.def
LsTrans ls.def
END
echo '0 0 0 0 0 0 1 0 0 2 0 0 3 0 0 4 0 0' >initial.def
def ls 'NTransfer 1' <<'END'
0 0 0 0 -1 0
END
def trans 'NTransfer 4' <<END
0 0 0 0 -$((1+x)) 0
0 1 0 1 $x 0
1 0 1 0 -$x 0
1 1 1 1 $x 0
END
