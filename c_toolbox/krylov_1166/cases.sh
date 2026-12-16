# Sourced by the #1165 driver. Preserve the physical clean control.
merge_case() {
    sed -i 's@LsTrans ../ls.def@LsTrans local.def@' namelist.def
    cp ../ls.def local.def
    case "$1" in
        directed)
            sed -i '2cNTransfer 5' local.def
            echo '2 0 1 0 0.125 0' >>local.def
            sed -i '2cNInterAll 4' interall.def
            echo '2 0 1 0 0 0 0 0 0.125 0' >>interall.def ;;
        asymmetric)
            echo 'Trans trans.def' >>namelist.def
            head -5 local.def | sed '2cNTransfer 1' >trans.def
            echo '2 0 1 0 0.125 0' >>trans.def ;;
        split)
            sed -i '2cNTransfer 6
6i0 0 0 0 18014398509481984 0
6a0 0 0 0 -18014398509481984 0' local.def ;;
        spectator)
            echo 'LsInterAll lsinterall.def' >>namelist.def
            head -5 interall.def | sed '2cNInterAll 2' >lsinterall.def
            cat >>lsinterall.def <<'END'
0 0 0 0 1 0 1 0 18014398509481984 0
1 0 1 0 0 0 0 0 -18014398509481984 0
END
            ;;
        zero)
            sed -i '2cNTransfer 8' local.def
            cat >>local.def <<'END'
0 0 2 0 18014398509481984 0
2 0 0 0 18014398509481984 0
0 0 2 0 -18014398509481984 0
2 0 0 0 -18014398509481984 0
END
            ;;
    esac
}
