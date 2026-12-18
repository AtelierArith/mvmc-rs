//! A single QP plane still leaves two nonempty measurement ranges.
use super::*;

#[test]
#[ignore = "requires two matching CUDA devices for single-plane measurements"]
fn two_gpu_one_plane_ordinary_both_tapes_and_indexed_bins() {
    for path in [
        input("one-plane-mobile", false),
        complex::input("one-plane-complex"),
        local_input(true, false, "one-plane-spin"),
    ] {
        // Retain just the identity, with no duplicate projection terms.
        super::super::pl_records::controls(&path, "NMPTrans", 1);
        fs::write(
            path.with_file_name("qptransidx.def"),
            "===\nNQPTrans 1\n===\n===\n===\n0 1.0 0.0\n0 0 0 1\n0 1 1 1\n0 2 2 1\n0 3 3 1\n",
        )
        .unwrap();
        // Five walkers split 2 + 3 for three windows of each of two bins.
        for supplied in [true, false] {
            compare_planes(&path, false, supplied, 1, WINDOWS);
        }
        check_indexed(&path, &[], false);
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}
