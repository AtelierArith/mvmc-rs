use std::{collections::HashMap, fs, path::Path};

pub fn check_samples(trace: &Path, expected: &Path) {
    let dump = fs::read_to_string(expected).unwrap();
    let fields: HashMap<_, Vec<_>> = dump
        .lines()
        .map(|line| {
            let mut words = line.split_whitespace();
            (words.next().unwrap(), words.collect())
        })
        .collect();
    for key in [
        "ele_idx",
        "ele_cfg",
        "ele_num",
        "ele_proj_cnt",
        "ele_spn",
        "counter",
        "draws",
        "next624",
    ] {
        let file = if key == "draws" { "draw-count" } else { key };
        let text = fs::read_to_string(trace.join(format!("sample-0/{file}.txt"))).unwrap();
        let mut actual: Vec<_> = text.split_whitespace().collect();
        if key == "counter" {
            actual.truncate(fields[key].len()); // C exports six or eight counters.
        }
        assert_eq!(actual, fields[key], "{key}");
    }
}
