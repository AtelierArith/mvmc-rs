//! C 1.5.0 setRestartParameter / ReadInitParameter. No external runtime.
pub fn record(name: &str) -> (String, Option<Vec<u64>>) {
    let mut rows = include_str!("../fixtures/initial_records/restart_150.txt").lines();
    while let Some(key) = rows.next() {
        let input = rows.next().unwrap();
        let output = rows.next().unwrap();
        if key == name {
            let bits = (output != "rejected").then(|| {
                output
                    .strip_prefix("accepted")
                    .unwrap()
                    .split_whitespace()
                    .map(|field| u64::from_str_radix(field, 16).unwrap())
                    .collect()
            });
            return (input.replace('|', "\n"), bits);
        }
    }
    panic!("missing C 1.5.0 restart expectation for {name}")
}
