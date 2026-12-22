//! A site contributes two spin orbitals. Wide launches keep the maximum
//! stack out of smaller entries, but sparse chains just above 512 sites
//! should not copy a 512-word occupation for every Hamiltonian term.
//! The trace, cache and checkpoint still use their packed lengths.

/// Select a const generic for the whole chain, before the first proposal.
/// The host selects the wide entry for more than 512 sites and validates
/// the upper bound of 16,383. The small classes retain the cache padding.
macro_rules! with_chain_words {
    ($wide:expr, $sites:expr, |$words:ident| $body:expr) => {{
        if $wide {
            match $sites {
                ..=1024 => {
                    const $words: usize = 32;
                    $body
                }
                ..=4096 => {
                    const $words: usize = 128;
                    $body
                }
                _ => {
                    const $words: usize = 512;
                    $body
                }
            }
        } else if $sites <= 32 {
            const $words: usize = 1;
            $body
        } else {
            const $words: usize = 16;
            $body
        }
    }};
}
pub(crate) use with_chain_words;
