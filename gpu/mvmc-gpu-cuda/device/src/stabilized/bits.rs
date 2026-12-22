//! Unpadded up-spin and down-spin bit strings. Only the final word
//! may have unused high bits. The active width comes from the model.

use super::*;

#[derive(Clone, Copy)]
pub(crate) struct Bits<const W: usize> {
    pub(crate) words: [u64; W],
}

impl<const W: usize> PartialEq for Bits<W> {
    fn eq(&self, other: &Self) -> bool {
        self.words.iter().zip(&other.words).all(|(a, b)| a == b)
    }
}

impl<const W: usize> Default for Bits<W> {
    fn default() -> Self {
        Self { words: [0; W] }
    }
}

impl<const W: usize> Bits<W> {
    pub(crate) fn count(&self) -> i32 {
        self.words.iter().map(|v| v.count_ones() as i32).sum()
    }

    // The caller supplies a validated orbital in 0..2*ns, with ns <= 32*W.
    #[inline(always)]
    pub(crate) unsafe fn occupied(&self, i: i32) -> bool {
        *self.words.as_ptr().at(i >> 6) & (1u64 << (i & 63)) != 0
    }

    #[inline(always)]
    pub(crate) unsafe fn flip(&mut self, i: i32) {
        *self.words.as_mut_ptr().at(i >> 6) ^= 1u64 << (i & 63);
    }

    #[inline(always)]
    pub(crate) unsafe fn below(&self, i: i32) -> i32 {
        let p = self.words.as_ptr();
        let mut count = (*p.at(i >> 6) & ((1u64 << (i & 63)) - 1)).count_ones();
        for w in 0..(i >> 6) {
            count += (*p.at(w)).count_ones();
        }
        count as i32
    }

    /// Apply a creation/annihilation pair. The caller discards an
    /// excluded target, including one with its first site already cleared.
    pub(crate) unsafe fn move_particle(&mut self, a: i32, b: i32, parity: &mut i32) -> bool {
        if !self.occupied(a) {
            return false;
        }
        self.flip(a);
        if self.occupied(b) {
            return false;
        }
        *parity ^= self.below(a) ^ self.below(b);
        self.flip(b);
        true
    }

    // Extract up to 32 bits across the unaligned down-spin boundary.
    pub(super) unsafe fn chunk(&self, i: i32, width: i32) -> u32 {
        let p = self.words.as_ptr().at(i >> 6);
        let offset = i & 63;
        let mut value = (*p >> offset) as u32;
        if offset + width > 64 {
            value |= (*p.at(1) as u32) << (64 - offset);
        }
        value & (u32::MAX >> (32 - width))
    }

    /// Very large dense endpoints can outgrow even the shared list
    /// of labels. Select the occupied orbital directly from the key.
    pub(super) unsafe fn orbital(&self, mut rank: i32) -> i32 {
        for (i, &word) in self.words.iter().enumerate() {
            let n = word.count_ones() as i32;
            if rank < n {
                let mut rest = word;
                for _ in 0..rank {
                    rest &= rest - 1;
                }
                return 64 * i as i32 + rest.trailing_zeros() as i32;
            }
            rank -= n;
        }
        // A rank comes from an index in the occupied submatrix.
        unsafe { core::hint::unreachable_unchecked() }
    }
}

#[inline(always)]
pub(crate) fn word_count(ns: i32) -> i32 {
    (2 * ns + 63) / 64
}
