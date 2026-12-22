//! One cache per streamed chain and launch. Only thread zero reads or
//! writes entries. A miss evaluates the original ordered row.

use super::*;
use core::num::NonZeroU32;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Column {
    pub(super) x: [Bounded; 4],
}

// Each entry is a packed Fock key, a column and two i32 fields. A
// negative degree marks an unused entry, whose other fields are unread.
// In particular a degree-zero entry can represent the empty key.
#[derive(Clone, Copy)]
pub(super) struct Cache {
    base: *mut u64,
    words: i32,
    pub(super) slots: i32,
}

impl Cache {
    const COLUMN_WORDS: i32 = (core::mem::size_of::<Column>() / 8) as i32;

    pub(super) fn new(scratch: PlaneScratch, ns: i32) -> Self {
        // Same powers of two and hash input lengths as the host's site
        // classes. Leave space for the Pfaffian, reductions and ESS.
        let (words, slots) = match ns {
            ..=16 => (1, 128),
            17..=32 => (1, 16),
            33..=64 => (2, 16),
            65..=128 => (4, 8),
            129..=256 => (8, 16),
            257..=512 => (16, 8),
            _ => {
                let words = word_count(ns);
                // Every wide entry includes metadata even for an empty key.
                let size =
                    unsafe { NonZeroU32::new_unchecked((words + Self::COLUMN_WORDS + 1) as u32) };
                (words, max(1, (512 / size) as i32))
            }
        };
        Self {
            base: scratch.cache(),
            words,
            slots,
        }
    }

    fn entry(&self, slot: i32) -> *mut u64 {
        self.base.at(slot * (self.words + Self::COLUMN_WORDS + 1))
    }

    fn state(&self, entry: *mut u64) -> *mut i32 {
        entry.at(self.words + Self::COLUMN_WORDS).cast()
    }

    pub(super) unsafe fn clear(&self) {
        for slot in 0..self.slots {
            *self.state(self.entry(slot)) = -1;
        }
    }

    pub(super) unsafe fn index<const W: usize>(&self, key: &Bits<W>) -> i32 {
        const GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut hash = 0;
        for w in 0..self.words {
            hash = (hash ^ *key.words.as_ptr().at(w)).wrapping_mul(GAMMA);
        }
        hash = (hash ^ (hash >> 32)).wrapping_mul(GAMMA);
        ((hash >> 32) as u32 % NonZeroU32::new_unchecked(self.slots as u32)) as i32
    }

    unsafe fn matches<const W: usize>(&self, entry: *const u64, key: &Bits<W>) -> bool {
        (0..self.words).all(|w| *entry.at(w) == *key.words.as_ptr().at(w))
    }

    pub(super) unsafe fn get<const W: usize>(
        &self,
        key: &Bits<W>,
        degree: i32,
        out: &mut Column,
    ) -> bool {
        let entry = self.entry(self.index(key));
        if *self.state(entry) < degree || !self.matches(entry, key) {
            return false;
        }
        *out = *entry.at(self.words).cast::<Column>();
        true
    }

    // Independent columns contain Psi, H′Psi, H Psi and H H′Psi. Only
    // a complete four-entry column has a physical term count (#1172).
    pub(super) unsafe fn image<const W: usize>(&self, key: &Bits<W>, out: &mut Column) -> i32 {
        if !self.get(key, 3, out) {
            return -1;
        }
        *self.state(self.entry(self.index(key))).at(1)
    }

    pub(super) unsafe fn put<const W: usize>(
        &self,
        key: &Bits<W>,
        degree: i32,
        value: Column,
        terms: i32,
    ) {
        let entry = self.entry(self.index(key));
        let state = self.state(entry);
        if *state > degree && self.matches(entry, key) {
            return;
        }
        for w in 0..self.words {
            *entry.at(w) = *key.words.as_ptr().at(w);
        }
        *entry.at(self.words).cast::<Column>() = value;
        *state = degree;
        *state.at(1) = terms;
    }
}
