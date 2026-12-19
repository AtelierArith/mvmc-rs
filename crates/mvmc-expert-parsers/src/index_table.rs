//! Dense square site and spin-orbital lookup tables.

use std::ops::{Index, IndexMut};

/// Directed site or bond pairs use the same layout in lookup tables and
/// duplicate checks. The first endpoint is contiguous.
#[inline]
pub(crate) fn pair_slot(size: usize, row: usize, col: usize) -> usize {
    assert!(row < size && col < size);
    row + size * col
}

/// A square table with the first logical index contiguous. The entry
/// `(row, col)` is at `row + size * col`, including for directed maps.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IndexTable {
    size: usize,
    values: Vec<i64>,
}

impl IndexTable {
    /// Initialize every entry, including the diagonal.
    pub fn filled(size: usize, value: i64) -> Self {
        Self {
            size,
            values: vec![value; size.checked_mul(size).expect("index table size overflow")],
        }
    }

    /// Construct from logical rows, checking that the input is square.
    pub fn from_rows(rows: Vec<Vec<i64>>) -> Self {
        let mut table = Self::filled(rows.len(), 0);
        for (i, row) in rows.into_iter().enumerate() {
            assert_eq!(row.len(), table.size);
            for (j, value) in row.into_iter().enumerate() {
                table[(i, j)] = value;
            }
        }
        table
    }

    /// Number of rows and columns.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Whether the table has no sites.
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    /// Contiguous entries for a fixed second site or spin-orbital index.
    #[inline]
    pub fn column(&self, col: usize) -> &[i64] {
        assert!(col < self.size);
        &self.values[col * self.size..(col + 1) * self.size]
    }

    /// Flat column-major storage.
    pub fn as_slice(&self) -> &[i64] {
        &self.values
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [i64] {
        &mut self.values
    }

    /// Consume the table and return its column-major storage.
    pub fn into_vec(self) -> Vec<i64> {
        self.values
    }

    /// Read a logical entry if both coordinates exist.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Option<&i64> {
        (row < self.size && col < self.size).then(|| &self[(row, col)])
    }

    /// Traverse logical rows in C file order.
    pub fn rows(&self) -> impl Iterator<Item = impl ExactSizeIterator<Item = &i64>> {
        (0..self.size).map(|row| self.values[row..].iter().step_by(self.size))
    }
}

impl Index<(usize, usize)> for IndexTable {
    type Output = i64;

    #[inline]
    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        &self.values[pair_slot(self.size, row, col)]
    }
}

impl IndexMut<(usize, usize)> for IndexTable {
    #[inline]
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut Self::Output {
        &mut self.values[pair_slot(self.size, row, col)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directed_table_preserves_logical_rows_and_column_storage() {
        let mut table = IndexTable::from_rows(vec![vec![-1, 2, 3], vec![4, -1, 6], vec![7, 8, -1]]);
        table[(1, 2)] = -2;
        assert_eq!(table.as_slice(), &[-1, 4, 7, 2, -1, 8, 3, -2, -1]);
        assert_eq!(
            table.rows().flatten().copied().collect::<Vec<_>>(),
            [-1, 2, 3, 4, -1, -2, 7, 8, -1]
        );
        assert_eq!(table.get(3, 0), None);
        assert_eq!(table.get(0, 3), None);
        assert_eq!(IndexTable::default().rows().count(), 0);
    }
}
