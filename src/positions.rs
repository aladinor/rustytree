//! The positions a list selects along one axis (#162), in 2 bytes each
//! (#216).
//!
//! A read holds its positions from start to end: its chunk tasks run on
//! other threads without the GIL, so they cannot borrow `NumPy`'s array. As
//! `u64` that is 8 bytes per position, 8 times the result of an `int8` read.
//! So [`Positions`] cuts the axis into blocks of [`BLOCK_LEN`] elements and
//! holds each position as its `u16` offset in its block. That takes no
//! longer to make than a copy of the positions, and less to read.

use std::sync::Arc;

/// Elements of the axis in a block: as many as a `u16` tells apart.
const BLOCK_LEN: u64 = 1 << u16::BITS;

/// Strictly increasing positions along an axis. Cloning shares them.
///
/// Besides 2 bytes per position it takes 16 per block that holds one. More
/// than 8 bytes per position in all therefore means that the positions lie
/// over 24,000 elements apart on average; then the chunks that hold them
/// cost a read far more than they do.
#[derive(Clone, Debug)]
pub(crate) struct Positions {
    /// The blocks that hold a position, ascending.
    blocks: Arc<[Block]>,
    /// Every position, less the origin of its block.
    offsets: Arc<[u16]>,
}

/// A block of the axis that holds a position.
#[derive(Clone, Copy, Debug)]
struct Block {
    /// Its first element, a multiple of [`BLOCK_LEN`].
    origin: u64,
    /// The index in [`Positions::offsets`] of its first position.
    start: usize,
}

impl From<&[u64]> for Positions {
    /// `positions` must be strictly increasing.
    fn from(positions: &[u64]) -> Self {
        debug_assert!(positions.is_sorted_by(|a, b| a < b), "strictly increasing");
        let mut blocks = Vec::new();
        let mut start = 0;
        while let Some(&first) = positions.get(start) {
            let origin = first - first % BLOCK_LEN;
            blocks.push(Block { origin, start });
            start += positions[start..].partition_point(|&p| p - origin < BLOCK_LEN);
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the low 16 bits are the offset in the block"
        )]
        let offsets = positions.iter().map(|&p| p as u16).collect();
        Self {
            blocks: blocks.into(),
            offsets,
        }
    }
}

impl Positions {
    /// How many there are.
    pub(crate) fn len(&self) -> usize {
        self.offsets.len()
    }

    /// How many lie before `position`.
    fn rank(&self, position: u64) -> usize {
        let after = self.blocks.partition_point(|b| b.origin <= position);
        let Some(block) = after.checked_sub(1).map(|i| self.blocks[i]) else {
            return 0;
        };
        let end = self.blocks.get(after).map_or(self.len(), |next| next.start);
        match u16::try_from(position - block.origin) {
            Ok(offset) => {
                let offsets = &self.offsets[block.start..end];
                block.start + offsets.partition_point(|&o| o < offset)
            }
            // Past the block, before the next.
            Err(_) => end,
        }
    }

    /// The first one at or after `position`, if any.
    pub(crate) fn first_from(&self, position: u64) -> Option<u64> {
        let index = self.rank(position);
        (index < self.len()).then(|| self.run(index, index + 1).get(0))
    }

    /// The ones in `start..end` (`start <= end`).
    pub(crate) fn between(&self, start: u64, end: u64) -> Run<'_> {
        self.run(self.rank(start), self.rank(end))
    }

    /// The `low`-th up to the `high`-th.
    fn run(&self, low: usize, high: usize) -> Run<'_> {
        // The block of the `low`-th is the last to start at or before it.
        let first = self.blocks.partition_point(|b| b.start <= low);
        let last = self.blocks.partition_point(|b| b.start < high);
        Run {
            blocks: &self.blocks[first.saturating_sub(1).min(last)..last],
            offsets: &self.offsets,
            low,
            high,
        }
    }
}

/// Consecutive entries of a [`Positions`]: those that fall in one chunk.
pub(crate) struct Run<'a> {
    /// The blocks that hold them: one or two, for a chunk no longer than a
    /// block.
    blocks: &'a [Block],
    /// [`Positions::offsets`], all of them.
    offsets: &'a [u16],
    low: usize,
    high: usize,
}

impl Run<'_> {
    /// How many positions there are.
    pub(crate) fn len(&self) -> usize {
        self.high - self.low
    }

    /// How many positions of the list lie before these.
    pub(crate) fn rank(&self) -> usize {
        self.low
    }

    /// The `j`-th position (`j < len`), by a search of the blocks: to go over
    /// them all, use [`Run::parts`].
    pub(crate) fn get(&self, j: usize) -> u64 {
        let index = self.low + j;
        let block = self.blocks.partition_point(|b| b.start <= index) - 1;
        self.blocks[block].origin + u64::from(self.offsets[index])
    }

    /// The positions block by block: the index in the run of a block's first
    /// position, the block's origin, and its positions' offsets from there.
    pub(crate) fn parts(&self) -> impl Iterator<Item = (usize, u64, &[u16])> {
        self.blocks.iter().enumerate().map(|(i, block)| {
            let start = block.start.max(self.low);
            let end = self.blocks.get(i + 1).map_or(self.high, |next| next.start);
            (start - self.low, block.origin, &self.offsets[start..end])
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{BLOCK_LEN, Positions, Run};

    /// The positions of `run`, gone over both ways.
    fn listed(run: &Run<'_>) -> Vec<u64> {
        let mut by_part = Vec::new();
        for (at, origin, offsets) in run.parts() {
            assert_eq!(at, by_part.len(), "where the part starts");
            by_part.extend(offsets.iter().map(|&o| origin + u64::from(o)));
        }
        let by_index: Vec<u64> = (0..run.len()).map(|j| run.get(j)).collect();
        assert_eq!(by_part, by_index);
        by_part
    }

    /// `first_from` and `between` find what a search of the list finds: at
    /// both ends of a block, across blocks that hold no position, and before
    /// and after them all, wherever the list starts. Past `u32` too.
    #[test]
    fn positions_are_found_as_in_the_list() {
        for start in [0, 1, BLOCK_LEN - 1, BLOCK_LEN, (1 << 32) - 1, 1 << 32] {
            // The last and first elements of blocks, a block of one
            // position, two empty blocks, and a dense stretch.
            let base = start - start % BLOCK_LEN;
            let mut list = vec![start, base + 2 * BLOCK_LEN - 1, base + 2 * BLOCK_LEN];
            list.extend((0..300).map(|i| base + 5 * BLOCK_LEN + 65_400 + i * i % 7 + 7 * i));
            let positions = Positions::from(&list[..]);
            assert_eq!(positions.len(), list.len());

            let around = |p: &u64| [p.saturating_sub(1), *p, p + 1];
            let mut probes: Vec<u64> = list.iter().step_by(23).flat_map(around).collect();
            probes.extend(list[..4].iter().flat_map(around));
            probes.extend((0..8).flat_map(|b| around(&(base + b * BLOCK_LEN))));
            probes.push(u64::MAX);
            probes.sort_unstable();
            for (i, &from) in probes.iter().enumerate() {
                let low = list.partition_point(|&p| p < from);
                assert_eq!(positions.first_from(from), list.get(low).copied(), "{from}");
                for &to in &probes[i..] {
                    let high = list.partition_point(|&p| p < to);
                    let run = positions.between(from, to);
                    assert_eq!((run.rank(), run.len()), (low, high - low), "{from}..{to}");
                    assert_eq!(listed(&run), list[low..high], "{from}..{to}");
                }
            }
        }
    }

    /// Nothing overflows at the largest positions a dimension can have.
    #[test]
    fn positions_reach_the_end_of_u64() {
        let list = [0, u64::MAX - 65_536, u64::MAX - 3, u64::MAX - 1];
        let positions = Positions::from(&list[..]);
        assert_eq!(positions.first_from(1), Some(u64::MAX - 65_536));
        assert_eq!(positions.first_from(u64::MAX - 2), Some(u64::MAX - 1));
        assert_eq!(positions.first_from(u64::MAX), None);
        assert_eq!(listed(&positions.between(0, u64::MAX)), list);
    }

    #[test]
    fn no_positions_hold_nothing() {
        let none = Positions::from(&[][..]);
        assert_eq!((none.len(), none.first_from(0)), (0, None));
        assert_eq!(none.between(0, u64::MAX).len(), 0);
        assert_eq!(none.between(0, u64::MAX).parts().count(), 0);
    }

    /// What #216 is about: 2 bytes per position, and 16 per block.
    #[test]
    fn positions_take_two_bytes_each() {
        let list: Vec<u64> = (0..200_000).filter(|p| p % 3 != 1).collect();
        let positions = Positions::from(&list[..]);
        let bytes = size_of_val(&*positions.offsets) + size_of_val(&*positions.blocks);
        assert_eq!(bytes, 2 * list.len() + 16 * 4);
    }
}
