// Copyright (c) 2023 Doug Hoyte
// Distributed under the MIT software license

//! A minimal open-addressing hash set specialized for 32-byte keys.
//!
//! Used by the IdList reconciliation path, where the standard library's
//! `HashSet` with a SipHash-based hasher is a measurable bottleneck
//! (the keys are 32 random bytes and there can be thousands of them per
//! message). This set stores keys inline in a single allocation, hashes
//! with a quick multiply-xor mix of the four 64-bit words, and uses linear
//! probing with tombstones for deletion. It keeps no_std compatibility
//! (zero dependencies).

use alloc::vec;
use alloc::vec::Vec;
use core::convert::TryInto;

use crate::ID_SIZE;

const EMPTY: u8 = 0;
const FULL: u8 = 1;
const TOMB: u8 = 2;

/// Open-addressing set of 32-byte keys.
#[derive(Debug, Clone, Default)]
pub(crate) struct IdSet {
    keys: Vec<[u8; ID_SIZE]>,
    state: Vec<u8>,
    len: usize,
    cap_mask: usize,
}

impl IdSet {
    /// Create an empty set pre-sized for `capacity` elements.
    #[inline]
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.saturating_add(1).next_power_of_two().max(8) * 2;
        IdSet {
            keys: vec![[0u8; ID_SIZE]; cap],
            state: vec![EMPTY; cap],
            len: 0,
            cap_mask: cap - 1,
        }
    }

    /// Hash a 32-byte key to a table index.
    #[inline]
    fn hash_index(key: &[u8], mask: usize) -> usize {
        let w0 = u64::from_le_bytes(key[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(key[8..16].try_into().unwrap());
        let w2 = u64::from_le_bytes(key[16..24].try_into().unwrap());
        let w3 = u64::from_le_bytes(key[24..32].try_into().unwrap());
        let mut h = w0
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(w1);
        h = h.rotate_left(31).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(w2);
        h = h.rotate_left(31).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(w3);
        h as usize & mask
    }

    /// Insert `key`. Returns true if it was not already present.
    #[inline]
    pub(crate) fn insert(&mut self, key: &[u8; ID_SIZE]) -> bool {
        self.insert_from(key)
    }

    /// Insert `key` from a borrowed slice of exactly [`ID_SIZE`] bytes,
    /// returning true if it was not already present.
    ///
    /// This is the hot path when decoding a wire IdList: the ids arrive as a
    /// slice inside the message buffer, so hashing and copying directly from
    /// the slice avoids materializing an intermediate `[u8; ID_SIZE]` first.
    #[inline]
    pub(crate) fn insert_from(&mut self, key: &[u8]) -> bool {
        debug_assert!(key.len() == ID_SIZE);

        let w0 = u64::from_le_bytes(key[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(key[8..16].try_into().unwrap());
        let w2 = u64::from_le_bytes(key[16..24].try_into().unwrap());
        let w3 = u64::from_le_bytes(key[24..32].try_into().unwrap());

        let mut h = w0
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(w1);
        h = h.rotate_left(31).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(w2);
        h = h.rotate_left(31).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(w3);

        let mut i = h as usize & self.cap_mask;
        loop {
            match self.state[i] {
                EMPTY => {
                    self.keys[i].copy_from_slice(key);
                    self.state[i] = FULL;
                    self.len += 1;
                    return true;
                }
                FULL if &self.keys[i][..] == key => {
                    // Already present (possibly a tombstone being resurrected).
                    self.state[i] = FULL;
                    return false;
                }
                _ => {
                    i = (i + 1) & self.cap_mask;
                }
            }
        }
    }

    /// Does the set contain `key`?
    #[inline]
    pub(crate) fn contains(&self, key: &[u8; ID_SIZE]) -> bool {
        let mut i = Self::hash_index(key, self.cap_mask);
        loop {
            match self.state[i] {
                EMPTY => return false,
                FULL if self.keys[i] == *key => return true,
                _ => i = (i + 1) & self.cap_mask,
            }
        }
    }

    /// Remove `key` from a borrowed slice of exactly [`ID_SIZE`] bytes.
    /// Returns true if it was present (i.e. was removed).
    ///
    /// This is the hot probe of the flipped classify direction: hashing and
    /// comparing directly against the wire slice avoids materializing an
    /// intermediate `[u8; ID_SIZE]`.
    #[inline]
    pub(crate) fn remove_from(&mut self, key: &[u8]) -> bool {
        debug_assert!(key.len() == ID_SIZE);

        let mut i = Self::hash_index(key, self.cap_mask);
        loop {
            match self.state[i] {
                EMPTY => return false,
                FULL if &self.keys[i][..] == key => {
                    self.state[i] = TOMB;
                    self.len -= 1;
                    return true;
                }
                _ => i = (i + 1) & self.cap_mask,
            }
        }
    }

    /// Is the set empty?
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Remove `key`. Returns true if it was present.
    #[inline]
    pub(crate) fn remove(&mut self, key: &[u8; ID_SIZE]) -> bool {
        let mut i = Self::hash_index(key, self.cap_mask);
        loop {
            match self.state[i] {
                EMPTY => return false,
                FULL if self.keys[i] == *key => {
                    self.state[i] = TOMB;
                    self.len -= 1;
                    return true;
                }
                _ => i = (i + 1) & self.cap_mask,
            }
        }
    }

    /// Iterate over present keys. Order is undefined and may differ between
    /// calls; the negentropy protocol does not prescribe IdList leftover order.
    pub(crate) fn iter_full<'a>(&'a self) -> impl Iterator<Item = &'a [u8; ID_SIZE]> + 'a {
        self.state
            .iter()
            .zip(self.keys.iter())
            .filter(|(s, _)| **s == FULL)
            .map(|(_, k)| k)
    }
}
