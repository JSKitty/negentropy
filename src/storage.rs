// Copyright (c) 2023 Doug Hoyte
// Copyright (c) 2023 Yuki Kishimoto
// Distributed under the MIT software license

//! Module that contains the various storage implementations

use alloc::vec::Vec;
use core::convert::TryInto;
use core::ops::Deref;

use crate::types::{Accumulator, Bound, Fingerprint, Item};
use crate::{Error, Id, ID_SIZE};

/// Storage
#[derive(Debug)]
pub enum Storage<'a, T: 'a> {
    /// Borrowed
    Borrowed(&'a T),
    /// Owned
    Owned(T),
}

impl<T> Deref for Storage<'_, T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(b) => b,
            Self::Owned(b) => b,
        }
    }
}

/// NegentropyStorageBase
pub trait NegentropyStorageBase {
    /// Size
    fn size(&self) -> Result<usize, Error>;

    /// Get Item
    fn get_item(&self, i: usize) -> Result<Option<Item>, Error>;

    /// Iterate
    fn iterate(
        &self,
        begin: usize,
        end: usize,
        cb: &mut dyn FnMut(Item, usize) -> Result<bool, Error>,
    ) -> Result<(), Error>;

    /// Find Lower Bound
    fn find_lower_bound(&self, first: usize, last: usize, value: &Bound) -> usize;

    /// Write the ids of items in `[begin, end)` into `out` (which must have
    /// room for `(end - begin) * ID_SIZE` bytes). Returns the number of bytes
    /// written. The default implementation uses `iterate`; storage backends may
    /// override with a monomorphized bulk copy.
    fn emit_ids(&self, begin: usize, end: usize, out: &mut [u8]) -> Result<usize, Error> {
        let mut offset = 0usize;
        self.iterate(begin, end, &mut |item: Item, _| {
            out[offset..offset + ID_SIZE].copy_from_slice(item.id.as_bytes());
            offset += ID_SIZE;
            Ok(true)
        })?;
        Ok(offset)
    }

    /// Fingerprint
    fn fingerprint(&self, begin: usize, end: usize) -> Result<Fingerprint, Error> {
        let mut out = Accumulator::new();

        self.iterate(begin, end, &mut |item: Item, _| {
            out.add(&item.id)?;
            Ok(true)
        })?;

        out.get_fingerprint((end - begin) as u64)
    }
}

/// Negentropy Storage Vector
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NegentropyStorageVector {
    items: Vec<Item>,
    prefix: Vec<Accumulator>,
    sealed: bool,
}

impl NegentropyStorageVector {
    /// Create new storage
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create new storage with capacity
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            items: Vec::with_capacity(capacity),
            prefix: Vec::new(),
            sealed: false,
        }
    }

    /// Insert item
    pub fn insert(&mut self, created_at: u64, id: Id) -> Result<(), Error> {
        if self.sealed {
            return Err(Error::AlreadySealed);
        }

        let elem: Item = Item::with_timestamp_and_id(created_at, id);
        self.items.push(elem);

        Ok(())
    }

    /// Seal
    pub fn seal(&mut self) -> Result<(), Error> {
        if self.sealed {
            return Err(Error::AlreadySealed);
        }
        self.sealed = true;

        self.items.sort();
        self.items.dedup();

        // Build prefix sums of item ids (interpreted as little-endian 256-bit
        // integers). fingerprint(begin, end) can then be computed in O(1) as
        // the difference of two prefix entries instead of re-adding all items.
        let mut acc = Accumulator::new();
        self.prefix = Vec::with_capacity(self.items.len() + 1);
        self.prefix.push(acc);
        for item in self.items.iter() {
            acc.add(&item.id)?;
            self.prefix.push(acc);
        }

        Ok(())
    }

    /// Unseal
    #[inline]
    pub fn unseal(&mut self) -> Result<(), Error> {
        self.sealed = false;
        Ok(())
    }

    #[inline]
    fn check_sealed(&self) -> Result<(), Error> {
        if !self.sealed {
            return Err(Error::NotSealed);
        }
        Ok(())
    }

    #[inline]
    fn check_bounds(&self, begin: usize, end: usize) -> Result<(), Error> {
        if begin > end || end > self.items.len() {
            return Err(Error::BadRange);
        }
        Ok(())
    }

    /// Bulk-copy the ids of items `[begin, end)` into `out`.
    #[inline]
    pub fn emit_ids_bulk(&self, begin: usize, end: usize, out: &mut [u8]) -> Result<usize, Error> {
        self.check_sealed()?;
        self.check_bounds(begin, end)?;
        let n = end - begin;
        debug_assert!(out.len() >= n * ID_SIZE);
        for (i, it) in self.items[begin..end].iter().enumerate() {
            let dst = i * ID_SIZE;
            out[dst..dst + ID_SIZE].copy_from_slice(it.id.as_bytes());
        }
        Ok(n * ID_SIZE)
    }
}

impl NegentropyStorageBase for NegentropyStorageVector {
    fn size(&self) -> Result<usize, Error> {
        self.check_sealed()?;
        Ok(self.items.len())
    }

    fn get_item(&self, i: usize) -> Result<Option<Item>, Error> {
        self.check_sealed()?;
        Ok(self.items.get(i).copied())
    }

    fn iterate(
        &self,
        begin: usize,
        end: usize,
        cb: &mut dyn FnMut(Item, usize) -> Result<bool, Error>,
    ) -> Result<(), Error> {
        self.check_sealed()?;
        self.check_bounds(begin, end)?;

        for i in begin..end {
            if !cb(self.items[i], i)? {
                break;
            }
        }

        Ok(())
    }

    fn emit_ids(&self, begin: usize, end: usize, out: &mut [u8]) -> Result<usize, Error> {
        self.emit_ids_bulk(begin, end, out)
    }

    fn fingerprint(&self, begin: usize, end: usize) -> Result<Fingerprint, Error> {
        self.check_sealed()?;
        self.check_bounds(begin, end)?;

        // O(1) fingerprint via prefix sums: (prefix[end] - prefix[begin]) mod 2^256.
        let mut sum = Accumulator::new();
        // Negate begin-value (two's complement over 256 bits) then add end-value.
        let b = self.prefix[begin].buf();
        let e = self.prefix[end].buf();
        // sum = e - b  ==  e + (~b + 1)
        let mut borrow = true; // add 1 (two's complement negation: ~b + 1)
        for i in 0..4 {
            let eb = u64::from_le_bytes(e[i*8..i*8+8].try_into()?);
            let bb = u64::from_le_bytes(b[i*8..i*8+8].try_into()?);
            let nb = !bb;
            let (mut v, o1) = eb.overflowing_add(nb);
            let (v2, o2) = v.overflowing_add(borrow as u64);
            let carry = o1 || o2;
            v = v2;
            sum.buf_mut()[i*8..i*8+8].copy_from_slice(&v.to_le_bytes());
            borrow = carry;
        }
        sum.get_fingerprint((end - begin) as u64)
    }

    fn find_lower_bound(&self, mut first: usize, last: usize, value: &Bound) -> usize {
        let mut count: usize = last - first;

        while count > 0 {
            let mut it: usize = first;
            let step: usize = count / 2;
            it += step;

            if self.items[it] < value.item {
                it += 1;
                first = it;
                count -= step + 1;
            } else {
                count = step;
            }
        }

        first
    }
}
