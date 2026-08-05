// Copyright (c) 2023 Doug Hoyte
// Copyright (c) 2023 Yuki Kishimoto
// Distributed under the MIT software license

//! Rust implementation of the negentropy set-reconciliation protocol.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![allow(clippy::vec_init_then_push)]
#![cfg_attr(bench, feature(test))]
#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

#[cfg(bench)]
extern crate test;

#[cfg(feature = "std")]
extern crate std;

use alloc::vec::Vec;
use core::convert::TryFrom;
#[cfg(feature = "std")]

mod constants;
mod encoding;
mod error;
mod id;
mod idset;
mod sha256;
mod storage;
mod types;

pub use self::constants::{FINGERPRINT_SIZE, ID_SIZE, PROTOCOL_VERSION};
use self::encoding::{decode_var_int, encode_var_int, encode_var_int_to, get_byte_array, get_bytes};
use self::idset::IdSet;
pub use self::error::Error;
pub use self::id::Id;
pub use self::storage::{NegentropyStorageBase, NegentropyStorageVector, Storage};
use self::types::Mode;
pub use self::types::{Bound, Item};

const MAX_U64: u64 = u64::MAX;
const BUCKETS: usize = 16;
const DOUBLE_BUCKETS: usize = BUCKETS * 2;

/// Append all 32-byte ids in `wire_ids` (which must contain exactly `num`
/// ids) to `ids` as [`Id`]s. Fast path for entries where our range is empty:
/// every one of their ids is then necessarily needed.
#[inline]
fn append_wire_ids(ids: &mut Vec<Id>, wire_ids: &[u8], num: usize) {
    debug_assert!(wire_ids.len() == num * ID_SIZE);
    let old_len = ids.len();
    ids.resize_with(old_len + num, || Id::from_byte_array([0u8; ID_SIZE]));
    let mut src_off = 0usize;
    for dst in ids[old_len..].iter_mut() {
        dst.copy_from_slice(&wire_ids[src_off..src_off + ID_SIZE]);
        src_off += ID_SIZE;
    }
}

/// Negentropy
#[derive(Debug)]
pub struct Negentropy<'a, T> {
    storage: Storage<'a, T>,
    frame_size_limit: u64,
    is_initiator: bool,
    last_timestamp_in: u64,
    last_timestamp_out: u64,
}

impl<'a, T> Negentropy<'a, T>
where
    T: NegentropyStorageBase,
{
    /// Create a new [`Negentropy`] instance.
    ///
    /// Frame size limit must be `equal to 0` or `greater than 4096`.
    pub fn new(storage: Storage<'a, T>, frame_size_limit: u64) -> Result<Self, Error> {
        if frame_size_limit != 0 && frame_size_limit < 4096 {
            return Err(Error::FrameSizeLimitTooSmall);
        }

        Ok(Self {
            storage,
            frame_size_limit,
            is_initiator: false,
            last_timestamp_in: 0,
            last_timestamp_out: 0,
        })
    }

    /// Create a new [`Negentropy`] instance from **owned** storage.
    ///
    /// Frame size limit must be `equal to 0` or `greater than 4096`
    #[inline]
    pub fn owned(storage: T, frame_size_limit: u64) -> Result<Self, Error> {
        Self::new(Storage::Owned(storage), frame_size_limit)
    }

    /// Create a new [`Negentropy`] instance from **borrowed** storage.
    ///
    /// Frame size limit must be `equal to 0` or `greater than 4096`.
    #[inline]
    pub fn borrowed(storage: &'a T, frame_size_limit: u64) -> Result<Self, Error> {
        Self::new(Storage::Borrowed(storage), frame_size_limit)
    }

    /// Initiate reconciliation set
    pub fn initiate(&mut self) -> Result<Vec<u8>, Error> {
        if self.is_initiator {
            return Err(Error::AlreadyBuiltInitialMessage);
        }
        self.is_initiator = true;

        let bytes: Vec<u8> =
            self.split_range(0, self.storage.size()?, Bound::with_timestamp(MAX_U64))?;

        let mut output: Vec<u8> = Vec::with_capacity(1 + bytes.len());
        output.push(PROTOCOL_VERSION as u8);
        output.extend(bytes);

        Ok(output)
    }

    /// Check if this instance has been used to create an initial message
    #[inline]
    pub fn is_initiator(&self) -> bool {
        self.is_initiator
    }

    /// Set Initiator: for resuming initiation flow with a new instance
    #[inline]
    pub fn set_initiator(&mut self) {
        self.is_initiator = true;
    }

    /// Reconcile (server method)
    pub fn reconcile(&mut self, query: &[u8]) -> Result<Vec<u8>, Error> {
        if self.is_initiator {
            return Err(Error::Initiator);
        }

        self.reconcile_aux(query, &mut Vec::new(), &mut Vec::new())
    }

    /// Reconcile (client method)
    pub fn reconcile_with_ids(
        &mut self,
        query: &[u8],
        have_ids: &mut Vec<Id>,
        need_ids: &mut Vec<Id>,
    ) -> Result<Option<Vec<u8>>, Error> {
        if !self.is_initiator {
            return Err(Error::NonInitiator);
        }

        let output: Vec<u8> = self.reconcile_aux(query, have_ids, need_ids)?;
        if output.len() == 1 {
            return Ok(None);
        }

        Ok(Some(output))
    }

    fn reconcile_aux(
        &mut self,
        mut query: &[u8],
        have_ids: &mut Vec<Id>,
        need_ids: &mut Vec<Id>,
    ) -> Result<Vec<u8>, Error> {
        self.last_timestamp_in = 0;
        self.last_timestamp_out = 0;

        let mut full_output: Vec<u8> = Vec::with_capacity(1);
        full_output.push(PROTOCOL_VERSION as u8);

        let protocol_version: u64 = get_byte_array::<1>(&mut query)?
            .first()
            .copied()
            .map(|b| b as u64)
            .ok_or(Error::ProtocolVersionNotFound)?;

        if !(0x60..=0x6F).contains(&protocol_version) {
            return Err(Error::InvalidProtocolVersion);
        }

        if protocol_version != PROTOCOL_VERSION {
            if self.is_initiator {
                return Err(Error::UnsupportedProtocolVersion);
            } else {
                return Ok(full_output);
            }
        }

        let storage_size = self.storage.size()?;
        let mut prev_bound: Bound = Bound::new();
        let mut prev_index: usize = 0;
        let mut skip: bool = false;

        let mut o: Vec<u8> = Vec::new();

        while !query.is_empty() {
            o.clear();

            let curr_bound: Bound = self.decode_bound(&mut query)?;
            let mode: Mode = self.decode_mode(&mut query)?;

            let lower: usize = prev_index;
            let mut upper: usize =
                self.storage
                    .find_lower_bound(prev_index, storage_size, &curr_bound);

            match mode {
                Mode::Skip => {
                    skip = true;
                }
                Mode::Fingerprint => {
                    let their_fingerprint: [u8; FINGERPRINT_SIZE] = get_byte_array(&mut query)?;
                    let our_fingerprint: [u8; FINGERPRINT_SIZE] =
                        self.storage.fingerprint(lower, upper)?.to_bytes();

                    if their_fingerprint != our_fingerprint {
                        // do_skip
                        if skip {
                            skip = false;
                            self.encode_bound_to(&mut o, &prev_bound);
                            self.encode_mode_to(&mut o, Mode::Skip);
                        }

                        o.extend(self.split_range(lower, upper, curr_bound)?);
                    } else {
                        skip = true;
                    }
                }
                Mode::IdList => {
                    let num_ids: u64 = decode_var_int(&mut query)?;

                    if self.is_initiator {
                        // Initiator: classify which of their ids we have / lack.
                        let num_client: usize = upper - lower;
                        let wire_ids: &[u8] = get_bytes(&mut query, (num_ids as usize) * ID_SIZE)?;

                        if num_client == 0 {
                            // Our range is empty: all of their ids are needed
                            // (they cannot be ops we have). Bulk-append, no
                            // hashing, no probe.
                            append_wire_ids(need_ids, wire_ids, num_ids as usize);
                        } else if (num_client * 4) < (num_ids as usize) {
                            // Flip: our own range is tiny, their list is large.
                            // Build an L1-resident set of OUR ids and probe
                            // their ids against it — O(num_ids) hashes instead
                            // of O(num_client) inserts + a big table scan.
                            let mut our_elems = IdSet::with_capacity(num_client.min(32));
                            self.storage.iterate(lower, upper, &mut |item: Item, _| {
                                our_elems.insert_from(item.id.as_bytes());
                                Ok(true)
                            })?;

                            if our_elems.is_empty() {
                                append_wire_ids(need_ids, wire_ids, num_ids as usize);
                            } else {
                                for chunk in wire_ids.chunks_exact(ID_SIZE) {
                                    if !our_elems.remove_from(chunk) {
                                        need_ids.push(Id::from_slice(chunk)?);
                                    }
                                }
                                // Remaining our-ids were absent from their list:
                                // push in STORAGE order (iter_full order may
                                // differ between runs — golden requires stable
                                // have order).
                                if !our_elems.is_empty() {
                                    let mut idx = lower;
                                    while idx < upper {
                                        if let Some(Item { id, .. }) = self.storage.get_item(idx)? {
                                            if our_elems.remove_from(id.as_bytes()) {
                                                have_ids.push(id);
                                            }
                                        }
                                        idx += 1;
                                    }
                                }
                            }
                        } else {
                            let mut their_elems = IdSet::with_capacity(num_ids as usize);
                            for chunk in wire_ids.chunks_exact(ID_SIZE) {
                                their_elems.insert_from(chunk);
                            }
                            self.storage.iterate(lower, upper, &mut |item: Item, _| {
                                let k: Id = item.id;
                                if !their_elems.contains(k.as_bytes()) {
                                    have_ids.push(k);
                                } else {
                                    their_elems.remove(k.as_bytes());
                                }
                                Ok(true)
                            })?;

                            skip = true;
                            for k in their_elems.iter_full() {
                                need_ids.push(Id::from_byte_array(*k));
                            }
                        }
                        skip = true;
                    } else {
                        // Relay (non-initiator): the classify pass is dead work here
                        // (its only outputs, have_ids / need_ids, are initiator-only).
                        // Advance past their id list and respond with all our ids.
                        get_bytes(&mut query, (num_ids as usize) * ID_SIZE)?;

                        // do_skip
                        if skip {
                            skip = false;
                            self.encode_bound_to(&mut o, &prev_bound);
                            self.encode_mode_to(&mut o, Mode::Skip);
                        }

                        // With an unlimited frame size the per-item limit check never
                        // fires, so a single bulk id-copy is byte-identical to the
                        // closure walk and much faster (no dyn dispatch, no per-item
                        // extend, no per-item bounds check).
                        if self.frame_size_limit == 0 {
                            let n = upper.saturating_sub(lower);

                            // Flush any pending o (e.g. a do_skip header) in
                            // wire order BEFORE this entry (the o buffer is
                            // otherwise flushed at the bottom of the loop).
                            full_output.extend(&o);
                            o.clear();

                            // Grow full_output in place and emit the ids
                            // directly into it. This avoids both a per-entry
                            // allocation AND a second copy of the payload (the
                            // append into full_output), halving the write
                            // traffic for large IdList responses.
                            self.encode_bound_to(&mut full_output, &curr_bound);
                            self.encode_mode_to(&mut full_output, Mode::IdList);
                            encode_var_int_to(&mut full_output, n as u64);
                            let base = full_output.len();
                            full_output.resize(base + n * ID_SIZE, 0);
                            self.storage.emit_ids(lower, upper, &mut full_output[base..])?;
                        } else {
                            let mut response_ids: Vec<u8> = Vec::with_capacity(upper.saturating_sub(lower) * ID_SIZE);
                            let mut num_response_ids: usize = 0;
                            let mut end_bound = curr_bound;

                            self.storage
                                .iterate(lower, upper, &mut |item: Item, index| {
                                    if self.exceeded_frame_size_limit(
                                        full_output.len() + response_ids.len(),
                                    ) {
                                        end_bound = Bound::from_item(&item);
                                        upper = index; // shrink upper so that remaining range gets correct fingerprint
                                        return Ok(false);
                                    }

                                    response_ids.extend(item.id.iter());
                                    num_response_ids += 1;
                                    Ok(true)
                                })?;

                            self.encode_bound_to(&mut o, &end_bound);
                            self.encode_mode_to(&mut o, Mode::IdList);
                            o.extend(encode_var_int(num_response_ids as u64));
                            o.append(&mut response_ids);

                            full_output.extend(&o);
                            o.clear();
                        }
                    }
                }
            }

            if self.exceeded_frame_size_limit(full_output.len() + o.len()) {
                // frameSizeLimit exceeded: Stop range processing and return a fingerprint for the remaining range
                let remaining_fingerprint = self.storage.fingerprint(upper, storage_size)?;

                self.encode_bound_to(&mut full_output, &Bound::with_timestamp(MAX_U64));
                self.encode_mode_to(&mut full_output, Mode::Fingerprint);
                full_output.extend(remaining_fingerprint.iter());
                break;
            } else {
                full_output.extend(&o);
            }

            prev_index = upper;
            prev_bound = curr_bound;
        }

        Ok(full_output)
    }

    fn split_range(
        &mut self,
        lower: usize,
        upper: usize,
        upper_bound: Bound,
    ) -> Result<Vec<u8>, Error> {
        let num_elems: usize = upper - lower;
        let mut o: Vec<u8> = Vec::with_capacity(10 + 10 + num_elems);

        if num_elems < DOUBLE_BUCKETS {
            self.encode_bound_to(&mut o, &upper_bound);
            self.encode_mode_to(&mut o, Mode::IdList);

            o.extend(encode_var_int(num_elems as u64));
            self.storage.iterate(lower, upper, &mut |item: Item, _| {
                o.extend(item.id.iter());
                Ok(true)
            })?;
        } else {
            let items_per_bucket: usize = num_elems / BUCKETS;
            let buckets_with_extra: usize = num_elems % BUCKETS;
            let mut curr: usize = lower;

            for i in 0..BUCKETS {
                let bucket_size: usize =
                    items_per_bucket + (if i < buckets_with_extra { 1 } else { 0 });
                let our_fingerprint = self.storage.fingerprint(curr, curr + bucket_size)?;
                curr += bucket_size;

                let next_bound = if curr == upper {
                    upper_bound
                } else {
                    let mut prev_item: Item = Item::with_timestamp(0);
                    let mut curr_item: Item = Item::with_timestamp(0);

                    self.storage
                        .iterate(curr - 1, curr + 1, &mut |item: Item, index| {
                            if index == curr - 1 {
                                prev_item = item;
                            } else {
                                curr_item = item;
                            }

                            Ok(true)
                        })?;

                    self.get_minimal_bound(&prev_item, &curr_item)?
                };

                self.encode_bound_to(&mut o, &next_bound);
                self.encode_mode_to(&mut o, Mode::Fingerprint);
                o.extend(our_fingerprint.iter());
            }
        }

        Ok(o)
    }

    #[inline]
    fn exceeded_frame_size_limit(&self, n: usize) -> bool {
        self.frame_size_limit != 0 && n > (self.frame_size_limit as usize) - 200
    }

    // Decoding
    #[inline]
    fn decode_mode(&self, encoded: &mut &[u8]) -> Result<Mode, Error> {
        let mode = decode_var_int(encoded)?;
        Mode::try_from(mode)
    }

    fn decode_timestamp_in(&mut self, encoded: &mut &[u8]) -> Result<u64, Error> {
        let timestamp: u64 = decode_var_int(encoded)?;
        let mut timestamp = if timestamp == 0 {
            MAX_U64
        } else {
            timestamp - 1
        };
        timestamp = timestamp.saturating_add(self.last_timestamp_in);
        self.last_timestamp_in = timestamp;
        Ok(timestamp)
    }

    fn decode_bound(&mut self, encoded: &mut &[u8]) -> Result<Bound, Error> {
        let timestamp = self.decode_timestamp_in(encoded)?;
        let len: usize = decode_var_int(encoded)? as usize;
        let id: &[u8] = get_bytes(encoded, len)?;
        Bound::with_timestamp_and_id(timestamp, id)
    }

    // Encoding
    #[inline]
    fn encode_mode_to(&self, out: &mut Vec<u8>, mode: Mode) {
        encode_var_int_to(out, mode.as_u64());
    }

    #[inline]
    fn encode_timestamp_out_to(&mut self, out: &mut Vec<u8>, timestamp: u64) {
        if timestamp == MAX_U64 {
            self.last_timestamp_out = MAX_U64;
            encode_var_int_to(out, 0);
            return;
        }

        let temp: u64 = timestamp;
        let timestamp: u64 = timestamp.saturating_sub(self.last_timestamp_out);
        self.last_timestamp_out = temp;
        encode_var_int_to(out, timestamp.saturating_add(1));
    }

    fn encode_bound_to(&mut self, out: &mut Vec<u8>, bound: &Bound) {
        self.encode_timestamp_out_to(out, bound.item.timestamp);
        encode_var_int_to(out, bound.id_len as u64);
        out.extend_from_slice(&bound.item.id[..bound.id_len]);
    }

    fn get_minimal_bound(&self, prev: &Item, curr: &Item) -> Result<Bound, Error> {
        if curr.timestamp != prev.timestamp {
            Ok(Bound::with_timestamp(curr.timestamp))
        } else {
            let mut shared_prefix_bytes: usize = 0;
            let curr_key = curr.id;
            let prev_key = prev.id;

            for i in 0..ID_SIZE {
                if curr_key[i] != prev_key[i] {
                    break;
                }
                shared_prefix_bytes += 1;
            }
            Ok(Bound::with_timestamp_and_id(
                curr.timestamp,
                &curr_key[..shared_prefix_bytes + 1],
            )?)
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use self::storage::NegentropyStorageVector;
    use super::*;

    #[test]
    fn test_reconciliation_set() {
        // Client
        let mut storage_client = NegentropyStorageVector::new();
        storage_client
            .insert(
                0,
                Id::from_byte_array([
                    0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa,
                    0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa,
                    0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa,
                ]),
            )
            .unwrap();
        storage_client
            .insert(
                1,
                Id::from_byte_array([
                    0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb,
                    0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb,
                    0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb,
                ]),
            )
            .unwrap();
        storage_client.seal().unwrap();

        let mut client = Negentropy::new(Storage::Borrowed(&storage_client), 0).unwrap();
        let init_output = client.initiate().unwrap();

        // Relay
        let mut storage_relay = NegentropyStorageVector::new();
        storage_relay
            .insert(
                0,
                Id::from_byte_array([
                    0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa,
                    0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa,
                    0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa,
                ]),
            )
            .unwrap();
        storage_relay
            .insert(
                2,
                Id::from_byte_array([
                    0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc,
                    0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc,
                    0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc,
                ]),
            )
            .unwrap();
        storage_relay
            .insert(
                3,
                Id::from_byte_array([
                    0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
                    0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
                    0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
                ]),
            )
            .unwrap();
        storage_relay
            .insert(
                5,
                Id::from_byte_array([
                    0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22,
                    0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22,
                    0x22, 0x22, 0x22, 0x22, 0x22, 0x22,
                ]),
            )
            .unwrap();
        storage_relay
            .insert(
                10,
                Id::from_byte_array([
                    0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33,
                    0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33,
                    0x33, 0x33, 0x33, 0x33, 0x33, 0x33,
                ]),
            )
            .unwrap();
        storage_relay.seal().unwrap();
        let mut relay = Negentropy::new(Storage::Borrowed(&storage_relay), 0).unwrap();
        let reconcile_output = relay.reconcile(&init_output).unwrap();

        // Client
        let mut have_ids = Vec::new();
        let mut need_ids = Vec::new();
        let reconcile_output_with_ids = client
            .reconcile_with_ids(&reconcile_output, &mut have_ids, &mut need_ids)
            .unwrap();

        // Check reconcile with IDs output
        assert!(reconcile_output_with_ids.is_none());

        // Check have IDs
        assert!(have_ids.contains(&Id::from_byte_array([
            0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb,
            0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb,
            0xbb, 0xbb, 0xbb, 0xbb
        ])));

        // Check need IDs
        #[cfg(feature = "std")]
        need_ids.sort();
        assert_eq!(
            need_ids,
            vec![
                Id::from_byte_array([
                    0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
                    0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
                    0x11, 0x11, 0x11, 0x11, 0x11, 0x11
                ]),
                Id::from_byte_array([
                    0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22,
                    0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22,
                    0x22, 0x22, 0x22, 0x22, 0x22, 0x22
                ]),
                Id::from_byte_array([
                    0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33,
                    0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33,
                    0x33, 0x33, 0x33, 0x33, 0x33, 0x33
                ]),
                Id::from_byte_array([
                    0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc,
                    0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc,
                    0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc
                ]),
            ]
        )
    }
}

#[cfg(bench)]
mod benches {
    use test::{black_box, Bencher};

    use super::storage::NegentropyStorageVector;
    use super::Id;

    #[bench]
    pub fn insert(bh: &mut Bencher) {
        let mut storage_client = NegentropyStorageVector::new();
        bh.iter(|| {
            black_box(storage_client.insert(
                0,
                Id::from_byte_array([
                    0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa,
                    0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa,
                    0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa,
                ]),
            ))
            .unwrap();
        });
    }
}
