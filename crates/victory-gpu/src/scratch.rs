//! Buffers kept per thread for the submitting thread's hot paths
//! (`VICTORY_SUBMIT_REUSE=1`, [`crate::switch::submit_reuse`]): a call takes
//! the thread's buffer, fills it, and gives it back emptied when done, so the
//! next call finds the room already there.
//!
//! A buffer is taken out of its slot, not borrowed: a call that runs again
//! inside itself on the same thread (a helper's work taken while waiting)
//! finds the slot empty and starts a new buffer, and nothing panics. What a
//! buffer held is dropped when it is given back, as the `Vec` collected per
//! call was dropped at the end of the call: nothing is kept alive longer.

use std::cell::Cell;
use std::thread::LocalKey;

/// Bigger buffers than this (bytes) are not kept: a rare huge call does not
/// hold its memory for the thread's life.
const MOST_KEPT: usize = 16 << 20;

/// The slot a thread keeps a buffer in.
pub(crate) type Slot<T> = LocalKey<Cell<Vec<T>>>;

/// A buffer of `slot`'s, empty, given back to it when dropped.
pub(crate) struct Scratch<T: 'static> {
    slot: &'static Slot<T>,
    vec: Vec<T>,
}

impl<T: 'static> Scratch<T> {
    /// The thread's buffer from `slot` (a new one if it is in use or none
    /// was kept), empty.
    pub(crate) fn take(slot: &'static Slot<T>) -> Scratch<T> {
        let mut vec = slot.try_with(Cell::take).unwrap_or_default();
        vec.clear();
        Scratch { slot, vec }
    }
}

impl<T: 'static> std::ops::Deref for Scratch<T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Vec<T> {
        &self.vec
    }
}

impl<T: 'static> std::ops::DerefMut for Scratch<T> {
    fn deref_mut(&mut self) -> &mut Vec<T> {
        &mut self.vec
    }
}

impl<T: 'static> Drop for Scratch<T> {
    fn drop(&mut self) {
        let mut vec = std::mem::take(&mut self.vec);
        // What it held goes now, as a collected `Vec` went at the end of the
        // call.
        vec.clear();
        if vec.capacity().saturating_mul(size_of::<T>().max(1)) > MOST_KEPT {
            return;
        }
        // (While the thread ends its slots may be gone: then it is dropped.)
        let _ = self.slot.try_with(|s| {
            // A buffer given back by a call inside this one may be there:
            // the bigger stays.
            let there = s.take();
            s.set(if there.capacity() > vec.capacity() { there } else { vec });
        });
    }
}

/// Declares thread-local slots for [`Scratch`] buffers:
/// `scratch_slots! { static NAME: Type; ... }` makes each `NAME` a
/// `LocalKey<Cell<Vec<Type>>>`.
#[macro_export]
#[doc(hidden)]
macro_rules! scratch_slots {
    ($($(#[$m:meta])* static $name:ident: $t:ty;)+) => {
        thread_local! {
            $($(#[$m])* static $name: std::cell::Cell<Vec<$t>> = const { std::cell::Cell::new(Vec::new()) };)+
        }
    };
}

#[cfg(test)]
mod tests {
    use super::Scratch;
    use std::sync::Arc;

    crate::scratch_slots! {
        static NUMBERS: u32;
        static HELD: Arc<u32>;
    }

    #[test]
    fn the_room_is_kept_and_the_buffer_comes_empty() {
        {
            let mut a = Scratch::take(&NUMBERS);
            a.extend(0..1000);
        }
        let b = Scratch::take(&NUMBERS);
        assert!(b.is_empty());
        assert!(b.capacity() >= 1000);
    }

    #[test]
    fn a_call_inside_another_gets_a_buffer_of_its_own() {
        let mut outer = Scratch::take(&NUMBERS);
        outer.push(1);
        {
            let mut inner = Scratch::take(&NUMBERS);
            assert!(inner.is_empty());
            inner.push(2);
        }
        assert_eq!(&outer[..], [1]);
    }

    #[test]
    fn what_it_held_is_dropped_when_given_back() {
        let one = Arc::new(7u32);
        {
            let mut held = Scratch::take(&HELD);
            held.push(one.clone());
            assert_eq!(Arc::strong_count(&one), 2);
        }
        assert_eq!(Arc::strong_count(&one), 1);
    }
}
