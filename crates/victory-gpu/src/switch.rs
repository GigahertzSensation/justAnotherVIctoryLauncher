//! The `VICTORY_*` on/off switches (`VICTORY_D3D12_DEBUG=1` and its siblings).

use std::ffi::OsStr;

/// Whether a switch's value turns it on: it is set, and is not `0`.
///
/// A switch used to be on whenever its variable existed, so `VICTORY_D3D12_WARP=0` (typed to switch it off, or left
/// over from comparing two runs) still selected the software adapter. Any other value keeps the old meaning.
fn value_is_on(value: Option<&OsStr>) -> bool {
    value.is_some_and(|v| v != "0")
}

/// Whether the environment variable `name` switches something on.
pub(crate) fn on(name: &str) -> bool {
    value_is_on(std::env::var_os(name).as_deref())
}

/// `VICTORY_LANE_CUTS=1` (off by default): cuts of the submitting thread's
/// time per submission, together because each alone is lost in the noise
/// of a run. The title waits for our fences behind the serial preparation
/// of a frame's ~20 submissions. With it: an empty refresh around ranges
/// shaders write is known from the journal gap by gap
/// (`Shadow::nothing_new`); what keeps a submission's steps from being
/// prepared is found once, not for each of the cut, the steps on the card
/// and the wait (`host::card_steps`); the write-watch askings of a
/// submission are grouped by reservation (`watch::ask_ahead`); the
/// submitting thread spins briefly before it sleeps on its helpers
/// (`shadow::wide`); and `VICTORY_FRONT_KEEP=1` is on too. What reaches the
/// card and title memory is the same.
#[cfg(windows)]
pub(crate) fn lane_cuts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LANE_CUTS").is_some_and(|v| v == "1"))
}

/// `VICTORY_SUBMIT_REUSE=1` (off by default): the submitting thread's hot
/// paths (`Shadow::merge_under_writes`, `Shadow::stale_under_writes`, the
/// write-watch askings, `shadow::wide_each`, `card_steps::plan` and
/// `take_steps`, `send::take`, the declared writes, `join_ranges`) fill
/// buffers kept per thread ([`crate::scratch`]) or sized up front instead of
/// collecting new ones at every call: the profile of that thread had a tenth
/// of its samples in the allocator. The answers are the same,
/// in the same order.
#[cfg(windows)]
pub(crate) fn submit_reuse() -> bool {
    crate::asked_for!("VICTORY_SUBMIT_REUSE")
}

/// `VICTORY_CARD_STEPS_MORE=1` (off by default): a submission's steps done on
/// the card in front of its lists (`VICTORY_CARD_STEPS`, `host::card_steps`)
/// may be up to 65,536 (not 12,288) and read up to 32 MB (not 4 MB) into our
/// buffer between; that buffer is made as large as a submission needs and
/// kept for the next one that needs as much.
///
/// Why: in the deck save's heavy camera view (~11,900 draws, 47 ms frames)
/// about one host round a frame (eight joined parts, `VICTORY_JOIN_PARTS=8`)
/// holds more fills of constants than that: every one reads the title's
/// 174 MB heap, which flights declare written as a whole (a root view has no
/// size), so every one is asked. The plan refused the lot ("too many steps
/// depend on it", diag runs rc-all-save-s and rc-stack-save), the submitting
/// thread waited for every flight (13.6 ms a frame) and the card ran dry
/// behind it (8.6 ms). The caps only bound our own work and memory: which
/// steps are taken, in which order and on which level is the same plan, so
/// what reaches the card and title memory is what it is for a submission
/// under the old caps, and what the wait would have given.
#[cfg(windows)]
pub(crate) fn card_steps_more() -> bool {
    crate::asked_for!("VICTORY_CARD_STEPS_MORE")
}

/// A switch that is on unless its variable is `0`, read once; with
/// `VICTORY_AB` naming it (diagnostics builds, `crate::ab`), on and off while
/// the title runs.
#[cfg(windows)]
#[macro_export]
#[doc(hidden)]
macro_rules! toggled {
    ($name:literal) => {{
        #[cfg(feature = "diagnostics")]
        {
            static BIT: std::sync::OnceLock<Result<bool, u32>> = std::sync::OnceLock::new();
            match BIT.get_or_init(|| match $crate::ab::bit($name) {
                Some(bit) => Err(bit),
                None => Ok(std::env::var_os($name).is_none_or(|v| v != "0")),
            }) {
                Ok(on) => *on,
                Err(bit) => $crate::ab::on(*bit),
            }
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| std::env::var_os($name).is_none_or(|v| v != "0"))
        }
    }};
}

/// A switch that is off unless its variable is `1`, read once; with
/// `VICTORY_AB` naming it (diagnostics builds), on and off while the title
/// runs.
#[cfg(windows)]
#[macro_export]
#[doc(hidden)]
macro_rules! asked_for {
    ($name:literal) => {{
        static ASKED: std::sync::OnceLock<Result<bool, u32>> = std::sync::OnceLock::new();
        let asked = ASKED.get_or_init(|| {
            #[cfg(feature = "diagnostics")]
            if let Some(bit) = $crate::ab::bit($name) {
                return Err(bit);
            }
            Ok(std::env::var_os($name).is_some_and(|v| v == "1"))
        });
        match *asked {
            Ok(on) => on,
            #[cfg(feature = "diagnostics")]
            Err(bit) => $crate::ab::on(bit),
            #[cfg(not(feature = "diagnostics"))]
            Err(_) => false,
        }
    }};
}

/// `VICTORY_SKIP_EMPTY=1` (off by default): a host list that recorded no
/// command is not given to `ExecuteCommandLists` (`crate::host::skip`). The
/// card ran some 200 such lists a frame (GPU trace: 324 lists a
/// frame on our queue, 194 under half a microsecond, each with a gap of some
/// 4 us behind it). The list is still closed, landed, reset and used again
/// as before; its prelude, its bottom-of-pipe writes, the fence signal behind
/// its submission and the order of the other lists stay as they were. An
/// `ExecuteCommandLists` call left with no list is not made. Read once; with
/// `VICTORY_AB` naming it (diagnostics builds), on and off while the title
/// runs.
#[cfg(windows)]
pub(crate) fn skip_empty() -> bool {
    crate::asked_for!("VICTORY_SKIP_EMPTY")
}

#[cfg(test)]
mod tests {
    use super::value_is_on;
    use std::ffi::OsStr;

    #[test]
    fn unset_is_off() {
        assert!(!value_is_on(None));
    }

    #[test]
    fn zero_is_off() {
        assert!(!value_is_on(Some(OsStr::new("0"))));
    }

    #[test]
    fn one_is_on() {
        assert!(value_is_on(Some(OsStr::new("1"))));
    }

    #[test]
    fn other_values_keep_their_old_meaning() {
        // Documented as `=1`; anything else that was on before stays on: only `0` is new.
        for value in ["", "true", "yes", "2", "00", " 0", "0 "] {
            assert!(value_is_on(Some(OsStr::new(value))), "{value:?}");
        }
    }
}
