//! What the direct queue finds at its `Wait` for a staged send.
//!
//! With `VICTORY_SEND_STAGE_LOG=1` (off by default) each submission's wait
//! on the copy queue's fence notes whether the copy was already done, how
//! long passed between the stage copy list and the sync list going to their
//! queues, and whether the stage had to make a new card twin. The line
//! ([`line`]) follows the frame-rate line. With the switch off nothing is
//! read, timed or written.

use std::sync::Mutex;

/// The switch's value: on only for `1`.
pub(crate) fn parse(v: Option<&str>) -> bool {
    v == Some("1")
}

/// Whether the waits are logged (`VICTORY_SEND_STAGE_LOG=1`; off by
/// default), read once.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse(std::env::var("VICTORY_SEND_STAGE_LOG").ok().as_deref()))
}

/// The waits of a window.
#[derive(Default)]
pub(crate) struct Tally {
    waits: u32,
    late: u32,
    twins: u32,
    late_twins: u32,
    gaps_us: Vec<u64>,
}

impl Tally {
    const fn new() -> Tally {
        Tally { waits: 0, late: 0, twins: 0, late_twins: 0, gaps_us: Vec::new() }
    }

    /// A wait: the copy `done` or not when it was recorded, `gap_us` from
    /// the stage list's submit to the sync list's, and whether the stage
    /// made a new card twin.
    pub(crate) fn note(&mut self, done: bool, gap_us: u64, new_twin: bool) {
        self.waits += 1;
        self.late += u32::from(!done);
        self.twins += u32::from(new_twin);
        self.late_twins += u32::from(!done && new_twin);
        self.gaps_us.push(gap_us);
    }

    /// The log line, counts per frame over `frames`; none without waits.
    pub(crate) fn text(&self, frames: f64) -> Option<String> {
        if self.waits == 0 {
            return None;
        }
        let mut gaps = self.gaps_us.clone();
        gaps.sort_unstable();
        let at = |p: f64| {
            let rank = ((p * gaps.len() as f64).ceil() as usize).clamp(1, gaps.len());
            gaps[rank - 1] as f64 / 1000.0
        };
        let per = |n: u32| f64::from(n) / frames.max(1.0);
        Some(format!(
            "staged sends at their wait (VICTORY_SEND_STAGE_LOG=1) per frame: {:.1} waits, {:.1} with the copy not done; \
             stage to list submit p50 {:.2} p95 {:.2} max {:.2} ms; {:.1} new card twins, {:.1} of the late ones had one",
            per(self.waits),
            per(self.late),
            at(0.50),
            at(0.95),
            gaps[gaps.len() - 1] as f64 / 1000.0,
            per(self.twins),
            per(self.late_twins)
        ))
    }
}

static STATE: Mutex<Tally> = Mutex::new(Tally::new());

/// A wait of the window (see [`Tally::note`]).
pub(crate) fn note(done: bool, gap_us: u64, new_twin: bool) {
    STATE.lock().unwrap_or_else(|e| e.into_inner()).note(done, gap_us, new_twin);
}

/// Writes the line of the window over `frames` frames and starts anew.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let mut t = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(text) = t.text(frames) {
        tracing::info!("{text}");
    }
    *t = Tally::new();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_log_is_off_by_default() {
        assert!(!parse(None));
        assert!(parse(Some("1")));
    }

    #[test]
    fn late_waits_and_their_twins_are_counted() {
        let mut t = Tally::default();
        t.note(true, 100, false);
        t.note(false, 5_000, true);
        t.note(false, 200, false);
        let s = t.text(1.0).unwrap();
        assert!(s.contains("3.0 waits, 2.0 with the copy not done"));
        assert!(s.contains("1.0 new card twins, 1.0 of the late ones had one"));
        assert!(s.contains("max 5.00 ms"));
    }

    #[test]
    fn nothing_is_written_without_waits() {
        assert_eq!(Tally::default().text(1.0), None);
    }
}
