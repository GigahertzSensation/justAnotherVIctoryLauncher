//! The spread of the frame times, in every run that asks for it.
//!
//! The frame-rate line is a mean over five seconds; a stall of four to seven
//! milliseconds in some frames, or what a meter costs, shows in the
//! percentiles and not in that mean. With `VICTORY_FRAME_HIST=1` (off by
//! default, as every new thing is) each presented frame's time since the
//! one before goes into a histogram, and the percentiles are written
//! ([`line`]) where the frame-rate figures are taken: every second, over the
//! very frames the meter counted for that second (the full frame-rate line
//! itself is only logged every fifth of those seconds, with that second's
//! figures). Nothing is recorded or written with the switch off.

use std::sync::Mutex;
use std::time::Instant;

/// Buckets of the histogram, each [`BUCKET_US`] wide; the last one takes
/// every frame of 99.75 ms and longer.
const BUCKETS: usize = 400;
/// Microseconds in a bucket.
const BUCKET_US: u64 = 250;

/// The switch's value: on only for `1`.
pub(crate) fn parse(v: Option<&str>) -> bool {
    v == Some("1")
}

/// Whether frame times are kept (`VICTORY_FRAME_HIST=1`; off by default),
/// read once.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse(std::env::var("VICTORY_FRAME_HIST").ok().as_deref()))
}

/// Frame times in buckets of 250 microseconds, and the longest one exactly.
pub(crate) struct Hist {
    counts: [u32; BUCKETS],
    frames: u32,
    max_us: u64,
}

impl Hist {
    pub(crate) fn new() -> Hist {
        Hist { counts: [0; BUCKETS], frames: 0, max_us: 0 }
    }

    /// A frame of `us` microseconds.
    pub(crate) fn note(&mut self, us: u64) {
        let bucket = ((us / BUCKET_US) as usize).min(BUCKETS - 1);
        self.counts[bucket] += 1;
        self.frames += 1;
        self.max_us = self.max_us.max(us);
    }

    /// The time in milliseconds under which `p` of the frames fell: the
    /// upper edge of the bucket of the sample of rank `ceil(p * n)`.
    pub(crate) fn percentile(&self, p: f64) -> f64 {
        let rank = ((p * f64::from(self.frames)).ceil() as u32).clamp(1, self.frames.max(1));
        let mut seen = 0;
        for (i, &n) in self.counts.iter().enumerate() {
            seen += n;
            if seen >= rank {
                return (i as u64 + 1) as f64 * BUCKET_US as f64 / 1000.0;
            }
        }
        BUCKETS as f64 * BUCKET_US as f64 / 1000.0
    }

    /// The longest frame, in milliseconds.
    pub(crate) fn max_ms(&self) -> f64 {
        self.max_us as f64 / 1000.0
    }

    /// Frames of `ms` milliseconds or longer (to the bucket: frames from
    /// `ms` on; the last bucket cannot tell 100 ms from more).
    pub(crate) fn over(&self, ms: u32) -> u32 {
        let first = (u64::from(ms) * 1000 / BUCKET_US) as usize;
        self.counts.iter().skip(first.min(BUCKETS - 1)).sum()
    }

    /// The log line of the frames noted, or none if there were none.
    pub(crate) fn text(&self) -> Option<String> {
        if self.frames == 0 {
            return None;
        }
        Some(format!(
            "frame times (VICTORY_FRAME_HIST=1): {} frames, p50 {:.2} p95 {:.2} p99 {:.2} max {:.2} ms; over 20 ms {}, \
             over 25 ms {}, over 33 ms {}, over 50 ms {}",
            self.frames,
            self.percentile(0.50),
            self.percentile(0.95),
            self.percentile(0.99),
            self.max_ms(),
            self.over(20),
            self.over(25),
            self.over(33),
            self.over(50)
        ))
    }
}

/// The histogram since the last line, and when the frame before was
/// presented (none only before the first frame of the run).
static STATE: Mutex<Option<(Hist, Option<Instant>)>> = Mutex::new(None);

/// A frame was presented: its time since the one before goes in.
pub(crate) fn frame() {
    if !on() {
        return;
    }
    let now = Instant::now();
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let (hist, last) = state.get_or_insert_with(|| (Hist::new(), None));
    if let Some(before) = last.replace(now) {
        hist.note(now.duration_since(before).as_micros() as u64);
    }
}

/// Writes the line of the frames since the last one and starts anew. The
/// reference frame is kept, so a window holds one time for each frame
/// presented in it.
pub(crate) fn line() {
    if !on() {
        return;
    }
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((hist, _)) = state.as_mut() {
        if let Some(text) = hist.text() {
            tracing::info!("{text}");
        }
        *hist = Hist::new();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_one_only() {
        assert!(parse(Some("1")));
        assert!(!parse(None));
        assert!(!parse(Some("0")));
    }

    #[test]
    fn percentiles_come_from_the_buckets() {
        let mut h = Hist::new();
        for _ in 0..98 {
            h.note(20_000);
        }
        h.note(30_000);
        h.note(45_000);
        assert_eq!(h.percentile(0.50), 20.25);
        assert_eq!(h.percentile(0.99), 30.25);
        assert_eq!(h.max_ms(), 45.0);
        assert_eq!(h.over(25), 2);
        assert_eq!(h.over(33), 1);
    }

    #[test]
    fn a_long_frame_lands_in_the_last_bucket() {
        let mut h = Hist::new();
        h.note(500_000);
        assert_eq!(h.percentile(1.0), 100.0);
        assert_eq!(h.max_ms(), 500.0);
    }

    #[test]
    fn an_empty_window_writes_nothing() {
        assert_eq!(Hist::new().text(), None);
    }
}
