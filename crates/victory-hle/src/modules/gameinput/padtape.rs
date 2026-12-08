//! The title's pad readings written to a file, and played back from one, for
//! test runs nobody sits at (upstream 1082df39, recorded here at the other end).
//!
//! `VICTORY_INPUT_RECORD=<file>` writes what the title is given: every change
//! of a gamepad device's reading after the keyboard, the mouse and
//! `bindings.ini` have been turned into pad input (the stand-in pad with its
//! bound keys, the mouse buttons' triggers, the captured mouse's right stick,
//! the radial wheel), and every mouse motion the native mouse camera hook adds
//! to the title's look. `VICTORY_INPUT_REPLAY=<file>` gives the title those
//! readings and that motion at those times instead of the host's; the
//! keyboard device then holds no key down. Upstream recorded the host pads
//! before any of that, so a drive played with mouse and keyboard came back
//! as nothing.
//!
//! One line per change, numbers in hex (floats and the motion as their bits),
//! times in milliseconds since the first poll (a poll every 8 ms; the
//! motion when the camera takes it, once a frame):
//! - `ms slot -`: the device in `slot` is gone (slots 0 to 3 are the host
//!   pads, 4 the stand-in pad);
//! - `ms slot buttons lt rt lx ly rx ry`: its reading;
//! - `ms m dx dy`: mouse counts the native camera took.
//!
//! A line `wait` in a replayed file holds the readings (and gives no motion)
//! until the file `<file>.go` exists; the times after it count from that
//! moment.

use super::{PADS, PadState};
use std::io::Write;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

/// The gamepad devices the title can see: the host pads and the stand-in pad.
pub(super) const SLOTS: usize = PADS + 1;
pub(super) type Pads = [Option<PadState>; SLOTS];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Step {
    Wait,
    Pad { ms: u64, slot: usize, pad: Option<PadState> },
    Motion { ms: u64, dx: i32, dy: i32 },
}

fn step(text: &str) -> Option<Step> {
    let text = text.trim();
    if text == "wait" {
        return Some(Step::Wait);
    }
    let mut words = text.split_whitespace();
    let ms = u64::from_str_radix(words.next()?, 16).ok()?;
    let what = words.next()?;
    let rest: Vec<u32> = words.map_while(|w| u32::from_str_radix(w, 16).ok()).collect();
    if what == "m" {
        let &[dx, dy] = rest.as_slice() else { return None };
        return Some(Step::Motion { ms, dx: dx as i32, dy: dy as i32 });
    }
    let slot = usize::from_str_radix(what, 16).ok().filter(|&s| s < SLOTS)?;
    let pad = match rest.as_slice() {
        [] if text.ends_with('-') => None,
        &[buttons, lt, rt, lx, ly, rx, ry] => Some(PadState {
            buttons,
            left_trigger: f32::from_bits(lt),
            right_trigger: f32::from_bits(rt),
            left_x: f32::from_bits(lx),
            left_y: f32::from_bits(ly),
            right_x: f32::from_bits(rx),
            right_y: f32::from_bits(ry),
        }),
        _ => return None,
    };
    Some(Step::Pad { ms, slot, pad })
}

fn pad_line(ms: u64, slot: usize, pad: Option<PadState>) -> String {
    match pad {
        None => format!("{ms:x} {slot:x} -"),
        Some(p) => format!(
            "{ms:x} {slot:x} {:x} {:x} {:x} {:x} {:x} {:x} {:x}",
            p.buttons,
            p.left_trigger.to_bits(),
            p.right_trigger.to_bits(),
            p.left_x.to_bits(),
            p.left_y.to_bits(),
            p.right_x.to_bits(),
            p.right_y.to_bits(),
        ),
    }
}

/// Writes the readings that changed, and the motion.
pub(super) struct Record {
    out: Box<dyn Write + Send>,
    last: Option<Pads>,
}

impl Record {
    pub(super) fn new(out: Box<dyn Write + Send>) -> Self {
        Self { out, last: None }
    }

    pub(super) fn pads(&mut self, ms: u64, pads: &Pads) {
        for (slot, &pad) in pads.iter().enumerate() {
            if self.last.is_some_and(|last| last[slot] == pad) {
                continue;
            }
            let _ = writeln!(self.out, "{}", pad_line(ms, slot, pad));
        }
        self.last = Some(*pads);
    }

    pub(super) fn motion(&mut self, ms: u64, (dx, dy): (i32, i32)) {
        if (dx, dy) != (0, 0) {
            let _ = writeln!(self.out, "{ms:x} m {:x} {:x}", dx as u32, dy as u32);
        }
    }
}

/// Plays a file back: the readings by the poll, the motion by the camera, each
/// with a cursor of its own over the same steps.
pub(super) struct Replay {
    steps: Vec<Step>,
    /// The poll's cursor, the readings it has reached, and the `wait`s it passed.
    pad_at: usize,
    now: Pads,
    waits: usize,
    /// The milliseconds the times count from: the last `wait`'s go.
    from: u64,
    /// The camera's cursor, and the `wait`s it passed.
    motion_at: usize,
    motion_waits: usize,
    /// Whether the poll may go past a `wait` (the go file, or a test).
    go: Box<dyn FnMut() -> bool + Send>,
    asked: Option<u64>,
}

impl Replay {
    pub(super) fn new(text: &str, go: Box<dyn FnMut() -> bool + Send>) -> Self {
        Self {
            steps: text.lines().filter_map(step).collect(),
            pad_at: 0,
            now: [None; SLOTS],
            waits: 0,
            from: 0,
            motion_at: 0,
            motion_waits: 0,
            go,
            asked: None,
        }
    }

    pub(super) fn steps(&self) -> usize {
        self.steps.len()
    }

    /// The readings at `ms`.
    pub(super) fn pads(&mut self, ms: u64) -> Pads {
        while let Some(&step) = self.steps.get(self.pad_at) {
            match step {
                Step::Wait => {
                    // The go file is looked for four times a second at most.
                    if self.asked.is_some_and(|asked| ms < asked + 250) {
                        break;
                    }
                    self.asked = Some(ms);
                    if !(self.go)() {
                        break;
                    }
                    self.waits += 1;
                    self.from = ms;
                }
                Step::Pad { ms: at, slot, pad } => {
                    if at > ms.saturating_sub(self.from) {
                        break;
                    }
                    self.now[slot] = pad;
                }
                Step::Motion { .. } => {}
            }
            self.pad_at += 1;
        }
        self.now
    }

    /// The motion due by `ms`: never past a `wait` the poll has not passed.
    pub(super) fn motion(&mut self, ms: u64) -> (i32, i32) {
        let (mut dx, mut dy) = (0i32, 0i32);
        while let Some(&step) = self.steps.get(self.motion_at) {
            match step {
                Step::Wait => {
                    if self.motion_waits >= self.waits {
                        break;
                    }
                    self.motion_waits += 1;
                }
                Step::Motion { ms: at, dx: x, dy: y } => {
                    // A step of a part the poll has left is due at once.
                    if self.motion_waits == self.waits && at > ms.saturating_sub(self.from) {
                        break;
                    }
                    dx = dx.saturating_add(x);
                    dy = dy.saturating_add(y);
                }
                Step::Pad { .. } => {}
            }
            self.motion_at += 1;
        }
        (dx, dy)
    }
}

enum Tape {
    Record(Record),
    Replay(Replay),
}

fn tape() -> Option<MutexGuard<'static, Tape>> {
    static TAPE: OnceLock<Option<Mutex<Tape>>> = OnceLock::new();
    TAPE.get_or_init(|| {
        if let Some(path) = std::env::var_os("VICTORY_INPUT_REPLAY").filter(|v| !v.is_empty()) {
            let text = match std::fs::read_to_string(&path) {
                Ok(text) => text,
                Err(e) => {
                    println!("input          VICTORY_INPUT_REPLAY does not read ({e}): the host's input");
                    return None;
                }
            };
            let mut go = path.clone();
            go.push(".go");
            let go = std::path::PathBuf::from(go);
            let replay = Replay::new(&text, Box::new(move || go.exists()));
            println!("input          replayed from a file: {} steps", replay.steps());
            return Some(Mutex::new(Tape::Replay(replay)));
        }
        let path = std::env::var_os("VICTORY_INPUT_RECORD").filter(|v| !v.is_empty())?;
        match std::fs::File::create(&path) {
            Ok(file) => {
                println!("input          recorded to a file: what the title is given");
                Some(Mutex::new(Tape::Record(Record::new(Box::new(file)))))
            }
            Err(e) => {
                println!("input          VICTORY_INPUT_RECORD cannot be written ({e}): not recorded");
                None
            }
        }
    })
    .as_ref()
    .map(|tape| tape.lock().unwrap_or_else(PoisonError::into_inner))
}

/// The tape's clock: milliseconds of the hub's clock (`super::now`).
fn ms() -> u64 {
    super::now() / 1000
}

/// Records the readings the title is about to be given, or replaces them with the
/// replayed ones. `true` while replaying: the keyboard then holds no key down.
pub(super) fn pads(pads: &mut Pads) -> bool {
    let Some(mut tape) = tape() else {
        return false;
    };
    match &mut *tape {
        Tape::Record(record) => {
            record.pads(ms(), pads);
            false
        }
        Tape::Replay(replay) => {
            *pads = replay.pads(ms());
            true
        }
    }
}

/// The native camera's motion: `taken` (the host's) recorded, or the replayed
/// motion in its place. `None` when no tape is set.
pub(super) fn motion(taken: impl FnOnce() -> (i32, i32)) -> Option<(i32, i32)> {
    let mut tape = tape()?;
    match &mut *tape {
        Tape::Record(record) => {
            let delta = taken();
            record.motion(ms(), delta);
            Some(delta)
        }
        Tape::Replay(replay) => {
            let _ = taken();
            Some(replay.motion(ms()))
        }
    }
}

/// Whether a file is being replayed: the camera then takes motion with no captured mouse.
pub(super) fn replaying() -> bool {
    tape().is_some_and(|tape| matches!(&*tape, Tape::Replay(_)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// A buffer the recorder writes and the test reads back.
    #[derive(Clone, Default)]
    struct Shared(Arc<Mutex<Vec<u8>>>);

    impl Write for Shared {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn pad(buttons: u32, rt: f32, lx: f32, rx: f32) -> PadState {
        PadState { buttons, right_trigger: rt, left_x: lx, right_x: rx, left_y: -0.25, ..Default::default() }
    }

    #[test]
    fn a_recorded_drive_replays_the_same_readings_and_motion() {
        // The stand-in pad as mouse and keyboard make it (slot 4), a host pad coming
        // and going (slot 0), and the camera's motion, at poll and frame times.
        let mut polls: Vec<(u64, Pads)> = Vec::new();
        let mut at = [None; SLOTS];
        for ms in (0..400).step_by(8) {
            at[PADS] = Some(pad(
                if ms % 64 < 32 { 0x10 } else { 0 },
                (ms % 100) as f32 / 100.0,
                if ms > 200 { -1.0 } else { 1.0 },
                f32::from_bits(0x3e99_999a) * (ms as f32 / 400.0),
            ));
            at[0] = (100..=180).contains(&ms).then(|| pad(0x1000, 0.0, 0.5, 0.0));
            polls.push((ms, at));
        }
        let motion: Vec<(u64, (i32, i32))> =
            (5..400).step_by(16).map(|ms| (ms, (ms as i32 - 200, -(ms as i32 % 7)))).collect();

        let file = Shared::default();
        let mut record = Record::new(Box::new(file.clone()));
        let mut moves = motion.iter().peekable();
        for (ms, pads) in &polls {
            while let Some(&&(at, delta)) = moves.peek() {
                if at > *ms {
                    break;
                }
                record.motion(at, delta);
                moves.next();
            }
            record.pads(*ms, pads);
        }
        let text = String::from_utf8(file.0.lock().unwrap().clone()).unwrap();
        // Only changes are written: fewer lines than readings.
        assert!(text.lines().count() < polls.len() * SLOTS + motion.len());

        let mut replay = Replay::new(&text, Box::new(|| true));
        let mut total = (0, 0);
        for (ms, pads) in &polls {
            assert_eq!(replay.pads(*ms), *pads, "at {ms} ms");
            let (dx, dy) = replay.motion(*ms);
            total = (total.0 + dx, total.1 + dy);
            let due = motion.iter().filter(|(at, _)| at <= ms).fold((0, 0), |a, (_, d)| (a.0 + d.0, a.1 + d.1));
            assert_eq!(total, due, "motion by {ms} ms");
        }
    }

    #[test]
    fn a_wait_holds_the_readings_and_the_motion_until_go() {
        let text = "0 4 1 0 0 0 0 0 0\nwait\n10 4 2 0 0 0 0 0 0\n10 m 5 fffffffd\n";
        let go = Arc::new(AtomicBool::new(false));
        let gone = go.clone();
        let mut replay = Replay::new(text, Box::new(move || gone.load(Ordering::Relaxed)));
        assert_eq!(replay.pads(0).map(|p| p.map(|p| p.buttons))[PADS], Some(1));
        assert_eq!(replay.motion(5_000), (0, 0));
        assert_eq!(replay.pads(5_000)[PADS].map(|p| p.buttons), Some(1));
        go.store(true, Ordering::Relaxed);
        // Asked again a quarter second after the last look; the times count from then.
        assert_eq!(replay.pads(5_300)[PADS].map(|p| p.buttons), Some(1));
        assert_eq!(replay.motion(5_305), (0, 0));
        assert_eq!(replay.pads(5_315)[PADS].map(|p| p.buttons), Some(1));
        assert_eq!(replay.pads(5_316)[PADS].map(|p| p.buttons), Some(2));
        assert_eq!(replay.motion(5_316), (5, -3));
        assert_eq!(replay.motion(5_400), (0, 0));
    }

    #[test]
    fn lines_parse_back() {
        assert_eq!(step("1f 2 -"), Some(Step::Pad { ms: 0x1f, slot: 2, pad: None }));
        assert_eq!(step("1f 9 -"), None, "no such slot");
        assert_eq!(step("a m ffffffff 3"), Some(Step::Motion { ms: 10, dx: -1, dy: 3 }));
        assert_eq!(step(" wait "), Some(Step::Wait));
        assert_eq!(step("1 4 1 2"), None);
        let p = pad(0x5, 0.5, -1.0, 0.25);
        assert_eq!(step(&pad_line(7, 4, Some(p))), Some(Step::Pad { ms: 7, slot: 4, pad: Some(p) }));
    }
}
