# VIctory-NVIDIA

A compatibility layer that runs the Xbox Series build v1.0.2.1 of a title
natively on Windows, from **your own dump of your own copy**, tuned for NVIDIA
GeForce RTX cards. It is written in Rust. The title's x86-64 image runs in
process. Its Xbox system API is implemented on the host, its D3D12.X command
streams are translated to host Direct3D 12, and its GFX10 shaders are
translated to DXIL.

> **This repository contains no game files, code or assets.** You need your
> own legally obtained copy of the title. This project is not affiliated with
> or endorsed by the title's developer or publisher, nor by NVIDIA or AMD. See
> [docs/asset-policy.md](docs/asset-policy.md).

## Where this tree comes from

- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and its
  contributors: the loader, the runtime services, the Direct3D 12 back end and
  the shader recompiler.
- **[foxhound](https://github.com/readmet3xt-lab/foxhound)** by
  readmet3xt-lab, the base of this tree. It brought the Series X profile at
  2560x1440, DLSS Super Resolution and Frame Generation through NVIDIA
  Streamline, and an estimate of indirect light and reflections.
- **VIctory-NVIDIA** by trustno1-coder, the fork this tree was cloned from. It
  added the F1 menu, the F3 stats panel, frame generation from 2x to 6x
  switched while playing, FSR 3 frame generation for cards without DLSS frame
  generation, and the built-in launcher. It also carried the pull requests sent
  to it. GitHub later disabled that repository and its forks.
- **This fork**: the work described below, measured on one PC.

## Where it stands

All numbers come from one PC: Windows 11, a recent desktop CPU, 32 GB of RAM and
an **NVIDIA GeForce RTX 30-series card**. The setup is the title's Xbox Series build
v1.0.2.1 and DLSS Quality. Frame rates are the layer's own count of rendered
frames, before frame generation, in the open world.

The console profile sets the picture size. The Series S profile renders a
1280x720 scene, which DLSS Quality brings to a 1920x1080 output. Only the
Series X profile gives a native 2560x1440 output, from a scene of about
1707x960. The 1440 size in F1 (SERIES X PICTURE) applies to the Series X
profile only.

| | |
|---|---|
| Series S (1080p output), world, no ray tracing (4-minute bench, no frame generation) | 27.5-28.6 fps, low 5% 26-27.5 |
| Series X (native 1440p), same build, save and bench | 25.3 fps, low 5% 24.3 |
| Series S, world, hardware ray tracing on | 23-27 fps, 25-26.7 in the latest runs |
| A 3-hour play session (Series S, no ray tracing, frame generation 3x) | 24.2 fps rendered on average, low 5% 20.2 |
| In-game phone | readable, with and without ray tracing |

**The goal has not been reached yet.** The goal is a native 1440p output,
never below 30 rendered frames a second, with DLSS and frame generation up to
3x. Native 1440p is the Series X profile, at 25.3 fps: about 6 ms a frame short
of 30. In the Series X profile the title draws about 14% more, and our thread
prepares and copies 3-4 ms more, than in the Series S profile. Two stages are
full at the same time:

- **The card** spends about 29 ms a frame in the title's own command lists.
  It is serialised rather than busy: in a GPU trace the front end waits for
  idle 37.6% of the frame and the SMs issue 10.4% of the time. Our own lists
  take about 2.9 ms.
- **The submitting thread** works 31-35 ms a frame, mostly to find out what the
  title wrote. That work is the guards, the write watch, the compares and the
  copies, all at the granularity of 64 KiB blocks.

Frame generation on this card: RTX 30-series cards have no DLSS frame
generation of their own. Here it runs at 3x through the third-party
[MFG Unlocker](https://github.com/dashdogy/MFG-Unlocker) mod. That mod is off
by default (F1, MFG UNLOCKER), is not part of this program and is downloaded
from its author's release only when you turn it on. FSR 3 frame generation (2x)
is the built-in way on RTX 20 and 30 cards; it has not been measured in this
fork.

## What this fork adds

The numbers are from benches on the PC above. A change was kept only when it
measured better than the ±1.5 fps noise, or when it fixed a fault.

**The submitting thread**

- Submission N+1 is prepared while N is sent (`VICTORY_PREP_AHEAD=2`): its
  preparation went from 17-22 to 12 ms.
- The thread's preparation is shortened per submission (lane cuts). Refreshes
  already in front stay done across the submission's own copies (front keep).
  Host lists that recorded nothing stay off the queue. Buffers are kept per
  thread, and slot pointers are read without the lock.
- The guards' notes are cut into 256 shards of 16 MiB regions, each behind its
  own lock: world without ray tracing went from 26.6 to 28.3 fps.
- mimalloc is the allocator, and the retire queue is in shards.
- The write-watch journal is kept in pieces of 512 pages. The checks per frame
  went from 4.45 to about 2.2 ms, and they no longer grow through a session.
- A fill that reads constants a placed copy writes in the same list reads the
  copy's source (`VICTORY_FORWARD_PLACED=1`). Waits in flight went from 8.1 to
  3.4 ms.

**The card**

- The launcher switches the card-awake spinner off: +27% on Series S and +19%
  on Series X at the opening.
- Shader stores mark the 64 KiB pieces they write, and the compares on the card
  hash only those (`VICTORY_CMP_BOUNDS=1`, +1.2 fps).
- Our sends go over a copy queue (`VICTORY_SEND_STAGE=1`): the lists that wait
  for them went from 1.2 to 0.28 ms.
- Late textures catch up (`VICTORY_TEXTURE_CATCHUP=1`).

**Hardware ray tracing** (`VICTORY_HW_RT=1`, or HARDWARE RAY TRACING in F1;
off by default)

- Ported from upstream VIctory (PR #3706). The title's `XboxBvhBuilder` calls
  build DXR 1.1 structures, and the translator lifts the title's traversal
  loops to `RayQuery`.
- Static samplers are pinned so that the driver's library keeps the ray-tracing
  pipelines: 1,995 were compiled at every start before, 1 now.
- Structures are refit every 4 frames. Static inputs are hashed and rebuilt
  when they change. Decodes wait for title memory to settle, and they read
  through copies. Decoded index buffers live in an arena of 16 MiB chunks.

**Fixes**

- A device removal fixed: "host command list did not close" (`0x80070057`).
  Copies into BC textures were repeated into placed twins of another format
  family.
- The in-game phone's screen is readable by day (`VICTORY_SMEM_SCALE`).
- A hang in ray tracing's decode settling fixed: a lock was held across title
  memory reads.

**Input** (ports from upstream VIctory)

- Mouse and keyboard with `bindings.ini` and F1 KEY BINDINGS.
- The native mouse camera.
- Keyboard and mouse steering of vehicles.
- Prompts that follow the controls.
- What the title is given can be recorded to a file and replayed, for
  unattended runs.

**The launcher**

- `victory.exe` with no arguments starts the game with the tested set of
  switches, plus the ray-tracing set when ray tracing is on.
- It reads `victory-settings.txt` beside itself first, and finds the game
  through `VICTORY_MENU_GAME` in that file.

**Measuring** (all off by default)

- Meters:
  - card meter by kind of list, and GPU times by pipeline;
  - guards, write watch, checks and copies per class of title memory
    (`VICTORY_CLASS_METER`);
  - D3D12 objects made per frame (`VICTORY_MADE_METER`);
  - frame-time histogram (`VICTORY_FRAME_HIST`);
  - compare counters.
- Marker ranges for GPU traces (`VICTORY_MARKERS`).
- A stack profiler in the release build.

## Running it

1. Get `VIctory-NVIDIA.exe` from a release, or build `victory.exe` yourself
   (below).
2. Put it, with `victory-settings.txt`, next to `game_scarlett_master.exe` in
   **your own dump** of the title's Xbox Series build v1.0.2.1. Or put them
   anywhere, with the line
   `VICTORY_MENU_GAME=D:\path\to\game_scarlett_master.exe` in the settings file.
3. Double-click it. Windows may say the publisher is unknown, because the file
   is not signed: "More info", then "Run anyway".

On the first start:

- It asks once whether to download NVIDIA's DLSS and frame generation files
  (about 70 MB) from NVIDIA's own GitHub. They are NVIDIA's and not part of
  this program. Say no and the game runs with its own upscaling and no frame
  generation.
- On a card without DLSS frame generation it asks the same for AMD's FSR 3
  DLLs (about 30 MB, from AMD's FidelityFX SDK).
- On Windows 10, which stops at shader model 6.5, it asks the same for
  Microsoft's D3D12 Agility runtime.
- **The first start of each new version restarts by itself once.** It plays
  about 20 seconds while the driver compiles pipelines, then starts the game
  again.

The recommended settings are in
[release/victory-settings.txt](release/victory-settings.txt): the Series S
profile (1920x1080 output, the faster one), DLSS Quality, frame generation 3x,
ray tracing off. CONSOLE: SERIES X in F1 gives the native 1440p picture, about
3 fps slower.

In the game:

- **F1** opens the settings menu: DLSS, frame generation, hardware ray tracing,
  frame rate cap, console profile, picture size and more. It saves into
  `victory-settings.txt`, and SAVE AND RESTART NOW applies the change.
- **F3** shows the stats panel.

Settings, saves, caches and logs are kept under `%LOCALAPPDATA%\victory`;
`VICTORY_HOME` moves them elsewhere. When reporting a problem, attach the
newest `victory-nvidia-*.log` from `%LOCALAPPDATA%\victory\logs`.

You need:

- Windows 10 or 11 (x64);
- a CPU with AVX2;
- 32 GB of RAM;
- an SSD;
- an NVIDIA GeForce RTX card with a recent driver (DLSS frame generation needs
  an RTX 40 or later, and more than 2x needs an RTX 50).

## Building it

Install [Rust](https://rustup.rs) (the toolchain is pinned in
`rust-toolchain.toml`) and the Visual Studio Build Tools with "Desktop
development with C++", then:

```powershell
cargo build --release --locked -p victory    # target\release\victory.exe
cargo test --workspace --locked
```

Nothing of NVIDIA's or AMD's is needed to build. Their files are loaded at run
time.

## GitHub workflows

- **CI** (`.github/workflows/ci.yml`), on pull requests and pushes to `main`:
  clippy on the release and diagnostics builds, then the tests, on
  `windows-latest`.
- **Release** (`.github/workflows/release.yml`), on a `v*` tag or started by
  hand. It builds `victory.exe` on GitHub's Windows runner and publishes:
  - `VIctory-NVIDIA.exe`;
  - the recommended `victory-settings.txt`;
  - a zip of both;
  - the exe's SHA-256.

## Credits

- [VIctory](https://github.com/Marvisak/VIctory) by Marvisak and its
  contributors.
- [foxhound](https://github.com/readmet3xt-lab/foxhound) by readmet3xt-lab.
- VIctory-NVIDIA by trustno1-coder, with the people who sent it pull requests:
  fxceless, codec-d (cool_fox), avatarmanz, DexNom, Belobug and others.
- Upstream VIctory's hardware ray tracing (PR #3706, from Leslie-d-a's HWRT).
- NVIDIA Streamline and DLSS, AMD FidelityFX, Microsoft's D3D12 Agility SDK
  and the MFG Unlocker mod belong to their owners. They are loaded at run time
  and are not in this repository.

## License

GPL-3.0-or-later, as VIctory and foxhound. See [LICENSE](LICENSE). The one file
that is not covered is named in [docs/asset-policy.md](docs/asset-policy.md).
