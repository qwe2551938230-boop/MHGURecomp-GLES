# MHGURecomp OpenGL ES backend (experimental, H700 / Linux)

This fork adds an **OpenGL ES 3.1/3.2 backend** to [MHGURecomp](https://github.com/morerokk/MHGURecomp) so Monster
Hunter Generations Ultimate can run on low-end Linux handhelds that have no usable Vulkan driver — initially the
Allwinner **H700** (4× Cortex-A53, Mali-G31 MP2, 640×400 display, 1 GB RAM class, ROCKNIX Linux).

> **Status: experimental / work in progress.** It boots, reaches the title/menu and the village (including free
> movement) on H700, but this is not yet a full-game compatible build. Expect missing effects and untested quests.
>
> **No game files are included.** You must own Monster Hunter Generations Ultimate 1.4.0 and generate the game code
> library from your own dump. This repository contains only runtime source code.

![H700 village, original-quality defaults](images/h700-village-original-quality.png)

*Village on H700 at 640×400 with the original-quality defaults restored (anti-aliasing, shadows, lighting and UI).*

## What this fork changes

- **`runtime/nvn/gles/gles.c`** (new, ~360 KB): executes the recorded NVN command lists with OpenGL ES calls instead
  of Vulkan. It keeps the same shader contract as the Vulkan backend: `maxwell/translate.c` emits Vulkan-style GLSL,
  and the GLES backend adapts it to GLSL ES, stripping unsupported syntax/extensions, binding attributes/outputs by
  name, and compensating for row-order/Y-flip differences between Vulkan and GLES framebuffers.
- **`runtime/nvn/gles/mhgu_fs_defaults.h`**: opt-in/embedded shader variants used by the diagnostic experiments.
- **`runtime/nvn/gles/glibc_compat.c` / `.h`**: `strlcpy`/`strlcat`/`arc4random` fallbacks for glibc 2.35.
- **`runtime/cpu.h`**: uses a 64 GB `GUEST_BASE` (same as Android) on Linux as well. The game code library must be
  generated with the same `GUEST_BASE`; see [Building and running](#building-and-running).
- **`runtime/gamelib.c`**: optional `MHGU_GAMELIB_ID` environment override, so a pre-built `mhgugame.so` with a
  different build ID can be loaded during cross-build experiments.
- Small backend guards in `overlay.h`, `bottom_hud.h`, `main.c`, `ui.c`, `translate.c` and platform files.
- **`tools/build_gles.sh`**: self-contained Zig cross-build script (aarch64 Linux, glibc 2.35).

The repository is based on upstream tag **`0.22.4`**. The Vulkan backend is left in place, but the GLES path is the
only one developed/validated here.

## H700 performance snapshot

Measured on H700, 640×400, ROCKNIX Linux, with `MHGU_GPUL=3` (per-pass timing, village menu steady state):

| Metric | Original-quality defaults |
|---|---:|
| Frame time / HUD rate | 149–166 ms (**~6 FPS**, HUD 173.5 ms) |
| GPU Scene | 57.7–58.3 ms |
| GPU Post (original FXAA) | 40.1–40.2 ms |
| GPU Shadow | 7.2–7.4 ms |
| GPU Mask | 5.9–6.1 ms |
| GPU Depth | ~0.1 ms |
| CPU exec | 63–68 ms (`glDraw` 26.6, pass 10.0, idx 6.8, tex 5.5, ubo 4.7, attr 4.3) |
| Draws / frame | 513–532 |
| Present/swap wait | ~72–76 ms |

The default configuration prioritises **original visual quality**: anti-aliasing, shadows, bloom/small render
targets and original ground/flower shaders are enabled. The following optimisations are enabled by default because
they preserve appearance (or are semantically equivalent):

- `colorfast` — replaces the post-process colour matrix/gamma shader (FS `7a029000`) with straight matrix/mix/gamma
  code; gamma == 1 skips `pow`.
- `overlayfast` — semantically equivalent overlay passthrough + Tint (FS `7af34100`).
- `tex_partial` — uploads only the non-zero top rows of the four `1024×64` RGBA32F skin-palette textures after the
  first full upload (about 1 MB/frame → ~0.03 MB/frame on the village test).
- `tex_rename` / `tex_nohash`, State Cache, Mesh Cache, VBO ring, static index cache.

A previous "performance first" configuration reached **~17–18 FPS (55–60 ms)** by skipping small render passes,
using single-tap FXAA, skipping shadows/depth passes and simplifying ground/flower shaders. That is **not** the
default because the visual downgrade was rejected; it remains available through opt-in switches (see below).

### Where the remaining time goes

1. **GPU Scene (~58 ms)** — 3D scene fill/overdraw/texture sampling on Mali-G31. This is the main hardware limit.
2. **GPU Post (~40 ms)** — the original FXAA shader, translated through the generic Maxwell→GLSL path into a very
   heavy GLSL ES shader. A cleaner shader translator / dedicated FXAA path would give the largest single win without
   changing the look.
3. **CPU exec (~66 ms)** — ~500 draw submissions/frame through GLES plus pass/FBO setup, index/attribute uploads
   and texture palette uploads. `glDraw` alone is ~26 ms.

Other observations from the experiments (details in the commit history / diagnostics in `gles.c`):

- `MHGU_SKIP_FSH=7aa34300` skips a mask-pass fragment shader (about 3 draws/frame) and saves ~2.4–2.6 ms of mask GPU
  time with a visually close village-menu screenshot. It is **opt-in only** and has not been validated in free
  movement or combat.
- Skipping `7a8a9900` makes shadows black; skipping `7b805e00`/`7b8a8600` makes mask GPU time worse; skipping
  ground/world shaders or using simplified variants either breaks the image or gives no clean gain. Do not treat
  pass skipping as free performance without visual and depth-correctness checks.
- `MHGU_VS_TRIM` (removing unused vertex shader varyings) compiled 29+ variants with no GPU gain and slightly more
  CPU/startup work — opt-in only.
- `MHGU_GPUL=4` (per-draw timing) distorts results badly; use `MHGU_GPUL=3` for pass/class timings.

## Known limitations / good places to help

- **Not implemented (logged once/skipped):** compute dispatches, indirect draws, storage images, draw-texture,
  NVN events.
- **Not supported yet:** MSAA, FSR, HDR, the Forge ImGui overlay, and other features that assume the Vulkan backend.
- **Testing scope:** main menu, village menu and village free movement were checked visually; full quests/combat,
  long sessions, suspend/resume, memory pressure and other GPUs are not yet validated.
- **No Android support in this fork.** Android users should use the upstream MHGURecomp Android build (Vulkan).
  This backend targets Linux GLES (e.g. H700, potentially RK3588 with Mesa/Panthor, but that is untested).
- **Potential work items:**
  - Replace the generic FXAA translation with a clean GLSL ES FXAA that keeps the original look and cuts the
    40 ms post cost.
  - Reduce CPU draw submission overhead (batching/state sorting/retained passes) — ~500 draws/frame is the other
    wall.
  - Optimise the scene ground/world/flower shaders without dropping visible features (keep visual regression checks).
  - Port the GLES backend to other Mali/Panfrost devices and add a proper renderer test harness (image diff +
    frame time) for the three scenes (village menu, free movement, combat).
  - Rebase onto newer upstream releases (`0.22.4` is the base here).

## Environment switches

All switches are read from the environment, or from the options file named by `MHGU_OPTS` (default
`/storage/mhgup/opts.txt`, one `key value` per line, polled once per present).

**Diagnostics / profiling**

| Variable | Meaning |
|---|---|
| `MHGU_GPUL=3` | Enable GPU timer queries and print per-pass class totals (`scene`, `ground`, `mask`, `post`, `depth`, `shadow`). Use `3` for measurements; `4` is per-draw and distorts results. |
| `MHGU_PROF=1` | Print CPU frame timing/exec breakdown (`perf`, `perf2`, `perf3`). |
| `MHGU_GLES_DIAG=1` | Log GL errors and diagnostic checks. |
| `MHGU_DUMP_GLSL=1` / `MHGU_GFX_DUMP` / `MHGU_MASK_DUMP` | Dump translated shaders / render targets for inspection. |
| `MHGU_TRACE=1` | Trace draw/command state for a few frames. |

**Runtime configuration**

| Variable | Meaning |
|---|---|
| `MHGU_DATA_DIR=/path/to/data` | Directory containing `exefs/` and `romfs/`. |
| `MHGU_GAMELIB_ID=<id>` | Accept a `mhgugame.so` whose build ID differs from this runtime's computed ID. |
| `MHGU_SCENE_RT_SCALE=1.0` | Scene render-target scale (keep `1.0` for original 640×400 quality). |
| `MHGU_STATE_CACHE=4` | GL state cache level (default 4). |
| `MHGU_MESHCACHE=2` | Mesh cache level (default 2). |
| `MHGU_VBORING=1`, `MHGU_RANGE=1` | Vertex ring buffer / range upload paths used by the H700 launcher. |

**Visual/quality switches (defaults are original look)**

| Variable | Default | Meaning |
|---|---|---|
| `MHGU_COLORFAST=1` | on | Equivalent linear colour matrix/gamma post shader. Set `0` to use the translated original. |
| `MHGU_OVERLAY_FAST=1` | on | Equivalent overlay passthrough + Tint. |
| `MHGU_TEX_PARTIAL=1` | on | Partial palette texture uploads. Set `0` to upload full textures. |
| `MHGU_TEX_RENAME=1`, `MHGU_TEX_NOHASH=1` | on | Texture key shortcuts. |
| `MHGU_SKIP_SHADOW=1`, `MHGU_SKIP_DEPTH640=1`, `MHGU_SKIP_SMALL=1` | off | Skip shadows/depth/small RT passes (visual downgrade — opt-in). |
| `MHGU_SHADOW_ALT=1` | off | Alternate shadow update path (visual downgrade). |
| `MHGU_FASTFXAA=1` | off | Single-tap FXAA (visual downgrade — opt-in). |
| `MHGU_FLOWER_VARIANT=n`, `MHGU_GROUND_VARIANT=n` | off | Experimental shader variants. |
| `MHGU_SKIP_FSH=<hex>`, `MHGU_SKIP_FSH2=<hex>`, `MHGU_SKIP_PID=<n>`, `MHGU_SKIP_RT=<hex>` | off | Diagnostic per-shader/pass skips. |
| `MHGU_VS_TRIM=1` | off | Strip unused vertex-shader varyings (no gain observed). |
| `MHGU_OPTS=/path/opts.txt` | `/storage/mhgup/opts.txt` | Runtime option file; keys include `skip_shadow`, `skip_small`, `skip_fsh`, `trace`, `reset`, etc. |

> For visual acceptance, run with the default environment (do **not** set the downgrade switches) and compare
> screenshots against the upstream Vulkan rendering. The H700 baseline screenshot above was captured with defaults.

## Building and running

### 1. Prerequisites

- A legally obtained **Monster Hunter Generations Ultimate 1.4.0** dump (`exefs/` + `romfs/`), same as upstream.
- Zig 0.13.x for cross-compiling (`ZIG=/path/to/zig`), targeting `aarch64-linux-gnu.2.35`.
- aarch64 target headers + linker libraries for SDL3, EGL/GLESv2, FFmpeg (avcodec/avformat/avutil), zstd and zlib.
  Put them under `deps/include` and `deps/lib` (or set `GLES_INCLUDE_DIR` / `GLES_LIB_DIR`). See
  [`deps/README.md`](../deps/README.md). **Do not commit vendor libraries or game assets.**
- The game code library `mhgugame.so` generated from your own dump with the upstream Makefile flow
  (`make gen GAME=/path/to/game`, then build the Linux/aarch64 game library with `make`). Because this fork changes
  `runtime/cpu.h`'s `GUEST_BASE` to 64 GB, the library must be generated from **this fork's** sources so the base
  matches. If you load a library built elsewhere, set `MHGU_GAMELIB_ID` to its ID (the runtime prints the expected
  ID at startup).

### 2. Build the runtime

```bash
ZIG=/path/to/zig bash tools/build_gles.sh
# output: build-gles/mhgurecomp_gles
```

The build script compiles all runtime sources with `-DMHGU_GLES_BACKEND` and links against the libraries in
`deps/lib`. It is intentionally separate from the upstream Makefile because the upstream Linux build still pulls in
the Vulkan shader compiler/toolchain; feel free to wire this into a Makefile target in a follow-up.

### 3. Deploy on H700 (ROCKNIX / Wayland)

Example directory on the device:

```
/storage/mhgup/
  mhgurecomp_gles          # built runtime
  mhgugame.so              # game code library built from your dump
  data/exefs/...           # your game files
  data/romfs/...
```

An example launcher is provided at [`tools/run_h700_example.sh`](../tools/run_h700_example.sh). Edit the paths and
replace `MHGU_GAMELIB_ID` with the ID printed by your build (or omit it if IDs match):

```sh
export XDG_RUNTIME_DIR=/var/run/0-runtime-dir
export WAYLAND_DISPLAY=wayland-1
export MHGU_DATA_DIR=/storage/mhgup/data
export MHGU_GAMELIB_ID=<your-gamelib-id>
export MHGU_VBORING=1
export MHGU_RANGE=1
export MHGU_SCENE_RT_SCALE=1.0
export MHGU_STATE_CACHE=4
export MHGU_MESHCACHE=2
cd /storage/mhgup
taskset -c 0-2 ./mhgurecomp_gles
```

`taskset -c 0-2` is what the test launcher used to keep the process off one core; on ROCKNIX/Sway you may also need
to fullscreen the window (`swaymsg '[app_id="mhgurecomp_gles"] fullscreen enable'`). A swap file was enabled on the
1 GB test device to avoid OOM during loading.

### 4. Reproduce the performance profile

```sh
MHGU_PROF=1 MHGU_GPUL=3 ./mhgurecomp_gles
```

Wait until the village menu is steady, then inspect `log.txt` for `gpul cls`, `perf:`, `perf2:` and `perf3:` lines.
Use `MHGU_GPUL=3` (not `4`). For screenshots on ROCKNIX/Wayland, use `grim` with `XDG_RUNTIME_DIR` and
`WAYLAND_DISPLAY` set.

## Credits and license

- Upstream: [morerokk/MHGURecomp](https://github.com/morerokk/MHGURecomp) (MIT). This fork keeps the upstream
  `LICENSE` and `THIRD_PARTY_NOTICES`.
- GLES backend and H700 optimizations: contributors to this fork.
- Monster Hunter Generations Ultimate is © Capcom. This project ships no game code, assets, or keys; bring your own
  legally dumped game files.
- This is an unofficial community project, not affiliated with Capcom, Nintendo, or the upstream author.

Issues/PRs with profiler data (`MHGU_GPUL=3` + `MHGU_PROF=1` logs), screenshots and GPU/driver details are welcome.