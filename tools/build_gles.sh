#!/usr/bin/env bash
# Cross-compile the experimental OpenGL ES backend of MHGURecomp (aarch64 Linux / glibc 2.35, e.g. Allwinner H700).
#
# This builds ONLY the runtime executable (`mhgurecomp_gles`). It does NOT contain any game code or game data:
# generate the game code library (`mhgugame.so`) from your own Monster Hunter Generations Ultimate 1.4.0 dump with
# the upstream Makefile (`make gen GAME=/path/to/game`), then point MHGU_GAMELIB_ID at that library's ID if the IDs
# differ (see docs/GLES_BACKEND.md).
#
# Requirements:
#   * Zig 0.13.x (set ZIG=/path/to/zig, or put `zig` on PATH)
#   * aarch64 sysroot headers and linker libraries for: SDL3, EGL, GLESv2, FFmpeg (avcodec/avformat/avutil), zstd, zlib.
#     Put them under deps/include and deps/lib (see deps/README.md), or override GLES_INCLUDE_DIR / GLES_LIB_DIR.
#     The device libraries are NOT redistributed here.
#
# Usage:
#   ZIG=/path/to/zig bash tools/build_gles.sh
#   ZIG=/path/to/zig GLES_INCLUDE_DIR=/opt/sysroot/usr/include GLES_LIB_DIR=/opt/sysroot/usr/lib bash tools/build_gles.sh
#
# Environment:
#   ZIG                 Zig executable (default: zig)
#   TARGET              Zig target triple (default: aarch64-linux-gnu.2.35)
#   DEPS                dependency root (default: <repo>/deps)
#   GLES_INCLUDE_DIR    headers root (default: $DEPS/include)
#   GLES_LIB_DIR        linker libraries (default: $DEPS/lib)
#   BUILD_DIR           build output (default: <repo>/build-gles)
#   OUT                 output binary (default: $BUILD_DIR/mhgurecomp_gles)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

ZIG=${ZIG:-zig}
TARGET=${TARGET:-aarch64-linux-gnu.2.35}
DEPS=${DEPS:-$ROOT/deps}
INC=${GLES_INCLUDE_DIR:-$DEPS/include}
LIB=${GLES_LIB_DIR:-$DEPS/lib}
BUILD_DIR=${BUILD_DIR:-$ROOT/build-gles}
OBJ=${OBJ:-$BUILD_DIR/obj}
OUT=${OUT:-$BUILD_DIR/mhgurecomp_gles}

command -v "$ZIG" >/dev/null 2>&1 || { echo "error: Zig not found ('$ZIG'). Set ZIG=/path/to/zig." >&2; exit 1; }
for h in SDL3/SDL.h libavcodec/avcodec.h libavformat/avformat.h libavutil/avutil.h zstd.h zlib.h; do
    [ -f "$INC/$h" ] || { echo "error: missing header $INC/$h (see deps/README.md)" >&2; exit 1; }
done
for l in libSDL3.so libEGL.so libGLESv2.so libavformat.so libavcodec.so libavutil.so libzstd.so libz.so; do
    [ -e "$LIB/$l" ] || { echo "error: missing linker stub/library $LIB/$l (copy the target's .so files, see deps/README.md)" >&2; exit 1; }
done

mkdir -p "$OBJ" "$(dirname "$OUT")"

# GAMELIB_ID: same inputs as upstream Makefile's GAMELIB_ID (a library built with another ID can be accepted by
# setting MHGU_GAMELIB_ID=<its id>; this fork has no game code of its own).
GAMELIB_ID=$(cat tools/gen.py tools/lifter.py tools/neon.py tools/nso.py tools/gamelib_entry.c \
    runtime/hle/hle_symbols.txt runtime/cpu.h runtime/vfp.h runtime/neon_rt.h runtime/gamelib.h 2>/dev/null | tr -d '\r' | \
    { cat; echo '-O2 -fno-strict-aliasing -ffp-contract=off -fno-math-errno -Wno-return-type -Wno-unused-label -Wno-parentheses-equality -Wno-unused-value -fvisibility=hidden -Iruntime -fPIC'; } | sha256sum | cut -c1-16)
echo "GAMELIB_ID = $GAMELIB_ID"
cat > "$BUILD_DIR/gles_id.h" <<EOF
#define GAMELIB_ID "$GAMELIB_ID"
#define MHGU_VERSION "gles-wip"
EOF

CFLAGS=(-O2 -g -fno-strict-aliasing -w -fPIC -DMHGU_GLES_BACKEND -DMHGU_DUAL_SCREEN
    -include "$BUILD_DIR/gles_id.h" -include "$ROOT/runtime/nvn/gles/glibc_compat.h"
    -I"$INC" -Iruntime -Iruntime/net/ryusrv/shim -Iruntime/net/ryusrv
    -Ithird_party/cimgui -Ithird_party/cimgui/imgui -Ithird_party/enet/include)

C_SRCS=(runtime/nvn/gles/glibc_compat.c runtime/*.c runtime/hle/*.c runtime/services/*.c runtime/net/*.c
    runtime/nvn/objects.c runtime/nvn/cmdbuf.c runtime/nvn/nvn_args.c runtime/nvn/tegra.c
    runtime/nvn/formats.c runtime/nvn/astc.c runtime/nvn/bcn.c
    runtime/nvn/maxwell/translate.c runtime/nvn/gles/gles.c
    runtime/platform/linux.c runtime/platform/linux_sdl.c
    runtime/forge_imgui.c)
CXX_SRCS=(runtime/overlay.cpp runtime/settings_panel.cpp runtime/binding_view.cpp
    third_party/cimgui/cimgui.cpp third_party/cimgui/imgui/imgui.cpp third_party/cimgui/imgui/imgui_draw.cpp
    third_party/cimgui/imgui/imgui_tables.cpp third_party/cimgui/imgui/imgui_widgets.cpp
    third_party/cimgui/imgui/imgui_demo.cpp runtime/net/ryusrv/*.cpp)
ENET_SRCS=(third_party/enet/callbacks.c third_party/enet/compress.c third_party/enet/host.c third_party/enet/list.c
    third_party/enet/packet.c third_party/enet/peer.c third_party/enet/protocol.c third_party/enet/unix.c)

objname() { echo "$OBJ/$(echo "$1" | sed 's/\.[^.]*$//; s/\//-/g').o"; }

echo "compiling C sources..."
for f in "${C_SRCS[@]}" "${ENET_SRCS[@]}"; do
    o=$(objname "$f")
    [ -f "$o" ] && [ "$o" -nt "$f" ] && continue
    echo "  CC $f"
    "$ZIG" cc -target "$TARGET" "${CFLAGS[@]}" -c "$f" -o "$o"
done

echo "compiling C++ sources..."
for f in "${CXX_SRCS[@]}"; do
    o=$(objname "$f")
    [ -f "$o" ] && [ "$o" -nt "$f" ] && continue
    echo "  CXX $f"
    "$ZIG" c++ -target "$TARGET" -std=c++20 -fno-char8_t "${CFLAGS[@]}" -DMHGU_NULL_BACKEND -DCIMGUI_NO_EXPORT -c "$f" -o "$o"
done

o="$OBJ/updater-sha256.o"
if [ ! -f "$o" ] || [ updater/sha256.c -nt "$o" ]; then
    echo "  CC updater/sha256.c"
    "$ZIG" cc -target "$TARGET" "${CFLAGS[@]}" -c updater/sha256.c -o "$o"
fi

echo "linking..."
# shellcheck disable=SC2046
"$ZIG" c++ -target "$TARGET" -std=c++17 -o "$OUT" $(find "$OBJ" -name '*.o' | sort) \
    -L"$LIB" -lSDL3 -lEGL -lGLESv2 -lavformat -lavcodec -lavutil -lzstd -lz \
    -lpthread -ldl -lm -rdynamic
echo "built: $OUT"
ls -la "$OUT"