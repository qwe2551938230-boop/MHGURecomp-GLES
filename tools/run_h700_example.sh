#!/bin/sh
# Example H700 (ROCKNIX/Wayland) launcher for the experimental GLES backend.
# Edit the paths and set MHGU_GAMELIB_ID to the ID printed by your build / game library.
set -eu

cd /storage/mhgup

export XDG_RUNTIME_DIR=/var/run/0-runtime-dir
export WAYLAND_DISPLAY=wayland-1
export MHGU_DATA_DIR=/storage/mhgup/data
# export MHGU_GAMELIB_ID=xxxxxxxxxxxxxxxx   # only needed if your mhgugame.so has a different build ID
export MHGU_VBORING=1
export MHGU_RANGE=1
export MHGU_SCENE_RT_SCALE=1.0
export MHGU_STATE_CACHE=4
export MHGU_MESHCACHE=2

# Optional option file polled once per present:
# export MHGU_OPTS=/storage/mhgup/opts.txt

# Keep the process off one CPU core on the 4×A53 H700 (as in the test setup).
exec taskset -c 0-2 ./mhgurecomp_gles