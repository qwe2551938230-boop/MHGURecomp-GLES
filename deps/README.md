# Build dependencies for the GLES backend

This fork does **not** ship game files, game code, or the target device's system libraries. To build the runtime
you need an aarch64 Linux sysroot (glibc 2.35 for Allwinner H700 / ROCKNIX) providing:

- **SDL3** headers (`SDL3/SDL.h`) and shared library (`libSDL3.so`)
- **EGL / OpenGL ES 3** headers and libraries (`libEGL.so`, `libGLESv2.so`)
- **FFmpeg** headers (`libavcodec/`, `libavformat/`, `libavutil/`) and shared libraries
  (`libavcodec.so`, `libavformat.so`, `libavutil.so`)
- **zstd** (`zstd.h`, `libzstd.so`) and **zlib** (`zlib.h`, `libz.so`)

Expected layout (defaults used by `tools/build_gles.sh`):

```
deps/
  include/
    SDL3/SDL.h
    libavcodec/avcodec.h
    libavformat/avformat.h
    libavutil/avutil.h
    zstd.h
    zlib.h
    ...
  lib/
    libSDL3.so   libEGL.so   libGLESv2.so
    libavformat.so   libavcodec.so   libavutil.so
    libzstd.so   libz.so
```

You can copy headers from the upstream dependency sources (SDL3, FFmpeg, zstd, zlib) and the `.so` files from your
own H700 device's `/usr/lib/` (keep the SONAME symlinks where applicable), or point `GLES_INCLUDE_DIR` /
`GLES_LIB_DIR` at an existing sysroot. Everything in `deps/` is ignored by git; do not commit proprietary vendor
libraries or game assets.