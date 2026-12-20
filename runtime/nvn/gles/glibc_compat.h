// Declarations for the glibc 2.35 compatibility helpers in glibc_compat.c.
#pragma once
#include <stddef.h>
size_t strlcpy(char *dst, const char *src, size_t size);
size_t strlcat(char *dst, const char *src, size_t size);