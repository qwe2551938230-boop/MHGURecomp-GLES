// GLES 3.2 backend: executes the same recorded NVN command lists as vulkan/exec.c, with OpenGL ES calls instead.
// Same shader contract (maxwell/translate.c emits Vulkan GLSL; this file adapts it to GLSL ES 3.2 and compiles it
// with the driver's own compiler - no shaderc, no SPIR-V). Guest memory is read directly (ES client pointers) for
// vertex / index data; uniform ranges go through one ring buffer per frame.
//
// Conventions: the game's window origin is top-left (as on the Switch). Vulkan matches it with a flip in the shader
// (ShaderKey.flip_y: gl_Position.y = -gl_Position.y) and a negative-height viewport. GL's framebuffer rows run the
// other way and GLES has no negative-height viewport, so this backend flips the clip-space Y in the shader
// (flip_y = 1 in the ShaderKey) and keeps the game's viewport / scissor / clear Y as-is (GL window row = texture row =
// the guest's Y). Every pass then lands its fragments on exactly the rows Vulkan's framebuffer would hold, which is
// what sampling a rendered RT with the game's UVs expects. (A previous version instead kept flip_y = 0 and mapped
// viewports with y_gl = pass_h - y - h: that mirrors every RT's rows against Vulkan's, so every render-to-texture
// sampled afterwards - the 3D scene - came out upside down while directly drawn 2D stayed right.)
// (The winding order flips with the clip-space Y mirror: glFrontFace takes ccw != flip_y, as vulkan/exec.c does.)
//
// Not implemented (logged once, skipped): compute dispatches, indirect draws, storage images, draw texture, events.
// Phase 1: main menu and quests without MSAA / FSR / HDR / the Forge overlay.
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <sys/stat.h>
#include <stdlib.h>
#include <string.h>

#include "../nvn.h"  // (hle.h -> rt.h: LOG, G2H, ST32/64, plat_now_ns, g_present_count; tegra.h)
#include "../../config.h"
#include "../bcn.h"
#include "../maxwell/shader.h"
#include "mhgu_fs_defaults.h"

// ------------------------------------------------------------------ GL (GLES 3.2) - declared by hand, no headers needed
typedef void GLvoid;
typedef unsigned int GLenum, GLuint, GLbitfield;
typedef int GLint, GLsizei;
typedef unsigned char GLboolean, GLubyte;
typedef char GLchar;
typedef float GLfloat, GLclampf;
typedef signed char GLbyte;
typedef short GLshort;
typedef unsigned short GLushort;
typedef int GLintptr, GLsizeiptr, GLsync;
typedef unsigned int GLDEBUGPROC;
#define GL_FALSE 0
#define GL_TRUE 1
#define GL_TEXTURE_2D 0x0DE1
#define GL_TEXTURE_3D 0x806F
#define GL_TEXTURE_CUBE_MAP 0x8513
#define GL_TEXTURE_2D_ARRAY 0x8C1A
#define GL_TEXTURE_CUBE_MAP_ARRAY 0x900F
#define GL_TEXTURE_CUBE_MAP_POSITIVE_X 0x8515
#define GL_TEXTURE_WRAP_S 0x2802
#define GL_TEXTURE_WRAP_T 0x2803
#define GL_TEXTURE_WRAP_R 0x8072
#define GL_TEXTURE_MIN_FILTER 0x2801
#define GL_TEXTURE_MAG_FILTER 0x2800
#define GL_TEXTURE_MAX_ANISOTROPY_EXT 0x84FE
#define GL_TEXTURE_MAX_LOD 0x813B
#define GL_TEXTURE_MIN_LOD 0x813A
#define GL_TEXTURE_BORDER_COLOR 0x1004
#define GL_TEXTURE_COMPARE_MODE 0x884C
#define GL_TEXTURE_COMPARE_FUNC 0x884D
#define GL_TEXTURE_SWIZZLE_RGBA 0x8E46
#define GL_CURRENT_PROGRAM 0x8B8D
#define GL_ACTIVE_TEXTURE 0x84E0
#define GL_TEXTURE_BASE_LEVEL 0x8136
#define GL_TEXTURE_MAX_LEVEL 0x813D
#define GL_TEXTURE_IMMUTABLE_FORMAT 0x912F
#define GL_REPEAT 0x2901
#define GL_CLAMP_TO_EDGE 0x812F
#define GL_MIRRORED_REPEAT 0x8370
#define GL_MIRROR_CLAMP_TO_EDGE 0x8E70
#define GL_CLAMP_TO_BORDER 0x812D
#define GL_NEAREST 0x2600
#define GL_LINEAR 0x2601
#define GL_NEAREST_MIPMAP_NEAREST 0x2700
#define GL_NEAREST_MIPMAP_LINEAR 0x2702
#define GL_LINEAR_MIPMAP_NEAREST 0x2701
#define GL_LINEAR_MIPMAP_LINEAR 0x2703
#define GL_COMPARE_REF_TO_TEXTURE 0x884E
#define GL_NEVER 0x0200
#define GL_LESS 0x0201
#define GL_EQUAL 0x0202
#define GL_LEQUAL 0x0203
#define GL_GREATER 0x0204
#define GL_NOTEQUAL 0x0205
#define GL_GEQUAL 0x0206
#define GL_ALWAYS 0x0207
#define GL_KEEP 0x1E00
#define GL_ZERO 0
#define GL_REPLACE 0x1E01
#define GL_INCR 0x1E02
#define GL_DECR 0x1E03
#define GL_INVERT 0x150A
#define GL_INCR_WRAP 0x8507
#define GL_DECR_WRAP 0x8508
#define GL_FUNC_ADD 0x8006
#define GL_FUNC_SUBTRACT 0x800A
#define GL_FUNC_REVERSE_SUBTRACT 0x800B
#define GL_MIN 0x8007
#define GL_MAX 0x8008
#define GL_ZEROf 0
#define GL_ONE 1
#define GL_SRC_COLOR 0x0300
#define GL_ONE_MINUS_SRC_COLOR 0x0301
#define GL_SRC_ALPHA 0x0302
#define GL_ONE_MINUS_SRC_ALPHA 0x0303
#define GL_DST_ALPHA 0x0304
#define GL_ONE_MINUS_DST_ALPHA 0x0305
#define GL_DST_COLOR 0x0306
#define GL_ONE_MINUS_DST_COLOR 0x0307
#define GL_SRC_ALPHA_SATURATE 0x0308
#define GL_CONSTANT_COLOR 0x8001
#define GL_ONE_MINUS_CONSTANT_COLOR 0x8002
#define GL_CONSTANT_ALPHA 0x8003
#define GL_ONE_MINUS_CONSTANT_ALPHA 0x8004
#define GL_SRC1_COLOR 0x88F9
#define GL_ONE_MINUS_SRC1_COLOR 0x88FA
#define GL_SRC1_ALPHA 0x88FB
#define GL_ONE_MINUS_SRC1_ALPHA 0x88FC
#define GL_BLEND 0x0BE2
#define GL_DEPTH_TEST 0x0B71
#define GL_STENCIL_TEST 0x0B90
#define GL_SCISSOR_TEST 0x0C11
#define GL_SCISSOR_BOX 0x0C10
#define GL_VIEWPORT 0x0BA2
#define GL_TEXTURE_BINDING_2D 0x8069
#define GL_CULL_FACE 0x0B44
#define GL_DEPTH_WRITEMASK 0x0B72
#define GL_DEPTH_FUNC 0x0B74
#define GL_COLOR_CLEAR_VALUE 0x0C22
#define GL_DEPTH_CLEAR_VALUE 0x0B73
#define GL_STENCIL_CLEAR_VALUE 0x0B76
#define GL_COLOR_WRITEMASK 0x0C23
#define GL_FRONT 0x0404
#define GL_BACK 0x0405
#define GL_FRONT_AND_BACK 0x0408
#define GL_CW 0x0900
#define GL_CCW 0x0901
#define GL_FRONT_FACE 0x0B46
#define GL_CULL_FACE_MODE 0x0B45
#define GL_POLYGON_OFFSET_FILL 0x8037
#define GL_POLYGON_OFFSET_FACTOR 0x8038
#define GL_POLYGON_OFFSET_UNITS 0x2A00
#define GL_POINT 0x1B00
#define GL_LINE 0x1B01
#define GL_FILL 0x1B02
#define GL_LINES 0x0001
#define GL_LINE_STRIP 0x0003
#define GL_LINE_LOOP 0x0002
#define GL_POINTS 0x0000
#define GL_TRIANGLES 0x0004
#define GL_TRIANGLE_STRIP 0x0005
#define GL_TRIANGLE_FAN 0x0006
#define GL_RED 0x1903
#define GL_RG 0x8227
#define GL_RGB 0x1907
#define GL_RGBA 0x1908
#define GL_BGRA 0x80E1
#define GL_R8 0x8229
#define GL_R8_SNORM 0x8F94
#define GL_R8UI 0x8232
#define GL_R8I 0x8231
#define GL_R16F 0x822D
#define GL_R16UI 0x8234
#define GL_R16I 0x8233
#define GL_R16 0x822A
#define GL_R16_SNORM 0x8F98
#define GL_R32F 0x822E
#define GL_R32UI 0x8236
#define GL_R32I 0x8235
#define GL_RG8 0x822B
#define GL_RG8_SNORM 0x8F95
#define GL_RG8UI 0x8238
#define GL_RG8I 0x8237
#define GL_RG16F 0x822F
#define GL_RG16UI 0x823A
#define GL_RG16I 0x8239
#define GL_RG16 0x822C
#define GL_RG16_SNORM 0x8F99
#define GL_RG32F 0x8230
#define GL_RG32UI 0x823C
#define GL_RG32I 0x823B
#define GL_RGBA8 0x8058
#define GL_RGBA8_SNORM 0x8F97
#define GL_RGBA8UI 0x8D7C
#define GL_RGBA8I 0x8D8E
#define GL_SRGB8_ALPHA8 0x8C43
#define GL_RGBA16F 0x881A
#define GL_RGBA16UI 0x8D76
#define GL_RGBA16I 0x8D88
#define GL_RGBA16 0x805B
#define GL_RGBA16_SNORM 0x8F9B
#define GL_RGBA32F 0x8814
#define GL_RGBA32UI 0x8D70
#define GL_RGBA32I 0x8D82
#define GL_R11F_G11F_B10F 0x8C3A
#define GL_RGB9_E5 0x8C3D
#define GL_RGB10_A2 0x8059
#define GL_RGB10_A2UI 0x906F
#define GL_RGB5_A1 0x8057
#define GL_RGB565 0x8D62
#define GL_RGBA4 0x8056
#define GL_DEPTH_COMPONENT16 0x81A5
#define GL_DEPTH_COMPONENT24 0x81A6
#define GL_DEPTH_COMPONENT32F 0x8CAC
#define GL_DEPTH24_STENCIL8 0x88F0
#define GL_DEPTH32F_STENCIL8 0x8FAC
#define GL_STENCIL_INDEX8 0x8D48
#define GL_STENCIL_INDEX 0x1901
#define GL_NONE 0
#define GL_INVALID_INDEX 0xFFFFFFFFu
#define GL_TEXTURE0 0x84C0
#define GL_ZERO 0
#define GL_DEPTH_COMPONENT 0x1902
#define GL_DEPTH_STENCIL 0x84F9
#define GL_DEPTH_STENCIL_ATTACHMENT 0x821A
#define GL_DEPTH_ATTACHMENT 0x8D00  // (0x8D20 is GL_STENCIL_ATTACHMENT: that typo made every depth-only FBO incomplete 0x8cd6)
#define GL_STENCIL_ATTACHMENT 0x8D20
#define GL_COLOR_ATTACHMENT0 0x8CE0
#define GL_DRAW_FRAMEBUFFER 0x8CA9
#define GL_READ_FRAMEBUFFER 0x8CA8
#define GL_FRAMEBUFFER 0x8D40
#define GL_COLOR 0x1800
#define GL_DEPTH_BUFFER_BIT 0x00000100
#define GL_STENCIL_BUFFER_BIT 0x00000400
#define GL_COLOR_BUFFER_BIT 0x00004000
#define GL_UNIFORM_BUFFER 0x8A11
#define GL_SHADER_STORAGE_BUFFER 0x90D2
#define GL_FLOAT 0x1406
#define GL_HALF_FLOAT 0x140B
#define GL_UNSIGNED_BYTE 0x1401
#define GL_BYTE 0x1400
#define GL_UNSIGNED_SHORT 0x1403
#define GL_SHORT 0x1402
#define GL_UNSIGNED_INT 0x1405
#define GL_INT 0x1404
#define GL_UNSIGNED_INT_2_10_10_10_REV 0x8368
#define GL_INT_2_10_10_10_REV 0x8D9C
#define GL_UNSIGNED_INT_10F_11F_11F_REV 0x8C3B
#define GL_UNSIGNED_INT_5_9_9_9_REV 0x8C3E
#define GL_UNSIGNED_SHORT_4_4_4_4 0x8033
#define GL_UNSIGNED_SHORT_5_6_5 0x8363
#define GL_UNSIGNED_SHORT_5_5_5_1 0x8034
#define GL_FLOAT_32_UNSIGNED_INT_24_8_REV 0x8DAD
#define GL_ARRAY_BUFFER 0x8892
#define GL_ELEMENT_ARRAY_BUFFER 0x8893
#define GL_STREAM_DRAW 0x88E0
#define GL_DYNAMIC_DRAW 0x88E8
#define GL_STATIC_DRAW 0x88E4
#define GL_VERTEX_SHADER 0x8B31
#define GL_FRAGMENT_SHADER 0x8B30
#define GL_COMPILE_STATUS 0x8B81
#define GL_LINK_STATUS 0x8B82
#define GL_ACTIVE_UNIFORM_BLOCKS 0x8A36
#define GL_UNIFORM_BLOCK_INDEX 0x8A29
#define GL_UNIFORM_BLOCK_BINDING 0x8A2F
#define GL_UNIFORM_TYPE 0x8A37
#define GL_COMPUTE_SHADER 0x91B9
#define GL_SHADING_LANGUAGE_VERSION 0x8B8C
#define GL_VERTEX_ATTRIB_ARRAY_INTEGER 0x8626
#define GL_FRAMEBUFFER_BINDING 0x8CA6
#define GL_DRAW_FRAMEBUFFER_BINDING 0x8CA6
#define GL_MAX_DRAW_BUFFERS 0x8824
#define GL_MAX_TEXTURE_IMAGE_UNITS 0x8872
#define GL_MAX_UNIFORM_BLOCK_SIZE 0x8A30
#define GL_MAX_UNIFORM_BUFFER_BINDINGS 0x8A62
#define GL_MAX_ELEMENT_INDEX 0x8D6B
#define GL_MAX_COLOR_ATTACHMENTS 0x8CDF
#define GL_COMPRESSED_RGBA_ASTC_4x4_KHR 0x93B0
#define GL_COMPRESSED_SRGB8_ALPHA8_ASTC_4x4_KHR 0x93E0
#define GL_RED_INTEGER 0x8D94
#define GL_RG_INTEGER 0x8228
#define GL_RGBA_INTEGER 0x8D99
#define GL_GREEN 0x1904
#define GL_BLUE 0x1905
#define GL_ALPHA 0x1906
#define GL_UNSIGNED_INT_24_8 0x84FA

#ifndef GL_APICALL
#define GL_APICALL
#define GL_APIENTRY
#endif

GL_APICALL void GL_APIENTRY glEnable(GLenum);
GL_APICALL void GL_APIENTRY glDisable(GLenum);
GL_APICALL GLboolean GL_APIENTRY glIsEnabled(GLenum);
GL_APICALL void GL_APIENTRY glBlendFuncSeparate(GLenum, GLenum, GLenum, GLenum);
GL_APICALL void GL_APIENTRY glBlendEquationSeparate(GLenum, GLenum);
GL_APICALL void GL_APIENTRY glBlendFuncSeparatei(GLuint, GLenum, GLenum, GLenum, GLenum);
GL_APICALL void GL_APIENTRY glBlendEquationSeparatei(GLuint, GLenum, GLenum);
GL_APICALL void GL_APIENTRY glBlendColor(GLfloat, GLfloat, GLfloat, GLfloat);
GL_APICALL void GL_APIENTRY glColorMaski(GLuint, GLboolean, GLboolean, GLboolean, GLboolean);
GL_APICALL void GL_APIENTRY glEnablei(GLenum, GLuint);
GL_APICALL void GL_APIENTRY glDisablei(GLenum, GLuint);
GL_APICALL void GL_APIENTRY glDepthFunc(GLenum);
GL_APICALL void GL_APIENTRY glDepthMask(GLboolean);
GL_APICALL void GL_APIENTRY glDepthRangef(GLclampf, GLclampf);
GL_APICALL void GL_APIENTRY glStencilOpSeparate(GLenum, GLenum, GLenum, GLenum);
GL_APICALL void GL_APIENTRY glStencilFuncSeparate(GLenum, GLenum, GLint, GLuint);
GL_APICALL void GL_APIENTRY glStencilMaskSeparate(GLenum, GLuint);
GL_APICALL void GL_APIENTRY glCullFace(GLenum);
GL_APICALL void GL_APIENTRY glFrontFace(GLenum);
GL_APICALL void GL_APIENTRY glPolygonOffset(GLfloat, GLfloat);
GL_APICALL void GL_APIENTRY glLineWidth(GLfloat);
GL_APICALL void GL_APIENTRY glPointSize(GLfloat);
GL_APICALL void GL_APIENTRY glViewport(GLint, GLint, GLsizei, GLsizei);
GL_APICALL void GL_APIENTRY glScissor(GLint, GLint, GLsizei, GLsizei);
GL_APICALL void GL_APIENTRY glClearColor(GLfloat, GLfloat, GLfloat, GLfloat);
GL_APICALL void GL_APIENTRY glClearDepthf(GLclampf);
GL_APICALL void GL_APIENTRY glClearStencil(GLint);
GL_APICALL void GL_APIENTRY glClear(GLbitfield);
GL_APICALL void GL_APIENTRY glColorMask(GLboolean, GLboolean, GLboolean, GLboolean);
GL_APICALL void GL_APIENTRY glDrawBuffers(GLsizei, const GLenum *);
GL_APICALL void GL_APIENTRY glReadBuffer(GLenum);
GL_APICALL void GL_APIENTRY glGenTextures(GLsizei, GLuint *);
GL_APICALL void GL_APIENTRY glDeleteTextures(GLsizei, const GLuint *);
GL_APICALL void GL_APIENTRY glBindTexture(GLenum, GLuint);
GL_APICALL void GL_APIENTRY glActiveTexture(GLenum);
GL_APICALL void GL_APIENTRY glTexParameteri(GLenum, GLenum, GLint);
GL_APICALL void GL_APIENTRY glTexParameteriv(GLenum, GLenum, const GLint *);
GL_APICALL void GL_APIENTRY glGetTexParameteriv(GLenum, GLenum, GLint *);
GL_APICALL void GL_APIENTRY glTexParameterfv(GLenum, GLenum, const GLfloat *);
GL_APICALL void GL_APIENTRY glTexImage2D(GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void *);
GL_APICALL void GL_APIENTRY glTexSubImage2D(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, const void *);
GL_APICALL void GL_APIENTRY glTexImage3D(GLenum, GLint, GLint, GLsizei, GLsizei, GLsizei, GLint, GLenum, GLenum, const void *);
GL_APICALL void GL_APIENTRY glTexSubImage3D(GLenum, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLenum, GLenum, const void *);
GL_APICALL void GL_APIENTRY glCompressedTexImage2D(GLenum, GLint, GLenum, GLsizei, GLsizei, GLint, GLsizei, const void *);
GL_APICALL void GL_APIENTRY glCompressedTexSubImage2D(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLsizei, const void *);
GL_APICALL void GL_APIENTRY glCompressedTexImage3D(GLenum, GLint, GLenum, GLsizei, GLsizei, GLsizei, GLint, GLsizei, const void *);
GL_APICALL void GL_APIENTRY glCompressedTexSubImage3D(GLenum, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLenum, GLsizei, const void *);
GL_APICALL void GL_APIENTRY glTexStorage2D(GLenum, GLsizei, GLenum, GLsizei, GLsizei);
GL_APICALL void GL_APIENTRY glGetTexLevelParameteriv(GLenum, GLint, GLenum, GLint *);
GL_APICALL void GL_APIENTRY glGetFramebufferAttachmentParameteriv(GLenum, GLenum, GLenum, GLint *);
#ifndef GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE
#define GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE 0x8CD0
#define GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME 0x8CD1
#endif
#ifndef GL_TEXTURE_WIDTH
#define GL_TEXTURE_WIDTH 0x1000
#define GL_TEXTURE_HEIGHT 0x1001
#endif
GL_APICALL void GL_APIENTRY glTexStorage3D(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLsizei);
GL_APICALL void GL_APIENTRY glPixelStorei(GLenum, GLint);
GL_APICALL void GL_APIENTRY glVertexAttribPointer(GLuint, GLint, GLenum, GLboolean, GLsizei, const void *);
GL_APICALL void GL_APIENTRY glVertexAttribIPointer(GLuint, GLint, GLenum, GLsizei, const void *);
GL_APICALL void GL_APIENTRY glVertexAttribDivisor(GLuint, GLuint);
GL_APICALL void GL_APIENTRY glEnableVertexAttribArray(GLuint);
GL_APICALL void GL_APIENTRY glGenVertexArrays(GLsizei, GLuint *);
GL_APICALL void GL_APIENTRY glBindVertexArray(GLuint);
GL_APICALL void GL_APIENTRY glDeleteVertexArrays(GLsizei, const GLuint *);
GL_APICALL void GL_APIENTRY glDisableVertexAttribArray(GLuint);
GL_APICALL void GL_APIENTRY glDrawArrays(GLenum, GLint, GLsizei);
GL_APICALL void GL_APIENTRY glDrawElements(GLenum, GLsizei, GLenum, const void *);
GL_APICALL void GL_APIENTRY glDrawRangeElements(GLenum, GLuint, GLuint, GLsizei, GLenum, const void *);
GL_APICALL void GL_APIENTRY glDrawRangeElementsBaseVertex(GLenum, GLuint, GLuint, GLsizei, GLenum, const void *, GLint);
GL_APICALL void GL_APIENTRY glDrawArraysInstanced(GLenum, GLint, GLsizei, GLsizei);
GL_APICALL void GL_APIENTRY glDrawElementsInstanced(GLenum, GLsizei, GLenum, const void *, GLsizei);
GL_APICALL void GL_APIENTRY glDrawElementsBaseVertex(GLenum, GLsizei, GLenum, const void *, GLint);
GL_APICALL void GL_APIENTRY glDrawElementsInstancedBaseVertex(GLenum, GLsizei, GLenum, const void *, GLsizei, GLint);
GL_APICALL GLuint GL_APIENTRY glCreateShader(GLenum);
GL_APICALL void GL_APIENTRY glShaderSource(GLuint, GLsizei, const GLchar *const *, const GLint *);
GL_APICALL void GL_APIENTRY glCompileShader(GLuint);
GL_APICALL void GL_APIENTRY glGetShaderiv(GLuint, GLenum, GLint *);
GL_APICALL void GL_APIENTRY glGetShaderInfoLog(GLuint, GLsizei, GLsizei *, GLchar *);
GL_APICALL void GL_APIENTRY glDeleteShader(GLuint);
GL_APICALL GLuint GL_APIENTRY glCreateProgram(void);
GL_APICALL void GL_APIENTRY glAttachShader(GLuint, GLuint);
GL_APICALL void GL_APIENTRY glLinkProgram(GLuint);
GL_APICALL void GL_APIENTRY glGetProgramiv(GLuint, GLenum, GLint *);
GL_APICALL void GL_APIENTRY glGetProgramInfoLog(GLuint, GLsizei, GLsizei *, GLchar *);
GL_APICALL void GL_APIENTRY glDeleteProgram(GLuint);
GL_APICALL void GL_APIENTRY glUseProgram(GLuint);
GL_APICALL GLint GL_APIENTRY glGetUniformLocation(GLuint, const GLchar *);
GL_APICALL void GL_APIENTRY glGetUniformiv(GLuint, GLint, GLint *);
GL_APICALL void GL_APIENTRY glUniform1i(GLint, GLint);
GL_APICALL const GLubyte *GL_APIENTRY glGetStringi(GLenum, GLuint);
GL_APICALL void GL_APIENTRY glUniform1f(GLint, GLfloat);
GL_APICALL void GL_APIENTRY glUniformBlockBinding(GLuint, GLuint, GLuint);
GL_APICALL void GL_APIENTRY glBindAttribLocation(GLuint, GLuint, const GLchar *);
GL_APICALL GLuint GL_APIENTRY glGetUniformBlockIndex(GLuint, const GLchar *);
GL_APICALL void GL_APIENTRY glGenBuffers(GLsizei, GLuint *);
GL_APICALL void GL_APIENTRY glDeleteBuffers(GLsizei, const GLuint *);
GL_APICALL void GL_APIENTRY glBindBuffer(GLenum, GLuint);
GL_APICALL void GL_APIENTRY glBindBufferRange(GLenum, GLuint, GLuint, GLintptr, GLsizeiptr);
GL_APICALL void GL_APIENTRY glBindBufferBase(GLenum, GLuint, GLuint);
GL_APICALL void GL_APIENTRY glBufferData(GLenum, GLsizeiptr, const void *, GLenum);
GL_APICALL void GL_APIENTRY glBufferSubData(GLenum, GLintptr, GLsizeiptr, const void *);
GL_APICALL void *GL_APIENTRY glMapBufferRange(GLenum, GLintptr, GLsizeiptr, GLbitfield);
GL_APICALL GLboolean GL_APIENTRY glUnmapBuffer(GLenum);
GL_APICALL void GL_APIENTRY glFlushMappedBufferRange(GLenum, GLintptr, GLsizeiptr);
#ifndef GL_MAP_WRITE_BIT
#define GL_MAP_WRITE_BIT 0x0002
#define GL_MAP_FLUSH_EXPLICIT_BIT 0x0010
#define GL_MAP_UNSYNCHRONIZED_BIT 0x0020
#endif
GL_APICALL void GL_APIENTRY glGenFramebuffers(GLsizei, GLuint *);
GL_APICALL void GL_APIENTRY glDeleteFramebuffers(GLsizei, const GLuint *);
GL_APICALL void GL_APIENTRY glBindFramebuffer(GLenum, GLuint);
GL_APICALL void GL_APIENTRY glFramebufferTexture2D(GLenum, GLenum, GLenum, GLuint, GLint);
GL_APICALL void GL_APIENTRY glFramebufferTextureLayer(GLenum, GLenum, GLuint, GLint, GLint);
GL_APICALL GLenum GL_APIENTRY glCheckFramebufferStatus(GLenum);
GL_APICALL void GL_APIENTRY glBlitFramebuffer(GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLbitfield, GLenum);
GL_APICALL void GL_APIENTRY glReadPixels(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void *);
GL_APICALL void GL_APIENTRY glGetIntegerv(GLenum, GLint *);
GL_APICALL void GL_APIENTRY glFinish(void);
GL_APICALL GLenum GL_APIENTRY glGetError(void);
GL_APICALL const GLubyte *GL_APIENTRY glGetString(GLenum);
typedef uint64_t GLuint64;
GL_APICALL void GL_APIENTRY glGenQueries(GLsizei, GLuint *);
GL_APICALL void GL_APIENTRY glBeginQuery(GLenum, GLuint);
GL_APICALL void GL_APIENTRY glEndQuery(GLenum);
GL_APICALL void GL_APIENTRY glGetQueryObjectuiv(GLuint, GLenum, GLuint *);
#define GL_RENDERER 0x1F01
#define GL_VERSION 0x1F02
#define GL_VENDOR 0x1F00
#define GL_UNPACK_ALIGNMENT 0x0CF5
#define GL_UNPACK_ROW_LENGTH 0x0CF2
#define GL_NEAREST 0x2600
#define GL_LINEAR 0x2601
#define GL_FRAMEBUFFER_COMPLETE 0x8CD5
#define GL_COLOR_ATTACHMENT1 0x8CE1
#define GL_COLOR_ATTACHMENT(x) (0x8CE0 + (x))

// SDL3 (the window the runtime made; ui.c gives it SDL_WINDOW_OPENGL for this build)
#include <SDL3/SDL_video.h>

// ---- EGL over the window's Wayland surface (hand-rolled: our config asks for ES 3)
typedef struct wl_display wl_display;
typedef struct wl_surface wl_surface;
typedef void *EGLDisplay, *EGLSurface, *EGLContext, *EGLConfig;
typedef int EGLint;
#include <SDL3/SDL_properties.h>  // (SDL_GetPointerProperty / SDL_GetWindowProperties, right signatures)
static wl_display *g_wl_display_of(SDL_Window *w);
static wl_surface *g_wl_surface_of(SDL_Window *w);
#define SDL_PROP_WINDOW_WAYLAND_DISPLAY_POINTER "SDL.window.wayland.display"
#define SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER "SDL.window.wayland.surface"
#define SDL_PROP_WINDOW_WAYLAND_EGL_WINDOW_POINTER "SDL.window.wayland.egl_window"
#define EGL_SURFACE_TYPE 0x3033
#define EGL_RENDERABLE_TYPE 0x3040
#define EGL_WINDOW_BIT 0x0004
#define EGL_OPENGL_ES3_BIT 0x0040
#define EGL_NONE 0x3038
#define EGL_OPENGL_ES_API 0x30A0
#define EGL_NO_CONTEXT 0
#define EGL_NO_SURFACE 0
#define EGL_PLATFORM_WAYLAND_KHR 0x31D8
extern EGLDisplay eglGetPlatformDisplay(unsigned platform, void *native, const EGLint *attrs);
extern unsigned eglInitialize(EGLDisplay, EGLint *maj, EGLint *min);
extern unsigned eglChooseConfig(EGLDisplay, const EGLint *, EGLConfig *, EGLint, EGLint *);
extern EGLSurface eglCreateWindowSurface(EGLDisplay, EGLConfig, void *win, const EGLint *);
extern EGLContext eglCreateContext(EGLDisplay, EGLConfig, EGLContext, const EGLint *);
extern unsigned eglMakeCurrent(EGLDisplay, EGLSurface, EGLSurface, EGLContext);
extern unsigned eglSwapBuffers(EGLDisplay, EGLSurface);
extern unsigned eglBindAPI(unsigned api);
extern unsigned eglGetError(void);
extern unsigned eglQuerySurface(EGLDisplay, EGLSurface, EGLint, EGLint *);
extern EGLSurface eglGetCurrentSurface(EGLint);
extern EGLDisplay eglGetCurrentDisplay(void);
extern void wl_egl_window_get_attached_size(void *win, int *w, int *h);

// (compatibility stubs the rest of the runtime calls)
void vk_set_msaa(uint32_t n) { (void)n; }
void vk_cycle_msaa(void) {}
bool vk_hdr_stats(void *out) { return false; }
volatile bool g_bottom_hud_on;
void bottom_hud_touch_input(uint64_t *buttons, int32_t *rx, int32_t *ry) { (void)buttons; (void)rx; (void)ry; }
void bottom_hud_touch(bool down, uint32_t u, uint32_t v) { (void)down; (void)u; (void)v; }
void bottom_hud_record(void *d) { (void)d; }
void bottom_hud_discard(void) {}
bool bottom_hud_draw(void *cb, int seq) { (void)cb; (void)seq; return false; }
void second_display_tick(void) {}
bool second_display_event(void *e) { (void)e; return false; }
bool second_display_window_open(void) { return false; }
void second_display_init(void) {}

// ------------------------------------------------------------------ helpers
// (nvn.h brings hle.h -> rt.h: LOG, G2H, ST32/ST64, plat_now_ns, ui_window, g_present_count)
void nvn_sync_set_seq(uint64_t guest, uint64_t seq);  // (objects.c)
#include "../../config.h"  // g_config, g_render_size / g_render_host / g_render_aspect / g_rscale
#define GUEST_OK(a, n) ((a) && (a) < 0xFFFFFF00ull && (n) <= 0xFFFFFF00ull - (a))
volatile int g_gpuprof_request;
volatile int g_shadow_scissor_mode;
int g_clear_draw = -1;
static uint64_t g_frames;
static uint64_t g_frame_id;  // (diagnostic: = g_present_count at the last present)
static uint64_t g_stat_draws, g_stat_noprog, g_stat_noprogram, g_stat_nort, g_stat_texup, g_stat_vbring;
static uint64_t g_perf_exec_ns, g_perf_calls, g_perf_present_ns, g_perf_swap_ns, g_perf_last_ns;  // (diagnostic: frame cost split)
static uint64_t g_perf_gpuwait_ns;  // (diagnostic MHGU_SYNC=1: time the GPU-completion probe at the end of present blocks)
static uint64_t g_perf_t_pass, g_perf_t_state, g_perf_t_draw;  // (diagnostic: draw cost split)
static uint64_t g_perf_s_fix, g_perf_s_ubo, g_perf_s_tex, g_perf_s_idx, g_perf_s_attr;
static uint64_t g_perf_txup_ns, g_perf_tsamp_ns, g_perf_tbind_ns;  // (diagnostic: tex section split: upload / sampler / bind)
static uint64_t g_perf_txh_ns, g_perf_txr_ns, g_perf_txgl_ns, g_perf_txe_ns;  // (diagnostic: inside tex_upload: guest hash / texture rename / GL subimage / whole-call)
static uint64_t g_perf_txprep_ns, g_perf_txsub_ns, g_tx_bytes;  // (exp23: inside tex_upload_level: CPU deswizzle/decode/expand vs GL upload call)
// ---- GPU pass timer queries (GL_EXT_disjoint_timer_query, async ring: result is read frames later, never waited on)
typedef void (GL_APIENTRY *PFNGLGETQUERYOBJECTUI64V)(GLuint, GLenum, GLuint64 *);
static PFNGLGETQUERYOBJECTUI64V pGetQuery64;
static int g_tq_ok;
#define GQ_N 128
#define GQ_TIME_ELAPSED 0x88BF
static struct { GLuint q; int active; uint64_t frame; uint32_t addr, w, h; int draws; } g_gq[GQ_N];
static int g_gq_next, g_gq_cur = -1;
static uint64_t g_gq_trace_frame;
static struct { uint32_t addr, w, h, passes, draws; uint64_t gpu_ns; } g_gpurts[32];
static int g_gpurts_n;
// ---- GPU ledger (MHGU_GPUL=1): pass timer queries + frame timer + non-blocking fences + CPU draw cost.
//      All query/fence results are harvested >= 2 frames later without waiting (glClientWaitSync timeout 0).
typedef void *GLFENCE;
typedef GLFENCE (GL_APIENTRY *PFNGLFENCESYNCPROC)(GLenum, GLbitfield);
typedef GLenum (GL_APIENTRY *PFNGLCLIENTWAITSYNCPROC)(GLFENCE, GLbitfield, GLuint64);
typedef void (GL_APIENTRY *PFNGLDELETESYNCPROC)(GLFENCE);
static PFNGLFENCESYNCPROC pFenceSync;
static PFNGLCLIENTWAITSYNCPROC pClientWaitSync;
static PFNGLDELETESYNCPROC pDeleteSync;
static int g_sync_ok;
static int g_gpl_on = -1;
static int gpl_mode(void) { if (g_gpl_on < 0) { const char *e = getenv("MHGU_GPUL"); g_gpl_on = e ? atoi(e) : 0; } return g_gpl_on; }
static int gpl_enabled(void) { return gpl_mode() > 0; }
enum { GPL_OTHER = 0, GPL_SCENE, GPL_GROUND, GPL_MASK, GPL_POST, GPL_DEPTH, GPL_SHADOW, GPL_CLS_N };
static const char *const gpl_cls_name[GPL_CLS_N] = { "other", "scene", "ground", "mask", "post", "depth", "shadow" };
#define GPL_PQ_N 2048
#define GPL_FQ_N 32
#define GPL_FN 96
#define GPL_RT_N 32
typedef struct {
    GLuint q; int active; uint64_t frame, seq, issue_ns;
    uint32_t addr, w, h, fmt; int cls, draws; uint64_t cpu_ns;
    uint64_t progs[2];
    uint32_t tag, pid;
} GplPass;
static GplPass g_pl[GPL_PQ_N];
static int g_pl_next, g_pl_cur = -1;
static uint32_t g_pl_pass_addr, g_pl_pass_w, g_pl_pass_h, g_pl_pass_fmt;
static uint32_t g_pl_pass_seq, g_pl_pass_cls;
static uint64_t g_gpl_cls_samp[GPL_CLS_N][128];
static int g_gpl_cls_sn[GPL_CLS_N];
#define GPL_EDGE_N 64
static struct { uint32_t prod, cons, cnt; uint64_t ns; } g_gpl_edge[GPL_EDGE_N];
static int g_gpl_edge_n;
typedef struct { GLuint q; int active; uint64_t frame, issue_ns; } GplFQ;
static GplFQ g_frq[GPL_FQ_N];
static int g_frq_next;
typedef struct { GLFENCE s; uint32_t addr; int cls; uint64_t frame, seq, issue_ns; int signaled; int raw_checked; int raw_pending; } GplFence;
static GplFence g_gf[GPL_FN];
static int g_gf_next;
// window accumulators
static struct { uint64_t gpu_ns, cpu_ns, progs[2]; uint32_t passes, draws; } g_gpl_cls[GPL_CLS_N];
static struct { uint32_t addr, w, h, fmt, cls, passes, draws; uint64_t gpu_ns, cpu_ns; } g_gpl_rt[GPL_RT_N];
static int g_gpl_rt_n;
static uint64_t g_gpl_frame_ns; static uint32_t g_gpl_frame_n;
// (GPUL mode 4: per-program GPU time from per-draw timer queries, aggregated by FS hash)
static struct { uint32_t hash, pid, calls, draws; uint64_t gpu_ns; } g_pp[128];
static int g_pp_n;
static uint32_t g_gpl_passes, g_gpl_rtsw, g_gpl_last_rt;
static uint64_t g_gpl_raw_ns; static uint32_t g_gpl_raw_draws, g_gpl_raw_pending, g_gpl_raw_signaled, g_gpl_raw_nofence;
static uint32_t g_gpl_f_issued, g_gpl_f_pending_obs, g_gpl_f_observed, g_gpl_f_skipped, g_pl_slot_skip;
static uint32_t g_gpl_f_iss_cls[GPL_CLS_N];
static uint64_t g_gpl_f_lat_ns; static uint32_t g_gpl_f_lat_frames;
static uint32_t g_gpl_raw_cache_addr; static uint64_t g_gpl_raw_cache_frame; static int g_gpl_raw_cache_val;
// (opt: per-draw cost profile - glDraw ns and whole-draw ns bucketed by vertex count, plus per-program glDraw totals)
static int gles_prof(void) { static int d = -1; if (d < 0) d = getenv("MHGU_PROF") ? atoi(getenv("MHGU_PROF")) : 0; return d; }
#define PROF_NB 7
static const uint32_t prof_thr[PROF_NB] = {8, 32, 128, 512, 2048, 8192, 0xFFFFFFFF};
static uint64_t g_prof_gd_ns[PROF_NB], g_prof_tot_ns[PROF_NB];
static int g_prof_hist[8];
static uint32_t g_prof_cnt[PROF_NB];
static uint64_t g_prof_prog_ns[256];
static uint32_t g_prof_prog_cnt[256];
// (per-program detail: histogram of glDraw ns, vertex totals/max, rt addr/format, texture count, shader switches in)
static uint16_t g_prof_prog_h[256][8];
static uint64_t g_prof_prog_vc[256];
static uint32_t g_prof_prog_vmax[256];
static uint32_t g_prof_prog_rt[256], g_prof_prog_fmt[256];
static uint8_t g_prof_prog_ntex[256];
static uint32_t g_prof_prog_sw[256];
static int g_prof_last_pid;
static uint64_t g_prof_all_ns; static uint32_t g_prof_all_cnt; static uint32_t g_prof_frames;
// (hazard attribution: [0] no sampled RT, [1] samples a gpu-owned RT texture; [2] first draw of a pass (fbo switched)
//  [3] same-frame RAW (RT written in the current frame) [4] prev-frame RAW [5] stale/never-written gpu_owned
//  [6] same-frame RAW on the first draw of a pass [7] same-frame RAW on pass-first draw (consumer_draw_begin))
static uint64_t g_hz_ns[8]; static uint32_t g_hz_cnt[8];
static unsigned g_hz_last_fbo;
static uint32_t g_pass_seq, g_hz_last_pass;
// (exp2: per-RT producer/consumer table)
#define HZ_RT_N 24
static struct { uint32_t addr, w, h, fmt, wr_cnt, raw_cnt, fc_cnt; uint64_t wr_ns, raw_ns, fc_ns, gap_ns; int last_wf_frame, gap_n; uint64_t last_wr_end_ns; } g_hzrt[HZ_RT_N];
static int g_hzrt_n;
// (align: draws whose vertex fetch violates Panfrost 4-byte base/stride alignment -> CPU vertex translate fallback)
static uint64_t g_align_tot, g_align_bad; static uint32_t g_align_pid[256]; static int g_align_log;
static int hzrt_idx(uint32_t addr, uint32_t w, uint32_t h, uint32_t fmt) {
    for (int i = 0; i < g_hzrt_n; i++) if (g_hzrt[i].addr == addr) return i;
    if (g_hzrt_n >= HZ_RT_N) return -1;
    int i = g_hzrt_n++;
    memset(&g_hzrt[i], 0, sizeof g_hzrt[i]);
    g_hzrt[i].addr = addr; g_hzrt[i].w = w; g_hzrt[i].h = h; g_hzrt[i].fmt = fmt; g_hzrt[i].last_wf_frame = -1;
    return i;
}
// (exp2: one-frame timeline trace, MHGU_TRACE=<frame id>)
static int tr_cfg(void) { static int v = -2; if (v == -2) { const char *s = getenv("MHGU_TRACE"); v = s ? atoi(s) : 0; } return v; }
static uint32_t tr_fbo, tr_addr, tr_w, tr_h, tr_vsum, tr_pass_seq; static int tr_have_pass, tr_n;
static uint64_t tr_t0_ns, tr_first_ns, tr_sum_ns, tr_max_ns, tr_t_start, tr_t_end;
static uint32_t tr_edge_a[16]; static int tr_edge_n;
static uint32_t g_prof_passes, g_prof_lists;

static int g_prof_all_ns_ok_dummy;
static int usb(uint64_t ns) { uint64_t us = ns / 1000; return us < 40 ? 0 : us < 80 ? 1 : us < 150 ? 2 : us < 300 ? 3 : us < 600 ? 4 : us < 1500 ? 5 : us < 4000 ? 6 : 7; }
static void prof_reset_win(void) {
    memset(g_prof_prog_h, 0, sizeof g_prof_prog_h);
    memset(g_prof_prog_vc, 0, sizeof g_prof_prog_vc);
    memset(g_prof_prog_vmax, 0, sizeof g_prof_prog_vmax);
    memset(g_prof_prog_rt, 0, sizeof g_prof_prog_rt);
    memset(g_prof_prog_fmt, 0, sizeof g_prof_prog_fmt);
    memset(g_prof_prog_ntex, 0, sizeof g_prof_prog_ntex);
    memset(g_prof_prog_sw, 0, sizeof g_prof_prog_sw);
    g_prof_last_pid = 0; g_prof_all_ns = 0; g_prof_all_cnt = 0; g_prof_frames = 0;
    memset(g_hz_ns, 0, sizeof g_hz_ns); memset(g_hz_cnt, 0, sizeof g_hz_cnt); g_hz_last_fbo = 0; g_hz_last_pass = 0;
    g_align_tot = g_align_bad = 0; memset(g_align_pid, 0, sizeof g_align_pid);
    g_hzrt_n = 0; memset(g_hzrt, 0, sizeof g_hzrt);
}

// The verbose probes (read-backs, guest hashes, RT dumps) cost real time on this device: MHGU_GLES_DIAG=1 turns them on.
// The counters below and the perf lines stay on: they are what tells a slow frame from a wrong one.
static int gles_diag(void) {
    static int d = -1;
    if (d < 0) d = getenv("MHGU_GLES_DIAG") ? atoi(getenv("MHGU_GLES_DIAG")) : 0;
    return d;
}
static int gles_diag2(void) { return gles_diag() >= 2; }
#define DIAGCHK(tag) do { if (gles_diag()) { GLenum e_ = glGetError(); if (e_) LOG("[gles] err@%s %x\n", tag, e_); } } while (0)
static int g_perf_depth;

// (opt: runtime option overrides, polled from MHGU_OPTS - default /storage/mhgup/opts.txt - once per present.
//  Lets one game session A/B several configurations without restarting. Lines: key=value, '#' comments.)
typedef struct {
    int shadow_alt;      // refresh colourless depth >=1024-wide passes once in N frames (0 = every frame; old content stays)
    int skip_shadow;     // 1 = skip every colourless (depth-only) pass
    int skip_all;        // 1 = skip every draw (diagnostic)
    int skip_depth640;   // 1 = skip colourless depth passes narrower than 1024 (the 640x400 depth pass)
    uint32_t skip_rt;    // skip draws targeting this colour RT address (hex, 0 = off)
    uint32_t skip_rt2;   // second RT address to skip
    int skip_small;      // 1 = skip every colour pass whose RT is <= 320x200 (the bloom/downsample chain; diagnostic)
    int mask_nocolor;    // 1 = mask RT 36fd0200 is a shared-depth prepass: keep depth writes, disable colour writes
    int overlay_skip;    // 1 = skip the dead fullscreen RGBA overlay draws (FS 7af34100) in post RT
    int post_alt;        // colour RTs <= 320x200 rendered once in N frames (0 = every frame)
    int tex_rename;      // 1 = dynamic texture uploads ping-pong between two GL texture objects (never overwrite in-flight storage)
    int tex_nohash;      // 1 = dynamic textures: skip the full-buffer FNV hash (sample hash is still compared on the slow path)
    int skip_pid;        // skip every draw of this program id (g_seen order = "prog N" in the log; 0 = off)
    int skip_pid2;       // second program id to skip
    int gpuq;            // 1 = per-pass GL_TIME_ELAPSED timer queries (costs ~45 ms/frame of perturbance: diagnostic only)
    uint32_t skip_fsh, skip_fsh2;  // skip every draw whose FS code hash is this (hex; see "bind: prog N ... fs <hash>")
    uint32_t trace_frame; // frame id to trace (0 = none)
} RtOpts;
static RtOpts g_ro;
static int g_ro_init;
static void ro_env_defaults(void) {
    const char *e;
    // (2026-12-20 quality rollback: visual-affecting fast paths default OFF; keep only pixel-equivalent CPU wins:
    //  tex_rename/tex_nohash, colorfast matrix/gamma, tex_partial row upload)
    g_ro.tex_rename = 1; g_ro.tex_nohash = 1; g_ro.shadow_alt = 0;
    g_ro.skip_shadow = 0; g_ro.skip_depth640 = 0;
    if ((e = getenv("MHGU_SKIP_SHADOW"))) g_ro.skip_shadow = atoi(e);
    if ((e = getenv("MHGU_SKIP_DEPTH640"))) g_ro.skip_depth640 = atoi(e);
    if ((e = getenv("MHGU_SHADOW_ALT"))) g_ro.shadow_alt = atoi(e);
    if ((e = getenv("MHGU_TEX_RENAME"))) g_ro.tex_rename = atoi(e);
    if ((e = getenv("MHGU_TEX_NOHASH"))) g_ro.tex_nohash = atoi(e);
    if ((e = getenv("MHGU_SKIP_PID"))) g_ro.skip_pid = atoi(e);
    if ((e = getenv("MHGU_SKIP_PID2"))) g_ro.skip_pid2 = atoi(e);
    if ((e = getenv("MHGU_GPUQ"))) g_ro.gpuq = atoi(e);
    if ((e = getenv("MHGU_SKIP_FSH"))) g_ro.skip_fsh = (uint32_t)strtoul(e, NULL, 16);
    if ((e = getenv("MHGU_SKIP_FSH2"))) g_ro.skip_fsh2 = (uint32_t)strtoul(e, NULL, 16);
    if (getenv("MHGU_SKIP_ALL")) g_ro.skip_all = 1;
    g_ro.skip_small = 0;  // (quality default 2026-12-20: restore full <=320x200 bloom/post chain; MHGU_SKIP_SMALL=1 enables the CPU-saving skip)
    if ((e = getenv("MHGU_SKIP_SMALL"))) g_ro.skip_small = atoi(e);
    if ((e = getenv("MHGU_MASK_NOCOLOR"))) g_ro.mask_nocolor = atoi(e);
    if ((e = getenv("MHGU_OVERLAY_SKIP"))) g_ro.overlay_skip = atoi(e);
    if ((e = getenv("MHGU_POST_ALT"))) g_ro.post_alt = atoi(e);
    if ((e = getenv("MHGU_TEX_RENAME"))) g_ro.tex_rename = atoi(e);
    if ((e = getenv("MHGU_TEX_NOHASH"))) g_ro.tex_nohash = atoi(e);
    if ((e = getenv("MHGU_SKIP_RT"))) g_ro.skip_rt = (uint32_t)strtoul(e, NULL, 16);
    if ((e = getenv("MHGU_SKIP_RT2"))) g_ro.skip_rt2 = (uint32_t)strtoul(e, NULL, 16);
}
static void ro_poll(void) {
    if (!g_ro_init) { g_ro_init = 1; ro_env_defaults(); g_ro.trace_frame = tr_cfg() > 0 ? (uint32_t)tr_cfg() : 0; g_gq_trace_frame = g_ro.trace_frame; }
    const char *path = getenv("MHGU_OPTS");
    if (!path) path = "/storage/mhgup/opts.txt";
    {  // (only re-read when the file changed: a line like trace=1 must act once, not every frame)
        static long long last_mt, last_sz;
        struct stat sb;
        if (stat(path, &sb) != 0) return;
        long long mt = (long long)sb.st_mtim.tv_sec * 1000000000ll + (long long)sb.st_mtim.tv_nsec;
        if (mt == last_mt && (long long)sb.st_size == last_sz) return;
        last_mt = mt; last_sz = (long long)sb.st_size;
    }
    FILE *f = fopen(path, "rb");
    if (!f) return;
    char line[160];
    while (fgets(line, sizeof line, f)) {
        char *eq = strchr(line, '=');
        if (!eq || line[0] == '#') continue;
        *eq = 0;
        char *k = line, *v = eq + 1;
        while (*k == ' ' || *k == '\t') k++;
        char *ke = k + strlen(k);
        while (ke > k && (ke[-1] == ' ' || ke[-1] == '\t' || ke[-1] == '\r' || ke[-1] == '\n')) *--ke = 0;
        int iv = (int)strtol(v, NULL, 0);
        uint32_t uv = (uint32_t)strtoul(v, NULL, 16);
        if (!strcmp(k, "shadow_alt")) g_ro.shadow_alt = iv;
        else if (!strcmp(k, "skip_shadow")) g_ro.skip_shadow = iv;
        else if (!strcmp(k, "skip_all")) g_ro.skip_all = iv;
        else if (!strcmp(k, "skip_depth640")) g_ro.skip_depth640 = iv;
        else if (!strcmp(k, "skip_rt")) g_ro.skip_rt = uv;
        else if (!strcmp(k, "skip_rt2")) g_ro.skip_rt2 = uv;
        else if (!strcmp(k, "skip_small")) g_ro.skip_small = iv;
        else if (!strcmp(k, "mask_nocolor")) g_ro.mask_nocolor = iv;
        else if (!strcmp(k, "overlay_skip")) g_ro.overlay_skip = iv;
        else if (!strcmp(k, "post_alt")) g_ro.post_alt = iv;
        else if (!strcmp(k, "tex_rename")) g_ro.tex_rename = iv;
        else if (!strcmp(k, "tex_nohash")) g_ro.tex_nohash = iv;
        else if (!strcmp(k, "skip_pid")) g_ro.skip_pid = iv;
        else if (!strcmp(k, "skip_pid2")) g_ro.skip_pid2 = iv;
        else if (!strcmp(k, "gpuq")) g_ro.gpuq = iv;
        else if (!strcmp(k, "skip_fsh")) g_ro.skip_fsh = uv;
        else if (!strcmp(k, "skip_fsh2")) g_ro.skip_fsh2 = uv;
        else if (!strcmp(k, "trace")) { if (iv && !g_ro.trace_frame) { g_ro.trace_frame = (uint32_t)g_frame_id + 15; g_gq_trace_frame = g_ro.trace_frame; } }
        else if (!strcmp(k, "reset")) { g_ro = (RtOpts){0}; ro_env_defaults(); }
    }
    fclose(f);
}
static int tr_armed(void) {
    return (tr_cfg() > 0 && g_frame_id == (uint64_t)tr_cfg()) || (g_ro.trace_frame && g_frame_id == (uint64_t)g_ro.trace_frame);
}

// ================================================================== state (mirrors vulkan/exec.c's `st`)
typedef struct { uint64_t addr, size; } Range;
typedef struct {
    NvnTexture *color[8];
    NvnTextureView cview[8];
    uint8_t has_cview[8];
    int ncolor;
    NvnTexture *depth;
    NvnTextureView dview;
    uint8_t has_dview;
} RtState;
static struct {
    RtState rt;
    bool rt_dirty;
    NvnProgram *program;
    uint8_t blend[8][8];
    uint32_t channel_mask;
    uint8_t color_state[4], ds[8], ms[0x18], poly[4];
    float poly_offset[3];
    uint32_t attrib[16];
    int nattrib;
    uint32_t stream[16][2];
    int nstream;
    Range vbuf[16], ubuf[6][18], sbuf[6][16];
    uint64_t tex[6][32];
    NvnDescPool *tpool, *spool;
    float viewport[16][4];
    int32_t scissor[16][4];
    float depth_range[16][2];
    float blend_color[4];
    uint32_t stencil_ref[2], stencil_mask[2], stencil_vmask[2];
    bool prim_restart, depth_clamp;
    uint32_t restart_index;
    float alpha_ref;
    uint64_t copy_row_stride, copy_image_stride;
} st;

static void st_defaults(void) {
    memset(&st, 0, sizeof st);
    for (int i = 0; i < 16; i++) {
        st.viewport[i][2] = 1280; st.viewport[i][3] = 720;
        st.scissor[i][2] = 16384; st.scissor[i][3] = 16384;
        st.depth_range[i][1] = 1.0f;
    }
    st.channel_mask = 0xFFFFFFFF;
    st.stencil_mask[0] = st.stencil_mask[1] = 0xFF;
    st.stencil_vmask[0] = st.stencil_vmask[1] = 0xFF;
    st.ds[1] = 1; st.ds[2] = 2;
    st.poly[1] = 1; st.poly[2] = 2;
    for (int i = 0; i < 8; i++) { st.blend[i][1] = 2; st.blend[i][2] = 1; st.blend[i][3] = 2; st.blend[i][4] = 1; st.blend[i][5] = 1; st.blend[i][6] = 1; }
}

// ------------------------------------------------------------------ context / thread
static void *gl_ctx;
static SDL_Window *gl_win;
static pthread_t gl_thread;
static pthread_mutex_t gl_lock = PTHREAD_MUTEX_INITIALIZER;
static int gl_fails;
static int gl_major, gl_minor;  // (the context's version: Mesa's Panfrost gives 3.1 on the G31)
static wl_display *g_wl_display_of(SDL_Window *w) {
    return (wl_display *)SDL_GetPointerProperty(SDL_GetWindowProperties(w), SDL_PROP_WINDOW_WAYLAND_DISPLAY_POINTER, NULL);
}
static wl_surface *g_wl_surface_of(SDL_Window *w) {
    return (wl_surface *)SDL_GetPointerProperty(SDL_GetWindowProperties(w), SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER, NULL);
}
static EGLDisplay g_egl_dpy;
static EGLSurface g_egl_surf;
static EGLConfig g_egl_cfg;
static EGLint gl_major_e, gl_minor_e;
static EGLConfig cs_cfg[32];
static EGLint n_cfg;
static int gl_make_failLogged;
// (this Mesa's libGLESv2 starts returning GL_INVALID_ENUM from glCreateShader(GL_FRAGMENT_SHADER) once the game's
// first programs are built - present-time creations work: pre-create a pool at context creation and hand those out)
#define SHADER_POOL_N 16
#define PROG_POOL_N 16
static GLuint pool_fs[SHADER_POOL_N], pool_vs[SHADER_POOL_N], pool_prog[PROG_POOL_N];
static int pool_fs_n, pool_vs_n, pool_prog_n;
static int g_shader_ver = 300;
static uint32_t g_max_cb_vec4 = 4096;
static void arena_init(void);
static void idx_buf_init(void);
static void vbo_ring_init(void);
static void present_init(void);
static void hud_init(void);
static GLenum bf(uint8_t f);
static GLenum be(uint8_t e);

// ================================================================== GL state cache (opt MHGU_STATE_CACHE)
// Levels: 0 off | 1 +texture bindings | 2 +vertex attrib & array buffer | 3 +raster state | 4 +program & UBO bindings
// All draw-path state changes go through these wrappers; every external GL path that touches tracked state calls one of
// the sc_invalidate_*() functions so a stale entry can never be reused. Counters: hit[0..6]/miss[0..6].
//   0 prog | 1 tex bind | 2 active unit | 3 attrib | 4 vbo/eab bind | 5 raster | 6 ubo
typedef struct {
    uint8_t valid, enabled, is_int, norm;
    GLint size; GLenum type; GLsizei stride; const void *ptr; GLuint buf; GLuint divisor;
} ScAttr;
typedef struct {
    uint8_t blend_en[8]; GLenum blend_func[8][4]; GLenum blend_eq[8][2]; uint8_t color_mask[8]; float blend_color[4];
    int8_t depth_en, depth_mask, stencil_en, cull_en, poly_en, scissor_en, prim_restart, line_set;
    GLenum depth_func, cull_face, front_face;
    GLenum st_op[2][3]; GLenum st_func[2]; GLint st_ref[2]; GLuint st_vmask[2], st_wmask[2];
    float poly_fac, poly_units;
    GLint vp[4]; float drange[2]; GLint sc[4];
    uint8_t vp_v, dr_v, sc_v;
} ScRaster;
typedef struct {
    GLuint program;                 // 0xFFFFFFFF unknown
    int active_unit;                // -1 unknown
    GLuint tex[32][5];              // [unit][target slot] 0xFFFFFFFF unknown
    GLuint array_buf, elem_buf;     // 0xFFFFFFFF unknown
    ScAttr attr[32];
    ScRaster r;
    GLuint ub_buf[2][24]; intptr_t ub_off[2][24]; GLsizeiptr ub_size[2][24]; uint8_t ub_base[2][24]; // [0]=ubo [1]=ssbo
    uint64_t hit[8], miss[8];
} ScState;
static ScState g_sc;
static uint64_t g_attrptr_calls, g_mesh_vao_sw;
static GLuint g_cur_vao;  // (P3: current VAO; 0 = default VAO used by the state cache)
static int sc_mode(void) { static int m = -1; if (m < 0) { const char *e = getenv("MHGU_STATE_CACHE"); m = e ? atoi(e) : 4; if (m < 0) m = 0; if (m > 4) m = 4; } return m; }
#define SC_HIT(k)  do { g_sc.hit[k]++; } while (0)
#define SC_MISS(k) do { g_sc.miss[k]++; } while (0)
static void sc_clear_counters(void) { memset(g_sc.hit, 0, sizeof g_sc.hit); memset(g_sc.miss, 0, sizeof g_sc.miss); }
static void sc_invalidate_prog(void) { g_sc.program = 0xFFFFFFFFu; }
static void sc_invalidate_ubo(void) {
    for (int t = 0; t < 2; t++) for (int b = 0; b < 24; b++) { g_sc.ub_buf[t][b] = 0xFFFFFFFFu; g_sc.ub_base[t][b] = 0; }
}
static void sc_invalidate_tex(void) {
    g_sc.active_unit = -1;
    for (int u = 0; u < 32; u++) for (int t = 0; t < 5; t++) g_sc.tex[u][t] = 0xFFFFFFFFu;
}
static void sc_invalidate_attr(void) {
    for (int i = 0; i < 32; i++) g_sc.attr[i].valid = 0;
    g_sc.array_buf = 0xFFFFFFFFu;
    g_sc.elem_buf = 0xFFFFFFFFu;
}
static void sc_invalidate_raster(void) {
    memset(&g_sc.r, 0, sizeof g_sc.r);
    for (int i = 0; i < 8; i++) { g_sc.r.blend_en[i] = 0xFF; g_sc.r.color_mask[i] = 0xFF; }
    g_sc.r.depth_en = g_sc.r.depth_mask = g_sc.r.stencil_en = g_sc.r.cull_en = g_sc.r.poly_en = -1;
    g_sc.r.scissor_en = g_sc.r.prim_restart = -1;
    g_sc.r.depth_func = 0xFFFFFFFFu; g_sc.r.cull_face = 0xFFFFFFFFu; g_sc.r.front_face = 0xFFFFFFFFu;
    g_sc.r.poly_fac = g_sc.r.poly_units = -1e30f;
}
static void sc_invalidate_all(void) { sc_invalidate_prog(); sc_invalidate_ubo(); sc_invalidate_tex(); sc_invalidate_attr(); sc_invalidate_raster(); }
static void sc_bind_vao(GLuint v) {
    if (g_cur_vao == v) return;
    glBindVertexArray(v);
    g_cur_vao = v;
    g_mesh_vao_sw++;
}

static void sc_use_program(GLuint p) {
    if (sc_mode() >= 4) {
        if (g_sc.program == p) { SC_HIT(0); return; }
        SC_MISS(0);
    }
    glUseProgram(p);
    g_sc.program = p;
}
static int sc_tex_slot(GLenum target) {
    switch (target) {
    case GL_TEXTURE_2D: return 0;
    case GL_TEXTURE_3D: return 1;
    case GL_TEXTURE_2D_ARRAY: return 2;
    case GL_TEXTURE_CUBE_MAP: return 3;
    default: return -1;
    }
}
static void sc_active_tex(int unit) {
    if (sc_mode() >= 1) {
        if (g_sc.active_unit == unit) { SC_HIT(2); return; }
        SC_MISS(2);
        if (g_sc.active_unit < 0)
            for (int u = 0; u < 32; u++) for (int t = 0; t < 5; t++) g_sc.tex[u][t] = 0xFFFFFFFFu;
    }
    glActiveTexture(GL_TEXTURE0 + (GLenum)unit);
    g_sc.active_unit = unit;
}
static void sc_bind_tex(GLenum target, GLuint tex) {
    int sl = sc_tex_slot(target);
    if (sc_mode() >= 1) {
        if (sl >= 0 && g_sc.active_unit >= 0) {
            if (g_sc.tex[g_sc.active_unit][sl] == tex) { SC_HIT(1); return; }
            SC_MISS(1);
            glBindTexture(target, tex);
            g_sc.tex[g_sc.active_unit][sl] = tex;
            return;
        }
        SC_MISS(1);
    }
    glBindTexture(target, tex);
}
static void sc_bind_array_buffer(GLuint buf) {
    if (sc_mode() >= 2) {
        if (g_sc.array_buf == buf) { SC_HIT(4); return; }
        SC_MISS(4);
    }
    glBindBuffer(GL_ARRAY_BUFFER, buf);
    g_sc.array_buf = buf;
}
static void sc_bind_elem_buffer(GLuint buf) {
    if (sc_mode() >= 2) {
        if (g_sc.elem_buf == buf) { SC_HIT(4); return; }
        SC_MISS(4);
    }
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, buf);
    g_sc.elem_buf = buf;
}
// returns 1 on cache hit, 0 when GL calls were emitted (or 2 when caching is off)
static int sc_attr_apply(GLuint i, int enabled, int is_int, GLint size, GLenum type, GLboolean norm, GLsizei stride, const void *ptr, GLuint divisor) {
    if (i >= 32) {
        if (enabled) {
            glEnableVertexAttribArray(i);
            if (is_int) glVertexAttribIPointer(i, size, type, stride, ptr);
            else glVertexAttribPointer(i, size, type, norm, stride, ptr);
            glVertexAttribDivisor(i, divisor);
            g_attrptr_calls++;
        } else {
            glDisableVertexAttribArray(i);
            glVertexAttribPointer(i, size, type, norm, stride, ptr);
            g_attrptr_calls++;
        }
        return 2;
    }
    ScAttr *a = &g_sc.attr[i];
    uint8_t nb = (uint8_t)norm;
    if (sc_mode() >= 2) {
        if (a->valid && a->enabled == (uint8_t)enabled &&
            (!enabled || (a->is_int == (uint8_t)is_int && a->size == size && a->type == type && a->norm == nb &&
                          a->stride == stride && a->buf == g_sc.array_buf && a->divisor == divisor))) {
            if (!enabled || a->ptr == ptr) { SC_HIT(3); return 1; }
            // layout (enable/format/stride/buffer/divisor) unchanged, only the ring offset moved: one call instead of four
            if (is_int) glVertexAttribIPointer(i, size, type, stride, ptr);
            else glVertexAttribPointer(i, size, type, norm, stride, ptr);
            g_attrptr_calls++;
            a->ptr = ptr;
            SC_HIT(7);
            return 2;
        }
        SC_MISS(3);
    }
    if (enabled) {
        glEnableVertexAttribArray(i);
        if (is_int) glVertexAttribIPointer(i, size, type, stride, ptr);
        else glVertexAttribPointer(i, size, type, norm, stride, ptr);
        g_attrptr_calls++;
        glVertexAttribDivisor(i, divisor);
        a->valid = 1; a->enabled = 1; a->is_int = (uint8_t)is_int; a->size = size; a->type = type; a->norm = nb;
        a->stride = stride; a->ptr = ptr; a->buf = g_sc.array_buf; a->divisor = divisor;
    } else {
        glDisableVertexAttribArray(i);
        glVertexAttribPointer(i, size, type, norm, stride, ptr);
        g_attrptr_calls++;
        a->valid = 1; a->enabled = 0; a->is_int = 0; a->size = size; a->type = type; a->norm = nb;
        a->stride = stride; a->ptr = ptr; a->buf = g_sc.array_buf; a->divisor = 0;
    }
    return 0;
}
static void sc_set_blend_color(const float *c) {
    if (sc_mode() >= 3) {
        if (!memcmp(g_sc.r.blend_color, c, 16)) { SC_HIT(5); return; }
        SC_MISS(5);
    }
    glBlendColor(c[0], c[1], c[2], c[3]);
    memcpy(g_sc.r.blend_color, c, 16);
}
static void sc_set_blend_i(int i, int on, const uint8_t *b) {
    GLenum sf = bf(b[1]), df = bf(b[2]), sr = bf(b[3]), dr = bf(b[4]);
    GLenum eqr = be(b[5]), eqa = be(b[6]);
    if (sc_mode() >= 3) {
        int hit = (g_sc.r.blend_en[i] == (uint8_t)(on ? 1 : 0)) &&
                  (!on || (g_sc.r.blend_func[i][0] == sf && g_sc.r.blend_func[i][1] == df && g_sc.r.blend_func[i][2] == sr &&
                           g_sc.r.blend_func[i][3] == dr && g_sc.r.blend_eq[i][0] == eqr && g_sc.r.blend_eq[i][1] == eqa));
        if (hit) { SC_HIT(5); return; }
        SC_MISS(5);
    }
    if (on) {
        glBlendFuncSeparatei((GLuint)i, sf, df, sr, dr);
        glBlendEquationSeparatei((GLuint)i, eqr, eqa);
        glEnablei(GL_BLEND, (GLuint)i);
    } else glDisablei(GL_BLEND, (GLuint)i);
    g_sc.r.blend_en[i] = (uint8_t)(on ? 1 : 0);
    g_sc.r.blend_func[i][0] = sf; g_sc.r.blend_func[i][1] = df; g_sc.r.blend_func[i][2] = sr; g_sc.r.blend_func[i][3] = dr;
    g_sc.r.blend_eq[i][0] = eqr; g_sc.r.blend_eq[i][1] = eqa;
}
static void sc_set_colormask_i(int i, uint8_t wm) {
    if (sc_mode() >= 3) {
        if (g_sc.r.color_mask[i] == wm) { SC_HIT(5); return; }
        SC_MISS(5);
    }
    glColorMaski((GLuint)i, wm & 1, (wm >> 1) & 1, (wm >> 2) & 1, (wm >> 3) & 1);
    g_sc.r.color_mask[i] = wm;
}
static void sc_set_depth(int test, GLenum func, int mask) {
    if (sc_mode() >= 3) {
        if (g_sc.r.depth_en == (int8_t)test && g_sc.r.depth_mask == (int8_t)mask && (!test || g_sc.r.depth_func == func)) { SC_HIT(5); return; }
        SC_MISS(5);
    }
    if (test) {
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(func);
        glDepthMask(mask ? GL_TRUE : GL_FALSE);
    } else {
        glDisable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);
    }
    g_sc.r.depth_en = (int8_t)test; g_sc.r.depth_mask = (int8_t)mask; g_sc.r.depth_func = func;
}
static void sc_set_stencil(int active, const GLenum ops[2][3], const GLenum funcs[2], const GLint refs[2], const GLuint vm[2], const GLuint wm[2]) {
    if (sc_mode() >= 3) {
        int hit = (g_sc.r.stencil_en == (int8_t)active);
        if (hit && active)
            for (int f = 0; f < 2; f++)
                if (g_sc.r.st_func[f] != funcs[f] || g_sc.r.st_ref[f] != refs[f] || g_sc.r.st_vmask[f] != vm[f] ||
                    g_sc.r.st_wmask[f] != wm[f] || g_sc.r.st_op[f][0] != ops[f][0] || g_sc.r.st_op[f][1] != ops[f][1] || g_sc.r.st_op[f][2] != ops[f][2]) hit = 0;
        if (hit) { SC_HIT(5); return; }
        SC_MISS(5);
    }
    if (active) {
        glEnable(GL_STENCIL_TEST);
        for (int f = 0; f < 2; f++) {
            GLenum face = f ? GL_BACK : GL_FRONT;
            glStencilOpSeparate(face, ops[f][0], ops[f][1], ops[f][2]);
            glStencilFuncSeparate(face, funcs[f], refs[f], vm[f]);
            glStencilMaskSeparate(face, wm[f]);
        }
    } else glDisable(GL_STENCIL_TEST);
    g_sc.r.stencil_en = (int8_t)active;
    if (active) for (int f = 0; f < 2; f++) {
        g_sc.r.st_op[f][0] = ops[f][0]; g_sc.r.st_op[f][1] = ops[f][1]; g_sc.r.st_op[f][2] = ops[f][2];
        g_sc.r.st_func[f] = funcs[f]; g_sc.r.st_ref[f] = refs[f]; g_sc.r.st_vmask[f] = vm[f]; g_sc.r.st_wmask[f] = wm[f];
    }
}
static void sc_set_cull_poly(int cull_on, GLenum cull, GLenum front, int poly_on, float fac, float units) {
    if (sc_mode() >= 3) {
        int hit = (g_sc.r.cull_en == (int8_t)cull_on) && (!cull_on || (g_sc.r.cull_face == cull && g_sc.r.front_face == front)) &&
                  (g_sc.r.poly_en == (int8_t)poly_on) && (!poly_on || (g_sc.r.poly_fac == fac && g_sc.r.poly_units == units));
        if (hit) { SC_HIT(5); return; }
        SC_MISS(5);
    }
    if (cull_on) {
        glEnable(GL_CULL_FACE);
        glCullFace(cull);
        glFrontFace(front);
    } else glDisable(GL_CULL_FACE);
    if (poly_on) {
        glEnable(GL_POLYGON_OFFSET_FILL);
        glPolygonOffset(fac, units);
    } else glDisable(GL_POLYGON_OFFSET_FILL);
    g_sc.r.cull_en = (int8_t)cull_on; g_sc.r.cull_face = cull; g_sc.r.front_face = front;
    g_sc.r.poly_en = (int8_t)poly_on; g_sc.r.poly_fac = fac; g_sc.r.poly_units = units;
}
static void sc_line_width1(void) {
    if (sc_mode() >= 3) {
        if (g_sc.r.line_set) { SC_HIT(5); return; }
        SC_MISS(5);
    }
    glLineWidth(1.0f);
    g_sc.r.line_set = 1;
}
static void sc_set_view_scissor(const GLint vp[4], float zn, float zf, const GLint sc[4]) {
    if (sc_mode() >= 3) {
        if (g_sc.r.vp_v && g_sc.r.dr_v && g_sc.r.sc_v && g_sc.r.scissor_en == 1 &&
            !memcmp(g_sc.r.vp, vp, 16) && g_sc.r.drange[0] == zn && g_sc.r.drange[1] == zf && !memcmp(g_sc.r.sc, sc, 16)) {
            SC_HIT(5);
            return;
        }
        SC_MISS(5);
    }
    glViewport(vp[0], vp[1], vp[2], vp[3]);
    glDepthRangef(zn, zf);
    glEnable(GL_SCISSOR_TEST);
    glScissor(sc[0], sc[1], sc[2], sc[3]);
    memcpy(g_sc.r.vp, vp, 16); memcpy(g_sc.r.sc, sc, 16);
    g_sc.r.drange[0] = zn; g_sc.r.drange[1] = zf;
    g_sc.r.vp_v = g_sc.r.dr_v = g_sc.r.sc_v = 1; g_sc.r.scissor_en = 1;
}
static void sc_set_prim_restart(int on) {
    if (sc_mode() >= 3) {
        if (g_sc.r.prim_restart == (int8_t)on) { SC_HIT(5); return; }
        SC_MISS(5);
    }
    if (on) glEnable(0x8D69 /*GL_PRIMITIVE_RESTART_FIXED_INDEX*/);
    else glDisable(0x8D69);
    g_sc.r.prim_restart = (int8_t)on;
}
static void sc_bind_ubo_base(GLuint binding, GLuint buf) {
    if (sc_mode() >= 4 && binding < 24) {
        if (g_sc.ub_buf[0][binding] == buf && g_sc.ub_base[0][binding] == 1) { SC_HIT(6); return; }
        SC_MISS(6);
    }
    glBindBufferBase(GL_UNIFORM_BUFFER, binding, buf);
    if (binding < 24) { g_sc.ub_buf[0][binding] = buf; g_sc.ub_base[0][binding] = 1; g_sc.ub_off[0][binding] = 0; g_sc.ub_size[0][binding] = 0; }
}
static void sc_bind_range(GLenum target, GLuint binding, GLuint buf, GLintptr off, GLsizeiptr size) {
    int t = target == GL_UNIFORM_BUFFER ? 0 : 1;
    if (sc_mode() >= 4 && binding < 24) {
        if (!g_sc.ub_base[t][binding] && g_sc.ub_buf[t][binding] == buf && g_sc.ub_off[t][binding] == (intptr_t)off &&
            g_sc.ub_size[t][binding] == size) { SC_HIT(6); return; }
        SC_MISS(6);
    }
    glBindBufferRange(target, binding, buf, off, size);
    if (binding < 24) { g_sc.ub_base[t][binding] = 0; g_sc.ub_buf[t][binding] = buf; g_sc.ub_off[t][binding] = (intptr_t)off; g_sc.ub_size[t][binding] = size; }
}

// (Mali GLES: a D32F texture can be sampled, but it is not always attachable as a depth target
// (FBO status 0x8cd6 INCOMPLETE_ATTACHMENT). Probe once; fmt_gl() falls back to D24 when needed.)
static int g_d32f_renderable;
static void probe_d32f(void) {
    GLuint t = 0, fb = 0;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT32F, 4, 4);
    glGenFramebuffers(1, &fb);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fb);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, t, 0);
    glDrawBuffers(1, (GLenum[]){GL_NONE});
    g_d32f_renderable = glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    glBindTexture(GL_TEXTURE_2D, 0);
    glDeleteFramebuffers(1, &fb);
    glDeleteTextures(1, &t);
    while (glGetError()) {}
    LOG("[gles] depth32f renderable: %d\n", g_d32f_renderable);
    sc_invalidate_all();
}

// (diagnostic: which depth FBO shapes is this driver happy with?)
static void probe_depth_fbo(void) {
    static const GLint sizes[4][2] = {{1024, 3072}, {1024, 1024}, {2048, 2048}, {64, 64}};
    static const GLenum ifmts[2] = {GL_DEPTH_COMPONENT24, GL_DEPTH_COMPONENT16};
    GLint mts = 0, mrs = 0;
    glGetIntegerv(0x0D33 /* GL_MAX_TEXTURE_SIZE */, &mts);
    glGetIntegerv(0x84E8 /* GL_MAX_RENDERBUFFER_SIZE */, &mrs);
    LOG("[gles] max texture %d renderbuffer %d\n", mts, mrs);
    for (int f = 0; f < 2; f++)
        for (int s = 0; s < 4; s++) {
            GLuint t = 0, fb = 0;
            glGenTextures(1, &t); glBindTexture(GL_TEXTURE_2D, t);
            glTexStorage2D(GL_TEXTURE_2D, 1, ifmts[f], sizes[s][0], sizes[s][1]);
            GLenum e0 = glGetError();
            glGenFramebuffers(1, &fb); glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fb);
            glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, t, 0);
            glDrawBuffers(1, (GLenum[]){GL_NONE});
            LOG("[gles] probe depth fbo %x %dx%d: status %x texerr %x\n", ifmts[f], sizes[s][0], sizes[s][1],
                glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER), e0);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
            glDeleteFramebuffers(1, &fb); glDeleteTextures(1, &t);
        }
    {
        GLuint t = 0, fb = 0;
        glGenTextures(1, &t); glBindTexture(GL_TEXTURE_2D, t);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT24, 1024, 3072);
        glGenFramebuffers(1, &fb); glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fb);
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, t, 0);
        GLuint c = 0;
        glGenTextures(1, &c); glBindTexture(GL_TEXTURE_2D, c);
        glTexStorage2D(GL_TEXTURE_2D, 1, 0x8058 /* GL_RGBA8 */, 1024, 3072);
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, 0x8CE0 /* GL_COLOR_ATTACHMENT0 */, GL_TEXTURE_2D, c, 0);
        glDrawBuffers(1, (GLenum[]){0x8CE0});
        LOG("[gles] probe depth fbo D24 1024x3072 + RGBA8 colour: %x\n", glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER));
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0); glDeleteFramebuffers(1, &fb); glDeleteTextures(1, &t); glDeleteTextures(1, &c);
    }
    while (glGetError()) {}
    sc_invalidate_all();
}

// (the context is made on the thread that first needs it: the game's graphics thread calls
// nvnDeviceInitialize, and EGL contexts can be current on one thread only)
static GLuint idx_buf;  // (defined with the index ring below)
static void gl_make_current(void) {
    if (pthread_equal(gl_thread, pthread_self())) return;
    { static int entered; if (entered++ < 4) LOG("[gles] make_current: thread enter (ctx %p dpy %p)\n", gl_ctx, (void *)g_egl_dpy); }
    if (!gl_ctx) {
        // (SDL made the context attributes in ui.c: ES 3.1 on the window's own wl_egl_window)
        gl_ctx = SDL_GL_CreateContext(gl_win);
        if (!gl_ctx) { if (gl_make_failLogged++ < 3) LOG("[gles] SDL_GL_CreateContext failed\n"); return; }
        SDL_GL_SetSwapInterval(0);
        const char *v = (const char *)glGetString(GL_VERSION);
        LOG("[gles] context on the render thread: %s\n", v ? v : "?");
        {
            GLint ne = 0;
            glGetIntegerv(0x821D /* GL_NUM_EXTENSIONS */, &ne);
            int has_fl = 0, has_fl10 = 0, has_tq = 0;
            for (int i = 0; i < ne; i++) {
                const char *e = (const char *)glGetStringi(0x1F03 /* GL_EXTENSIONS */, (GLuint)i);
                if (!e) continue;
                if (strstr(e, "OES_texture_float_linear")) has_fl = 1;
                if (strstr(e, "OES_texture_half_float_linear")) has_fl10 = 1;
                if (strstr(e, "GL_EXT_disjoint_timer_query")) has_tq = 1;
            }
            if (has_tq) {
                pGetQuery64 = (PFNGLGETQUERYOBJECTUI64V)SDL_GL_GetProcAddress("glGetQueryObjectui64vEXT");
                if (!pGetQuery64) pGetQuery64 = (PFNGLGETQUERYOBJECTUI64V)SDL_GL_GetProcAddress("glGetQueryObjectui64v");
                g_tq_ok = pGetQuery64 != NULL;
            }
            pFenceSync = (PFNGLFENCESYNCPROC)SDL_GL_GetProcAddress("glFenceSync");
            pClientWaitSync = (PFNGLCLIENTWAITSYNCPROC)SDL_GL_GetProcAddress("glClientWaitSync");
            pDeleteSync = (PFNGLDELETESYNCPROC)SDL_GL_GetProcAddress("glDeleteSync");
            g_sync_ok = pFenceSync && pClientWaitSync && pDeleteSync;
            LOG("[gles] extensions %d: float_linear %d half_float_linear %d timer_query %d gpu_sync %d gpul %d\n",
                ne, has_fl, has_fl10, g_tq_ok, g_sync_ok, gpl_enabled());
            GLint lt = 0, lv = 0, lc = 0;
            glGetIntegerv(0x8872 /* GL_MAX_TEXTURE_IMAGE_UNITS */, &lt);
            glGetIntegerv(0x8B4C /* GL_MAX_VERTEX_TEXTURE_IMAGE_UNITS */, &lv);
            glGetIntegerv(0x8B4D /* GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS */, &lc);
            LOG("[gles] texture units: fragment %d vertex %d combined %d\n", lt, lv, lc);
        }
        sscanf(v ? v : "", "OpenGL ES %d.%d", &gl_major, &gl_minor);
        g_shader_ver = (gl_major > 3 || (gl_major == 3 && gl_minor >= 1)) ? 310 : 300;
        pool_fs_n = SHADER_POOL_N; pool_vs_n = SHADER_POOL_N; pool_prog_n = PROG_POOL_N;
        glGenTextures(1, (GLuint[]){0});  // (nop GL call to be sure the context works)
        glGenTextures(0, NULL);
        glGenTextures(1, (GLuint[]){0});
        for (int i = 0; i < SHADER_POOL_N; i++) { pool_fs[i] = glCreateShader(GL_FRAGMENT_SHADER); if (!pool_fs[i]) { pool_fs_n = i; break; } }
        for (int i = 0; i < SHADER_POOL_N; i++) { pool_vs[i] = glCreateShader(GL_VERTEX_SHADER); if (!pool_vs[i]) { pool_vs_n = i; break; } }
        for (int i = 0; i < PROG_POOL_N; i++) { pool_prog[i] = glCreateProgram(); if (!pool_prog[i]) { pool_prog_n = i; break; } }
        while (glGetError()) {}
        LOG("[gles] shader pool: %d fragment, %d vertex, %d programs\n", pool_fs_n, pool_vs_n, pool_prog_n);
        {
            GLint mub = 16384;
            glGetIntegerv(GL_MAX_UNIFORM_BLOCK_SIZE, &mub);
            g_max_cb_vec4 = (uint32_t)(mub / 16);
            if (g_max_cb_vec4 < 256) g_max_cb_vec4 = 256;
            GLint mubn = 36;
            glGetIntegerv(GL_MAX_UNIFORM_BUFFER_BINDINGS, &mubn);
            LOG("[gles] max uniform block %d bytes (%u vec4s), bindings %d\n", mub, g_max_cb_vec4, mubn);
        }
        arena_init();
        idx_buf_init();
        vbo_ring_init();
        present_init();
        probe_d32f();
        probe_depth_fbo();
        static const float zero[4] = {0, 0, 0, 1};
        for (int i = 0; i < 32; i++) {
            glDisableVertexAttribArray((GLuint)i);
            glVertexAttribPointer((GLuint)i, 4, GL_FLOAT, GL_FALSE, 0, zero);
        }
        sc_invalidate_all();
        g_cur_vao = 0;
        g_sc.elem_buf = idx_buf;
        g_sc.array_buf = 0;
        gl_thread = pthread_self();
        return;
    }
    if (!SDL_GL_MakeCurrent(gl_win, gl_ctx) && gl_make_failLogged++ < 3) {
        LOG("[gles] SDL_GL_MakeCurrent on a new thread failed\n");
        return;
    }
    gl_thread = pthread_self();
}

// (the context must not stay current: execute and present come from different game threads, and EGL allows one
// current thread only. Each entry point releases it when it is done.)
static void gl_release(void) {
    if (pthread_equal(gl_thread, pthread_self())) {
        SDL_GL_MakeCurrent(gl_win, NULL);
        memset(&gl_thread, 0, sizeof gl_thread);
    }
}

static void vklog(const char *what, uint32_t code) {
    if (gl_fails++ < 40) LOG("[gles] GL error %x from %s\n", code, what);
}
#define GLCHK(what) do { GLenum e_ = glGetError(); if (e_) vklog(what, e_); } while (0)

// ------------------------------------------------------------------ fixed-function tables (vulkan/exec.c's, GL side)
static GLenum bf(uint8_t f) {
    switch (f) {
    case 1: return GL_ZERO; case 2: return GL_ONE;
    case 3: return GL_SRC_COLOR; case 4: return GL_ONE_MINUS_SRC_COLOR;
    case 5: return GL_SRC_ALPHA; case 6: return GL_ONE_MINUS_SRC_ALPHA;
    case 7: return GL_DST_ALPHA; case 8: return GL_ONE_MINUS_DST_ALPHA;
    case 9: return GL_DST_COLOR; case 10: return GL_ONE_MINUS_DST_COLOR;
    case 11: return GL_SRC_ALPHA_SATURATE;
    case 0x10: return GL_SRC1_COLOR; case 0x11: return GL_ONE_MINUS_SRC1_COLOR;
    case 0x12: return GL_SRC1_ALPHA; case 0x13: return GL_ONE_MINUS_SRC1_ALPHA;
    case 0x61: return GL_CONSTANT_COLOR; case 0x62: return GL_ONE_MINUS_CONSTANT_COLOR;
    case 0x63: return GL_CONSTANT_ALPHA; case 0x64: return GL_ONE_MINUS_CONSTANT_ALPHA;
    default: return GL_ONE;
    }
}
static GLenum be(uint8_t e) {
    switch (e) {
    case 2: return GL_FUNC_SUBTRACT; case 3: return GL_FUNC_REVERSE_SUBTRACT;
    case 4: return GL_MIN; case 5: return GL_MAX;
    default: return GL_FUNC_ADD;
    }
}
static GLenum cf(uint8_t f) {
    switch (f) {
    case 1: return GL_NEVER; case 2: return GL_LESS; case 3: return GL_EQUAL;
    case 4: return GL_LEQUAL; case 5: return GL_GREATER; case 6: return GL_NOTEQUAL;
    case 7: return GL_GEQUAL; default: return GL_ALWAYS;
    }
}
// (shadow-sampler operand-order experiment: NVN/NVN-like APIs may compare texel-against-ref while GL/VK compare
// ref-against-texel; flipping turns > into < and <= into >=)
static uint8_t cf_flip(uint8_t f) {
    switch (f) {
    case 1: return 0; case 2: return 5; case 3: return 3; case 4: return 7;
    case 5: return 2; case 6: return 6; case 7: return 4; default: return 1;
    }
}
static GLenum so(uint8_t o) {
    switch (o) {
    case 2: return GL_ZERO; case 3: return GL_REPLACE; case 4: return GL_INCR;
    case 5: return GL_DECR; case 6: return GL_INVERT; case 7: return GL_INCR_WRAP;
    case 8: return GL_DECR_WRAP; default: return GL_KEEP;
    }
}
int gles_rt_kind(uint32_t f);  // 0 float, 1 int, 2 uint
int gles_rt_kind(uint32_t f) {
    switch (f) {
    case 0x27: case 0x2C: case 0x2F: case 0x3E: return 2;
    case 0x28: case 0x2D: case 0x30: return 1;
    default: return 0;
    }
}

// ================================================================== textures
typedef struct {
    GLuint tex;
    GLuint tex_alt;         // (opt tex_rename: second texture object for dynamic uploads, ping-ponged so the upload never targets storage the GPU is still reading)
    GLenum target;          // GL_TEXTURE_2D / _3D / _2D_ARRAY / _CUBE_MAP / _CUBE_MAP_ARRAY
    uint32_t width, height, depth, layers, levels;
    uint32_t phys_w, phys_h; // (experiment: MHGU_SCENE_RT_SCALE physical allocation size of the scene RT; 0 => same as width/height)
    uint32_t format;        // NVN format
    int bcn;                // BCN_* when the GPU has no BCn (decoded to RGBA8 / R8 / RG8)
    int astc;               // native ASTC blocks
    uint8_t expand_rgb;     // RGB8 -> RGBA8 on upload
    uint8_t alpha_one;      // swizzle alpha to 1 (RGBX-like formats)
    uint8_t rgba4;          // (exp P7: BCn atlas stored as RGBA4 for 4x lower texture bandwidth; opt MHGU_TEX_4444)
    uint8_t pal_rows;  // (opt tex_partial: 1024x64 RGBA32F palette had rows 1..63 all zero at the last upload)
    bool depth_fmt, srgb;
    bool uploaded, dynamic, gpu_owned, samples_ms;
    uint64_t data_hash, sample_hash;
    uint32_t checked_frame, full_frame;
    uint64_t wgen;
    uint64_t sampler_key;   // the sampler state last set on this texture
    uint64_t gpu_bytes;     // (diagnostic: estimated GL storage)
    int last_wf_frame;      // (diagnostic: g_frame_id of the last draw that rendered into this texture as RT)
    uint64_t last_wr_end_ns; // (diagnostic: plat_now_ns at the end of that draw)
} TexBackend;

#define TTEX_TAB 4096
static struct { NvnTexture *t; TexBackend *b; } ttab[TTEX_TAB];
static int ttab_n;
static uint64_t g_tex_bytes;   // (diagnostic: sum of the GL textures' estimated storage)
static int g_tex_n, g_prog_n;

static TexBackend *tex_backend(NvnTexture *t) {
    if (t->backend) return t->backend;  // (opt P5: O(1) fast path; the old linear ttab scan ran on every texture bind)
    for (int i = 0; i < ttab_n; i++)
        if (ttab[i].t == t) return ttab[i].b;
    TexBackend *b = calloc(1, sizeof *b);
    if (ttab_n < TTEX_TAB) { ttab[ttab_n].t = t; ttab[ttab_n].b = b; ttab_n++; }
    t->backend = b;
    return b;
}

bool renderer_format_is_depth(uint32_t f) { return f >= 0x31 && f <= 0x36; }
bool renderer_format_has_stencil(uint32_t f) { return f == 0x31 || f == 0x35 || f == 0x36; }

// NVN format -> GL internal format (+ format/type for uploads, or compressed)
typedef struct { GLint internal; GLenum format, type; int compressed; } GlFmt;
static GlFmt fmt_gl(uint32_t f) {
    switch (f) {
    case 0x01: return (GlFmt){GL_R8, GL_RED, GL_UNSIGNED_BYTE};
    case 0x02: return (GlFmt){GL_R8_SNORM, GL_RED, GL_BYTE};
    case 0x03: return (GlFmt){GL_R8UI, GL_RED_INTEGER, GL_UNSIGNED_BYTE};
    case 0x04: return (GlFmt){GL_R8I, GL_RED_INTEGER, GL_BYTE};
    case 0x05: return (GlFmt){GL_R16F, GL_RED, GL_HALF_FLOAT};
    case 0x06: return (GlFmt){GL_R16, GL_RED, GL_UNSIGNED_SHORT};
    case 0x07: return (GlFmt){GL_R16_SNORM, GL_RED, GL_SHORT};
    case 0x08: return (GlFmt){GL_R16UI, GL_RED_INTEGER, GL_UNSIGNED_SHORT};
    case 0x09: return (GlFmt){GL_R16I, GL_RED_INTEGER, GL_SHORT};
    case 0x0A: return (GlFmt){GL_R32F, GL_RED, GL_FLOAT};
    case 0x0B: return (GlFmt){GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT};
    case 0x0C: return (GlFmt){GL_R32I, GL_RED_INTEGER, GL_INT};
    case 0x0D: return (GlFmt){GL_RG8, GL_RG, GL_UNSIGNED_BYTE};
    case 0x0E: return (GlFmt){GL_RG8_SNORM, GL_RG, GL_BYTE};
    case 0x0F: return (GlFmt){GL_RG8UI, GL_RG_INTEGER, GL_UNSIGNED_BYTE};
    case 0x10: return (GlFmt){GL_RG8I, GL_RG_INTEGER, GL_BYTE};
    case 0x11: return (GlFmt){GL_RG16F, GL_RG, GL_HALF_FLOAT};
    case 0x12: return (GlFmt){GL_RG16, GL_RG, GL_UNSIGNED_SHORT};
    case 0x13: return (GlFmt){GL_RG16_SNORM, GL_RG, GL_SHORT};
    case 0x14: return (GlFmt){GL_RG16UI, GL_RG_INTEGER, GL_UNSIGNED_SHORT};
    case 0x15: return (GlFmt){GL_RG16I, GL_RG_INTEGER, GL_SHORT};
    case 0x16: return (GlFmt){GL_RG32F, GL_RG, GL_FLOAT};
    case 0x17: return (GlFmt){GL_RG32UI, GL_RG_INTEGER, GL_UNSIGNED_INT};
    case 0x18: return (GlFmt){GL_RG32I, GL_RG_INTEGER, GL_INT};
    case 0x19: return (GlFmt){GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, 0};  // RGB8: expanded (alpha_one)
    case 0x25: return (GlFmt){GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE};
    case 0x26: return (GlFmt){GL_RGBA8_SNORM, GL_RGBA, GL_BYTE};
    case 0x27: return (GlFmt){GL_RGBA8UI, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE};
    case 0x28: return (GlFmt){GL_RGBA8I, GL_RGBA_INTEGER, GL_BYTE};
    case 0x29: return (GlFmt){GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT};
    case 0x2A: return (GlFmt){GL_RGBA16, GL_RGBA, GL_UNSIGNED_SHORT};
    case 0x2B: return (GlFmt){GL_RGBA16_SNORM, GL_RGBA, GL_SHORT};
    case 0x2C: return (GlFmt){GL_RGBA16UI, GL_RGBA_INTEGER, GL_UNSIGNED_SHORT};
    case 0x2D: return (GlFmt){GL_RGBA16I, GL_RGBA_INTEGER, GL_SHORT};
    case 0x2E: return (GlFmt){GL_RGBA32F, GL_RGBA, GL_FLOAT};
    case 0x2F: return (GlFmt){GL_RGBA32UI, GL_RGBA_INTEGER, GL_UNSIGNED_INT};
    case 0x30: return (GlFmt){GL_RGBA32I, GL_RGBA_INTEGER, GL_INT};
    case 0x31: return (GlFmt){GL_STENCIL_INDEX8, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE};
    case 0x32: return (GlFmt){GL_DEPTH_COMPONENT16, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT};
    case 0x33: return (GlFmt){GL_DEPTH_COMPONENT24, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT};
    case 0x34: return g_d32f_renderable ? (GlFmt){GL_DEPTH_COMPONENT32F, GL_DEPTH_COMPONENT, GL_FLOAT}
                                        : (GlFmt){GL_DEPTH_COMPONENT24, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT};
    case 0x35: return (GlFmt){GL_DEPTH24_STENCIL8, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8};
    case 0x36: return (GlFmt){GL_DEPTH32F_STENCIL8, GL_DEPTH_STENCIL, GL_FLOAT_32_UNSIGNED_INT_24_8_REV};
    case 0x37: return (GlFmt){GL_SRGB8_ALPHA8, GL_RGBA, GL_UNSIGNED_BYTE, 0};
    case 0x38: return (GlFmt){GL_SRGB8_ALPHA8, GL_RGBA, GL_UNSIGNED_BYTE};
    case 0x39: return (GlFmt){GL_RGBA4, GL_RGBA, GL_UNSIGNED_SHORT_4_4_4_4};
    case 0x3A: case 0x3C: return (GlFmt){GL_RGB565, GL_RGB, GL_UNSIGNED_SHORT_5_6_5};
    case 0x3B: return (GlFmt){GL_RGB5_A1, GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1};
    case 0x3D: return (GlFmt){GL_RGB10_A2, GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV};
    case 0x3E: return (GlFmt){GL_RGB10_A2UI, GL_RGBA_INTEGER, GL_UNSIGNED_INT_2_10_10_10_REV};
    case 0x3F: return (GlFmt){GL_R11F_G11F_B10F, GL_RGB, GL_UNSIGNED_INT_10F_11F_11F_REV};
    case 0x40: return (GlFmt){GL_RGB9_E5, GL_RGB, GL_UNSIGNED_INT_5_9_9_9_REV};
    // BC1-3 / BC7 / BC6H: no hardware support on Mali -> CPU decode into RGBA8
    case 0x41: case 0x42: case 0x43: case 0x44: case 0x45: case 0x46: case 0x47: case 0x48:
    case 0x4D: case 0x4E: case 0x4F: case 0x50:
        return (GlFmt){GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE};
    case 0x49: case 0x4A: return (GlFmt){GL_R8, GL_RED, GL_UNSIGNED_BYTE};    // BC4
    case 0x4B: case 0x4C: return (GlFmt){GL_RG8, GL_RG, GL_UNSIGNED_BYTE};    // BC5
    case 0x6D: return (GlFmt){GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, 0};
    case 0x71: return (GlFmt){GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT, 0};
    case 0x76: return (GlFmt){GL_RGBA32F, GL_RGBA, GL_FLOAT, 0};
    case 0x98: case 0x99: return (GlFmt){GL_RGBA8, GL_BGRA, GL_UNSIGNED_BYTE};
    case 0x9A: case 0x9B: return (GlFmt){GL_SRGB8_ALPHA8, GL_BGRA, GL_UNSIGNED_BYTE};
    default:
        if (f >= 0x79 && f <= 0x94) return (GlFmt){0, GL_RGBA, GL_UNSIGNED_BYTE, 1};  // ASTC: native
        return (GlFmt){GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE};
    }
}
static GLenum astc_internal(uint32_t f) {
    static const GLenum tab[14] = {
        0x93B0, 0x93B1, 0x93B2, 0x93B3, 0x93B4, 0x93B5, 0x93B6, 0x93B7, 0x93B8, 0x93B9, 0x93BA, 0x93BB, 0x93BC, 0x93BD};
    static const GLenum srgb[14] = {
        0x93E0, 0x93E1, 0x93E2, 0x93E3, 0x93E4, 0x93E5, 0x93E6, 0x93E7, 0x93E8, 0x93E9, 0x93EA, 0x93EB, 0x93EC, 0x93ED};
    int i = (f & 0xFF) - 0x79;
    i = i < 14 ? i : 0;
    return f >= 0x87 ? srgb[i] : tab[i];
}
static int bcn_kind_of(uint32_t f) {
    switch (f) {
    case 0x41: case 0x42: case 0x45: case 0x46: return BCN_BC1;
    case 0x43: case 0x47: return BCN_BC2;
    case 0x44: case 0x48: return BCN_BC3;
    case 0x49: return BCN_BC4U; case 0x4A: return BCN_BC4S;
    case 0x4B: return BCN_BC5U; case 0x4C: return BCN_BC5S;
    case 0x4D: case 0x4E: case 0x4F: case 0x50: return BCN_BC3;  // BC7/BC6H approximated as BC3 (rare: UI etc.)
    default: return BCN_NONE;
    }
}

static uint64_t hash_mem(const uint8_t *p, uint64_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint64_t i = 0; i < n; i++) { h ^= p[i]; h *= 0x100000001B3ull; }
    return h ? h : 1;
}
static uint64_t hash_sample(const uint8_t *p, uint64_t n) {
    // (512 spread-out probes was 4096 until 2026-12-19: 4096 cold cache-line reads per probed texture cost ms/frame on the A53)
    uint64_t h = 0xcbf29ce484222325ull, step = n / 512 + 1;
    for (uint64_t i = 0; i < n; i += step) { h ^= p[i]; h *= 0x100000001B3ull; }
    return h ? h : 1;
}

static GLenum gl_target_of(NvnTexture *t) {
    switch (t->target) {
    case 0: case 3: return GL_TEXTURE_2D;        // 1D / 1D array -> 2D
    case 2: return GL_TEXTURE_3D;
    case 8: return GL_TEXTURE_CUBE_MAP;
    case 9: return GL_TEXTURE_CUBE_MAP_ARRAY;
    case 4: case 6: return GL_TEXTURE_2D_ARRAY;
    default: return GL_TEXTURE_2D;
    }
}

// (object state + storage for texture name `tex` of b's shape; tex may be b->tex or an alternate object sharing the same layout)
static float scene_rt_scale(void) {
    const char *e = getenv("MHGU_SCENE_RT_SCALE");
    if (!e) return 1.0f;
    float s = (float)atof(e);
    return (s > 0.05f && s < 1.0f) ? s : 1.0f;
}
static uint32_t scene_rt_addr(void) {
    const char *e = getenv("MHGU_SCENE_RT_ADDR");
    return (uint32_t)strtoul(e ? e : "36940200", NULL, 16);
}
static float mask_rt_scale(void) {
    const char *e = getenv("MHGU_MASK_RT_SCALE");
    if (!e) return 1.0f;
    float s = (float)atof(e);
    return (s > 0.2f && s < 1.0f) ? s : 1.0f;
}
static void tex_gl_setup(TexBackend *b, GLuint tex) {
    GlFmt g = fmt_gl(b->format);
    uint32_t tw = b->phys_w ? b->phys_w : b->width, th = b->phys_h ? b->phys_h : b->height, depth = b->depth, layers = b->layers;
    GLint maxlevels = (GLint)b->levels;
    sc_bind_tex(b->target, tex);
    {  // (GL_TEXTURE_SWIZZLE_R..A are per-channel; RGBA takes a 4-vector: the old RGBA+i loop set invalid enums)
        GLint sw[4] = {GL_RED, GL_GREEN, GL_BLUE, GL_ALPHA};
        if (b->alpha_one) sw[3] = GL_ONE;
        glTexParameteriv(b->target, GL_TEXTURE_SWIZZLE_RGBA, sw);
    }
    glTexParameteri(b->target, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(b->target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(b->target, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(b->target, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(b->target, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    if (b->astc) {
        GLenum ci = astc_internal(b->format);
        if (b->target == GL_TEXTURE_2D) glTexStorage2D(GL_TEXTURE_2D, maxlevels, ci, tw, th);
        else glTexStorage3D(GL_TEXTURE_2D_ARRAY, maxlevels, ci, tw, th, layers);
    } else if (b->target == GL_TEXTURE_2D) {
        glTexStorage2D(GL_TEXTURE_2D, maxlevels, b->rgba4 ? GL_RGBA4 : g.internal, tw, th);
    } else if (b->target == GL_TEXTURE_3D) {
        glTexStorage3D(GL_TEXTURE_3D, maxlevels, b->rgba4 ? GL_RGBA4 : g.internal, tw, th, depth);
    } else if (b->target == GL_TEXTURE_2D_ARRAY) {
        glTexStorage3D(GL_TEXTURE_2D_ARRAY, maxlevels, b->rgba4 ? GL_RGBA4 : g.internal, tw, th, layers);
    } else {
        glTexStorage2D(GL_TEXTURE_CUBE_MAP, maxlevels, b->rgba4 ? GL_RGBA4 : g.internal, tw, th);
    }
    b->sampler_key = ~0ull;
}

static void tex_create(NvnTexture *t, TexBackend *b) {
    GlFmt g = fmt_gl(t->format);
    uint32_t tw = t->width ? t->width : 1, th = t->height ? t->height : 1;
    uint32_t layers = 1, depth = 1;
    switch (t->target) {
    case 2: depth = t->depth ? t->depth : 1; break;
    case 3: layers = th; th = 1; break;
    case 4: case 6: layers = t->depth ? t->depth : 1; break;
    case 8: layers = 6; break;
    case 9: layers = t->depth ? t->depth : 6; break;
    default: break;
    }
    uint32_t levels = t->levels ? t->levels : 1;
    { uint32_t m = 1, sz = tw > th ? tw : th; if (depth > sz) sz = depth;
      while (sz > 1) { sz >>= 1; m++; }
      if (levels > m) levels = m; }
    b->target = gl_target_of(t);
    b->format = t->format;
    b->width = tw; b->height = th; b->depth = depth; b->layers = layers; b->levels = levels;
    b->phys_w = tw; b->phys_h = th;
    if (b->target == GL_TEXTURE_2D && (uint32_t)t->addr == scene_rt_addr()) {
        float s = scene_rt_scale();
        if (s < 1.0f) {
            b->phys_w = (uint32_t)((float)tw * s + 0.5f); if (!b->phys_w) b->phys_w = 1;
            b->phys_h = (uint32_t)((float)th * s + 0.5f); if (!b->phys_h) b->phys_h = 1;
            LOG("[gles] scene rt scale %.2f: addr %llx phys %ux%u (logical %ux%u)\n", s, (unsigned long long)t->addr, b->phys_w, b->phys_h, tw, th);
        }
    }
    if (b->target == GL_TEXTURE_2D && (uint32_t)t->addr == 0x36fd0200u) {
        float s = mask_rt_scale();
        if (s < 1.0f) {
            b->phys_w = (uint32_t)((float)tw * s + 0.5f); if (!b->phys_w) b->phys_w = 1;
            b->phys_h = (uint32_t)((float)th * s + 0.5f); if (!b->phys_h) b->phys_h = 1;
            LOG("[gles] mask rt scale %.2f: addr %llx phys %ux%u (logical %ux%u)\n", s, (unsigned long long)t->addr, b->phys_w, b->phys_h, tw, th);
        }
    }
    b->depth_fmt = renderer_format_is_depth(t->format);
    b->srgb = t->format == 0x37 || t->format == 0x38 || t->format == 0x9A || t->format == 0x9B || t->format >= 0x87;
    b->expand_rgb = t->format == 0x19;
    b->alpha_one = t->format == 0x19 || t->format == 0x6D || t->format == 0x71 || t->format == 0x76 || t->format == 0x98 || t->format == 0x9A || t->format == 0x6D;
    b->astc = g.compressed;
    b->bcn = bcn_kind_of(t->format);
    if (b->target == GL_TEXTURE_2D && tw == 1024 && th == 1024 &&
        ((b->bcn == BCN_BC3 && (uint32_t)t->addr == 0x3e4a0200u) || (b->bcn == BCN_BC1 && (uint32_t)t->addr == 0x3efa0200u))) {
        const char *e4 = getenv("MHGU_TEX_4444");
        if (e4 && atoi(e4)) { b->rgba4 = 1; LOG("[gles] tex4444: fmt %x addr %llx -> RGBA4\n", t->format, (unsigned long long)t->addr); }
    }
    glGenTextures(1, &b->tex);
    tex_gl_setup(b, b->tex);
    {  // (diagnostic: GPU storage estimate by the internal format's texel size)
        int bpp = 4;
        switch (g.internal) {
        case GL_R8: case GL_R8_SNORM: case GL_R8UI: case GL_R8I: case GL_STENCIL_INDEX8: bpp = 1; break;
        case GL_RG8: case GL_RG8_SNORM: case GL_RG8UI: case GL_RG8I: case GL_R16: case GL_R16F:
        case GL_R16_SNORM: case GL_R16UI: case GL_R16I: case GL_DEPTH_COMPONENT16: bpp = 2; break;
        case GL_RG16: case GL_RG16F: case GL_RG16_SNORM: case GL_RG16UI: case GL_RG16I:
        case GL_R32F: case GL_RGBA4: case GL_RGB565: case GL_RGB5_A1: bpp = 4; break;
        case GL_R32UI: case GL_R32I: case GL_RG32F: case GL_RGBA16: case GL_RGBA16F: case GL_RGBA16_SNORM: bpp = 8; break;
        case GL_RGBA32F: case GL_RGBA16UI: case GL_RGBA16I: bpp = 16; break;
        case GL_DEPTH32F_STENCIL8: bpp = 8; break;
        case GL_DEPTH_COMPONENT24: case GL_DEPTH24_STENCIL8: case GL_DEPTH_COMPONENT32F: bpp = 4; break;
        default: break;  // RGBA8, sRGB8, BCn -> RGBA8, ASTC..., RGB10 etc.
        }
        if (b->astc) bpp = 1;  // (block data, roughly)
        uint64_t tl = 0;
        for (uint32_t lv = 0; lv < levels; lv++) {
            uint32_t w = tw >> lv, h = th >> lv;
            tl += (uint64_t)(w ? w : 1) * (h ? h : 1) * depth * layers * (uint64_t)bpp;
        }
        b->gpu_bytes = tl;
        g_tex_bytes += tl;
        g_tex_n++;
    }
}

// upload one level / layer from guest memory (deswizzled), into b's storage
static void tex_upload_level(TexBackend *b, NvnTexture *t, uint32_t layer, uint32_t lv, const uint8_t *src, bool linear) {
    uint64_t tl0 = plat_now_ns();
    const FormatInfo *fi = t->layout.fmt;
    LevelLayout l = tegra_level(&t->layout, lv);
    uint32_t w = l.w, h = l.h;
    if (w > b->width >> lv && (b->width >> lv)) w = b->width >> lv;
    if (h > b->height >> lv && (b->height >> lv)) h = b->height >> lv;
    uint32_t wb = l.wb, hb = l.hb, bpb = fi ? fi->bpb : 4;
    if (b->astc) {
        uint32_t row = wb * 16;
        uint8_t *lin = malloc((uint64_t)row * hb);
        if (linear) for (uint32_t y = 0; y < hb; y++) memcpy(lin + (uint64_t)y * row, src + (uint64_t)y * t->stride, row);
        else tegra_deswizzle(src, lin, wb, hb, 1, 16, l.block_height_log2, l.block_depth_log2);
        uint64_t tgs = plat_now_ns(); g_perf_txprep_ns += tgs - tl0;
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        GLenum ci = astc_internal(t->format);
        uint32_t bw = fi ? fi->bw : 4, bh = fi ? fi->bh : 4;
        if (b->target == GL_TEXTURE_2D)
            glCompressedTexSubImage2D(GL_TEXTURE_2D, lv, 0, 0, (w + bw - 1) / bw * bw, (h + bh - 1) / bh * bh, ci, row * hb, lin);
        else
            glCompressedTexSubImage3D(GL_TEXTURE_2D_ARRAY, lv, 0, 0, layer, (w + bw - 1) / bw * bw, (h + bh - 1) / bh * bh, 1, ci, row * hb, lin);
        g_perf_txsub_ns += plat_now_ns() - tgs; g_tx_bytes += (uint64_t)row * hb;
        free(lin);
        return;
    }
    if (b->bcn) {
        uint32_t row = wb * bpb;
        uint8_t *blocks = malloc((uint64_t)row * hb);
        if (linear) for (uint32_t y = 0; y < hb; y++) memcpy(blocks + (uint64_t)y * row, src + (uint64_t)y * t->stride, row);
        else tegra_deswizzle(src, blocks, wb, hb, 1, bpb, l.block_height_log2, l.block_depth_log2);
        uint32_t tn = bcn_texel_size(b->bcn);
        uint8_t *out = malloc((uint64_t)l.w * l.h * tn);
        bcn_decode(b->bcn, blocks, l.w, l.h, out);
        free(blocks);
        uint64_t tgs = plat_now_ns(); g_perf_txprep_ns += tgs - tl0;
        GLenum dformat = b->bcn == BCN_BC4U || b->bcn == BCN_BC4S ? GL_RED : b->bcn == BCN_BC5U || b->bcn == BCN_BC5S ? GL_RG : GL_RGBA;
        GLenum dtype = GL_UNSIGNED_BYTE;
        void *up = out;
        uint16_t *o16 = NULL;
        if (b->rgba4) {
            uint32_t n = (uint32_t)l.w * l.h;
            o16 = malloc((uint64_t)n * 2);
            for (uint32_t i = 0; i < n; i++) {
                uint16_t r = (uint16_t)(out[i * 4] >> 4), g2 = (uint16_t)(out[i * 4 + 1] >> 4);
                uint16_t b2 = (uint16_t)(out[i * 4 + 2] >> 4), a = (uint16_t)(out[i * 4 + 3] >> 4);
                o16[i] = (uint16_t)((r << 12) | (g2 << 8) | (b2 << 4) | a);
            }
            up = o16; dtype = GL_UNSIGNED_SHORT_4_4_4_4;
        }
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        if (b->target == GL_TEXTURE_2D)
            glTexSubImage2D(GL_TEXTURE_2D, lv, 0, 0, l.w, l.h, dformat, dtype, up);
        else
            glTexSubImage3D(GL_TEXTURE_2D_ARRAY, lv, 0, 0, layer, l.w, l.h, 1, dformat, dtype, up);
        g_perf_txsub_ns += plat_now_ns() - tgs; g_tx_bytes += (uint64_t)l.w * l.h * tn;
        free(o16); free(out);
        return;
    }
    uint32_t row = wb * bpb;
    uint64_t sz = (uint64_t)row * hb * l.d;
    uint8_t *lin = malloc(sz);
    if (linear) {
        for (uint32_t y = 0; y < hb; y++) memcpy(lin + (uint64_t)y * row, src + (uint64_t)y * t->stride, row);
    } else {
        tegra_deswizzle(src, lin, wb, hb, l.d, bpb, l.block_height_log2, l.block_depth_log2);
    }
    if (b->expand_rgb) {  // RGB8 -> RGBA8
        uint8_t *o = malloc((uint64_t)wb * 4 * hb * l.d);
        uint64_t n = (uint64_t)wb * hb * l.d;
        for (uint64_t i = 0; i < n; i++) { o[i * 4] = lin[i * 3]; o[i * 4 + 1] = lin[i * 3 + 1]; o[i * 4 + 2] = lin[i * 3 + 2]; o[i * 4 + 3] = 255; }
        free(lin);
        lin = o;
        row = wb * 4; bpb = 4;
    }
    uint64_t tgs = plat_now_ns(); g_perf_txprep_ns += tgs - tl0;
    GLenum gformat, gtype;
    GlFmt g = fmt_gl(b->format);
    gformat = g.format; gtype = g.type;
    if (gformat == GL_BGRA) gformat = GL_RGBA;  // swizzle handles the byte order: no (GL swizzle can't reorder bytes; BGRA upload is native in ES3)
    glPixelStorei(GL_UNPACK_ROW_LENGTH, (GLint)(row / bpb));
    if (b->target == GL_TEXTURE_2D)
        glTexSubImage2D(GL_TEXTURE_2D, lv, 0, 0, w, h, gformat, gtype, lin);
    else if (b->target == GL_TEXTURE_3D)
        glTexSubImage3D(GL_TEXTURE_3D, lv, 0, 0, 0, w, h, l.d, gformat, gtype, lin);
    else if (b->target == GL_TEXTURE_2D_ARRAY)
        glTexSubImage3D(GL_TEXTURE_2D_ARRAY, lv, 0, 0, layer, w, h, 1, gformat, gtype, lin);
    else {
        for (int f = 0; f < 6; f++) glTexSubImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + f, lv, 0, 0, w, h, gformat, gtype, lin);
    }
    g_perf_txsub_ns += plat_now_ns() - tgs; g_tx_bytes += (uint64_t)w * h * l.d * bpb;
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    free(lin);
}

// (diagnostic: per-window count of real GL texture re-uploads, grouped by NvnTexture)
static struct { NvnTexture *t; uint32_t cnt, w, h, fmt; uint64_t addr; } g_txup[24];
static uint32_t g_txup_n, g_txup_total, g_txup_other;
static void texup_stat(NvnTexture *t, TexBackend *b) {
    g_txup_total++;
    for (uint32_t i = 0; i < g_txup_n; i++)
        if (g_txup[i].t == t) { g_txup[i].cnt++; return; }
    if (g_txup_n < 24) {
        g_txup[g_txup_n].t = t; g_txup[g_txup_n].cnt = 1;
        g_txup[g_txup_n].w = b->width; g_txup[g_txup_n].h = b->height;
        g_txup[g_txup_n].fmt = t->format; g_txup[g_txup_n].addr = (uint64_t)t->addr; g_txup_n++;
    } else g_txup_other++;
}
static void fbo_cache_invalidate_tex(NvnTexture *t);
static void tex_upload(NvnTexture *t, TexBackend *b) {
    uint64_t tw0 = plat_now_ns();
    g_stat_texup++;
#define TXU_RET() do { g_perf_txe_ns += plat_now_ns() - tw0; return; } while (0)
    if (!t->addr || t->target == 10) TXU_RET();
    uint64_t frame = g_present_count;
    if (b->uploaded && b->checked_frame == frame + 1) TXU_RET();
    if (b->uploaded && !b->dynamic && ((frame + ((uintptr_t)b >> 6)) & 7)) TXU_RET();
    const FormatInfo *fi = t->layout.fmt;
    if (!fi || !fi->bpb) TXU_RET();
    uint64_t total = tegra_total_size(&t->layout);
    b->checked_frame = frame + 1;
    if (t->flags & 0x10) b->dynamic = true;
    const uint8_t *mem = (const uint8_t *)G2H((uint32_t)t->addr);
    bool full = b->dynamic || !b->uploaded;
    if (!full) {
        uint64_t sh = hash_sample(mem, total);
        if (sh == b->sample_hash) TXU_RET();
    }
    uint64_t th0 = plat_now_ns();
    uint64_t h;
    if (b->dynamic && g_ro.tex_nohash) {
        // (opt tex_nohash: a texture rebuilt every frame gets a new sample hash; the full-buffer pass is wasted CPU)
        uint64_t sh = hash_sample(mem, total);
        b->sample_hash = sh;
        h = sh ? sh : 1;
    } else {
        h = hash_mem(mem, total);
        b->sample_hash = hash_sample(mem, total);
    }
    g_perf_txh_ns += plat_now_ns() - th0;
    b->full_frame = frame;
    if (b->uploaded && h == b->data_hash) TXU_RET();
    if (b->uploaded && h != b->data_hash) b->dynamic = true;
    b->data_hash = h;
    // (opt tex_partial: the 4 rotating 1024x64 RGBA32F skinning palettes are 1 MB each, but in the village
    //  only rows 0..1 (2 * 1024 vec4 = 512 mat4, 32 KB) are non-zero; rows 2..63 are zero every frame. Uploading
    //  all 64 rows cost ~5 ms/frame CPU. First upload is full to zero-initialise the texture; after that only
    //  rows 0..max(cur_rows, prev_rows) are uploaded directly from guest memory (prev_rows makes a shrinking
    //  non-zero span clear its old rows too). This also skips the rename ping-pong because the partial update
    //  targets one texture object. MHGU_TEX_PARTIAL=0 restores full uploads.)
    const char *popt = getenv("MHGU_TEX_PARTIAL");
    int pal_elig = (!popt || atoi(popt)) && b->target == GL_TEXTURE_2D && b->width == 1024 && b->height == 64 &&
                   t->format == 0x2e && (t->flags & 0x10) && b->layers == 1 && b->levels == 1;
    int pal_cur_rows = 2;
    if (pal_elig) {
        uint32_t st = t->stride ? (uint32_t)t->stride : 1024u * 16u;
        for (int y = 2; y < 64; y++) {
            const uint64_t *rp = (const uint64_t *)(mem + (size_t)y * st);
            uint64_t o = 0;
            for (int x = 0; x < 2048; x++) o |= rp[x];
            if (o) pal_cur_rows = y + 1;
        }
    }
    int pal_partial = pal_elig && b->uploaded && t->stride >= 1024u * 16u;
    if (getenv("MHGU_PALLOG") && b->width == 1024 && b->height == 64 && t->format == 0x2e) {
        static int pdbg;
        if (pdbg++ < 16)
            LOG("[gles] paldbg flags %x target %x/%x layers %u/%u levels %u/%u up %d prevrows %d currows %d elig %d partial %d stride %u\n",
                t->flags, (unsigned)t->target, (unsigned)b->target, b->layers, t->layout.layers, b->levels, t->layout.levels,
                (int)b->uploaded, (int)b->pal_rows, pal_cur_rows, pal_elig, pal_partial, t->stride);
    }
    if (g_ro.tex_rename && b->uploaded && !pal_partial && !pal_elig) {
        // (opt tex_rename: upload into the alternate texture object instead of the one the GPU may still be sampling;
        //  the old object is reused two uploads later, by which time the GPU is long done with it)
        uint64_t tr0 = plat_now_ns();
        fbo_cache_invalidate_tex(t);
        if (!b->tex_alt) {
            glGenTextures(1, &b->tex_alt);
            tex_gl_setup(b, b->tex_alt);
        }
        GLuint old = b->tex;
        b->tex = b->tex_alt;
        b->tex_alt = old;
        b->sampler_key = ~0ull;
        g_perf_txr_ns += plat_now_ns() - tr0;
    }
    if (getenv("MHGU_PALLOG") && b->width == 1024 && b->height == 64 && t->format == 0x2e) {
        static struct { NvnTexture *t; uint64_t rh[64]; int have, cnt; } pl[8];
        static int pln;
        int pi = -1;
        for (int i = 0; i < pln; i++) if (pl[i].t == t) { pi = i; break; }
        if (pi < 0 && pln < 8) { pi = pln++; pl[pi].t = t; }
        if (pi >= 0 && pl[pi].cnt < 4000) {
            int chg = 0, nz = 0, first_chg = -1, last_chg = -1;
            uint32_t st = t->stride ? (uint32_t)t->stride : 1024u * 16u;
            uint64_t bm = 0;
            for (int y = 0; y < 64; y++) {
                const uint8_t *rp = mem + (size_t)y * st;
                uint64_t h = 0xcbf29ce484222325ull;
                int row_nz = 0;
                for (uint32_t x = 0; x < 1024u * 16u; x += 4) {
                    uint32_t wv = *(const uint32_t *)(rp + x);
                    h ^= wv; h *= 0x100000001b3ull;
                    if (wv) row_nz = 1;
                }
                if (row_nz) nz++;
                if (pl[pi].have && h != pl[pi].rh[y]) { chg++; if (first_chg < 0) first_chg = y; last_chg = y; bm |= (1ull << y); }
                pl[pi].rh[y] = h;
            }
            pl[pi].have = 1;
            const float *f0 = (const float *)mem;
            int pc0 = pl[pi].cnt++;
            if (pc0 < 3 || bm != 1ull || (pc0 % 200) == 0)
                LOG("[gles] pallog t%p cnt%d chg %d rows %d..%d nz %d stride %u bm %016llx f0 %.4f %.4f %.4f %.4f f1 %.4f %.4f %.4f %.4f\n",
                    (void *)t, pc0, chg, first_chg, last_chg, nz, st, (unsigned long long)bm,
                    f0[0], f0[1], f0[2], f0[3], f0[4], f0[5], f0[6], f0[7]);
        }
    }
    texup_stat(t, b);
    b->uploaded = true;
    uint32_t layers = t->layout.layers ? t->layout.layers : 1;
    if (layers > b->layers && b->depth == 1) layers = b->layers;
    uint64_t layer_size = tegra_layer_size(&t->layout);
    bool linear = (t->flags & 0x10) != 0;
    uint32_t levels = t->layout.levels < b->levels ? t->layout.levels : b->levels;
    uint64_t tg0 = plat_now_ns();
    sc_bind_tex(b->target, b->tex);
    if (pal_partial) {
        int pr = pal_cur_rows > (int)b->pal_rows ? pal_cur_rows : (int)b->pal_rows;
        if (pr < 2) pr = 2;
        if (pr > 64) pr = 64;
        glPixelStorei(GL_UNPACK_ROW_LENGTH, (GLint)(t->stride / 16));
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1024, pr, GL_RGBA, GL_FLOAT, mem);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        g_tx_bytes += 1024ull * 16ull * (uint64_t)pr;
        b->pal_rows = (uint8_t)pal_cur_rows;
    } else {
        for (uint32_t layer = 0; layer < layers; layer++)
            for (uint32_t lv = 0; lv < levels; lv++)
                tex_upload_level(b, t, layer, lv, mem + layer * layer_size + (tegra_level(&t->layout, lv)).offset, linear);
        if (pal_elig) b->pal_rows = (uint8_t)pal_cur_rows;
    }
    g_perf_txgl_ns += plat_now_ns() - tg0;
    {  // (diagnostic: did the guest-memory upload land? - read side only, the pass's DRAW fbo must stay)
        static int n;
        if (gles_diag() && n++ < 3) {
            GLuint fb = 0;
            glGenFramebuffers(1, &fb);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, fb);
            glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, b->tex, 0);
            while (glGetError()) {}
            unsigned char px[8] = {0};
            if (glCheckFramebufferStatus(GL_READ_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE)
                glReadPixels((GLint)(b->width / 2), (GLint)(b->height / 2), 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
            GLenum e = glGetError();
            LOG("[gles] up: tex %ux%u fmt %x addr %llx dyn %d -> px %02x%02x%02x%02x err %x\n",
                b->width, b->height, t->format, (unsigned long long)t->addr, b->dynamic,
                px[0], px[1], px[2], px[3], e);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
            glDeleteFramebuffers(1, &fb);
            sc_bind_tex(b->target, b->tex);
            while (glGetError()) {}
        }
    }
    g_perf_txe_ns += plat_now_ns() - tw0;
#undef TXU_RET
}

static void fbo_cache_invalidate_tex(NvnTexture *t);
void backend_texture_destroyed(NvnTexture *t) {
    TexBackend *b = t->backend;
    if (!b) return;
    fbo_cache_invalidate_tex(t);
    for (int i = 0; i < ttab_n; i++)
        if (ttab[i].b == b) { ttab[i] = ttab[--ttab_n]; break; }
    glDeleteTextures(1, &b->tex);
    if (b->tex_alt) glDeleteTextures(1, &b->tex_alt);
    sc_invalidate_tex();
    if (b->gpu_bytes) { g_tex_bytes -= b->gpu_bytes; if (g_tex_n > 0) g_tex_n--; }
    free(b);
    t->backend = NULL;
}

void backend_pool_written(uint64_t addr, uint64_t size) { (void)addr; (void)size; }
void renderer_mark_gpu_owned(NvnTexture *t) { tex_backend(t)->gpu_owned = true; }
void renderer_mark_dynamic(NvnTexture *t) { tex_backend(t)->dynamic = true; }
void renderer_upload_rgba(NvnTexture *t, const void *rgba, uint32_t w, uint32_t h, uint32_t stride) {
    TexBackend *b = tex_backend(t);
    if (!b->tex) tex_create(t, b);
    sc_bind_tex(GL_TEXTURE_2D, b->tex);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, (GLint)(stride / 4));
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    b->uploaded = true; b->dynamic = true; b->gpu_owned = true;
}

// BGRA-family formats: upload as GL_RGBA, swizzle the channels back (ES has no BGRA uploads)
static void tex_swizzle_fixup(TexBackend *b) {
    GLint sw[4] = {GL_RED, GL_GREEN, GL_BLUE, GL_ALPHA};
    if (b->format == 0x98 || b->format == 0x99 || b->format == 0x9A || b->format == 0x9B) {
        sw[0] = GL_BLUE; sw[2] = GL_RED;
    }
    if (b->alpha_one) sw[3] = GL_ONE;
    if (b->format == 0x39) { /* RGBA4 packed: ok */ }
    glTexParameteriv(b->target, GL_TEXTURE_SWIZZLE_RGBA, sw);
}

// formats ES 3.1 cannot filter linearly (no OES_texture_float_linear): a LINEAR sampler on them makes the
// texture incomplete, and sampling returns (0,0,0,1) - e.g. the skinning palette (RGBA32F) of the 3D VS
static bool fmt_unfilterable(uint32_t f) {
    switch (f) {
    case 0x03: case 0x04: case 0x08: case 0x09: case 0x0B: case 0x0C:
    case 0x0F: case 0x10: case 0x14: case 0x15: case 0x17: case 0x18:
    case 0x27: case 0x28: case 0x2C: case 0x2D: case 0x2F: case 0x30:
    case 0x0A: case 0x16: case 0x2E: case 0x76: case 0x3E:
        return true;
    default:
        return false;
    }
}

// ------------------------------------------------------------------ samplers (per-texture state: ES has no sampler objects)
static void tex_apply_sampler(TexBackend *b, NvnSamplerDesc *d) {
    if (!d) {
        if (b->sampler_key != 1) {
            b->sampler_key = 1;
            GLenum f = fmt_unfilterable(b->format) ? GL_NEAREST : GL_LINEAR;
            glTexParameteri(b->target, GL_TEXTURE_MIN_FILTER, f);
            glTexParameteri(b->target, GL_TEXTURE_MAG_FILTER, f);
            glTexParameteri(b->target, GL_TEXTURE_COMPARE_MODE, GL_NONE);
        }
        return;
    }
    // (ES 3.1 has no border clamp: GL_CLAMP_TO_BORDER needs ES 3.2 / OES_texture_border_clamp - fall back to edge)
    static const GLenum wraps[4] = {GL_REPEAT, GL_MIRRORED_REPEAT, GL_CLAMP_TO_EDGE, GL_CLAMP_TO_EDGE};
    static const GLenum wrap_ids[3] = {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_TEXTURE_WRAP_R};
    uint32_t bits[4];
    memcpy(bits, &d->lod_min, 4); memcpy(bits + 1, &d->lod_max, 4); memcpy(bits + 2, &d->max_aniso, 4); memcpy(bits + 3, &d->border[0], 4);
    uint64_t key = (uint64_t)d->min_filter | (uint64_t)d->mag_filter << 3 | (uint64_t)d->wrap[0] << 6 |
                   (uint64_t)d->wrap[1] << 9 | (uint64_t)d->wrap[2] << 12 | (uint64_t)(d->compare_mode != 0) << 15 |
                   (uint64_t)d->compare_func << 16 | (uint64_t)(bits[0] ^ bits[1] * 3 ^ bits[2] * 5 ^ bits[3] * 7) << 20;
    if (key == b->sampler_key) return;
    b->sampler_key = key;
    static const GLenum filters[3] = {GL_NEAREST, GL_LINEAR, GL_LINEAR};  // NVN: 0 nearest, 1 linear, 2 aniso->linear
    GLenum minf = filters[d->min_filter < 3 ? d->min_filter : 1], magf = filters[d->mag_filter < 3 ? d->mag_filter : 1];
    if (fmt_unfilterable(b->format)) { minf = GL_NEAREST; magf = GL_NEAREST; }
    glTexParameteri(b->target, GL_TEXTURE_MIN_FILTER, minf);
    glTexParameteri(b->target, GL_TEXTURE_MAG_FILTER, magf);
    for (int i = 0; i < 3; i++)
        glTexParameteri(b->target, wrap_ids[i], wraps[d->wrap[i] < 4 ? d->wrap[i] : 2]);
    if (d->compare_mode) {
        static int s_flip = -1;
        if (s_flip < 0) { const char *e = getenv("MHGU_SHADOW_FLIP"); s_flip = e && atoi(e); }
        uint8_t cfv = s_flip ? cf_flip((uint8_t)d->compare_func) : (uint8_t)d->compare_func;
        glTexParameteri(b->target, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
        glTexParameteri(b->target, GL_TEXTURE_COMPARE_FUNC, cf(cfv));
    } else {
        glTexParameteri(b->target, GL_TEXTURE_COMPARE_MODE, GL_NONE);
    }

    tex_swizzle_fixup(b);
}

// ================================================================== programs
#define PROG_TAB 4096
typedef struct {
    NvnProgram *np;
    uint64_t key;
    uint64_t code[2], cmax[2];
    ShaderKey vkey, fkey;
    ShaderInfo *vi, *fi;
    GLuint p;          // 0 not built
    int state;         // 0 building, 1 ready, 2 failed
    int ntex[2];       // texture units per stage
    bool logged_fail;
    int8_t ubind[2][18];  // uniform-block binding point per (stage, cbuf): vertex and fragment stages have separate
                          // NVN cbufs but GLES binding points are global - they must not collide (their data differs!)
} Prog;
static struct { uint64_t key; Prog *p; } prog_tab[PROG_TAB];

// GLSL ES adaptation of the translator's Vulkan GLSL (contract in maxwell/shader.h):
//  - "#version 320 es" + precision statements; extension lines out (int64 is compiled out with maxwell_no_int64;
//    subgroup shuffles get the emulations below; GL_EXT_texture_shadow_lod's array/cube shadow lookups: rare, fail)
//  - CB<k> uniform blocks -> std430 shader-storage blocks with binding k (dynamic indexing of big blocks: Mali's
//    GL_MAX_UNIFORM_BLOCK_SIZE is 16 KB, its SSBOs are not)
//  - the small blocks (RScale / Tint / AlphaRef / GMap) stay uniform blocks, bound by block index at link time
//  - sampler declarations lose their layout and retype 1D -> 2D (ES has no 1D textures); units via glUniform1i
typedef struct { char *s; size_t len, cap; } SB;
static void sb(SB *o, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt); va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (o->len + n + 1 > o->cap) { o->cap = (o->len + n + 1) * 2; o->s = realloc(o->s, o->cap); }
    vsnprintf(o->s + o->len, n + 1, fmt, ap2);
    o->len += n;
    va_end(ap2);
}
static void sb_raw(SB *o, const char *p, size_t n) {
    if (o->len + n + 1 > o->cap) { o->cap = (o->len + n + 1) * 2; o->s = realloc(o->s, o->cap); }
    memcpy(o->s + o->len, p, n); o->len += n; o->s[o->len] = 0;
}


static char *es_fix_glsl(const char *src, int stage, bool *used_shfl) {
    bool fail_gmem = false;
    const char *tpfx = stage == STAGE_FRAGMENT ? "tf" : "tv";  // (per-stage sampler names: one GL program)
    SB o = {0};
    // header
    if (g_shader_ver >= 310)
        sb(&o, "#version %d es\n#extension GL_EXT_separate_shader_objects : warn\nprecision highp float;\nprecision highp int;\n"
               "precision highp sampler2D;\nprecision highp sampler2DShadow;\nprecision highp sampler2DArray;\n"
               "precision highp sampler2DArrayShadow;\nprecision highp sampler3D;\nprecision highp samplerCube;\n"
               "precision highp sampler2DMS;\n", g_shader_ver);  // (sampler2DMSArray is reserved until ES 3.2)
    else
        sb(&o, "#version %d es\nprecision highp float;\nprecision highp int;\n"
               "precision highp sampler2D;\nprecision highp sampler2DShadow;\nprecision highp sampler2DArray;\n"
               "precision highp sampler2DArrayShadow;\nprecision highp sampler3D;\nprecision highp samplerCube;\n",
           g_shader_ver);
    if (g_shader_ver < 310)  // (GLSL ES 3.00 has no bitfield builtins: software stand-ins)
        sb(&o,
           "uint bitfieldExtract(uint v, int off, int bits) { return bits <= 0 ? 0u : off >= 32 ? 0u : (v >> off) & (bits >= 32 ? 0xFFFFFFFFu : ((1u << bits) - 1u)); }\n"
           "int bitfieldExtract(int v, int off, int bits) { return bits <= 0 ? 0 : off >= 32 ? 0 : (off + bits >= 32 ? v >> off : (v << (32 - off - bits)) >> (32 - off - bits)); }\n"
           "uint bitfieldInsert(uint base, uint ins, int off, int bits) { uint m = bits >= 32 ? 0xFFFFFFFFu : (((1u << bits) - 1u) << off); return (base & ~m) | ((ins << off) & m); }\n"
           "int bitfieldInsert(int base, int ins, int off, int bits) { return int(bitfieldInsert(uint(base), uint(ins), off, bits)); }\n"
           "int findMSB(uint v) { for (int i = 31; i >= 0; i--) if ((v & (1u << i)) != 0u) return i; return -1; }\n"
           "int findMSB(int v) { for (int i = 31; i >= 0; i--) if ((v & (1 << i)) != 0) return i; return -1; }\n"
           "int findLSB(uint v) { for (int i = 0; i < 32; i++) if ((v & (1u << i)) != 0u) return i; return -1; }\n"
           "int findLSB(int v) { for (int i = 0; i < 32; i++) if ((v & (1 << i)) != 0) return i; return -1; }\n"
           "int bitCount(uint v) { int n = 0; for (int i = 0; i < 32; i++) if ((v & (1u << i)) != 0u) n++; return n; }\n"
           "int bitCount(int v) { int n = 0; for (int i = 0; i < 32; i++) if ((v & (1 << i)) != 0) n++; return n; }\n");
    // (fma and umulhi32 are missing from GLSL ES 3.10 too - fma only lands in ES 3.2; the translator
    // emits them on float and integer types, so every overload gets a software stand-in)
    sb(&o,
       "uint umulhi32(uint a, uint b) { uint al = a & 65535u; uint ah = a >> 16; uint bl = b & 65535u; uint bh = b >> 16; uint ll = al * bl; uint lh = al * bh + ah * bl; uint mid = (ll >> 16) + (lh & 65535u); return ah * bh + (lh >> 16) + (mid >> 16); }\n"
       "float fma(float a, float b, float c) { return a * b + c; }\n"
       "vec2 fma(vec2 a, vec2 b, vec2 c) { return a * b + c; }\n"
       "vec3 fma(vec3 a, vec3 b, vec3 c) { return a * b + c; }\n"
       "vec4 fma(vec4 a, vec4 b, vec4 c) { return a * b + c; }\n"
       "int fma(int a, int b, int c) { return a * b + c; }\n"
       "uint fma(uint a, uint b, uint c) { return a * b + c; }\n"
       "ivec2 fma(ivec2 a, ivec2 b, ivec2 c) { return a * b + c; }\n"
       "ivec3 fma(ivec3 a, ivec3 b, ivec3 c) { return a * b + c; }\n"
       "ivec4 fma(ivec4 a, ivec4 b, ivec4 c) { return a * b + c; }\n"
       "uvec2 fma(uvec2 a, uvec2 b, uvec2 c) { return a * b + c; }\n"
       "uvec3 fma(uvec3 a, uvec3 b, uvec3 c) { return a * b + c; }\n"
       "uvec4 fma(uvec4 a, uvec4 b, uvec4 c) { return a * b + c; }\n");
    // quad-subgroup emulation (fragment only; the translator's vertex side keeps the lane-local value)
    if (stage == STAGE_FRAGMENT)
        sb(&o,
           "float gles_qshfl(float v, uint m) { float dx = dFdx(v), dy = dFdy(v); float r = v;\n"
           "  if ((m & 1u) != 0u) r = ((int(gl_FragCoord.x) & 1) == 0) ? v + dx : v - dx;\n"
           "  if ((m & 2u) != 0u) r = ((int(gl_FragCoord.y) & 1) == 0) ? r + dy : r - dy; return r; }\n"
           "vec2 gles_qshfl2(vec2 v, uint m) { return vec2(gles_qshfl(v.x, m), gles_qshfl(v.y, m)); }\n"
           "vec4 gles_qshfl4(vec4 v, uint m) { return vec4(gles_qshfl(v.x, m), gles_qshfl(v.y, m), gles_qshfl(v.z, m), gles_qshfl(v.w, m)); }\n");
    // pre-pass: explicit locations (not available in GLSL ES 3.00 here) and "precise gl_Position;" go away;
    // attributes and fragment outputs are bound by name before linking
    char *pre = malloc(strlen(src) + 1);
    {
        const char *rd = src;
        char *wr = pre;
        while (*rd) {
            if (!memcmp(rd, "precise gl_Position;", 19)) { rd += 19; continue; }
            if (!memcmp(rd, "layout(location = ", 18)) {
                const char *rp = strchr(rd, ')');
                if (rp) { rd = rp + 1; if (*rd == ' ') rd++; continue; }
            }
            *wr++ = *rd++;
        }
        *wr = 0;
    }
    src = pre;
    bool in_block = false, line_start = true;
    const char *p = src;
    while (*p) {
        const char *eol = strchr(p, '\n');
        size_t n = eol ? (size_t)(eol - p + 1) : strlen(p);
        if (line_start && n >= 9 && !memcmp(p, "#version", 8)) { p += n; line_start = eol != NULL; continue; }
        if (line_start && n >= 10 && !memcmp(p, "#extension", 10)) { p += n; line_start = eol != NULL; continue; }
        // strip "precise " qualifiers
        // (a token-aware strip: only at word boundaries)
        // rewrite layout(...) on declaration lines
        if (line_start && !memcmp(p, "layout(", 7)) {
            const char *rp = strchr(p, ')');
            if (rp && rp < p + n) {
                const char *decl = rp + 1;
                while (*decl == ' ') decl++;
                bool is_cb = !memcmp(decl, "uniform CB", 10);
                bool is_buffer = !memcmp(decl, "buffer ", 7);
                bool is_ubo = !memcmp(decl, "uniform ", 8) &&
                              memcmp(decl, "uniform sampler", 15) && memcmp(decl, "uniform image", 13);
                bool is_sampler = !memcmp(decl, "uniform sampler", 15) || !memcmp(decl, "uniform image", 13);
                if (is_cb) {
                    // layout(std140, set = S, binding = K) uniform CB<k> { uvec4 cb<k>[N]; } -> ES 3.00: a plain
                    // uniform block bound by block index (std140's uvec4 stride is 16, as std430's)
                    const char *b = strstr(p, "binding = ");
                    int k = b ? atoi(b + 10) : 0;
                    const char *nm = strstr(decl, "CB");
                    int cbi = nm ? atoi(nm + 2) : k;
                    const char *arr = strchr(p, '[');
                    uint32_t count = arr ? (uint32_t)strtoul(arr + 1, NULL, 10) : 1;
                    if (!count) count = 1;
                    if (count > g_max_cb_vec4) count = g_max_cb_vec4;
                    // (stage-prefixed block names: the same CB<k> in VS and FS can have different array sizes
                    // (cbuf_size differs per stage); GLSL ES links same-named uniform blocks only when their
                    // members match -> "error: uniform `cb5' declared as type `uvec4[32]' and type `uvec4[16]'")
                    // (no binding qualifier here: an explicit binding in the shader overrides glUniformBlockBinding,
                    // and vertex/fragment blocks with the same index carry *different* buffers - Prog.ubind
                    // assigns distinct binding points at link time, see es_bind_blocks)
                    sb(&o, "layout(std140) uniform %sCB%d { uvec4 %scb%d[%u]; };\n",
                       stage == STAGE_FRAGMENT ? "F" : "V", cbi, stage == STAGE_FRAGMENT ? "f" : "v", cbi, count);
                    p += n; line_start = eol != NULL; continue;
                }
                if (is_ubo || is_buffer) {
                    if (is_buffer) { fail_gmem = true; }
                    // keep the block, drop set/binding from the layout (UBOs bound by block index; SSBOs keep binding)
                    const char *b = strstr(p, "binding = ");
                    int k = b ? atoi(b + 10) : 0;
                    if (is_ubo) {
                        // (a named block spans to its closing brace: cut at the last '}' on the line,
                        // not the first ';' - the first ';' sits inside the member list; keep its binding)
                        const char *rbrace = NULL;
                        for (const char *q = decl; q < p + n; q++) if (*q == '}') rbrace = q;
                        if (rbrace && k) sb(&o, "layout(std140, binding = %d) %.*s;\n", k, (int)(rbrace + 1 - decl), decl);
                        else if (rbrace) sb(&o, "layout(std140) %.*s;\n", (int)(rbrace + 1 - decl), decl);
                        else sb(&o, "layout(std140) %.*s", (int)(strchr(decl, ';') + 1 - decl), decl);
                    }
                    else sb(&o, "layout(std430, binding = %d) %.*s", k, (int)(strchr(decl, ';') + 1 - decl), decl);
                    p += n; line_start = eol != NULL; continue;
                }
                if (is_sampler) {
                    // layout(set = S, binding = B) uniform samplerX t<i>;
                    const char *sc = strchr(decl, ';');
                    if (sc) {
                        const char *td = decl;
                        if (!memcmp(td, "uniform ", 8)) td += 8;  // (decl starts at "uniform"; the type follows it)
                        char ty[32] = {0};
                        const char *tyend = strchr(td, ' ');
                        if (tyend && tyend < sc) snprintf(ty, sizeof ty, "%.*s", (int)(tyend - td), td);
                        const char *gt = ty;
                        if (!strcmp(ty, "sampler1D")) gt = "sampler2D";
                        else if (!strcmp(ty, "sampler1DShadow")) gt = "sampler2DShadow";
                        else if (!strcmp(ty, "sampler1DArray")) gt = "sampler2DArray";
                        else if (!strcmp(ty, "sampler1DArrayShadow")) gt = "sampler2DArrayShadow";
                        else if (!strcmp(ty, "samplerCubeArray")) gt = "sampler2DArray";
                        else if (!strcmp(ty, "samplerCubeArrayShadow")) gt = "sampler2DArrayShadow";
                        else if (!strcmp(ty, "samplerBuffer")) gt = "sampler2D";
                        else if (!strcmp(ty, "sampler2DMSArray")) gt = "sampler2DArray";  // (ES 3.1 reserved; texelFetch arity matches, samples read as lods)
                        const char *nm = strstr(td, " t");
                        int ti = nm ? atoi(nm + 2) : 0;
                        sb(&o, "uniform %s %s%d;\n", gt, tpfx, ti);
                        p += n; line_start = eol != NULL; continue;
                    }
                }
            }
        }
        // subgroup shuffle calls -> emulations (fragment)
        if (stage == STAGE_FRAGMENT) {
            // scan the line for subgroupShuffle( / subgroupShuffleXor( etc. and rewrite
            const char *q = p;
            while (q < p + n) {
                const char *f = NULL; int flen = 0; bool xor_kind = false;
                if ((f = strstr(q, "subgroupShuffleXor("))) { flen = 18; xor_kind = true; }
                else if ((f = strstr(q, "subgroupShuffle("))) { flen = 16; }
                else if ((f = strstr(q, "subgroupShuffleUp("))) { flen = 18; }
                else if ((f = strstr(q, "subgroupShuffleDown("))) { flen = 20; }
                if (!f) break;
                *used_shfl = true;
                sb_raw(&o, q, f - q);
                const char *a = f + flen;
                const char *comma = strchr(a, ',');
                const char *cp = comma ? strchr(comma, ')') : NULL;
                if (!comma || !cp) { sb_raw(&o, q, (size_t)(p + n - q)); q = p + n; break; }
                char a0[64], b0[64];
                snprintf(a0, sizeof a0, "%.*s", (int)(comma - a), a);
                snprintf(b0, sizeof b0, "%.*s", (int)(cp - comma - 1), comma + 1);
                if (xor_kind) sb(&o, "gles_qshfl(%s, uint(%s))", a0, b0);
                else sb(&o, "(%s)", a0);  // up/down/any-lane: own value (approximation)
                q = cp + 1;
            }
            if (q > p && q < p + n) { sb_raw(&o, q, (size_t)(p + n - q)); p += n; line_start = eol != NULL; continue; }
        }
        // strip "precise "
        {
            const char *q = p;
            const char *pr;
            while ((pr = strstr(q, "precise ")) != NULL && pr < p + n) {
                if ((pr == p || pr[-1] == ' ' || pr[-1] == '\n')) {
                    sb_raw(&o, q, (size_t)(pr - q));
                    q = pr + 8;
                } else { sb_raw(&o, q, (size_t)(pr - q + 8)); q = pr + 8; }
            }
            if (q != p) { sb_raw(&o, q, (size_t)(p + n - q)); p += n; line_start = eol != NULL; continue; }
        }
        // (a "precise gl_Position;" line became a bare "gl_Position;" at file scope: drop it)
        if (o.len >= 4 && !memcmp(o.s + o.len - 4, "};", 2)) { }
        {
            size_t ls = o.len - (n < o.len ? n : o.len);
            const char *q = p;
            size_t qlen = n;
            if (qlen >= 15 && !memcmp(q, "gl_Position;", 12)) { p += n; line_start = eol != NULL; continue; }
        }
        sb_raw(&o, p, n);
        p += n;
        line_start = eol != NULL;
        (void)in_block;
    }
    // (body references to samplers t<i> follow the declarations' per-stage tf/tv prefixes)
    {
        SB r = {0};
        const char *s = o.s, *end = o.s + o.len;
        #define IDENTC(c) (((c) >= 'a' && (c) <= 'z') || ((c) >= 'A' && (c) <= 'Z') || ((c) >= '0' && (c) <= '9') || (c) == '_')
        while (s < end) {
            if (*s == 't' && s + 1 < end && s[1] >= '0' && s[1] <= '9' &&
                (s == o.s || !IDENTC(s[-1]))) {
                const char *d = s + 1;
                while (d < end && *d >= '0' && *d <= '9') d++;
                if (d == end || !IDENTC(*d)) {
                    sb(&r, "%s%.*s", tpfx, (int)(d - (s + 1)), s + 1);
                    s = d;
                    continue;
                }
            }
            // (constant-buffer blocks are stage-prefixed too: cb<k> -> vcb<k> / fcb<k>, both block AND members)
            if (*s == 'c' && s + 2 < end && s[1] == 'b' && s[2] >= '0' && s[2] <= '9' &&
                (s == o.s || !IDENTC(s[-1]))) {
                const char *d = s + 2;
                while (d < end && *d >= '0' && *d <= '9') d++;
                if (d == end || !IDENTC(*d)) {
                    sb(&r, "%s%.*s", stage == STAGE_FRAGMENT ? "fcb" : "vcb", (int)(d - (s + 2)), s + 2);
                    s = d;
                    continue;
                }
            }
            sb_raw(&r, s, 1);
            s++;
        }
        #undef IDENTC
        free(o.s);
        o = r;
    }
    if (fail_gmem) {
        static int n;
        if (n++ < 10) LOG("[gles] a shader reads global memory: skipped (rare)\n");
        free(o.s);
        return NULL;
    }
    free(pre);
    return o.s;
}

static Prog *prog_slot(uint64_t key) {
    uint32_t s = (uint32_t)((key ^ (key >> 31))) & (PROG_TAB - 1);
    while (prog_tab[s].key && prog_tab[s].key != key) s = (s + 1) & (PROG_TAB - 1);
    if (prog_tab[s].key) return prog_tab[s].p;
    Prog *p = calloc(1, sizeof *p);
    g_prog_n++;
    prog_tab[s].key = key;
    prog_tab[s].p = p;
    return p;
}

static GLuint es_compile(const char *src, int stage, const char *name) {
    if (!src) return 0;
    while (glGetError()) {}  // (clear any leftover error)
    GLuint sh = 0;
    if (stage == STAGE_FRAGMENT && pool_fs_n > 0) sh = pool_fs[--pool_fs_n];
    else if (stage == STAGE_VERTEX && pool_vs_n > 0) sh = pool_vs[--pool_vs_n];
    else sh = glCreateShader(stage == 0 ? GL_VERTEX_SHADER : GL_FRAGMENT_SHADER);
    if (!sh || gl_fails < 40) {
        GLenum e0 = glGetError();
        LOG("[gles] es_compile: shader id %u, glerror %x, src len %zu\n", sh, e0, strlen(src));
    }
    glShaderSource(sh, 1, (const GLchar *const *)&src, NULL);
    glCompileShader(sh);
    GLint ok = -1;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (ok != 1) {
        char log[4096];
        GLsizei n = 0;
        log[0] = 0;
        glGetShaderInfoLog(sh, sizeof log - 1, &n, log);
        log[n] = 0;
        LOG("[gles] %s compile: status %d glerror %x log(%d): %s | first 120 src: %.120s\n",
            name, ok, glGetError(), n, log, src);
        static const char *cache_dir_ok = NULL;
        if (!cache_dir_ok) { mkdir("cache", 0755); mkdir("cache/glsl", 0755); cache_dir_ok = ""; }
        char path[64];
        snprintf(path, sizeof path, "cache/glsl/%s_%s.glsl", name, stage == 0 ? "vs" : "fs");
        FILE *f = fopen(path, "wb");
        if (f) { fwrite(src, 1, strlen(src), f); fclose(f); }
        glDeleteShader(sh);
        return 0;
    }
    return sh;
}

static void es_bind_blocks(Prog *p) {
    // UBO blocks by name: RScale -> 18, Tint -> 19, GMap -> 20, AlphaRef -> 22
    static const struct { const char *name; GLuint binding; } blocks[] = {
        {"RScale", 18}, {"Tint", 19}, {"GMap", 20}, {"AlphaRef", 22},
    };
    char cbn[12];
    {  // (vertex and fragment cbuf k are different NVN buffers: give them distinct binding points)
        bool used[40] = {0};
        used[18] = used[19] = used[20] = used[22] = true;  // (RScale / Tint / GMap / AlphaRef)
        for (int s = 0; s < 2; s++)
            for (int k = 0; k < 18; k++) p->ubind[s][k] = -1;
        for (int s = 0; s < 2; s++) {
            for (int k = 0; k < 18; k++) {
                snprintf(cbn, sizeof cbn, s ? "FCB%d" : "VCB%d", k);
                GLuint bi = glGetUniformBlockIndex(p->p, cbn);
                if (bi == GL_INVALID_INDEX) continue;
                int b = k;
                if (used[b]) {
                    for (b = 21; b < 36; b++)
                        if (!used[b]) break;
                    if (b >= 36) {
                        static int once;
                        if (!once++) LOG("[gles] uniform binding points exhausted (vs %llx fs %llx)\n", (unsigned long long)p->code[0], (unsigned long long)p->code[1]);
                        continue;
                    }
                }
                used[b] = true;
                p->ubind[s][k] = (int8_t)b;
                glUniformBlockBinding(p->p, bi, (GLuint)b);
            }
        }
    }
    for (unsigned i = 0; i < sizeof blocks / sizeof blocks[0]; i++) {
        GLuint bi = glGetUniformBlockIndex(p->p, blocks[i].name);
        if (bi != GL_INVALID_INDEX) glUniformBlockBinding(p->p, bi, blocks[i].binding);
    }
    // sampler uniforms: fragment units 0..15, vertex units 16..
    for (int i = 0; i < p->fi->ntex; i++) {
        char name[8];
        snprintf(name, sizeof name, "tf%d", i);
        GLint loc = glGetUniformLocation(p->p, name);
        if (loc >= 0) glUniform1i(loc, i);
    }
    for (int i = 0; i < p->vi->ntex; i++) {
        char name[8];
        snprintf(name, sizeof name, "tv%d", i);
        GLint loc = glGetUniformLocation(p->p, name);
        if (loc >= 0) glUniform1i(loc, 16 + i);
    }
    p->ntex[0] = p->vi->ntex;
    p->ntex[1] = p->fi->ntex;
}

static bool prog_build(Prog *p) {
    uint64_t t0 = plat_now_ns();
    maxwell_gmem_base = HEAP_BASE;
    maxwell_gmem_size = HEAP_MAX;
    maxwell_no_int64 = true;  // Mali G31 has no shaderInt64; the translator's 32-bit path is battle-tested
    p->vi = maxwell_translate((const uint8_t *)G2H((uint32_t)p->code[0]), p->cmax[0], STAGE_VERTEX, &p->vkey);
    if (!p->vi || !p->vi->msl) {
        if (!p->logged_fail++) LOG("[gles] VS translate failed: %s (code %llx)\n", p->vi ? p->vi->error : "?", (unsigned long long)p->code[0]);
        p->state = 2;
        return false;
    }
    p->fkey.vs_out_mask = p->vi->out_mask;
    p->fi = maxwell_translate((const uint8_t *)G2H((uint32_t)p->code[1]), p->cmax[1], STAGE_FRAGMENT, &p->fkey);
    if (!p->fi || !p->fi->msl) {
        if (!p->logged_fail++) LOG("[gles] FS translate failed: %s (code %llx)\n", p->fi ? p->fi->error : "?", (unsigned long long)p->code[1]);
        p->state = 2;
        return false;
    }
    bool vs_shfl = false, fs_shfl = false;
    char *vs_src = es_fix_glsl(p->vi->msl, STAGE_VERTEX, &vs_shfl);
    char *fs_src = es_fix_glsl(p->fi->msl, STAGE_FRAGMENT, &fs_shfl);
    {  // (P8 accepted default: replace the FS of the 25 programs exclusive to the 36fd0200 silhouette-mask RT
       //  with a trivial blue=1 writer, keeping the 7 alpha-test masks as a compact equivalent shader.
       //  MHGU_MASK_FLAT=0 restores all original translated shaders; MHGU_MASK_KEEP overrides the keep list.)
        const char *mf = getenv("MHGU_MASK_FLAT");
        if (!mf || atoi(mf) > 0) {
            static const uint64_t mask_fs[] = {
                0x79d18500ull,0x79ea7f00ull,0x79f71500ull,0x7a2a7800ull,0x7a499700ull,0x7a572d00ull,0x7a800100ull,
                0x7aa34300ull,0x7aae0100ull,0x7ab45a00ull,0x7abfef00ull,0x7ae50100ull,0x7af8a900ull,0x7afb5e00ull,
                0x7b203400ull,0x7b378f00ull,0x7b560100ull,0x7b623a00ull,0x7b698400ull,0x7b752600ull,0x7b784300ull,
                0x7b78a900ull,0x7b805e00ull,0x7b8a8600ull,0x7b916800ull };
            int ismask = 0;
            for (size_t mi = 0; mi < sizeof(mask_fs) / sizeof(mask_fs[0]); mi++) if (p->code[1] == mask_fs[mi]) { ismask = 1; break; }
            if (ismask) {
                static const char *flat_src =
                    "#version 310 es\nprecision highp float;\nout vec4 c0;\nvoid main() { c0 = vec4(0.0, 0.0, 1.0, 0.0); }\n";
                if (getenv("MHGU_MASK_DUMP")) {
                    char dp[128];
                    snprintf(dp, sizeof dp, "/storage/mhgup/mfs_%llx.glsl", (unsigned long long)p->code[1]);
                    FILE *df = fopen(dp, "w");
                    if (df) { fputs(fs_src, df); fclose(df); }
                }
                char hx[24]; snprintf(hx, sizeof hx, "%llx", (unsigned long long)p->code[1]);
                const char *keep = getenv("MHGU_MASK_KEEP");
                if (!keep) keep = "79ea7f00,7a2a7800,7a800100,7aa34300,7b560100,7b623a00,7b784300";
                if (keep && *keep && strstr(keep, hx)) {
                    // compact equivalent of the original light mask alpha-test shader
                    // (79ea7f00/7aa34300 read fcb7[13][3], the other five fcb6[0][3])
                    static const char *light_a =
                        "#version 310 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2D;\n"
                        "layout(std140) uniform FCB4 { uvec4 fcb4[16]; };\n"
                        "layout(std140) uniform FCB7 { uvec4 fcb7[16]; };\n"
                        "uniform sampler2D tf0;\nin vec4 v3;\nin vec4 v6;\nout vec4 c0;\n"
                        "float as_f(uint x) { return uintBitsToFloat(x); }\n"
                        "void main() {\n"
                        "  float c = as_f(fcb7[13][3]);\n"
                        "  float a = texture(tf0, v6.xy).a * v3.a * c * c;\n"
                        "  if (a <= as_f(fcb4[0][0])) discard;\n"
                        "  c0 = vec4(0.0);\n}\n";
                    static const char *light_b =
                        "#version 310 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2D;\n"
                        "layout(std140) uniform FCB4 { uvec4 fcb4[16]; };\n"
                        "layout(std140) uniform FCB6 { uvec4 fcb6[16]; };\n"
                        "uniform sampler2D tf0;\nin vec4 v3;\nin vec4 v6;\nout vec4 c0;\n"
                        "float as_f(uint x) { return uintBitsToFloat(x); }\n"
                        "void main() {\n"
                        "  float c = as_f(fcb6[0][3]);\n"
                        "  float a = texture(tf0, v6.xy).a * v3.a * c * c;\n"
                        "  if (a <= as_f(fcb4[0][0])) discard;\n"
                        "  c0 = vec4(0.0);\n}\n";
                    int isa = p->code[1] == 0x79ea7f00ull || p->code[1] == 0x7aa34300ull;
                    free(fs_src);
                    fs_src = strdup(isa ? light_a : light_b);
                    LOG("[gles] maskflat: fs %llx compact light mask kept (%s)\n", (unsigned long long)p->code[1], isa ? "fcb7" : "fcb6");
                } else {
                    free(fs_src);
                    fs_src = strdup(flat_src);
                    LOG("[gles] maskflat: fs %llx replaced by flat blue writer\n", (unsigned long long)p->code[1]);
                }
            }
        }
    }
    if ((!getenv("MHGU_OVERLAY_FAST") || atoi(getenv("MHGU_OVERLAY_FAST"))) && p->code[1] == 0x7af34100ull) {
        // (post-pass 2D overlay: the translated FS multiplies v0 by gl_FragCoord.w * (1/gl_FragCoord.w),
        //  which is an expensive identity on every pixel. Keep the vertex colour and Tint epilogue only.)
        static const char *overlay_fast =
            "#version 310 es\nprecision highp float;\nprecision highp int;\n"
            "layout(std140, binding = 19) uniform Tint { vec4 ltint[2]; };\n"
            "in vec4 v0;\nout vec4 c0;\n"
            "void main() {\n  vec4 c = v0;\n"
            "  if (ltint[0].w > 0.0f) { vec3 g = c.rgb; float l = dot(g, vec3(0.299f, 0.587f, 0.114f));\n"
            "    c.rgb = mix(g, ltint[0].rgb * pow(l, ltint[1].w) + ltint[1].rgb * l, ltint[0].w); }\n"
            "  c0 = c;\n}\n";
        free(fs_src);
        fs_src = strdup(overlay_fast);
        LOG("[gles] overlayfast: fs %llx replaced by v0 passthrough + tint\n", (unsigned long long)p->code[1]);
    }
    if ((!getenv("MHGU_COLORFAST") || atoi(getenv("MHGU_COLORFAST"))) && p->code[1] == 0x7a029000ull) {
        // (colorfast: full-screen color-matrix/gamma pass 36d30200 -> 36a90200 (fs 7a029000, 1 draw/frame,
        //  ~6.7 ms GPU). The translated shader runs an interpreter switch + 3x log2/exp2 even when gamma==1.
        //  Keep the exact FCB matrix/mix/gamma semantics, but straight-line it and skip pow when gamma==1.
        //  MHGU_COLORFAST=0 restores the original translated shader.)
        static const char *colorfast =
            "#version 310 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2D;\n"
            "layout(std140) uniform FCB4 { uvec4 fcb4[16]; };\n"
            "layout(std140) uniform FCB5 { uvec4 fcb5[16]; };\n"
            "layout(std140) uniform FCB6 { uvec4 fcb6[16]; };\n"
            "layout(std140, binding = 19) uniform Tint { vec4 ltint[2]; };\n"
            "uniform sampler2D tf0;\nin vec4 v1;\nout vec4 c0;\n"
            "float as_f(uint x) { return uintBitsToFloat(x); }\n"
            "void main() {\n"
            "  vec4 s = texture(tf0, v1.xy);\n"
            "  float sr = s.r, sg = s.g, sb = s.b;\n"
            "  float r = fma(sr, as_f(fcb4[0][0]), fma(sg, as_f(fcb4[1][0]), fma(sb, as_f(fcb4[2][0]), as_f(fcb4[3][0]))));\n"
            "  float g = fma(sr, as_f(fcb4[0][1]), fma(sg, as_f(fcb4[1][1]), fma(sb, as_f(fcb4[2][1]), as_f(fcb4[3][1]))));\n"
            "  float b = fma(sr, as_f(fcb4[0][2]), fma(sg, as_f(fcb4[1][2]), fma(sb, as_f(fcb4[2][2]), as_f(fcb4[3][2]))));\n"
            "  float k = as_f(fcb5[0][3]);\n"
            "  r = max(0.0, mix(sr, r, k));\n"
            "  g = max(0.0, mix(sg, g, k));\n"
            "  b = max(0.0, mix(sb, b, k));\n"
            "  float gr = as_f(fcb6[0][0]), gg = as_f(fcb6[0][1]), gb = as_f(fcb6[0][2]);\n"
            "  if (gr != 1.0f) r = r > 0.0f ? exp2(log2(r) * gr) : 0.0f;\n"
            "  if (gg != 1.0f) g = g > 0.0f ? exp2(log2(g) * gg) : 0.0f;\n"
            "  if (gb != 1.0f) b = b > 0.0f ? exp2(log2(b) * gb) : 0.0f;\n"
            "  c0 = vec4(r, g, b, s.a);\n"
            "  if (ltint[0].w > 0.0f) { vec3 q = c0.rgb; float l = dot(q, vec3(0.299f, 0.587f, 0.114f));\n"
            "    c0.rgb = mix(q, ltint[0].rgb * pow(l, ltint[1].w) + ltint[1].rgb * l, ltint[0].w); }\n"
            "}\n";
        free(fs_src);
        fs_src = strdup(colorfast);
        LOG("[gles] colorfast: fs %llx replaced by straight-line matrix/mix/gamma pass\n", (unsigned long long)p->code[1]);
    }
    if (getenv("MHGU_FASTFXAA") && atoi(getenv("MHGU_FASTFXAA")) && p->code[1] == 0x7a83a200ull) {
        // (fastfxaa: the game's FXAA pass (fs 7a83a200, fullscreen 640x400 -> 36a90200) translated to a huge
        //  switch-dispatch shader costs ~40 ms/frame of GPU time on the G31; replace it with a plain tap. The
        //  luma tint epilogue is kept so tinted/fade screens still look right. MHGU_FASTFXAA=0 restores the real FXAA)
        static const char *fast =
            "#version 310 es\nprecision highp float;\nprecision highp int;\n"
            "layout(std140, binding = 19) uniform Tint { vec4 ltint[2]; };\n"
            "uniform sampler2D tf0;\nin vec4 v1;\nout vec4 c0;\n"
            "void main() {\n  vec4 c = textureLod(tf0, v1.xy, 0.0);\n"
            "  if (ltint[0].w > 0.0f) { vec3 g = c.rgb; float l = dot(g, vec3(0.299f, 0.587f, 0.114f));\n"
            "    c.rgb = mix(g, ltint[0].rgb * pow(l, ltint[1].w) + ltint[1].rgb * l, ltint[0].w); }\n"
            "  c0 = c;\n}\n";
        free(fs_src);
        fs_src = strdup(fast);
        LOG("[gles] fastfxaa: fs %llx replaced by single-tap passthrough\n", (unsigned long long)p->code[1]);
    }
    {  // (accepted P7/P8 defaults: flower v3 (drop dead mask sample) and ground v17 (drop mask sample).
       //  MHGU_FLOWER_VARIANT=0 / MHGU_GROUND_VARIANT=0 keep the original translated shader for A/B;
       //  MHGU_FS_OVERRIDE and MHGU_PID49_VARIANT below still take precedence for experiments.)
        const char *fv = getenv("MHGU_FLOWER_VARIANT");
        if (p->code[1] == 0x7a418000ull && fv && atoi(fv)) {
            free(fs_src); fs_src = strdup(g_fs_flower_v3);
            LOG("[gles] default flower v3 embedded applied to fs %llx\n", (unsigned long long)p->code[1]);
        }
        const char *gv = getenv("MHGU_GROUND_VARIANT");
        if (p->code[1] == 0x7aaf1500ull && gv && atoi(gv)) {
            free(fs_src); fs_src = strdup(g_fs_ground_v17);
            LOG("[gles] default ground v17 embedded applied to fs %llx\n", (unsigned long long)p->code[1]);
        }
    }
    {  // (diagnostic/optimization: MHGU_FS_OVERRIDE=<hexhash>:<path>[,<hexhash>:<path>...] replaces a matching FS with a file)
        const char *fo = getenv("MHGU_FS_OVERRIDE");
        if (fo && *fo) {
            char ob[512]; snprintf(ob, sizeof ob, "%s", fo);
            char hx[24]; snprintf(hx, sizeof hx, "%llx", (unsigned long long)p->code[1]);
            for (char *tok = strtok(ob, ","); tok; tok = strtok(NULL, ",")) {
                char *colon = strchr(tok, ':');
                if (!colon) continue;
                *colon = 0;
                if (strcasecmp(tok, hx)) continue;
                FILE *vf = fopen(colon + 1, "rb");
                if (!vf) { LOG("[gles] fsoverride: fs %llx cannot open %s\n", (unsigned long long)p->code[1], colon + 1); break; }
                fseek(vf, 0, SEEK_END); long sz = ftell(vf); fseek(vf, 0, SEEK_SET);
                char *buf = sz > 0 ? malloc((size_t)sz + 1) : NULL;
                if (buf && fread(buf, 1, (size_t)sz, vf) == (size_t)sz) {
                    buf[sz] = 0; free(fs_src); fs_src = buf;
                    LOG("[gles] fsoverride: fs %llx loaded from %s (%ld B)\n", (unsigned long long)p->code[1], colon + 1, sz);
                } else LOG("[gles] fsoverride: fs %llx read failed\n", (unsigned long long)p->code[1]);
                fclose(vf);
                break;
            }
        }
    }
    {  // (diagnostic A/B: MHGU_FS_KILL=<hash>[,<hash>...] replaces matching FS with a trivial constant writer so the
       //  GPU Timer delta vs baseline measures that program's real GPU cost without per-draw query perturbation)
        const char *fk = getenv("MHGU_FS_KILL");
        if (fk && *fk) {
            char kb[256]; snprintf(kb, sizeof kb, "%s", fk);
            char hx[24]; snprintf(hx, sizeof hx, "%llx", (unsigned long long)p->code[1]);
            int hit = 0;
            for (char *tok = strtok(kb, ", "); tok; tok = strtok(NULL, ", ")) if (!strcasecmp(tok, hx)) { hit = 1; break; }
            if (hit) {
                static const char *kill_src = "#version 310 es\nprecision highp float;\nout vec4 c0;\nvoid main() { c0 = vec4(0.25, 0.5, 0.75, 1.0); }\n";
                free(fs_src); fs_src = strdup(kill_src);
                LOG("[gles] fskill: fs %llx replaced by constant writer\n", (unsigned long long)p->code[1]);
            }
        }
    }
    {  // (diagnostic: pid49 ground FS variants; MHGU_PID49_VARIANT=1 C1 no-cubemap, 2 C2 minimal-ALU, 3 C3 single-tap floor; files /storage/mhgup/pid49_vN.glsl)
        const char *pv = getenv("MHGU_PID49_VARIANT");
        if (pv && atoi(pv) > 0 && p->code[1] == 0x7aaf1500ull) {
            char fn[96];
            snprintf(fn, sizeof fn, "/storage/mhgup/pid49_v%d.glsl", atoi(pv));
            FILE *vf = fopen(fn, "rb");
            if (vf) {
                fseek(vf, 0, SEEK_END); long sz = ftell(vf); fseek(vf, 0, SEEK_SET);
                char *buf = sz > 0 ? malloc((size_t)sz + 1) : NULL;
                if (buf && fread(buf, 1, (size_t)sz, vf) == (size_t)sz) {
                    buf[sz] = 0; free(fs_src); fs_src = buf;
                    LOG("[gles] pid49 variant %d: fs %llx loaded from %s (%ld B)\n", atoi(pv), (unsigned long long)p->code[1], fn, sz);
                }
                fclose(vf);
            } else LOG("[gles] pid49 variant: cannot open %s\n", fn);
        }
    }
    {  // (vstrim: drop VS outputs that the paired FS never declares/reads, e.g. World FS 7b808300 reads only
       //  v0/v6 while its VS writes 8 vec4 varyings. MHGU_VS_TRIM=0 disables.)
        const char *vt = getenv("MHGU_VS_TRIM");
        if (vt && atoi(vt) && vs_src && fs_src) {
            int used[8] = {0}, found = 0;
            for (const char *q = fs_src; (q = strstr(q, "in vec4 v")) != NULL; q += 8) {
                if (q[9] >= '0' && q[9] <= '7' && q[10] == ';') { used[q[9] - '0'] = 1; found++; }
            }
            if (found) {
                size_t sl = strlen(vs_src);
                char *out = malloc(sl + 1), *o = out;
                const char *l = vs_src;
                int dropped = 0;
                while (*l) {
                    const char *e = strchr(l, '\n');
                    size_t n = e ? (size_t)(e - l + 1) : strlen(l);
                    const char *s = l;
                    while (s < l + n && (*s == ' ' || *s == '\t')) s++;
                    int vi = -1;
                    if (!strncmp(s, "out vec4 v", 10) && s[10] >= '0' && s[10] <= '7' && s[11] == ';') vi = s[10] - '0';
                    else if (s[0] == 'v' && s[1] >= '0' && s[1] <= '7' && (s[2] == '[' || (s[2] == ' ' && s[3] == '='))) vi = s[1] - '0';
                    if (vi >= 0 && vi < 8 && !used[vi]) { dropped++; }
                    else { memcpy(o, l, n); o += n; }
                    l += n;
                }
                *o = 0;
                free(vs_src); vs_src = out;
                LOG("[gles] vstrim: vs %llx trimmed %d unused varying lines for fs %llx\n",
                    (unsigned long long)p->code[0], dropped, (unsigned long long)p->code[1]);
            }
        }
    }
    {  // (diagnostic: dump the generated GLSL of the programs whose vs/fs hash is listed in MHGU_DUMP_GLSL)
        const char *dl = getenv("MHGU_DUMP_GLSL");
        if (dl && *dl) {
            char b[512];
            snprintf(b, sizeof b, "%s", dl);
            for (char *tok = strtok(b, ", "); tok; tok = strtok(NULL, ", ")) {
                unsigned long long h = strtoull(tok, NULL, 16);
                if (p->code[0] != h && p->code[1] != h) continue;
                char fn[128];
                snprintf(fn, sizeof fn, "/storage/mhgup/glsl_%08llx_%08llx.glsl", (unsigned long long)p->code[0], (unsigned long long)p->code[1]);
                FILE *df = fopen(fn, "wb");
                if (df) {
                    fprintf(df, "// code[0]=%llx (VS)\n%s\n// code[1]=%llx (FS)\n%s\n", (unsigned long long)p->code[0], vs_src ? vs_src : "(null)",
                            (unsigned long long)p->code[1], fs_src ? fs_src : "(null)");
                    fclose(df);
                }
                LOG("[gles] dumped glsl %s\n", fn);
                break;
            }
        }
    }
    if (getenv("MHGU_DBGVS") && p->code[0] == strtoull(getenv("MHGU_DBGVS"), NULL, 16)) {
        const char *vm = getenv("MHGU_DBGVS_MODE") ? getenv("MHGU_DBGVS_MODE") : "0";
        char *ns;
        if (atoi(vm) == 1) {  // (diagnostic: what does the vertex-stage palette texture return?)
            ns = strdup("#version 310 es\nprecision highp float;\nprecision highp int;\n"
                        "in vec4 a0;\nin uvec4 a3;\n"
                        "layout(std140, binding=3) uniform VCB3 { uvec4 vcb3[16]; };\n"
                        "uniform sampler2D tv0;\n"
                        "out vec4 v0; out vec4 v1; out vec4 v2; out vec4 v3; out vec4 v4; out vec4 v5; out vec4 v6; out vec4 v7;\n"
                        "void main(){\n"
                        "  float k = uintBitsToFloat(vcb3[0][0]), ox = uintBitsToFloat(vcb3[0][1]), vv = uintBitsToFloat(vcb3[0][2]);\n"
                        "  float u = float(a3.x) * k + ox;\n"
                        "  vec4 t = textureLod(tv0, vec2(u, vv), 0.0);\n"
                        "  gl_Position = vec4(a0.xy, 0.0, 1.0);\n"
                        "  v0 = t; v1 = vec4(u, float(0), 0.0, 0.0); v2=vec4(0.0); v3=vec4(0.0); v4=vec4(0.0); v5=vec4(0.0); v6=vec4(0.0); v7=vec4(1.0);\n"
                        "}\n");
        } else if (atoi(vm) == 2) {  // (diagnostic: fixed uv sample of tv0 - is the vertex texture readable at all?)
            ns = strdup("#version 310 es\nprecision highp float;\n"
                        "in vec4 a0;\nuniform sampler2D tv0;\n"
                        "out vec4 v0; out vec4 v1; out vec4 v2; out vec4 v3; out vec4 v4; out vec4 v5; out vec4 v6; out vec4 v7;\n"
                        "void main(){\n"
                        "  vec4 t = textureLod(tv0, vec2(0.01, 0.0), 0.0);\n"
                        "  gl_Position = vec4(a0.xy, 0.0, 1.0);\n"
                        "  v0 = t; v1=vec4(0.0); v2=vec4(0.0); v3=vec4(0.0); v4=vec4(0.0); v5=vec4(0.0); v6=vec4(0.0); v7=vec4(1.0);\n"
                        "}\n");
        } else if (atoi(vm) == 4) {  // (diagnostic: show a3.x and vcb3[0].xy as colour: r=a3.x/255, g=vcb3[0][0]*64, b=vcb3[0][1]*64)
            ns = strdup("#version 310 es\nprecision highp float;\nprecision highp int;\n"
                        "in vec4 a0;\nin uvec4 a3;\n"
                        "layout(std140, binding=3) uniform VCB3 { uvec4 vcb3[16]; };\n"
                        "out vec4 v0; out vec4 v1; out vec4 v2; out vec4 v3; out vec4 v4; out vec4 v5; out vec4 v6; out vec4 v7;\n"
                        "void main(){\n"
                        "  gl_Position = vec4(a0.xy, 0.0, 1.0);\n"
                        "  v0 = vec4(float(a3.x)/255.0, uintBitsToFloat(vcb3[0][0])*64.0, uintBitsToFloat(vcb3[0][1])*64.0, 1.0);\n"
                        "  v1=vec4(0.0); v2=vec4(0.0); v3=vec4(0.0); v4=vec4(0.0); v5=vec4(0.0); v6=vec4(0.0); v7=vec4(1.0);\n"
                        "}\n");
        } else {  // default: trivial pass-through of attribute 0
            ns = strdup("#version 310 es\nprecision highp float;\n"
                        "in vec4 a0;\nout vec4 v0; out vec4 v1; out vec4 v2; out vec4 v3;\n"
                        "out vec4 v4; out vec4 v5; out vec4 v6; out vec4 v7;\n"
                        "void main(){ gl_Position = vec4(a0.xy, 0.0, 1.0); v0=vec4(0.0); v1=vec4(0.0); v2=vec4(0.0); v3=vec4(0.0);\n"
                        "  v4=vec4(0.0); v5=vec4(0.0); v6=vec4(0.0); v7=vec4(0.0); }\n");
        }
        free(vs_src);
        vs_src = ns;
        LOG("[gles] dbgvs override vs %llx mode %s\n", (unsigned long long)p->code[0], vm);
    }
    if (getenv("MHGU_GLES_MAGENTA") && st.rt.depth) {  // (diagnostic: solid magenta FS - does the VS rasterise at all?)
        free(fs_src);
        fs_src = strdup("#version 310 es\nprecision highp float;\nout vec4 c0;\nvoid main() { c0 = vec4(1.0, 0.0, 1.0, 1.0); }\n");
        LOG("[gles] magenta fs override vs %llx\n", (unsigned long long)p->code[0]);
    }
    if (getenv("MHGU_DBGFS")) {  // (diagnostic: replace one program's FS with a probe that prints its varyings as colour)
        unsigned long long want = strtoull(getenv("MHGU_DBGFS"), NULL, 16);
        if (p->code[1] == want) {
            const char *mode = getenv("MHGU_DBGFS_MODE") ? getenv("MHGU_DBGFS_MODE") : "0";
            const char *body = "c0 = vec4(v0.z, v1.z, v2.z, 1.0);";
            switch (atoi(mode)) {
            case 1: body = "c0 = vec4(v4.w, v5.x, v5.z, 1.0);"; break;
            case 2: body = "c0 = vec4(v0.x, v0.y, v5.y, 1.0);"; break;
            case 3: body = "c0 = vec4(v1.x, v1.y, v2.x, 1.0);"; break;
            case 4: body = "c0 = vec4(v2.y, v6.x, v6.z, 1.0);"; break;
            case 5: body = "c0 = vec4(v4.x, v4.y, v4.z, 1.0);"; break;
            case 6: body = "c0 = vec4(v0.w, v1.w, v2.w, 1.0);"; break;
            case 9: body = "c0 = vec4(1.0, 0.0, 1.0, 1.0);"; break;
            case 10: body = "c0 = vec4(v0.x*0.25+0.5, v0.y*0.25+0.5, v0.z*0.25+0.5, 1.0);"; break;
            case 11: body = "c0 = vec4(v0.w*0.25+0.5, v1.x, 0.0, 1.0);"; break;
            case 12: body = "c0 = vec4(v0.x, v0.y, v0.z, 1.0);"; break;
            default: break;
            }
            char *ns = malloc(512);
            snprintf(ns, 512,
                     "#version 310 es\nprecision highp float;\n"
                     "in vec4 v0;\nin vec4 v1;\nin vec4 v2;\nin vec4 v3;\nin vec4 v4;\nin vec4 v5;\nin vec4 v6;\nin vec4 v7;\n"
                     "out vec4 c0;\nvoid main(){ %s }\n",
                     body);
            free(fs_src);
            fs_src = ns;
            LOG("[gles] dbgfs override fs %llx mode %s\n", (unsigned long long)p->code[1], mode);
        }
    }
    {  // (diagnostic: dump every program's GLSL so it can be read offline)
        static int dumped;
        mkdir("cache", 0755); mkdir("cache/glsl", 0755);
        int di = dumped++;
        char pth[80];
        snprintf(pth, sizeof pth, "cache/glsl/p%d_vs.glsl", di);
        FILE *f = fopen(pth, "wb");
        if (f) { fwrite(vs_src, 1, strlen(vs_src), f); fclose(f); }
        snprintf(pth, sizeof pth, "cache/glsl/p%d_fs.glsl", di);
        f = fopen(pth, "wb");
        if (f) { fwrite(fs_src, 1, strlen(fs_src), f); fclose(f); }
        LOG("[gles] prog dump %d: vs %llx fs %llx (vntex %d fntex %d vattr %x vcb %x fcb %x fout %x)\n", di,
            (unsigned long long)p->code[0], (unsigned long long)p->code[1], p->vi->ntex, p->fi->ntex,
            p->vi->attr_mask, p->vi->cbuf_mask, p->fi->cbuf_mask, p->fi->out_mask);
    }
    GLuint vs = es_compile(vs_src, STAGE_VERTEX, "vs");
    GLuint fs = es_compile(fs_src, STAGE_FRAGMENT, "fs");
    free(vs_src);
    free(fs_src);
    if (!vs || !fs) { p->state = 2; return false; }
    GLuint pr = pool_prog_n > 0 ? pool_prog[--pool_prog_n] : glCreateProgram();
    glAttachShader(pr, vs);
    glAttachShader(pr, fs);
    for (int i = 0; i < 32; i++)
        if (p->vi->attr_mask & (1u << i)) {
            char nm[8];
            snprintf(nm, sizeof nm, "a%d", i);
            glBindAttribLocation(pr, (GLuint)i, nm);
        }
    {  // (glBindFragDataLocation is missing from this Mesa's libGLESv2 exports: resolve it; NULL: the
       // fragment outputs' declaration order is the rt order, which Mesa assigns as its locations anyway)
        static void (GL_APIENTRY *pBindFragData)(GLuint, GLuint, const GLchar *);
        if (!pBindFragData) pBindFragData = (void (GL_APIENTRY *)(GLuint, GLuint, const GLchar *))SDL_GL_GetProcAddress("glBindFragDataLocation");
        if (pBindFragData)
            for (int rt = 0; rt < 8; rt++)
                if (p->fi->out_mask & (0xFu << (rt * 4))) {
                    char nm[8];
                    snprintf(nm, sizeof nm, "c%d", rt);
                    pBindFragData(pr, (GLuint)rt, nm);
                }
    }
    glLinkProgram(pr);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(pr, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048];
        GLsizei n = 0;
        glGetProgramInfoLog(pr, sizeof log - 1, &n, log);
        log[n] = 0;
        if (!p->logged_fail++) LOG("[gles] program link failed (vs %llx fs %llx):\n%.1800s\n",
                                   (unsigned long long)p->code[0], (unsigned long long)p->code[1], log);
        glDeleteProgram(pr);
        p->state = 2;
        return false;
    }
    p->p = pr;
    glUseProgram(pr);  // (glUniform* below act on the current program: glLinkProgram does not make it current)
    sc_invalidate_prog();
    es_bind_blocks(p);
    p->state = 1;
    (void)t0;
    return true;
}

static Prog *get_program(NvnProgram *np, ShaderKey *vkey, ShaderKey *fkey) {
    if (!(np->stage_mask & 1) || !(np->stage_mask & 2)) return NULL;
    uint64_t h = 0xcbf29ce484222325ull;
    h = h * 0x100000001B3ull ^ np->stages[0].code_addr;
    h = h * 0x100000001B3ull ^ np->stages[1].code_addr;
    for (size_t i = 0; i < sizeof *vkey; i++) h = h * 0x100000001B3ull ^ ((const uint8_t *)vkey)[i];
    for (size_t i = 0; i < sizeof *fkey; i++) h = h * 0x100000001B3ull ^ ((const uint8_t *)fkey)[i];
    if (!h) h = 1;
    Prog *p = prog_slot(h);
    if (!p->np) {
        p->np = np;
        p->code[0] = np->stages[0].code_addr; p->code[1] = np->stages[1].code_addr;
        p->cmax[0] = np->stages[0].const_offset ? np->stages[0].const_offset : 0x10000;
        p->cmax[1] = np->stages[1].const_offset ? np->stages[1].const_offset : 0x10000;
        p->vkey = *vkey; p->fkey = *fkey;
        prog_build(p);
    }
    return p->state == 1 ? p : NULL;
}

void backend_program_created(const NvnProgram *np) {
    (void)np;  // (the game tells us its programs ahead of use; we build lazily at the first draw)
}

// ================================================================== render passes (FBOs)
static bool in_pass;
static uint32_t pass_w, pass_h;     // physical size of the current pass
static uint32_t pass_lw, pass_lh;   // logical (guest) size of the current pass (differs from pass_w/h only for MHGU_SCENE_RT_SCALE)
static GLint pass_internal[8];
static bool pass_stencil;
static GLuint cur_fbo;
static GLenum fbo_target_of(TexBackend *b) { return b->target == GL_TEXTURE_CUBE_MAP ? GL_TEXTURE_CUBE_MAP_POSITIVE_X : b->target; }

static void fbo_attach(GLenum fb, GLenum point, TexBackend *b, NvnTextureView *v, uint8_t has_view) {
    uint32_t lv = has_view && (v->setmask & 1) ? v->base_level : 0;
    uint32_t ly = has_view && (v->setmask & 2) ? v->min_layer : 0;
    if (b->target == GL_TEXTURE_3D)
        glFramebufferTextureLayer(fb, point, b->tex, lv, ly);
    else if (ly || b->target == GL_TEXTURE_2D_ARRAY)
        glFramebufferTextureLayer(fb, point, b->tex, lv, ly);
    else
        glFramebufferTexture2D(fb, point, fbo_target_of(b), b->tex, (GLint)lv);
}
static void pass_fbo_attach(GLenum point, TexBackend *b, NvnTextureView *v, uint8_t has_view) {
    fbo_attach(GL_DRAW_FRAMEBUFFER, point, b, v, has_view);
}
// (opt P5: render-target FBO cache. begin_pass/end_pass used to create and delete an FBO on every pass; the
//  village frame cycles through a handful of RT combinations (scene, mask, depth, post chain), and Mesa pays a
//  visible CPU cost for FBO construction/attachment/status checks. Keep complete FBOs keyed by RT attachments.)
#define FBO_CACHE_N 128
typedef struct {
    uint8_t used, ncolor, has_dv, stencil;
    NvnTexture *c[8];
    uint8_t has_cv[8];
    uint16_t c_base[8], c_layer[8];
    NvnTexture *depth;
    uint16_t d_base, d_layer;
    GLuint fbo;
    uint32_t lw, lh, pw, ph;
} FboCacheEnt;
static FboCacheEnt g_fc[FBO_CACHE_N];
static int g_fc_n;
static void fbo_cache_invalidate_tex(NvnTexture *t) {
    if (!t) return;
    for (int i = 0; i < g_fc_n; i++) {
        FboCacheEnt *e = &g_fc[i];
        if (!e->used) continue;
        int hit = e->depth == t;
        for (int k = 0; !hit && k < e->ncolor; k++) if (e->c[k] == t) hit = 1;
        if (hit) {
            if (e->fbo == cur_fbo) cur_fbo = 0;
            if (e->fbo) glDeleteFramebuffers(1, &e->fbo);
            e->used = 0;
        }
    }
}

static void gq_pass_begin(void) {
    if (g_gq_cur >= 0) { glEndQuery(GQ_TIME_ELAPSED); g_gq_cur = -1; }  // (pass restarted on a new RT without end_pass)
    if (!g_tq_ok || !g_ro.gpuq) return;
    int i = g_gq_next++ % GQ_N;
    if (g_gq[i].active) return;  // (ring slot still held by an in-flight result: skip timing this pass)
    if (!g_gq[i].q) glGenQueries(1, &g_gq[i].q);
    if (!g_gq[i].q) return;
    glBeginQuery(GQ_TIME_ELAPSED, g_gq[i].q);
    g_gq[i].active = 2;  // 2 = query issued, result not yet collected
    g_gq[i].frame = g_frame_id;
    g_gq[i].draws = 0;
    NvnTexture *tc = st.rt.color[0];
    if (tc) { g_gq[i].addr = (uint32_t)tc->addr; g_gq[i].w = tc->width; g_gq[i].h = tc->height; }
    else if (st.rt.depth) { g_gq[i].addr = (uint32_t)st.rt.depth->addr; g_gq[i].w = st.rt.depth->width; g_gq[i].h = st.rt.depth->height; }
    else { g_gq[i].addr = 0; g_gq[i].w = g_gq[i].h = 0; }
    g_gq_cur = i;
}
static void gq_pass_end(void) {
    if (g_gq_cur >= 0) { glEndQuery(GQ_TIME_ELAPSED); g_gq_cur = -1; }
}
static void gq_poll(void) {  // (once per present: harvest finished queries; never blocks)
    if (!g_tq_ok) return;
    for (int i = 0; i < GQ_N; i++) {
        if (g_gq[i].active != 2 || i == g_gq_cur) continue;
        GLuint avail = 0;
        glGetQueryObjectuiv(g_gq[i].q, 0x8867 /* GL_QUERY_RESULT_AVAILABLE */, &avail);
        if (!avail) continue;
        GLuint64 ns = 0;
        pGetQuery64(g_gq[i].q, 0x8866 /* GL_QUERY_RESULT */, &ns);
        g_gq[i].active = 0;
        int dr = g_gq[i].draws;
        if (dr <= 0) continue;
        if (g_gq_trace_frame && g_gq[i].frame == g_gq_trace_frame)
            LOG("[gles] gpu pass: f%llu rt=%08x %ux%u draws=%d gpu=%.3fms\n", (unsigned long long)g_gq[i].frame, g_gq[i].addr,
                g_gq[i].w, g_gq[i].h, dr, (double)ns / 1e6);
        int k = 0;
        for (; k < g_gpurts_n; k++) if (g_gpurts[k].addr == g_gq[i].addr) break;
        if (k == g_gpurts_n) {
            if (g_gpurts_n >= 32) continue;
            g_gpurts[k] = (typeof(g_gpurts[k])){0};
            g_gpurts[k].addr = g_gq[i].addr; g_gpurts[k].w = g_gq[i].w; g_gpurts[k].h = g_gq[i].h;
            g_gpurts_n++;
        }
        g_gpurts[k].passes++; g_gpurts[k].draws += (uint32_t)dr; g_gpurts[k].gpu_ns += ns;
    }
}

// ---- GPU ledger implementation (v2: no nested queries, skip OTHER pass queries, free-slot fences)
static int gpl_class_of(uint32_t addr) {
    if (addr == 0x36940200u) return GPL_SCENE;
    if (addr == 0x36fd0200u) return GPL_MASK;
    if (addr == 0x36a90200u) return GPL_POST;
    if (addr == 0x36e80200u) return GPL_DEPTH;
    if (addr == 0x41db0200u) return GPL_SHADOW;
    return GPL_OTHER;
}
static int gpl_rt_index(uint32_t addr, uint32_t w, uint32_t h, uint32_t fmt, int cls) {
    for (int i = 0; i < g_gpl_rt_n; i++) if (g_gpl_rt[i].addr == addr) return i;
    if (g_gpl_rt_n >= GPL_RT_N) return -1;
    int i = g_gpl_rt_n++;
    memset(&g_gpl_rt[i], 0, sizeof g_gpl_rt[i]);
    int rcls = gpl_class_of(addr);
    if (rcls == GPL_OTHER) rcls = cls;
    g_gpl_rt[i].addr = addr; g_gpl_rt[i].w = w; g_gpl_rt[i].h = h; g_gpl_rt[i].fmt = fmt; g_gpl_rt[i].cls = rcls;
    return i;
}
static void gpl_pass_begin_meta(void) {
    if (!gpl_enabled()) return;
    g_gpl_passes++;
    NvnTexture *t = st.rt.color[0] ? st.rt.color[0] : st.rt.depth;
    g_pl_pass_addr = t ? (uint32_t)t->addr : 0;
    g_pl_pass_w = t ? t->width : 0; g_pl_pass_h = t ? t->height : 0; g_pl_pass_fmt = t ? t->format : 0;
    g_pl_pass_seq = g_pass_seq; g_pl_pass_cls = gpl_class_of(g_pl_pass_addr);
    if (g_pl_pass_addr != g_gpl_last_rt) { g_gpl_rtsw++; g_gpl_last_rt = g_pl_pass_addr; }
}
static void gpl_seg_start(int cls) {
    if (!gpl_enabled() || !g_tq_ok) return;
    if (cls == GPL_OTHER) { g_pl_cur = -1; return; }  // (no timer query for tiny passes: low-perturbation ledger)
    int i = g_pl_next++ % GPL_PQ_N;
    if (g_pl[i].active) { g_pl_slot_skip++; g_pl_cur = -1; return; }
    if (!g_pl[i].q) glGenQueries(1, &g_pl[i].q);
    if (!g_pl[i].q) { g_pl_cur = -1; return; }
    glBeginQuery(GQ_TIME_ELAPSED, g_pl[i].q);
    g_pl[i].active = 2; g_pl[i].frame = g_frame_id; g_pl[i].seq = g_pl_pass_seq;
    g_pl[i].addr = g_pl_pass_addr; g_pl[i].w = g_pl_pass_w; g_pl[i].h = g_pl_pass_h; g_pl[i].fmt = g_pl_pass_fmt;
    g_pl[i].cls = cls; g_pl[i].draws = 0; g_pl[i].cpu_ns = 0; g_pl[i].issue_ns = plat_now_ns();
    g_pl[i].progs[0] = g_pl[i].progs[1] = 0;
    g_pl[i].tag = 0; g_pl[i].pid = 0;
    g_pl_cur = i;
}
static void gpl_seg_end(void) {
    if (!gpl_enabled()) return;
    if (g_pl_cur >= 0 && g_tq_ok) glEndQuery(GQ_TIME_ELAPSED);
    g_pl_cur = -1;
}
static void gpl_pass_end(void);
static void gpl_pass_begin(void) {
    if (!gpl_enabled()) return;
    if (g_pl_cur >= 0) gpl_pass_end();  // close a pass that ended implicitly (clear_region path has no end_pass)
    gpl_pass_begin_meta();
    gpl_seg_start(g_pl_pass_cls);
}
static void gpl_ground_begin(void) {
    if (!gpl_enabled()) return;
    gpl_seg_end();
    gpl_seg_start(GPL_GROUND);
}
static void gpl_ground_end(void) {
    if (!gpl_enabled()) return;
    gpl_seg_end();
    if (g_pl_pass_cls != GPL_OTHER) gpl_seg_start(g_pl_pass_cls);
}
static void gpl_draw_done(uint64_t dt_ns, int is_ground, int pid, uint32_t tag) {
    if (!gpl_enabled()) return;
    if (g_pl_cur >= 0) {
        g_pl[g_pl_cur].draws++; g_pl[g_pl_cur].cpu_ns += dt_ns;
        if (pid > 0 && pid < 128) g_pl[g_pl_cur].progs[(pid >> 6) & 1] |= 1ull << (pid & 63);
        if (gpl_mode() == 4) {
            // (mode 4: one timer query per draw, tagged with the FS hash for per-program GPU attribution)
            g_pl[g_pl_cur].tag = tag; g_pl[g_pl_cur].pid = (uint32_t)pid;
            gpl_seg_end();
            if (g_pl_pass_cls != GPL_OTHER) gpl_seg_start(g_pl_pass_cls);
            return;
        }
    }
    if (is_ground) gpl_ground_end();
}
static void gpl_fence_issue(void) {
    if (!gpl_enabled() || !g_sync_ok || gpl_mode() >= 3) return;  // mode 3 = pass timers only, no fences
    int cls = g_pl_pass_cls;
    if (cls != GPL_SCENE && cls != GPL_MASK && cls != GPL_POST && cls != GPL_DEPTH && cls != GPL_SHADOW) return;
    // issue fences only for RTs that actually show up as same-frame sampled producers in this scene
    uint32_t a = g_pl_pass_addr;
    if (a != 0x36940200u && a != 0x36fd0200u && a != 0x36a90200u && a != 0x36be0200u && a != 0x36d30200u && a != 0x3d1bca00u && a != 0x41d90200u) return;
    int i = -1;
    for (int k = 0; k < GPL_FN; k++) if (!g_gf[k].s) { i = k; break; }
    if (i < 0) { g_gpl_f_skipped++; return; }
    GLFENCE s = pFenceSync(0x9117 /* GL_SYNC_GPU_COMMANDS_COMPLETE */, 0);
    if (!s) return;
    g_gf[i].s = s; g_gf[i].addr = a; g_gf[i].cls = cls;
    g_gf[i].frame = g_frame_id; g_gf[i].seq = g_pl_pass_seq; g_gf[i].issue_ns = plat_now_ns();
    g_gf[i].signaled = 0; g_gf[i].raw_checked = 0; g_gf[i].raw_pending = 0;
    g_gpl_f_issued++;
    if (cls >= 0 && cls < GPL_CLS_N) g_gpl_f_iss_cls[cls]++;
}
static void gpl_pass_end(void) {
    if (!gpl_enabled()) return;
    gpl_seg_end();
    gpl_fence_issue();
}
static void gpl_note_raw(uint32_t saddr, uint64_t dt_ns) {
    if (!gpl_enabled()) return;
    g_gpl_raw_draws++; g_gpl_raw_ns += dt_ns;
    int fi = -1;
    for (int i = 0; i < GPL_FN; i++)
        if (g_gf[i].s && g_gf[i].addr == saddr && g_gf[i].frame == g_frame_id) { fi = i; break; }
    if (fi < 0) { g_gpl_raw_nofence++; return; }
    if (!g_gf[fi].raw_checked) {
        GLenum r = 0x911B;
        if (!g_gf[fi].signaled) r = pClientWaitSync(g_gf[fi].s, 0, 0);
        g_gf[fi].raw_checked = 1;
        g_gf[fi].raw_pending = (r == 0x911B /* GL_TIMEOUT_EXPIRED */);
    }
    if (g_gf[fi].raw_pending) g_gpl_raw_pending++; else g_gpl_raw_signaled++;
}
static void gpl_poll(void) {  // (called at present; never blocks)
    if (!gpl_enabled() || !g_tq_ok) return;
    uint64_t cur = g_frames;
    for (int i = 0; i < GPL_PQ_N; i++) {
        if (g_pl[i].active != 2 || i == g_pl_cur) continue;
        if (g_pl[i].frame + 2 > cur) continue;
        GLuint avail = 0;
        glGetQueryObjectuiv(g_pl[i].q, 0x8867 /* GL_QUERY_RESULT_AVAILABLE */, &avail);
        if (!avail) continue;
        GLuint64 ns = 0;
        pGetQuery64(g_pl[i].q, 0x8866 /* GL_QUERY_RESULT */, &ns);
        int cls = g_pl[i].cls;
        if (cls < 0 || cls >= GPL_CLS_N) cls = GPL_OTHER;
        g_gpl_cls[cls].gpu_ns += ns; g_gpl_cls[cls].cpu_ns += g_pl[i].cpu_ns;
        g_gpl_cls[cls].passes++; g_gpl_cls[cls].draws += (uint32_t)g_pl[i].draws;
        g_gpl_cls[cls].progs[0] |= g_pl[i].progs[0]; g_gpl_cls[cls].progs[1] |= g_pl[i].progs[1];
        if (g_gpl_cls_sn[cls] < 128) g_gpl_cls_samp[cls][g_gpl_cls_sn[cls]++] = ns;
        if (gpl_mode() == 4 && g_pl[i].tag) {
            int pi = -1;
            for (int k = 0; k < g_pp_n; k++) if (g_pp[k].hash == g_pl[i].tag) { pi = k; break; }
            if (pi < 0 && g_pp_n < 128) { pi = g_pp_n++; memset(&g_pp[pi], 0, sizeof g_pp[pi]); g_pp[pi].hash = g_pl[i].tag; g_pp[pi].pid = g_pl[i].pid; }
            if (pi >= 0) { g_pp[pi].gpu_ns += ns; g_pp[pi].calls++; g_pp[pi].draws += (uint32_t)g_pl[i].draws; }
        }
        int ri = gpl_rt_index(g_pl[i].addr, g_pl[i].w, g_pl[i].h, g_pl[i].fmt, cls);
        if (ri >= 0) {
            g_gpl_rt[ri].gpu_ns += ns; g_gpl_rt[ri].cpu_ns += g_pl[i].cpu_ns;
            g_gpl_rt[ri].passes++; g_gpl_rt[ri].draws += (uint32_t)g_pl[i].draws;
        }
        g_gpl_frame_ns += ns; g_gpl_frame_n++;
        g_pl[i].active = 0;
    }
    if (g_sync_ok) {
        for (int i = 0; i < GPL_FN; i++) {
            if (!g_gf[i].s) continue;
            if (g_gf[i].frame + 1 > cur) continue;
            GLenum r = pClientWaitSync(g_gf[i].s, 0, 0);
            if (r == 0x911B /* TIMEOUT */) { g_gpl_f_pending_obs++; continue; }
            uint64_t now = plat_now_ns();
            if (now > g_gf[i].issue_ns) g_gpl_f_lat_ns += now - g_gf[i].issue_ns;
            if (cur >= g_gf[i].frame) g_gpl_f_lat_frames += (uint32_t)(cur - g_gf[i].frame);
            if (r == 0x911A || r == 0x911C) g_gf[i].signaled = 1;
            g_gpl_f_observed++;
            pDeleteSync(g_gf[i].s);
            g_gf[i].s = NULL;
        }
    }
}
static void gpl_frame_end(void) { }
static void gpl_log(int win) {
    if (!gpl_enabled()) return;
    double fn = g_gpl_frame_n ? (double)g_gpl_frame_ns / 1e6 / win : 0.0;
    LOG("[gles] gpul: passsum %.1fms/f | exec %.1f | present %.1f swap %.1f | passes %.1f/f rtsw %.1f/f | raw %.1f/f cpu %.2fms pend %.0f%% sig %.0f%% nof %.0f%% | fence iss %.1f/f skip %u pendobs %u obs %u lat %.2ff %.1fms\n",
        fn, (double)g_perf_exec_ns / 1e6 / win, (double)g_perf_present_ns / 1e6 / win, (double)g_perf_swap_ns / 1e6 / win,
        (double)g_gpl_passes / win, (double)g_gpl_rtsw / win,
        (double)g_gpl_raw_draws / win, (double)g_gpl_raw_ns / 1e6 / win,
        g_gpl_raw_draws ? 100.0 * g_gpl_raw_pending / g_gpl_raw_draws : 0.0,
        g_gpl_raw_draws ? 100.0 * g_gpl_raw_signaled / g_gpl_raw_draws : 0.0,
        g_gpl_raw_draws ? 100.0 * g_gpl_raw_nofence / g_gpl_raw_draws : 0.0,
        (double)g_gpl_f_issued / win, g_gpl_f_skipped, g_gpl_f_pending_obs, g_gpl_f_observed,
        g_gpl_f_observed ? (double)g_gpl_f_lat_frames / g_gpl_f_observed : 0.0,
        g_gpl_f_observed ? (double)g_gpl_f_lat_ns / 1e6 / g_gpl_f_observed : 0.0);
    LOG("[gles] gpul miss: slot_skip %u | fence_cls scene %.1f mask %.1f post %.1f depth %.1f\n",
        g_pl_slot_skip, g_gpl_f_iss_cls[GPL_SCENE] / (double)win, g_gpl_f_iss_cls[GPL_MASK] / (double)win,
        g_gpl_f_iss_cls[GPL_POST] / (double)win, g_gpl_f_iss_cls[GPL_DEPTH] / (double)win);
    char b[900]; int o = 0;
    for (int c = 0; c < GPL_CLS_N && o < 760; c++)
        o += snprintf(b + o, sizeof b - (size_t)o, "%s%s g%.2f c%.2f d%.1f p%.1f",
            c ? " | " : "", gpl_cls_name[c], (double)g_gpl_cls[c].gpu_ns / 1e6 / win, (double)g_gpl_cls[c].cpu_ns / 1e6 / win,
            (double)g_gpl_cls[c].draws / win, (double)g_gpl_cls[c].passes / win);
    if (o > 0) LOG("[gles] gpul cls: %s\n", b);
    for (int c = 0; c < GPL_CLS_N; c++) {
        int n = g_gpl_cls_sn[c];
        if (!n) continue;
        uint64_t v[128];
        for (int i = 0; i < n; i++) v[i] = g_gpl_cls_samp[c][i];
        for (int a = 1; a < n; a++) { uint64_t x = v[a]; int k = a - 1; while (k >= 0 && v[k] > x) { v[k + 1] = v[k]; k--; } v[k + 1] = x; }
        int p95 = v[(int)((n - 1) * 0.95)];
        LOG("[gles] gpul stat: %s n=%d avg %.2f p95 %.2f max %.2f ms/pass | prN %d\n",
            gpl_cls_name[c], n, (double)g_gpl_cls[c].gpu_ns / 1e6 / (n ? n : 1), (double)p95 / 1e6, (double)v[n - 1] / 1e6,
            __builtin_popcountll(g_gpl_cls[c].progs[0]) + __builtin_popcountll(g_gpl_cls[c].progs[1]));
    }
    if (g_gpl_edge_n > 0) {
        int usede[GPL_EDGE_N]; memset(usede, 0, sizeof usede);
        char eb[700]; int eo = 0;
        for (int n = 0; n < 10 && n < g_gpl_edge_n && eo < 620; n++) {
            int bi = -1;
            for (int i = 0; i < g_gpl_edge_n; i++) if (!usede[i] && (bi < 0 || g_gpl_edge[i].cnt > g_gpl_edge[bi].cnt)) bi = i;
            if (bi < 0) break;
            usede[bi] = 1;
            eo += snprintf(eb + eo, sizeof eb - (size_t)eo, " %08x->%08x x%.1f/f cpu%.2fms |", g_gpl_edge[bi].prod, g_gpl_edge[bi].cons,
                (double)g_gpl_edge[bi].cnt / win, (double)g_gpl_edge[bi].ns / 1e6 / win);
        }
        if (eo > 0) LOG("[gles] gpul rawedge:%s\n", eb);
    }
    o = 0; b[0] = 0;
    int used[GPL_RT_N]; memset(used, 0, sizeof used);
    for (int n = 0; n < 10 && n < g_gpl_rt_n && o < 720; n++) {
        int bi = -1;
        for (int i = 0; i < g_gpl_rt_n; i++) if (!used[i] && (bi < 0 || g_gpl_rt[i].gpu_ns > g_gpl_rt[bi].gpu_ns)) bi = i;
        if (bi < 0) break;
        used[bi] = 1;
        o += snprintf(b + o, sizeof b - (size_t)o, " %08x %ux%u %s g%.2f c%.2f d%.0f p%.0f |", g_gpl_rt[bi].addr, g_gpl_rt[bi].w, g_gpl_rt[bi].h,
            gpl_cls_name[g_gpl_rt[bi].cls < GPL_CLS_N ? g_gpl_rt[bi].cls : 0],
            (double)g_gpl_rt[bi].gpu_ns / 1e6 / win, (double)g_gpl_rt[bi].cpu_ns / 1e6 / win,
            (double)g_gpl_rt[bi].draws / win, (double)g_gpl_rt[bi].passes / win);
    }
    if (o > 0) LOG("[gles] gpul rt:%s\n", b);
    if (gpl_mode() == 4 && g_pp_n > 0) {
        int usedp[128]; memset(usedp, 0, sizeof usedp);
        o = 0; b[0] = 0;
        for (int n = 0; n < 14 && n < g_pp_n && o < 760; n++) {
            int bi = -1;
            for (int i = 0; i < g_pp_n; i++) if (!usedp[i] && (bi < 0 || g_pp[i].gpu_ns > g_pp[bi].gpu_ns)) bi = i;
            if (bi < 0) break;
            usedp[bi] = 1;
            o += snprintf(b + o, sizeof b - (size_t)o, " p%u:%08x g%.2f d%.1f |", g_pp[bi].pid, g_pp[bi].hash,
                (double)g_pp[bi].gpu_ns / 1e6 / win, (double)g_pp[bi].draws / win);
        }
        if (o > 0) LOG("[gles] gpul prtop:%s\n", b);
        g_pp_n = 0;
    }
    memset(g_gpl_cls, 0, sizeof g_gpl_cls); memset(g_gpl_rt, 0, sizeof g_gpl_rt); g_gpl_rt_n = 0;
    memset(g_gpl_cls_sn, 0, sizeof g_gpl_cls_sn); g_gpl_edge_n = 0;
    g_gpl_frame_ns = 0; g_gpl_frame_n = 0; g_gpl_passes = 0; g_gpl_rtsw = 0;
    g_gpl_raw_ns = g_gpl_raw_draws = g_gpl_raw_pending = g_gpl_raw_signaled = g_gpl_raw_nofence = 0;
    g_gpl_f_issued = g_gpl_f_pending_obs = g_gpl_f_observed = 0; g_gpl_f_lat_ns = 0; g_gpl_f_lat_frames = 0;
    g_gpl_f_skipped = 0; g_pl_slot_skip = 0; memset(g_gpl_f_iss_cls, 0, sizeof g_gpl_f_iss_cls);
}

static void begin_pass(void) {
    if (in_pass && !st.rt_dirty) return;
    st.rt_dirty = false;
    // textures render targets write into are GPU-owned now: their guest contents are not re-uploaded
    for (int i = 0; i < st.rt.ncolor; i++)
        if (st.rt.color[i]) renderer_mark_gpu_owned(st.rt.color[i]);
    if (st.rt.depth) renderer_mark_gpu_owned(st.rt.depth);
    // (opt P5: reuse a cached complete FBO for this RT attachment set)
    uint32_t knc = st.rt.ncolor > 8 ? 8 : st.rt.ncolor;
    FboCacheEnt *fce = NULL;
    for (int i = 0; i < g_fc_n; i++) {
        FboCacheEnt *e = &g_fc[i];
        if (!e->used || e->ncolor != knc) continue;
        if (e->depth != st.rt.depth || e->has_dv != (uint8_t)(st.rt.depth && st.rt.has_dview)) continue;
        int ok = 1;
        for (uint32_t k = 0; k < knc; k++) {
            if (e->c[k] != st.rt.color[k] || e->has_cv[k] != (uint8_t)(st.rt.color[k] && st.rt.has_cview[k])) { ok = 0; break; }
            if (st.rt.color[k] && st.rt.has_cview[k]) {
                uint16_t bl = (st.rt.cview[k].setmask & 1) ? st.rt.cview[k].base_level : 0;
                uint16_t ml = (st.rt.cview[k].setmask & 2) ? st.rt.cview[k].min_layer : 0;
                if (e->c_base[k] != bl || e->c_layer[k] != ml) { ok = 0; break; }
            }
        }
        if (!ok) continue;
        if (st.rt.depth && st.rt.has_dview) {
            uint16_t bl = (st.rt.dview.setmask & 1) ? st.rt.dview.base_level : 0;
            uint16_t ml = (st.rt.dview.setmask & 2) ? st.rt.dview.min_layer : 0;
            if (e->d_base != bl || e->d_layer != ml) continue;
        }
        fce = e;
        break;
    }
    if (fce) {
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fce->fbo);
        uint32_t ac = 0;
        for (uint32_t i = 0; i < knc; i++) if (st.rt.color[i]) ac++;
        GLenum draws[8];
        if (!ac) { draws[0] = GL_COLOR_ATTACHMENT0; glDrawBuffers(1, draws); }
        else { for (uint32_t i = 0; i < ac; i++) draws[i] = GL_COLOR_ATTACHMENT(i); glDrawBuffers((GLsizei)ac, draws); }
        pass_lw = fce->lw; pass_lh = fce->lh; pass_w = fce->pw; pass_h = fce->ph;
        pass_stencil = fce->stencil != 0;
        cur_fbo = fce->fbo;
        in_pass = true;
        g_prof_passes++;
        g_pass_seq++;
        gq_pass_begin();
        gpl_pass_begin();
        return;
    }
    GLuint fbo = 0;
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo);
    uint32_t ncolor = 0;
    uint32_t minw = UINT32_MAX, minh = UINT32_MAX;
    uint32_t minpw = UINT32_MAX, minph = UINT32_MAX;
    GLenum draws[8];
    pass_stencil = false;
    for (int i = 0; i < st.rt.ncolor; i++) {
        NvnTexture *t = st.rt.color[i];
        if (!t) continue;
        TexBackend *b = tex_backend(t);
        if (!b->tex) tex_create(t, b);
        GLenum point = GL_COLOR_ATTACHMENT(i);
        pass_fbo_attach(point, b, &st.rt.cview[i], st.rt.has_cview[i]);
        draws[ncolor++] = point;
        uint32_t ew = b->width, eh = b->height;
        if (st.rt.has_cview[i] && (st.rt.cview[i].setmask & 1)) { ew >>= st.rt.cview[i].base_level; if (!ew) ew = 1; eh >>= st.rt.cview[i].base_level; if (!eh) eh = 1; }
        if (ew < minw) minw = ew;
        if (eh < minh) minh = eh;
        uint32_t pw = b->phys_w ? b->phys_w : ew, ph = b->phys_h ? b->phys_h : eh;
        if (pw < minpw) minpw = pw;
        if (ph < minph) minph = ph;
    }
    if (st.rt.depth) {
        TexBackend *b = tex_backend(st.rt.depth);
        if (!b->tex) tex_create(st.rt.depth, b);
        uint32_t dw = b->phys_w ? b->phys_w : b->width, dh = b->phys_h ? b->phys_h : b->height;
        if (minpw != UINT32_MAX && (dw != minpw || dh != minph)) {
            if (mask_rt_scale() < 1.0f) {
                // (exp P8: mask RT rendered at reduced physical size; give it a private matching depth target
                //  so the shared full-size depth buffer 36e80200 stays untouched/attached elsewhere)
                GLenum dfmt = renderer_format_has_stencil(st.rt.depth->format) ? GL_DEPTH24_STENCIL8 : GL_DEPTH_COMPONENT24;
                static struct { uint32_t w, h; GLenum fmt; GLuint tex; } dsl[4];
                int di = -1;
                for (int i = 0; i < 4; i++) if (dsl[i].tex && dsl[i].w == minpw && dsl[i].h == minph && dsl[i].fmt == dfmt) { di = i; break; }
                for (int i = 0; i < 4 && di < 0; i++) if (!dsl[i].tex) { di = i; }
                if (di >= 0) {
                    if (!dsl[di].tex) {
                        glGenTextures(1, &dsl[di].tex);
                        sc_bind_tex(GL_TEXTURE_2D, dsl[di].tex);
                        glTexStorage2D(GL_TEXTURE_2D, 1, dfmt, (GLint)minpw, (GLint)minph);
                        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
                        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
                        dsl[di].w = minpw; dsl[di].h = minph; dsl[di].fmt = dfmt;
                        static int logn;
                        if (logn++ < 4) LOG("[gles] mask rt scaled: private depth %ux%u fmt 0x%x\n", minpw, minph, dfmt);
                    }
                    if (dfmt == GL_DEPTH24_STENCIL8) { glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, dsl[di].tex, 0); pass_stencil = true; }
                    else glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, dsl[di].tex, 0);
                }
            } else {
                static int logn;
                if (logn++ < 3) LOG("[gles] scene rt scaled: skip depth attach addr %llx (%ux%u vs color %ux%u)\n",
                                    (unsigned long long)st.rt.depth->addr, dw, dh, minpw, minph);
            }
        } else if (renderer_format_is_depth(st.rt.depth->format) && b->depth_fmt) {
            if (renderer_format_has_stencil(st.rt.depth->format)) {
                pass_fbo_attach(GL_DEPTH_STENCIL_ATTACHMENT, b, &st.rt.dview, st.rt.has_dview);
                pass_stencil = true;
            } else
                pass_fbo_attach(GL_DEPTH_ATTACHMENT, b, &st.rt.dview, st.rt.has_dview);
            uint32_t ew = b->width, eh = b->height;
            if (ew < minw) minw = ew;
            if (eh < minh) minh = eh;
        }
    }
    // (no fixed 16 here: the depth attachment below sets the pass size - presetting 16x16 made every depth-only pass
    // (the game's per-frame depth clear, the 1024x3072 shadow map) a 16x16 pass: the depth clear covered 16x16 only
    // and every depth test in the village failed)
    if (!ncolor) {
        // (this driver (Mesa 26.2.4 / Mali-G31) calls every depth-only FBO incomplete (0x8cd6), whether the draw buffer
        // is GL_NONE or not: the game's depth-only passes (the 1024x3072 shadow map, the depth clear) never rendered.
        // Give them a throwaway colour attachment of the same size so the FBO is complete.)
        TexBackend *db = st.rt.depth ? tex_backend(st.rt.depth) : NULL;
        if (db && db->tex && db->depth_fmt) {
            static struct { uint32_t w, h; GLuint tex; } dum[4];
            int di = -1;
            for (int i = 0; i < 4; i++)
                if (dum[i].tex && dum[i].w == db->width && dum[i].h == db->height) { di = i; break; }
            for (int i = 0; i < 4 && di < 0; i++)
                if (!dum[i].tex) {
                    di = i;
                    glGenTextures(1, &dum[i].tex);
                    sc_bind_tex(GL_TEXTURE_2D, dum[i].tex);
                    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, (GLint)db->width, (GLint)db->height);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
                    dum[i].w = db->width; dum[i].h = db->height;
                    sc_bind_tex(GL_TEXTURE_2D, 0);
                }
            if (di >= 0) {
                glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dum[di].tex, 0);
                draws[0] = GL_COLOR_ATTACHMENT0;
            } else draws[0] = GL_NONE;
        } else draws[0] = GL_NONE;
        ncolor = 1;
        glDrawBuffers(1, draws);
    } else {
        glDrawBuffers((GLsizei)ncolor, draws);
    }
    if (minw == UINT32_MAX) minw = minh = 16;
    pass_lw = minw; pass_lh = minh;
    pass_w = minpw == UINT32_MAX ? minw : minpw;
    pass_h = minph == UINT32_MAX ? minh : minph;
    if (!pass_w || !pass_h) { pass_w = minw; pass_h = minh; }
    GLenum fbs = glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER);
    if (fbs != GL_FRAMEBUFFER_COMPLETE) {
        static int n;
        if (n++ < 10) {
            LOG("[gles] incomplete framebuffer status 0x%x (%u color, depth %p)\n", fbs, ncolor, (void *)st.rt.depth);
            for (int i = 0; i < 8 && i < st.rt.ncolor; i++) {
                NvnTexture *t = st.rt.color[i];
                if (!t) continue;
                TexBackend *b = tex_backend(t);
                LOG("[gles]   color[%d] nvn %p fmt %x (%ux%u) -> depth_fmt %d bcn %d astc %d gl %u tgt 0x%x (%ux%u) addr %llx\n", i,
                    (void *)t, t->format, t->width, t->height, b->depth_fmt, b->bcn, b->astc, b->tex, b->target, b->width, b->height,
                    (unsigned long long)t->addr);
            }
            if (st.rt.depth) {
                NvnTexture *t = st.rt.depth;
                TexBackend *b = tex_backend(t);
                LOG("[gles]   depth nvn %p fmt %x (%ux%u) -> depth_fmt %d gl %u tgt 0x%x lv %u (%ux%ux%u l%u) dview %u mask %x lvl %u layer %u addr %llx\n", (void *)t, t->format,
                    t->width, t->height, b->depth_fmt, b->tex, b->target, b->levels, b->width, b->height, b->depth, b->layers,
                    st.rt.has_dview, st.rt.dview.setmask, st.rt.dview.base_level, st.rt.dview.min_layer, (unsigned long long)t->addr);
                sc_active_tex(15);
                sc_bind_tex(b->target, b->tex);
                GLint tw = -1, th = -1;
                glGetTexLevelParameteriv(b->target, 0, GL_TEXTURE_WIDTH, &tw);
                glGetTexLevelParameteriv(b->target, 0, GL_TEXTURE_HEIGHT, &th);
                LOG("[gles]   depth storage: tex-level %dx%d glerr %x\n", tw, th, glGetError());
                sc_bind_tex(b->target, 0);
                sc_active_tex(0);
                {
                    GLint fbnow = -1, otype = -1, oname = -1, e0 = glGetError();
                    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &fbnow);
                    glGetFramebufferAttachmentParameteriv(GL_DRAW_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                                                          GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE, &otype);
                    glGetFramebufferAttachmentParameteriv(GL_DRAW_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                                                          GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME, &oname);
                    LOG("[gles]   fbo %d (cur %u) depth-attach type 0x%x name %d (tex %u) err %x\n", fbnow, cur_fbo,
                        otype, oname, b->tex, glGetError());
                    (void)e0;
                }
            }
        }
    }
    {   // (opt P5: remember this FBO for the next pass with the same RT attachments)
        FboCacheEnt *ne = NULL;
        for (int i = 0; i < g_fc_n; i++) if (!g_fc[i].used) { ne = &g_fc[i]; break; }
        if (!ne && g_fc_n < FBO_CACHE_N) ne = &g_fc[g_fc_n++];
        if (!ne) {
            ne = &g_fc[0];
            if (ne->fbo && ne->fbo != cur_fbo) glDeleteFramebuffers(1, &ne->fbo);
        }
        memset(ne, 0, sizeof *ne);
        ne->used = 1; ne->ncolor = (uint8_t)knc; ne->depth = st.rt.depth;
        ne->has_dv = (uint8_t)(st.rt.depth && st.rt.has_dview);
        if (ne->has_dv) {
            ne->d_base = (st.rt.dview.setmask & 1) ? st.rt.dview.base_level : 0;
            ne->d_layer = (st.rt.dview.setmask & 2) ? st.rt.dview.min_layer : 0;
        }
        for (uint32_t k = 0; k < knc; k++) {
            ne->c[k] = st.rt.color[k];
            ne->has_cv[k] = (uint8_t)(st.rt.color[k] && st.rt.has_cview[k]);
            if (ne->has_cv[k]) {
                ne->c_base[k] = (st.rt.cview[k].setmask & 1) ? st.rt.cview[k].base_level : 0;
                ne->c_layer[k] = (st.rt.cview[k].setmask & 2) ? st.rt.cview[k].min_layer : 0;
            }
        }
        ne->fbo = fbo; ne->lw = pass_lw; ne->lh = pass_lh; ne->pw = pass_w; ne->ph = pass_h; ne->stencil = pass_stencil ? 1 : 0;
    }
    cur_fbo = fbo;
    in_pass = true;
    g_prof_passes++;
    g_pass_seq++;
    gq_pass_begin();
    gpl_pass_begin();
}

static void end_pass(void) {
    if (!in_pass) return;
    gpl_pass_end();
    gq_pass_end();
    in_pass = false;
    cur_fbo = 0;  // (FBO stays in the cache; unbound lazily by the next begin_pass)
}
static void tr_flush(void) {
    if (!tr_have_pass) return;
    tr_have_pass = 0;
    LOG("[gles] trace pass: f%llu rt=%08x %ux%u draws=%d cpu=%.2fms first=%.2fms avg=%.2fms max=%.2fms v=%u t=%.1f..%.1fms\n",
        (unsigned long long)g_frame_id, tr_addr, tr_w, tr_h, tr_n, tr_sum_ns / 1e6, tr_first_ns / 1e6,
        tr_n ? (double)tr_sum_ns / 1e6 / tr_n : 0.0, tr_max_ns / 1e6, tr_vsum,
        tr_t0_ns ? (double)(tr_t_start - tr_t0_ns) / 1e6 : 0.0, tr_t0_ns ? (double)(tr_t_end - tr_t0_ns) / 1e6 : 0.0);
    tr_edge_n = 0;
}

// ================================================================== uniform / storage ring buffer
#define ARENA_SIZE (16u << 20)
static GLuint ubo_arena, ssbo_arena;
static uint64_t ubo_off, ssbo_off;

static void arena_map(int target);
static uint8_t *ubo_map, *ssbo_map;  // (persistent mappings of the two arenas: uploads are plain memcpy)

static void arena_init(void) {
    glGenBuffers(1, &ubo_arena);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo_arena);
    glBufferData(GL_UNIFORM_BUFFER, ARENA_SIZE, NULL, GL_STREAM_DRAW);
    glGenBuffers(1, &ssbo_arena);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_arena);
    glBufferData(GL_SHADER_STORAGE_BUFFER, ARENA_SIZE, NULL, GL_STREAM_DRAW);
    arena_map(GL_UNIFORM_BUFFER);
    arena_map(GL_SHADER_STORAGE_BUFFER);
    LOG("[gles] arena mapped: ubo %p ssbo %p (%u MB each)\n", (void *)ubo_map, (void *)ssbo_map, ARENA_SIZE >> 20);
}
// (the ring is never rewound per frame: rewriting a range the GPU is still reading makes the driver sync
// on every upload - that was 160 ms per draw on this device)
static void arena_frame(void) {}

static void arena_map(int target) {
    uint8_t **m = target == GL_UNIFORM_BUFFER ? &ubo_map : &ssbo_map;
    GLuint buf = target == GL_UNIFORM_BUFFER ? ubo_arena : ssbo_arena;
    glBindBuffer(target, buf);
    if (*m) { glUnmapBuffer(target); *m = NULL; }
    *m = glMapBufferRange(target, 0, ARENA_SIZE, GL_MAP_WRITE_BIT | GL_MAP_UNSYNCHRONIZED_BIT);  // (FLUSH_EXPLICIT made glFlushMappedBufferRange an INVALID_OPERATION on this Mesa; coherency works without it)
}
// reserve `size` bytes in the ring: returns a CPU pointer to write into, or NULL (caller falls back)
static uint8_t *arena_alloc(int target, uint64_t size, uint64_t align, uint64_t *out_off) {
    uint64_t *off = target == GL_UNIFORM_BUFFER ? &ubo_off : &ssbo_off;
    uint8_t **m = target == GL_UNIFORM_BUFFER ? &ubo_map : &ssbo_map;
    if (!size || size > ARENA_SIZE / 2) return NULL;
    uint64_t a = (*off + align - 1) & ~(align - 1);
    if (a + size > ARENA_SIZE) {  // wrap (once every 16 MB of uniforms): remapping syncs with the GPU
        arena_map(target);
        a = 0;
    }
    if (!*m) {  // (no mapping: keep the ring moving, the caller uploads the old way)
        *off = a + size;
        if (out_off) *out_off = a;
        return NULL;
    }
    *off = a + size;
    if (out_off) *out_off = a;
    return *m + a;
}

// copy a guest range into the ring and bind it (immediate mode: the draw that uses it follows right after)
static bool arena_bind(int target, uint64_t addr, uint64_t size, uint64_t binding, uint64_t align) {
    uint64_t a = 0;
    uint8_t *p = arena_alloc(target, size, align, &a);
    if (!p) {
        if (!size || size > ARENA_SIZE / 2) return false;
        sc_bind_range(target, (GLuint)binding, target == GL_UNIFORM_BUFFER ? ubo_arena : ssbo_arena,
                      (GLintptr)a, (GLsizeiptr)size);
        glBufferSubData(target, (GLintptr)a, (GLsizeiptr)size, G2H((uint32_t)addr));
        return true;
    }
    memcpy(p, G2H((uint32_t)addr), size);
    sc_bind_range(target, (GLuint)binding, target == GL_UNIFORM_BUFFER ? ubo_arena : ssbo_arena,
                  (GLintptr)a, (GLsizeiptr)size);
    DIAGCHK("bindrange");
    return true;
}

// same, from a CPU struct (the descriptor table)
static bool arena_bind_cpu(int target, const void *src, uint64_t size, uint64_t binding, uint64_t align) {
    uint64_t a = 0;
    uint8_t *p = arena_alloc(target, size, align, &a);
    if (!p) {
        if (!size || size > ARENA_SIZE / 2) return false;
        sc_bind_range(target, (GLuint)binding, target == GL_UNIFORM_BUFFER ? ubo_arena : ssbo_arena,
                      (GLintptr)a, (GLsizeiptr)size);
        glBufferSubData(target, (GLintptr)a, (GLsizeiptr)size, src);
        return true;
    }
    memcpy(p, src, size);
    sc_bind_range(target, (GLuint)binding, target == GL_UNIFORM_BUFFER ? ubo_arena : ssbo_arena,
                  (GLintptr)a, (GLsizeiptr)size);
    return true;
}

// ================================================================== draws
static int vertex_size_type(uint32_t fmt, GLenum *type, int *size, bool *integer, int *kind) {
    switch (fmt) {
    case 0x01: *size = 1; *type = GL_UNSIGNED_BYTE; *integer = false; break;
    case 0x02: *size = 1; *type = GL_BYTE; *integer = false; break;
    case 0x03: *size = 1; *type = GL_UNSIGNED_BYTE; *integer = true; break;
    case 0x04: *size = 1; *type = GL_BYTE; *integer = true; break;
    case 0x05: *size = 1; *type = GL_HALF_FLOAT; *integer = false; break;
    case 0x06: *size = 1; *type = GL_UNSIGNED_SHORT; *integer = false; break;
    case 0x07: *size = 1; *type = GL_SHORT; *integer = false; break;
    case 0x08: *size = 1; *type = GL_UNSIGNED_SHORT; *integer = true; break;
    case 0x09: *size = 1; *type = GL_SHORT; *integer = true; break;
    case 0x0A: *size = 1; *type = GL_FLOAT; *integer = false; break;
    case 0x0B: *size = 1; *type = GL_UNSIGNED_INT; *integer = true; break;
    case 0x0C: *size = 1; *type = GL_INT; *integer = true; break;
    case 0x0D: *size = 2; *type = GL_UNSIGNED_BYTE; *integer = false; break;
    case 0x0E: *size = 2; *type = GL_BYTE; *integer = false; break;
    case 0x0F: *size = 2; *type = GL_UNSIGNED_BYTE; *integer = true; break;
    case 0x10: *size = 2; *type = GL_BYTE; *integer = true; break;
    case 0x11: *size = 2; *type = GL_HALF_FLOAT; *integer = false; break;
    case 0x12: *size = 2; *type = GL_UNSIGNED_SHORT; *integer = false; break;
    case 0x13: *size = 2; *type = GL_SHORT; *integer = false; break;
    case 0x14: *size = 2; *type = GL_UNSIGNED_SHORT; *integer = true; break;
    case 0x15: *size = 2; *type = GL_SHORT; *integer = true; break;
    case 0x16: *size = 2; *type = GL_FLOAT; *integer = false; break;
    case 0x17: *size = 2; *type = GL_UNSIGNED_INT; *integer = true; break;
    case 0x18: *size = 2; *type = GL_INT; *integer = true; break;
    case 0x19: *size = 3; *type = GL_UNSIGNED_BYTE; *integer = false; break;
    case 0x1A: *size = 3; *type = GL_BYTE; *integer = false; break;
    case 0x1B: *size = 3; *type = GL_UNSIGNED_BYTE; *integer = true; break;
    case 0x1C: *size = 3; *type = GL_BYTE; *integer = true; break;
    case 0x1D: *size = 3; *type = GL_HALF_FLOAT; *integer = false; break;
    case 0x1E: *size = 3; *type = GL_UNSIGNED_SHORT; *integer = false; break;
    case 0x1F: *size = 3; *type = GL_SHORT; *integer = false; break;
    case 0x20: *size = 3; *type = GL_UNSIGNED_SHORT; *integer = true; break;
    case 0x21: *size = 3; *type = GL_SHORT; *integer = true; break;
    case 0x22: *size = 3; *type = GL_FLOAT; *integer = false; break;
    case 0x23: *size = 3; *type = GL_UNSIGNED_INT; *integer = true; break;
    case 0x24: *size = 3; *type = GL_INT; *integer = true; break;
    case 0x25: *size = 4; *type = GL_UNSIGNED_BYTE; *integer = false; break;
    case 0x26: *size = 4; *type = GL_BYTE; *integer = false; break;
    case 0x27: *size = 4; *type = GL_UNSIGNED_BYTE; *integer = true; break;
    case 0x28: *size = 4; *type = GL_BYTE; *integer = true; break;
    case 0x29: *size = 4; *type = GL_HALF_FLOAT; *integer = false; break;
    case 0x2A: *size = 4; *type = GL_UNSIGNED_SHORT; *integer = false; break;
    case 0x2B: *size = 4; *type = GL_SHORT; *integer = false; break;
    case 0x2C: *size = 4; *type = GL_UNSIGNED_SHORT; *integer = true; break;
    case 0x2D: *size = 4; *type = GL_SHORT; *integer = true; break;
    case 0x2E: *size = 4; *type = GL_FLOAT; *integer = false; break;
    case 0x2F: *size = 4; *type = GL_UNSIGNED_INT; *integer = true; break;
    case 0x30: *size = 4; *type = GL_INT; *integer = true; break;
    case 0x3D: case 0x69: *size = 4; *type = fmt == 0x69 ? GL_INT_2_10_10_10_REV : GL_UNSIGNED_INT_2_10_10_10_REV; *integer = false; break;
    case 0x3F: *size = 3; *type = GL_UNSIGNED_INT_10F_11F_11F_REV; *integer = false; break;
    case 0x40: *size = 3; *type = GL_UNSIGNED_INT_5_9_9_9_REV; *integer = false; break;
    default: *size = 4; *type = GL_FLOAT; *integer = false; break;
    }
    (void)kind;
    return 0;
}
// sizes for the integer-to-float vertex formats 0x51..0x68 (components from their byte size)
static int ifvf_size(uint32_t fmt) {
    switch (fmt) {
    case 0x51: case 0x52: return 1;
    case 0x53: case 0x54: return 2;
    case 0x55: case 0x56: return 4;
    case 0x57: case 0x58: return 2;
    case 0x59: case 0x5A: return 4;
    case 0x5B: case 0x5C: return 8;
    case 0x5D: case 0x5E: return 3;
    case 0x5F: case 0x60: return 6;
    case 0x61: case 0x62: return 12;
    case 0x63: case 0x64: return 4;
    case 0x65: case 0x66: return 8;
    case 0x67: case 0x68: return 16;
    default: return 4;
    }
}

static GLenum topo_gl(uint32_t mode, bool *native) {
    switch (mode) {
    case 0: *native = true; return GL_POINTS;
    case 1: *native = true; return GL_LINES;
    case 2: *native = false; return GL_LINE_LOOP;  // the vulkan side expands these; we can keep some native
    case 3: *native = true; return GL_LINE_STRIP;
    case 4: *native = true; return GL_TRIANGLES;
    case 5: *native = true; return GL_TRIANGLE_STRIP;
    case 6: *native = false; return GL_TRIANGLE_STRIP;
    case 7: *native = false; return GL_TRIANGLES;
    default: *native = false; return GL_TRIANGLES;
    }
}

// the fragment stage's texture bindings: (ShaderInfo.tex[i], slot) -> NvnTexture + sampler from the pools
static NvnTexture *shader_texture(int stage, ShaderTexture *tx, NvnSamplerDesc **sd_out) {
    *sd_out = NULL;
    int slot = ((int)tx->handle_offset - 0x20) / 8;
    uint64_t h = (slot >= 0 && slot < 32) ? st.tex[stage][slot] : 0;
    uint32_t tic = h & 0xFFFFF, tsc = (uint32_t)(h >> 20) & 0xFFF;
    NvnTexture *t = NULL;
    if (h && st.tpool && tic < (uint32_t)st.tpool->count) {
        NvnTexEntry *e = &((NvnTexEntry *)st.tpool->entries)[tic];
        t = e->tex;
        (void)e;
    }
    if (h && st.spool && tsc < (uint32_t)st.spool->count) *sd_out = &((NvnSamplerDesc *)st.spool->entries)[tsc];
    return t;
}

static uint32_t *expand_indices(uint32_t mode, uint32_t count, const void *indices, int itype, uint32_t first, uint32_t *out_count) {
    uint32_t tris = mode == 7 ? count / 4 * 2 : count >= 3 ? count - 2 : 0;
    uint32_t *out = malloc(tris * 3 * 4 + 4);
    uint32_t n = 0;
#define IDX(i) (indices ? (itype == 0 ? ((const uint8_t *)indices)[i] : itype == 1 ? ((const uint16_t *)indices)[i] : ((const uint32_t *)indices)[i]) : first + (i))
    if (mode == 7) {
        for (uint32_t q = 0; q + 3 < count; q += 4) {
            out[n++] = IDX(q); out[n++] = IDX(q + 1); out[n++] = IDX(q + 2);
            out[n++] = IDX(q); out[n++] = IDX(q + 2); out[n++] = IDX(q + 3);
        }
    } else {
        for (uint32_t i = 1; i + 1 < count; i++) { out[n++] = IDX(0); out[n++] = IDX(i); out[n++] = IDX(i + 1); }
    }
#undef IDX
    *out_count = n;
    return out;
}

// a GL buffer for expanded / widened indices (arena of its own)
static GLuint idx_buf;
static uint8_t *idx_map;  // (persistent mapping: glBufferSubData stalls the driver on this Mesa)
#define IDX_CAP (8u << 20)
static uint32_t idx_off;
static void idx_buf_init(void) {
    glGenBuffers(1, &idx_buf);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, idx_buf);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, IDX_CAP, NULL, GL_STREAM_DRAW);
    idx_map = glMapBufferRange(GL_ELEMENT_ARRAY_BUFFER, 0, IDX_CAP, GL_MAP_WRITE_BIT | GL_MAP_UNSYNCHRONIZED_BIT);
    if (!idx_map) LOG("[gles] idx ring map failed\n");
}
// append indices into the ring (rewriting offset 0 stalls the driver for ~19 ms per draw on this Mesa)
static const void *idx_upload(const void *src, uint64_t bytes) {
    if (!bytes || bytes > IDX_CAP / 2) return NULL;
    uint64_t off = idx_off;
    if (off + bytes > IDX_CAP) off = 0;  // (proven: glFinish here put this Mesa into a 4 s/frame crawl)
    if (idx_map) memcpy(idx_map + off, src, bytes);
    else {
        sc_bind_vao(0);
        sc_bind_elem_buffer(idx_buf);
        glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, (GLintptr)off, (GLsizeiptr)bytes, src);
    }
    idx_off = (uint32_t)((off + bytes + 3) & ~(uint64_t)3);
    return (const void *)(uintptr_t)off;
}

static int stat_draws, stat_skipped, stat_passes;
// (opt: vertex data ring. Drawn with client-side arrays the driver copies/allocates a transient BO per draw;
    // uploading the used vertex range here lets draws use array-buffer offsets instead. MHGU_VBORING=0 disables.)
static GLuint vbo_ring;
static uint8_t *vbo_ring_map;
#define VBO_RING_CAP (64u << 20)
static uint64_t vbo_ring_off, vbo_ring_bytes, vbo_ring_draws, vbo_ring_fallbacks;
static int vbo_ring_enabled(void) {
    static int e = -1;
    if (e < 0) { const char *s = getenv("MHGU_VBORING"); e = (!s || atoi(s)) ? 1 : 0; }
    return e;
}
static void vbo_ring_init(void) {
    if (vbo_ring || !vbo_ring_enabled()) return;
    glGenBuffers(1, &vbo_ring);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_ring);
    glBufferData(GL_ARRAY_BUFFER, VBO_RING_CAP, NULL, GL_STREAM_DRAW);
    vbo_ring_map = glMapBufferRange(GL_ARRAY_BUFFER, 0, VBO_RING_CAP, GL_MAP_WRITE_BIT | GL_MAP_UNSYNCHRONIZED_BIT);
    if (!vbo_ring_map) LOG("[gles] vbo ring map failed\n");
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    LOG("[gles] vbo ring: %u MB mapped %p\n", VBO_RING_CAP >> 20, (void *)vbo_ring_map);
}
static int valign_enabled(void) { static int e = -1; if (e < 0) { const char *s = getenv("MHGU_VALIGN"); e = s ? atoi(s) : 1; } return e; }
// (opt MHGU_RANGE, default on: glDrawRangeElements with the exact min/max index -> Mesa sets index_bounds_valid,
//  skipping Panfrost Bifrost's per-draw CPU min/max scan of the index buffer. MHGU_RANGE=0 restores glDrawElements.)
static int range_enabled(void) { static int e = -1; if (e < 0) { const char *s = getenv("MHGU_RANGE"); e = s ? atoi(s) : 1; } return e; }
// (align: push a vertex stream so that (base + residue) % 4 == 0 and stride is padded to a multiple of 4:
//  Panfrost falls back to a slow CPU vertex translate when attribute base or stride is not 4-byte aligned)
// (shared by the vertex ring and the P3 static mesh cache: pack nvert vertices with 4-byte stride padding)
static void stream_pack_copy(uint8_t *d, const uint8_t *s, uint32_t nvert, uint32_t stride, uint32_t ps) {
    if (ps == stride) memcpy(d, s, (size_t)nvert * stride);
    else {
        for (uint32_t i = 0; i < nvert; i++) {
            memcpy(d + (size_t)i * ps, s + (size_t)i * stride, stride);
            memset(d + (size_t)i * ps + stride, 0, ps - stride);
        }
    }
}
static uint64_t vbo_ring_push_stream(const void *src, uint32_t nvert, uint32_t stride, uint32_t residue) {
    if (!vbo_ring_map || !nvert || !stride) return UINT64_MAX;
    uint32_t ps = (stride + 3) & ~3u;
    uint64_t need = (uint64_t)nvert * ps + 16;
    if (need > VBO_RING_CAP / 4) return UINT64_MAX;
    uint64_t base = (vbo_ring_off + 3) & ~3ull;
    base += (4 - ((uint32_t)(base + residue) & 3)) & 3;
    if (base + (uint64_t)nvert * ps > VBO_RING_CAP) {
        base = 0;
        base += (4 - ((uint32_t)(base + residue) & 3)) & 3;
    }
    stream_pack_copy(vbo_ring_map + base, (const uint8_t *)src, nvert, stride, ps);
    vbo_ring_off = (base + (uint64_t)nvert * ps + 63) & ~63ull;
    vbo_ring_bytes += (uint64_t)nvert * stride;
    return base;
}
static uint64_t vbo_ring_push(const void *src, uint64_t bytes) {
    if (!vbo_ring_map || !bytes) return UINT64_MAX;
    uint64_t al = (bytes + 63) & ~63ull;
    if (al > VBO_RING_CAP / 4) return UINT64_MAX;
    if (vbo_ring_off + al > VBO_RING_CAP) vbo_ring_off = 0;
    memcpy(vbo_ring_map + vbo_ring_off, src, bytes);
    if (al > bytes) memset(vbo_ring_map + vbo_ring_off + bytes, 0, al - bytes);
    uint64_t off = vbo_ring_off;
    vbo_ring_off += al;
    vbo_ring_bytes += bytes;
    return off;
}

// ================================================================== P3 static mesh cache
// Converted vertex streams (and optionally transformed indices) are written once into persistent GL buffers at a
// fixed offset and described by a per-mesh VAO; later draws bind the VAO and skip the conversion/ring copy and
// all per-attribute glVertexAttribPointer calls.  Staticness is checked with the platform page write tracking
// (plat_written_pages, the same mechanism the Vulkan backend uses for its texture cache): an entry is invalidated
// when any guest page its vertex/index data was read from has been written since it was cached.
#define MESH_TAB 4096
#define MESH_MAX_SRC 20
#define MESH_VBO_CAP (24u << 20)
#define MESH_IBO_CAP (4u << 20)
typedef struct {
    uint32_t mode, count, first, base_inst, inst, itype, indexed, prim_restart, attr_mask, nattrib, nstream;
    int32_t base_vertex;
    uint64_t iaddr;
    uint32_t attrib[16];
    uint32_t stream[16][2];
    uint64_t vbuf_addr[16], vbuf_size[16];
} MeshKey;
typedef struct {
    uint8_t used, state;  // 1: static (valid while tracked pages unchanged), 2: dynamic (demoted; uses ring path)
    uint32_t gen;
    uint64_t hash;
    MeshKey k;
    GLuint vao;
    uint32_t idx_off, draw_icount, range_hi;
    GLenum itype_gl;
    uint8_t has_idx;
    uint32_t nsrc;
    struct { uint64_t addr, len; } src[MESH_MAX_SRC];
    uint64_t v_fault, v_ns;  // (fast path: fault epoch + time of last full validation; UINT64_MAX = none)
} MeshEnt;
static MeshEnt *g_mesh;
static int g_mesh_mode_cur = -1;
static int g_mesh_tab_used;
static GLuint g_mesh_vbo, g_mesh_ibo;
static uint64_t g_mesh_vbo_used, g_mesh_ibo_used;
static uint64_t g_mesh_lookups, g_mesh_hits, g_mesh_creates, g_mesh_demotes, g_mesh_full, g_mesh_dyn, g_mesh_upbytes, g_mesh_upbytes_total, g_mesh_skip_idx;

#define GL_PT_PAGE 4096ull
static uint32_t *g_pt_gen;
static uint32_t g_pt_cur = 1;
static int g_pt_state = -1;  // 1 tracking, 0 none
static uint64_t g_val_ns, g_val_calls, g_val_ranges, g_val_scan_pages, g_val_written_pages;  // (perf7 page-validation window counters)
static uint64_t g_val_full, g_val_fast;
static int g_pt_epoch_ok = -1;

static bool gles_pt_init(void) {
    if (g_pt_state >= 0) return g_pt_state;
    uint64_t pg = GL_PT_PAGE, one;
    int n = plat_written_pages((uint64_t)(uintptr_t)G2H(HEAP_BASE), GL_PT_PAGE, &one, 1, &pg);
    g_pt_state = n >= 0 && pg == GL_PT_PAGE;
    if (!g_pt_state) { LOG("[gles] no page write tracking (%d, page %llu): mesh cache disabled\n", n, (unsigned long long)pg); return false; }
    LOG("[gles] page write tracking on (%s): static mesh cache checks guest pages\n", plat_write_watch_mode());
    g_pt_gen = calloc(HEAP_MAX / GL_PT_PAGE, sizeof *g_pt_gen);
    if (!g_pt_gen) { g_pt_state = 0; return false; }
    uint64_t ep = 0;
    g_pt_epoch_ok = plat_write_watch_fault_epoch(&ep) ? 1 : 0;
    g_pt_gen[0] = ++g_pt_cur;
    LOG("[gles] page validation: multi-range + fault-epoch fast path %s\n", g_pt_epoch_ok ? "ON (2s revalidate)" : "OFF");
    return true;
}

static int gles_pt_check_multi(const uint64_t *addr, const uint64_t *size, int nranges, uint32_t since,
                               uint32_t *now, uint64_t *scanned_pages, uint64_t *written_pages) {
    if (nranges <= 0 || !addr || !size || !gles_pt_init()) return -1;
    static uint64_t haddr[MESH_MAX_SRC], hsize[MESH_MAX_SRC];
    static uint64_t pages[4096];
    uint64_t host0 = (uint64_t)(uintptr_t)G2H(HEAP_BASE);
    uint64_t scan = 0;
    for (int i = 0; i < nranges; i++) {
        if (!size[i] || addr[i] < HEAP_BASE || addr[i] - HEAP_BASE + size[i] > HEAP_MAX) return -1;
        uint64_t lo = (addr[i] - HEAP_BASE) & ~(GL_PT_PAGE - 1);
        uint64_t hi = (addr[i] - HEAP_BASE + size[i] + GL_PT_PAGE - 1) & ~(GL_PT_PAGE - 1);
        haddr[i] = host0 + lo; hsize[i] = hi - lo;
        scan += (hi - lo) / GL_PT_PAGE;
    }
    uint64_t pg = GL_PT_PAGE;
    int np = plat_written_pages_multi(haddr, hsize, nranges, pages, 4096, &pg);
    if (np < 0) return -1;
    uint32_t g = ++g_pt_cur;
    if (np >= 4096) {
        for (int i = 0; i < nranges; i++) {
            uint64_t p0 = (haddr[i] - host0) / GL_PT_PAGE, p1 = (haddr[i] + hsize[i] - host0) / GL_PT_PAGE;
            for (uint64_t p = p0; p < p1; p++) g_pt_gen[p] = g;
        }
    } else {
        for (int k = 0; k < np; k++) {
            uint64_t p = (pages[k] - host0) / GL_PT_PAGE;
            if (p < HEAP_MAX / GL_PT_PAGE) g_pt_gen[p] = g;
        }
    }
    if (now) *now = g;
    if (scanned_pages) *scanned_pages = scan;
    if (written_pages) *written_pages = (uint64_t)np;
    for (int i = 0; i < nranges; i++) {
        uint64_t p0 = (haddr[i] - host0) / GL_PT_PAGE, p1 = (haddr[i] + hsize[i] - host0) / GL_PT_PAGE;
        for (uint64_t p = p0; p < p1; p++) if (g_pt_gen[p] > since) return 1;
    }
    return 0;
}

static int mesh_mode(void) {
    if (g_mesh_mode_cur >= 0) return g_mesh_mode_cur;
    const char *s = getenv("MHGU_MESHCACHE");
    int m = s ? atoi(s) : 2;
    if (m < 0) m = 0;
    if (m > 2) m = 2;
    const char *dd = getenv("MHGU_DRAWDUMP");
    if (dd && atoi(dd) > 0) m = 0;
    if (m > 0 && !gles_pt_init()) m = 0;
    if (!g_mesh && m > 0) { g_mesh = calloc(MESH_TAB, sizeof(MeshEnt)); if (!g_mesh) m = 0; }
    g_mesh_mode_cur = m;
    if (m) LOG("[gles] mesh cache on: mode %d (1=vertex, 2=vertex+index), vbo %uMB ibo %uMB\n", m, MESH_VBO_CAP >> 20, MESH_IBO_CAP >> 20);
    else LOG("[gles] mesh cache off\n");
    return m;
}

static uint64_t mesh_hash_key(const MeshKey *k) {
    const uint8_t *p = (const uint8_t *)k;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < sizeof *k; i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h ? h : 1;
}

static void mesh_make_key(MeshKey *k, uint32_t attr_mask, uint32_t mode, uint32_t count, uint32_t first, uint32_t base_inst,
                          uint32_t inst, uint32_t indexed, uint32_t itype, int32_t base_vertex, uint64_t iaddr) {
    memset(k, 0, sizeof *k);
    k->mode = mode; k->count = count; k->first = first; k->base_inst = base_inst; k->inst = inst;
    k->indexed = indexed; k->itype = itype; k->base_vertex = (uint32_t)base_vertex; k->iaddr = iaddr;
    k->prim_restart = st.prim_restart ? 1u : 0u;
    k->attr_mask = attr_mask; k->nattrib = (uint32_t)st.nattrib; k->nstream = (uint32_t)st.nstream;
    for (int i = 0; i < 16; i++) {
        k->attrib[i] = i < st.nattrib ? st.attrib[i] : 0;
        k->stream[i][0] = i < st.nstream ? st.stream[i][0] : 0;
        k->stream[i][1] = i < st.nstream ? st.stream[i][1] : 0;
        k->vbuf_addr[i] = i < st.nstream ? st.vbuf[i].addr : 0;
        k->vbuf_size[i] = i < st.nstream ? st.vbuf[i].size : 0;
    }
}

static MeshEnt *mesh_lookup(const MeshKey *k, uint64_t h, MeshEnt **slot) {
    if (slot) *slot = NULL;
    if (!g_mesh) return NULL;
    uint32_t idx = (uint32_t)(h >> 32) % MESH_TAB;
    for (int probe = 0; probe < 64; probe++) {
        MeshEnt *e = &g_mesh[idx];
        if (!e->used) { if (slot && !*slot) *slot = e; return NULL; }
        if (e->hash == h && !memcmp(&e->k, k, sizeof *k)) return e;
        idx++; if (idx >= MESH_TAB) idx = 0;
    }
    return NULL;
}

static int mesh_ent_valid(MeshEnt *e) {
    uint64_t t0 = plat_now_ns();
    uint64_t f0 = 0, curf = 0;
    bool have_epoch = g_pt_epoch_ok > 0 && plat_write_watch_fault_epoch(&curf);
    if (have_epoch && e->v_fault == curf && curf != UINT64_MAX && e->v_ns &&
        t0 - e->v_ns < 2000000000ull) {  // (no armed-page write fault since last full check, blocks kept armed by 2s refreshes (< WT_IDLE 10.7s))
        g_val_ns += plat_now_ns() - t0;
        g_val_calls++; g_val_fast++;
        return 1;
    }
    if (have_epoch) f0 = curf;
    uint32_t now = 0;
    uint64_t scan = 0, wp = 0;
    uint64_t addrs[MESH_MAX_SRC], lens[MESH_MAX_SRC];
    for (uint32_t i = 0; i < e->nsrc; i++) { addrs[i] = e->src[i].addr; lens[i] = e->src[i].len; }
    int ch = gles_pt_check_multi(addrs, lens, (int)e->nsrc, e->gen, &now, &scan, &wp);
    g_val_ns += plat_now_ns() - t0;
    g_val_calls++; g_val_full++; g_val_ranges += e->nsrc; g_val_scan_pages += scan; g_val_written_pages += wp;
    if (ch != 0) { e->v_fault = UINT64_MAX; e->v_ns = 0; return 0; }
    e->gen = now;
    if (have_epoch) {
        uint64_t f1 = 0;
        if (plat_write_watch_fault_epoch(&f1) && f1 == f0) { e->v_fault = f1; e->v_ns = t0; }
        else { e->v_fault = UINT64_MAX; e->v_ns = 0; }  // (a fault during validation: re-check next time)
    } else { e->v_fault = UINT64_MAX; e->v_ns = 0; }
    return 1;
}

static uint32_t mesh_pages_baseline(const MeshEnt *tmp) {
    uint64_t addrs[MESH_MAX_SRC], lens[MESH_MAX_SRC];
    for (uint32_t i = 0; i < tmp->nsrc; i++) { addrs[i] = tmp->src[i].addr; lens[i] = tmp->src[i].len; }
    uint32_t now = 0;
    int ch = gles_pt_check_multi(addrs, lens, (int)tmp->nsrc, g_pt_cur, &now, NULL, NULL);
    return ch < 0 ? 0 : now;
}

static MeshEnt *mesh_try_create(const MeshKey *k, uint64_t h, MeshEnt *slot, uint32_t vmin, uint32_t vmax, int use_index,
                                int cache_idx, const void *idx_payload, uint32_t idx_bytes, uint32_t draw_icount,
                                GLenum itype_gl, uint32_t attr_mask) {
    if (!slot || !g_mesh || g_mesh_tab_used >= MESH_TAB - 128) { if (g_mesh_tab_used >= MESH_TAB - 128) g_mesh_full++; return NULL; }
    if (!attr_mask) return NULL;
    uint32_t nvert = vmax - vmin + 1;
    if (!nvert) return NULL;
    if (cache_idx && use_index && (!idx_payload || !idx_bytes)) return NULL;
    // eligibility of every active attribute + source guest ranges (deduped)
    MeshEnt tmp;
    memset(&tmp, 0, sizeof tmp);
    for (int i = 0; i < 32; i++) {
        if (!(attr_mask & (1u << i))) continue;
        uint32_t a = i < st.nattrib ? st.attrib[i] : 0x2E;
        uint32_t fmt = a & 0xFF, stream = (a >> 8) & 0x1F;
        if (i >= st.nattrib || fmt == 0 || stream >= 16) continue;  // zero constant attribute (disabled in VAO)
        if (fmt >= 0x51 && fmt <= 0x6C) continue;                    // approximated zero constant in the old path too
        uint32_t stride = stream < st.nstream ? st.stream[stream][0] : 0;
        uint32_t divisor = stream < st.nstream && stride ? st.stream[stream][1] : 0;
        if (!stride || divisor) return NULL;
        Range v = st.vbuf[stream];
        if (!v.addr) return NULL;
        uint64_t start = (uint64_t)v.addr + (uint64_t)vmin * stride;
        uint64_t len = (uint64_t)nvert * stride;
        if (!GUEST_OK(start, len)) return NULL;
        int seen = 0;
        for (uint32_t j = 0; j < tmp.nsrc; j++) if (tmp.src[j].addr == start && tmp.src[j].len == len) { seen = 1; break; }
        if (!seen) {
            if (tmp.nsrc >= MESH_MAX_SRC) return NULL;
            tmp.src[tmp.nsrc].addr = start; tmp.src[tmp.nsrc].len = len; tmp.nsrc++;
        }
    }
    if (!tmp.nsrc) return NULL;
    if (k->indexed) {
        uint32_t isz = k->itype == 0 ? 1 : k->itype == 1 ? 2 : 4;
        uint64_t len = (uint64_t)k->count * isz;
        if (!GUEST_OK(k->iaddr, len)) return NULL;
        int seen = 0;
        for (uint32_t j = 0; j < tmp.nsrc; j++) if (tmp.src[j].addr == k->iaddr && tmp.src[j].len == len) { seen = 1; break; }
        if (!seen) {
            if (tmp.nsrc >= MESH_MAX_SRC) return NULL;
            tmp.src[tmp.nsrc].addr = k->iaddr; tmp.src[tmp.nsrc].len = len; tmp.nsrc++;
        }
    }
    {  // merge page-aligned source ranges (sorted) so validation checks each page once, in one multi-range query
        uint64_t ma[MESH_MAX_SRC], ml[MESH_MAX_SRC];
        int mn = 0;
        for (uint32_t i = 0; i < tmp.nsrc; i++) {
            uint64_t a = tmp.src[i].addr & ~(GL_PT_PAGE - 1);
            uint64_t e = (tmp.src[i].addr + tmp.src[i].len + GL_PT_PAGE - 1) & ~(GL_PT_PAGE - 1);
            if (e <= a) continue;
            ma[mn] = a; ml[mn] = e - a; mn++;
        }
        for (int a = 1; a < mn; a++) {
            uint64_t va = ma[a], vl = ml[a]; int k = a - 1;
            while (k >= 0 && ma[k] > va) { ma[k + 1] = ma[k]; ml[k + 1] = ml[k]; k--; }
            ma[k + 1] = va; ml[k + 1] = vl;
        }
        int on = 0;
        for (int i = 0; i < mn; i++) {
            if (on > 0 && ma[i] <= tmp.src[on - 1].addr + tmp.src[on - 1].len) {
                uint64_t end = ma[i] + ml[i], oend = tmp.src[on - 1].addr + tmp.src[on - 1].len;
                if (end > oend) tmp.src[on - 1].len = end - tmp.src[on - 1].addr;
            } else {
                tmp.src[on].addr = ma[i]; tmp.src[on].len = ml[i]; on++;
            }
        }
        tmp.nsrc = (uint32_t)on;
    }
    uint32_t gen = mesh_pages_baseline(&tmp);
    if (!gen) return NULL;

    uint64_t vused = g_mesh_vbo_used;
    uint64_t upbytes = 0;
    uint64_t sbase[16][4];
    for (int s2 = 0; s2 < 16; s2++) for (int r2 = 0; r2 < 4; r2++) sbase[s2][r2] = UINT64_MAX;

    sc_bind_vao(0);
    if (!g_mesh_vbo) {
        glGenBuffers(1, &g_mesh_vbo);
        glBindBuffer(GL_ARRAY_BUFFER, g_mesh_vbo);
        glBufferData(GL_ARRAY_BUFFER, MESH_VBO_CAP, NULL, GL_DYNAMIC_DRAW);
    }
    glBindBuffer(GL_ARRAY_BUFFER, g_mesh_vbo);
    for (int i = 0; i < 32; i++) {
        if (!(attr_mask & (1u << i))) continue;
        uint32_t a = i < st.nattrib ? st.attrib[i] : 0x2E;
        uint32_t fmt = a & 0xFF, stream = (a >> 8) & 0x1F, off = a >> 13;
        if (i >= st.nattrib || fmt == 0 || stream >= 16) continue;
        if (fmt >= 0x51 && fmt <= 0x6C) continue;
        uint32_t res = off & 3;
        if (sbase[stream][res] != UINT64_MAX) continue;
        uint32_t stride = stream < st.nstream ? st.stream[stream][0] : 0;
        uint32_t ps = valign_enabled() ? (stride + 3) & ~3u : stride;
        uint64_t sz = (uint64_t)nvert * ps;
        uint64_t base = (vused + 63) & ~63ull;
        if (valign_enabled()) base += (4 - ((uint32_t)(base + res) & 3)) & 3;
        if (base + sz > MESH_VBO_CAP) return NULL;
        const void *src = G2H((uint32_t)((uint64_t)st.vbuf[stream].addr + (uint64_t)vmin * stride));
        uint8_t *stg = malloc((size_t)sz);
        if (!stg) return NULL;
        stream_pack_copy(stg, (const uint8_t *)src, nvert, stride, ps);
        glBufferSubData(GL_ARRAY_BUFFER, (GLintptr)base, (GLsizeiptr)sz, stg);
        free(stg);
        sbase[stream][res] = base;
        vused = (base + sz + 63) & ~63ull;
        upbytes += sz;
    }
    uint32_t ioff = 0;
    if (cache_idx && use_index) {
        ioff = (uint32_t)((g_mesh_ibo_used + 63) & ~63ull);
        if ((uint64_t)ioff + idx_bytes > MESH_IBO_CAP) return NULL;
        if (!g_mesh_ibo) {
            glGenBuffers(1, &g_mesh_ibo);
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, g_mesh_ibo);
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, MESH_IBO_CAP, NULL, GL_DYNAMIC_DRAW);
        } else glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, g_mesh_ibo);
        glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, (GLintptr)ioff, (GLsizeiptr)idx_bytes, idx_payload);
        upbytes += idx_bytes;
    }
    GLuint vao = 0;
    glGenVertexArrays(1, &vao);
    if (!vao) return NULL;
    glBindVertexArray(vao);
    g_cur_vao = vao;
    glBindBuffer(GL_ARRAY_BUFFER, g_mesh_vbo);
    for (int i = 0; i < 32; i++) {
        if (!(attr_mask & (1u << i))) continue;
        uint32_t a = i < st.nattrib ? st.attrib[i] : 0x2E;
        uint32_t fmt = a & 0xFF, stream = (a >> 8) & 0x1F, off = a >> 13;
        if (i >= st.nattrib || fmt == 0 || stream >= 16) continue;
        if (fmt >= 0x51 && fmt <= 0x6C) continue;
        uint32_t stride = stream < st.nstream ? st.stream[stream][0] : 0;
        uint32_t res = off & 3;
        if (sbase[stream][res] == UINT64_MAX) continue;
        GLenum vtype; int vsize, kind = 0; bool integer = false;
        vertex_size_type(fmt, &vtype, &vsize, &integer, &kind);
        uint32_t vstride = valign_enabled() ? (stride + 3) & ~3u : stride;
        const void *ptr = (const void *)(uintptr_t)(sbase[stream][res] + off);
        glEnableVertexAttribArray((GLuint)i);
        if (integer) glVertexAttribIPointer((GLuint)i, vsize, vtype, (GLsizei)vstride, ptr);
        else glVertexAttribPointer((GLuint)i, vsize, vtype, GL_TRUE, (GLsizei)vstride, ptr);
    }
    if (use_index) glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, (cache_idx && idx_payload) ? g_mesh_ibo : idx_buf);
    glBindVertexArray(0);
    g_cur_vao = 0;
    // restore the default VAO's element buffer (the index ring) and drop attribute/element state-cache assumptions
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, idx_buf);
    sc_invalidate_attr();
    g_sc.elem_buf = idx_buf;

    MeshEnt *e = slot;
    memset(e, 0, sizeof *e);
    e->used = 1; e->state = 1; e->gen = gen; e->hash = h; e->k = *k;
    e->vao = vao; e->idx_off = ioff; e->draw_icount = draw_icount; e->range_hi = vmax - vmin;
    e->itype_gl = itype_gl; e->has_idx = (uint8_t)((cache_idx && use_index) ? 1 : 0);
    e->nsrc = tmp.nsrc;
    memcpy(e->src, tmp.src, tmp.nsrc * sizeof tmp.src[0]);
    g_mesh_vbo_used = vused;
    if (e->has_idx) g_mesh_ibo_used = ((uint64_t)ioff + idx_bytes + 63) & ~63ull;
    g_mesh_tab_used++;
    g_mesh_upbytes += upbytes;
    g_mesh_upbytes_total += upbytes;
    g_mesh_creates++;
    return e;
}

static int disp_logged, ind_logged;
static bool shfl_warned;
static NvnProgram *g_seen[160];  // (diagnostic: programs in first-use order = "prog N" in the log)
static uint32_t g_seen_fsh[160];  // (fs code hash of the same programs)
static int g_nseen;
static uint32_t g_prog_draws[160];
static uint32_t g_cmd_hist[CMD_COUNT];
// (diagnostic: draws per render-target address in the current stat window, with a center-pixel readback at print)
static struct { uint32_t addr, daddr; uint32_t draws; uint32_t w, h, fmt; uint16_t pid[6]; uint32_t pcnt[6]; int np; } g_rt_stat[48];
static int g_rt_stat_n;

static void rt_stat_add(NvnTexture *t, int pid) {
    uint32_t a = t ? (uint32_t)t->addr : 0;
    int k = 0;
    for (; k < g_rt_stat_n; k++)
        if (g_rt_stat[k].addr == a) { g_rt_stat[k].draws++; break; }
    if (k == g_rt_stat_n) {
        if (g_rt_stat_n >= 48) return;
        g_rt_stat[g_rt_stat_n].addr = a;
        g_rt_stat[g_rt_stat_n].daddr = st.rt.depth ? (uint32_t)st.rt.depth->addr : 0;
        g_rt_stat[g_rt_stat_n].w = t ? t->width : 0;
        g_rt_stat[g_rt_stat_n].h = t ? t->height : 0;
        g_rt_stat[g_rt_stat_n].fmt = t ? t->format : 0;
        g_rt_stat[g_rt_stat_n].draws = 1;
        g_rt_stat[g_rt_stat_n].np = 0;
        g_rt_stat_n++;
    }
    for (int j = 0; j < g_rt_stat[k].np; j++)
        if (g_rt_stat[k].pid[j] == pid) { g_rt_stat[k].pcnt[j]++; return; }
    if (g_rt_stat[k].np < 6) {
        int j = g_rt_stat[k].np++;
        g_rt_stat[k].pid[j] = (uint16_t)pid;
        g_rt_stat[k].pcnt[j] = 1;
    }
}
static uint32_t tex_center_px(TexBackend *b) {
    if (!b || !b->tex || b->depth_fmt) return 0;
    if (b->target != GL_TEXTURE_2D && b->target != GL_TEXTURE_2D_ARRAY) return 0;
    GLuint fb = 0;
    glGenFramebuffers(1, &fb);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fb);
    if (b->target == GL_TEXTURE_2D_ARRAY) glFramebufferTextureLayer(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, b->tex, 0, 0);
    else glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, b->tex, 0);
    uint32_t px = 0;
    while (glGetError()) {}
    if (glCheckFramebufferStatus(GL_READ_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
        unsigned char c[4] = {0};
        glReadPixels((GLint)(b->width / 2), (GLint)(b->height / 2), 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, c);
        if (!glGetError()) px = (unsigned)c[0] | (unsigned)c[1] << 8 | (unsigned)c[2] << 16 | (unsigned)c[3] << 24;
        else px = 0xDEADBEEF;
    }
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fb);
    while (glGetError()) {}
    return px;
}
static void rt_depth_cov(TexBackend *b, uint32_t naddr, uint32_t nfmt) {  // (diagnostic: depth buffer coverage - were any fragments rasterised?)
    if (!b || !b->tex || !b->depth_fmt || b->width == 0 || b->height == 0 || b->width > 1024 || b->height > 1024) return;
    if (b->target != GL_TEXTURE_2D) return;
    static float *dbuf;
    static size_t dcap;
    size_t need = (size_t)b->width * b->height;
    if (need > dcap) { dbuf = realloc(dbuf, need * sizeof(float)); dcap = need; }
    if (!dbuf) return;
    GLuint fb = 0;
    glGenFramebuffers(1, &fb);
    glBindFramebuffer(GL_FRAMEBUFFER, fb);  // (DRAW too: glDrawBuffers(GL_NONE) below must land on this FBO, not the window FB)
    glFramebufferTexture2D(GL_FRAMEBUFFER, (nfmt == 0x31 || nfmt == 0x35 || nfmt == 0x36) ? 0x821A : GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, b->tex, 0);
    glDrawBuffers(1, (GLenum[]){GL_NONE});
    while (glGetError()) {}
    GLenum stt = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    size_t lt = 0;
    float mn = 1.f, mx = 0.f;
    GLenum er = 0xFFFFFFFFu;
    if (stt == GL_FRAMEBUFFER_COMPLETE) {
        memset(dbuf, 0, need * sizeof(float));
        glReadPixels(0, 0, (GLint)b->width, (GLint)b->height, GL_DEPTH_COMPONENT, GL_FLOAT, dbuf);
        er = glGetError();
        if (!er) for (size_t i = 0; i < need; i++) { float d = dbuf[i]; if (d < mn) mn = d; if (d > mx) mx = d; if (d < 0.999999f) lt++; }
    }
    LOG("[gles] depthcov %x %ux%u: status %x err %x lt1 %zu/%zu min %.5f max %.5f\n", naddr, b->width, b->height, (unsigned)stt, (unsigned)er, lt, need, mn, mx);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fb);
    while (glGetError()) {}
}
static void rt_coverage(TexBackend *b, uint32_t naddr) {  // (diagnostic: whole-RT pixel statistics for a texture)
    if (!b || !b->tex || b->depth_fmt || b->target != GL_TEXTURE_2D) return;
    if (b->width == 0 || b->height == 0 || b->width > 1024 || b->height > 1024) return;
    static unsigned char *buf;
    static size_t cap;
    size_t need = (size_t)b->width * b->height * 4;
    if (need > cap) { buf = realloc(buf, need); cap = need; }
    if (!buf) return;
    GLuint fb = 0;
    glGenFramebuffers(1, &fb);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fb);
    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, b->tex, 0);
    while (glGetError()) {}
    if (glCheckFramebufferStatus(GL_READ_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
        glReadPixels(0, 0, (GLsizei)b->width, (GLsizei)b->height, GL_RGBA, GL_UNSIGNED_BYTE, buf);
        if (!glGetError()) {
            size_t n = (size_t)b->width * b->height, a0 = 0, rgbnz = 0, opblack = 0;
            struct { uint32_t c, n; } top[4] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
            for (size_t i = 0; i < n; i++) {
                uint32_t c = (uint32_t)buf[i * 4] | (uint32_t)buf[i * 4 + 1] << 8 | (uint32_t)buf[i * 4 + 2] << 16 | (uint32_t)buf[i * 4 + 3] << 24;
                if (!(c >> 24)) a0++;
                if (c & 0x00FFFFFFu) rgbnz++;
                if (c == 0xFF000000u) opblack++;
                for (int k = 0; k < 4; k++) {
                    if (top[k].n && top[k].c == c) { top[k].n++; break; }
                    if (!top[k].n) { top[k].c = c; top[k].n = 1; break; }
                }
            }
            // (sort the 4 tracked colors descending)
            for (int i = 0; i < 4; i++) for (int j = i + 1; j < 4; j++)
                if (top[j].n > top[i].n) { uint32_t tc = top[i].c, tn = top[i].n; top[i].c = top[j].c; top[i].n = top[j].n; top[j].c = tc; top[j].n = tn; }
            LOG("[gles] rtcov v%u %x %ux%u: n %zu a0 %zu rgbnz %zu opblack %zu top %08x:%u %08x:%u %08x:%u %08x:%u\n", (g_frame_id / 60) & 3,
                naddr, b->width, b->height, n, a0, rgbnz, opblack, top[0].c, top[0].n, top[1].c, top[1].n, top[2].c, top[2].n, top[3].c, top[3].n);
        }
    }
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fb);
    while (glGetError()) {}
}

// (diagnostic: render a depth texture into a small RGBA8 target and read it back - the depth map's contents as
// numbers: ES3 cannot glReadPixels a depth attachment, so a trivial shader copies .r into two 8-bit channels)
static void probe_tex_depth(TexBackend *b, uint32_t naddr) {
    static GLuint prog, fbo, rt;
    static const float quad[8] = {-1, -1, 1, -1, -1, 1, 1, 1};
    if (!prog) {
        const char *vsrc = "#version 310 es\nlayout(location=0) in vec2 p; out vec2 v; void main(){ v = p*0.5+0.5; gl_Position = vec4(p,0.0,1.0); }\n";
        const char *fsrc = "#version 310 es\nprecision highp float; precision highp sampler2D; uniform sampler2D u; in vec2 v; out vec4 o;\nvoid main(){ float d = textureLod(u, v, 0.0).r; float e = d*255.0; float a = floor(e); float f = fract(e)*255.0; o = vec4(a/255.0, floor(f)/255.0, fract(f), 1.0); }\n";
        GLuint v = glCreateShader(GL_VERTEX_SHADER), f = glCreateShader(GL_FRAGMENT_SHADER);
        glShaderSource(v, 1, &vsrc, NULL); glCompileShader(v);
        glShaderSource(f, 1, &fsrc, NULL); glCompileShader(f);
        prog = glCreateProgram(); glAttachShader(prog, v); glAttachShader(prog, f); glLinkProgram(prog);
        GLint ok = 0; glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        GLint nu = 0; glGetProgramiv(prog, 0x8B86 /*GL_ACTIVE_UNIFORMS*/, &nu);
        LOG("[gles] depthprobe prog %u link %d uniforms %d err %x\n", prog, ok, nu, glGetError());
        glGenFramebuffers(1, &fbo);
        glGenTextures(1, &rt);
        glBindTexture(GL_TEXTURE_2D, rt);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 64, 16);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, rt, 0);
        LOG("[gles] depthprobe fbo status %x err %x\n", (unsigned)glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER), glGetError());
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    }
    if (!prog || !rt) { sc_invalidate_all(); return; }
    glDisable(GL_SCISSOR_TEST); glDisable(GL_BLEND); glDisable(GL_DEPTH_TEST); glDisable(GL_STENCIL_TEST); glDisable(GL_CULL_FACE);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glViewport(0, 0, 64, 16);
    glUseProgram(prog);
    sc_invalidate_prog();
    GLint loc = glGetUniformLocation(prog, "u");
    if (loc >= 0) glUniform1i(loc, 0);
    sc_active_tex(0);
    glBindTexture(GL_TEXTURE_2D, b->tex);
    sc_invalidate_tex();
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_NONE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    sc_bind_vao(0);
    glEnableVertexAttribArray(0);
    glVertexAttribDivisor(0, 0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, quad);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    GLenum e1 = glGetError();
    static unsigned char px[64 * 16 * 4];
    memset(px, 0, sizeof px);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
    glReadPixels(0, 0, 64, 16, GL_RGBA, GL_UNSIGNED_BYTE, px);
    GLenum e2 = glGetError();
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    glDisableVertexAttribArray(0);
    glUseProgram(0);
    b->sampler_key = 0;  // (the real sampler state must be reapplied)
    float mn = 1e9f, mx = -1e9f, sum = 0;
    int nz = 0, n1 = 0, n = 64 * 16;
    char rows[18];
    for (int q = 0; q < 16; q++) rows[q] = '.';
    rows[16] = 0;
    for (int i = 0; i < n; i++) {
        float d = (px[i * 4] + px[i * 4 + 1] / 255.0f) / 255.0f;
        if (d < mn) mn = d;
        if (d > mx) mx = d;
        sum += d;
        if (d > 0.002f) nz++;
        if (d > 0.995f) n1++;
        if (d > 0.002f && d < 0.995f) rows[i / 64] = '1';  // (row index = gl row, bottom up)
    }
    LOG("[gles] depthprobe %x %ux%u: err %x/%x min %.4f max %.4f mean %.4f nz %d n1 %d rows %s\n", naddr, b->width, b->height,
        (unsigned)e1, (unsigned)e2, (double)mn, (double)mx, (double)(sum / (float)n), nz, n1, rows);
    sc_invalidate_all();
}

static uint64_t dbgfs_hash(void) {
    static int done; static uint64_t v;
    if (!done) { const char *e = getenv("MHGU_DBGFS"); v = e ? strtoull(e, NULL, 16) : 0; done = 1; }
    return v;
}
static void draw(CmdRec *r, bool indexed) {
    g_stat_draws++;
    // (opt: drawn with no usable render target -> nothing is rasterised. Half of the village frame's draws target a
    // 0x0 / unformatted texture (the game's own window targets): no colour, no depth, nothing ever written. Skip the
    // draw and its FBO setup entirely. MHGU_KEEP_NORT=1 restores the old behaviour.)
    {
        bool has_any_rt = st.rt.depth && st.rt.depth->width && st.rt.depth->height;
        for (int _i = 0; !has_any_rt && _i < st.rt.ncolor; _i++) {
            NvnTexture *_t = st.rt.color[_i];
            if (_t && _t->width && _t->height) has_any_rt = true;
        }
        if (!has_any_rt) {
            static int keep = -1;
            if (keep < 0) keep = getenv("MHGU_KEEP_NORT") ? 1 : 0;
            if (!keep) {
                end_pass();
                g_stat_nort++;
                return;
            }
        }
    }
    uint64_t t_perf = plat_now_ns();  // (diagnostic: which step of the draw costs)
    {  // (runtime skips: g_ro, see ro_poll: shadow alt / skip shadow / skip RT / small post RTs)
        bool do_skip = false;
        bool colourless = (st.rt.ncolor == 0);
        if (g_ro.skip_all) do_skip = true;
        if (g_ro.overlay_skip && st.program && (st.program->stage_mask & 1) && (st.program->stage_mask & 2) &&
            st.program->stages[1].code_addr == 0x7af34100ull)
            do_skip = true;
        if (g_ro.skip_shadow && colourless) do_skip = true;
        if (g_ro.skip_depth640 && colourless && !(st.rt.depth && st.rt.depth->width >= 1024)) do_skip = true;
        if (g_ro.shadow_alt > 0 && colourless && st.rt.depth && st.rt.depth->width >= 1024 && (g_frames % (uint64_t)g_ro.shadow_alt) != 0) do_skip = true;
        uint32_t rt0 = 0, rtw = 0, rth = 0;
        for (int _i = 0; _i < st.rt.ncolor; _i++)
            if (st.rt.color[_i]) {
                if (_i == 0) { rt0 = (uint32_t)st.rt.color[0]->addr; rtw = st.rt.color[0]->width; rth = st.rt.color[0]->height; }
                if (g_ro.skip_rt && (uint32_t)st.rt.color[_i]->addr == g_ro.skip_rt) do_skip = true;
                if (g_ro.skip_rt2 && (uint32_t)st.rt.color[_i]->addr == g_ro.skip_rt2) do_skip = true;
            }
        if (!colourless && rtw && rth && rtw <= 320 && rth <= 200) {  // (the <=320x200 downsample/bloom chain)
            if (g_ro.skip_small) do_skip = true;
            if (g_ro.post_alt > 0 && (g_frames % (uint64_t)g_ro.post_alt) != 0) do_skip = true;
        }
        {   // (skip whole programs: runtime GPU attribution; pid = order of first use, as in "prog N" log lines)
            int epid = 0;
            if (st.program) {
                for (int k = 0; k < g_nseen; k++) if (g_seen[k] == st.program) { epid = k + 1; break; }
                if (!epid && g_nseen < 160) epid = g_nseen + 1;
            }
            if ((g_ro.skip_pid && epid == g_ro.skip_pid) || (g_ro.skip_pid2 && epid == g_ro.skip_pid2)) do_skip = true;
            if (epid > 0 && epid <= g_nseen) {
                uint32_t fh = g_seen_fsh[epid - 1];
                if ((g_ro.skip_fsh && fh == g_ro.skip_fsh) || (g_ro.skip_fsh2 && fh == g_ro.skip_fsh2)) do_skip = true;
            }
        }
        (void)rt0;
        if (do_skip) {
            end_pass();
            g_stat_nort++;
            return;
        }
    }
    uint64_t t_entry = t_perf;
    if (!st.program) { g_stat_noprog++; return; }
    ShaderKey vkey = {0}, fkey = {0};
    vkey.glsl = fkey.glsl = 1;
    // (Y flip in the shader (translate.c epilogue), the same as the Vulkan backend with the game's upper-left window
    // origin: viewport / scissor / clear Y are the guest's Y directly, see the header)
    vkey.flip_y = fkey.flip_y = 1;
    vkey.depth_minus_one = 0;
    for (int i = 0; i < st.nattrib; i++) {
        uint32_t fmt = st.attrib[i] & 0xFF;
        vkey.attr_kind[i] = (uint8_t)(fmt == 0x03 || fmt == 0x08 || fmt == 0x0B || fmt == 0x0F || fmt == 0x14 || fmt == 0x17 ||
                                      fmt == 0x1B || fmt == 0x20 || fmt == 0x23 || fmt == 0x27 || fmt == 0x2C || fmt == 0x2F ||
                                      fmt == 0x3E ? 2
                                                  : (fmt == 0x04 || fmt == 0x09 || fmt == 0x0C || fmt == 0x10 || fmt == 0x15 ||
                                                     fmt == 0x18 || fmt == 0x1C || fmt == 0x21 || fmt == 0x24 || fmt == 0x28 ||
                                                     fmt == 0x2D || fmt == 0x30 ? 1 : 0));
    }
    for (int i = 0; i < st.rt.ncolor; i++)
        if (st.rt.color[i]) fkey.rt_kind[i] = (uint8_t)gles_rt_kind(st.rt.color[i]->format);
    if (st.color_state[2] >= 1 && st.color_state[2] <= 7) fkey.alpha_func = st.color_state[2];
    Prog *pr = get_program(st.program, &vkey, &fkey);
    if (!pr) { g_stat_noprogram++; return; }
    // (diagnostic: dump a depth map's contents - one the fragment shader samples, or the pass's own depth target)
    if (gles_diag() && g_frame_id >= 1500) {
        static uint32_t paddr[8];
        static int pcount[8], pn;
        NvnTexture *pt = NULL;
        int pslot = -1;
        if (pr->fi && pr->fi->ntex) {
            for (int i = 0; i < pr->fi->ntex; i++) {
                NvnSamplerDesc *sd = NULL;
                NvnTexture *t = shader_texture(1, &pr->fi->tex[i], &sd);
                if (!t) continue;
                TexBackend *b = tex_backend(t);
                if (b->depth_fmt && b->tex) { pt = t; pslot = i; break; }
            }
        }
        if (!pt && st.rt.depth) {
            TexBackend *db = tex_backend(st.rt.depth);
            if (db->depth_fmt && db->tex) pt = st.rt.depth;
        }
        if (pt) {
            uint32_t a = (uint32_t)pt->addr;
            int k = -1;
            for (int q = 0; q < pn; q++) if (paddr[q] == a) { k = q; break; }
            if (k < 0 && pn < 8) { k = pn++; paddr[k] = a; pcount[k] = 0; }
            if (k >= 0 && pcount[k] < 3) {
                pcount[k]++;
                TexBackend *b = tex_backend(pt);
                LOG("[gles] depthprobe trigger: fsds %d (slot %d) passdepth %x addr %x frame %llu\n", pslot >= 0,
                    pslot, (unsigned)(st.rt.depth ? (uint32_t)st.rt.depth->addr : 0), a, (unsigned long long)g_frame_id);
                end_pass();
                probe_tex_depth(b, a);
            }
        }
    }
    if (st.rt_dirty) end_pass();
    begin_pass();
    sc_use_program(pr->p);
    DIAGCHK("use");
    g_perf_t_pass += plat_now_ns() - t_perf;
    t_perf = plat_now_ns();

    // ---- fixed-function state
    static int max_draws_cached;
    if (!max_draws_cached) {
        GLint ndb = 4;
        glGetIntegerv(GL_MAX_DRAW_BUFFERS, &ndb);
        max_draws_cached = ndb > 0 ? ndb : 4;
    }
    int max_draws = max_draws_cached;
    // blend / colour masks (per target; ES 3.2 has the indexed entry points)
    sc_set_blend_color(st.blend_color);
    for (uint32_t i = 0; i < (uint32_t)max_draws && i < 8; i++) {
        bool has = i < (uint32_t)st.rt.ncolor && st.rt.color[i];
        bool on = has && ((st.color_state[0] >> i) & 1) && !gles_rt_kind(st.rt.color[i]->format);
        sc_set_blend_i((int)i, on ? 1 : 0, st.blend[i]);
        uint32_t wm = ((st.channel_mask >> (i * 4)) & 0xF);
        if (has && pr->fi && !((pr->fi->out_mask >> (i * 4)) & 0xF)) wm = 0;  // targets the shader doesn't write keep contents
        if (has && g_ro.mask_nocolor && (uint32_t)st.rt.color[i]->addr == 0x36fd0200u) wm = 0; // mask RT = shared-depth prepass
        sc_set_colormask_i((int)i, (uint8_t)wm);
    }
    if (dbgfs_hash() && pr->code[1] == dbgfs_hash()) {
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glDisable(GL_BLEND);
        sc_invalidate_raster();
    }

    DIAGCHK("ff");
    // ---- uniforms / storage
    g_perf_s_fix += plat_now_ns() - t_perf;
    t_perf = plat_now_ns();
    for (int stage = 0; stage < 2; stage++) {
        ShaderInfo *si = stage ? pr->fi : pr->vi;
        for (int k = 0; k < 18; k++) {
            if (!(si->cbuf_mask & (1u << k))) continue;
            int ub = pr->ubind[stage][k];
            if (ub < 0) continue;  // (block not present in the linked program)
            if (k == 1) {  // compiler constants stored after the shader code
                NvnShaderStage *ss = &st.program->stages[stage];
                uint64_t size = ss->const_size ? ss->const_size : 16;
                if (size < si->cbuf_size[1]) size = si->cbuf_size[1];
                if (GUEST_OK(ss->code_addr + ss->const_offset, size))
                    arena_bind(GL_UNIFORM_BUFFER, ss->code_addr + ss->const_offset, size, (uint64_t)ub, 16);
                continue;
            }
            if (k < 3) continue;  // (cbuf 0: the descriptor table, built below)
            Range rb = st.ubuf[stage][k - 3];
            uint64_t size = si->cbuf_size[k] ? si->cbuf_size[k] : 256;
            if ((si->cbuf_dynamic & (1u << k)) && rb.size) size = rb.size > 0x10000 ? 0x10000 : rb.size;
            if (size > rb.size && rb.size) size = rb.size;
            if (size < 16) size = 16;
            if (rb.addr && GUEST_OK(rb.addr, size))
                arena_bind(GL_UNIFORM_BUFFER, rb.addr, size, (uint64_t)ub, 16);
        }
    }
    DIAGCHK("uboA");
    // cbuf 0 (both stages): the game's storage-buffer descriptor table
    for (int stage = 0; stage < 2; stage++) {
        ShaderInfo *si = stage ? pr->fi : pr->vi;
        if (!(si->cbuf_mask & 1)) continue;
        uint8_t drv[0x800] = {0};
        uint32_t base = 0x110 + 0x100 * (stage == 1 ? 4 : 0);
        for (int i = 0; i < 16; i++) {
            uint32_t *e = (uint32_t *)(drv + base + 16 * i);
            e[0] = (uint32_t)st.sbuf[stage][i].addr;
            e[2] = (uint32_t)st.sbuf[stage][i].size;
        }
        uint64_t size = si->cbuf_size[0] ? si->cbuf_size[0] : 256;
        if (size > sizeof drv) size = sizeof drv;
        int ub = pr->ubind[stage][0];
        if (ub >= 0) arena_bind_cpu(GL_UNIFORM_BUFFER, drv, size, (uint64_t)ub, 16);
    }
    DIAGCHK("uboB");
    // RScale: resolution scale table (1.0 normally; when the scene RT is physically scaled, rscale[0].xy = phys/logical
    // so shaders that divide gl_FragCoord by rscale[0].xy get logical 640x400 screen coords)
    {
        static GLuint rs_buf;
        static float rs_cur_k = 1.0f;
        float k = (pass_lw && pass_lh && pass_w != pass_lw) ? (float)pass_w / (float)pass_lw : 1.0f;
        if (!rs_buf) {
            glGenBuffers(1, &rs_buf);
            glBindBuffer(GL_UNIFORM_BUFFER, rs_buf);
            float rs[67 * 4] = {0};
            for (int i = 0; i < 67; i++) rs[i * 4] = rs[i * 4 + 1] = 1.0f;
            glBufferData(GL_UNIFORM_BUFFER, sizeof rs, rs, GL_DYNAMIC_DRAW);
            rs_cur_k = 1.0f;
        }
        if (k != rs_cur_k) {
            float rs[67 * 4] = {0};
            for (int i = 0; i < 67; i++) { rs[i * 4] = 1.0f; rs[i * 4 + 1] = 1.0f; }
            rs[0] = k; rs[1] = k;
            glBindBuffer(GL_UNIFORM_BUFFER, rs_buf);
            glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof rs, rs);
            rs_cur_k = k;
            LOG("[gles] rscale: pass scale %.3f (phys %ux%u logical %ux%u)\n", k, pass_w, pass_h, pass_lw, pass_lh);
        }
        sc_bind_ubo_base(18, rs_buf);
    }
    DIAGCHK("uboC");
    // AlphaRef: the fixed-function alpha test's reference
    if (pr->fkey.alpha_func) {
        static GLuint ar_buf;
        static float last_ar = -1.0f;
        if (!ar_buf) {
            glGenBuffers(1, &ar_buf);
            glBindBuffer(GL_UNIFORM_BUFFER, ar_buf);
            glBufferData(GL_UNIFORM_BUFFER, 16, NULL, GL_DYNAMIC_DRAW);
        }
        if (last_ar != st.alpha_ref) {
            float v[4] = {st.alpha_ref, 0, 0, 0};
            glBindBuffer(GL_UNIFORM_BUFFER, ar_buf);
            glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof v, v);
            last_ar = st.alpha_ref;
        }
        sc_bind_ubo_base(22, ar_buf);
    }
    DIAGCHK("uboD");
    // Tint: unused (zeros keep the shader's tint branch off)
    {
        static GLuint tint_buf;
        if (!tint_buf) {
            glGenBuffers(1, &tint_buf);
            glBindBuffer(GL_UNIFORM_BUFFER, tint_buf);
            float z[8] = {0};
            glBufferData(GL_UNIFORM_BUFFER, sizeof z, z, GL_STATIC_DRAW);
        }
        sc_bind_ubo_base(19, tint_buf);
    }
    DIAGCHK("uboE");
    // ---- depth / stencil
    {
        bool has_depth = st.rt.depth && renderer_format_is_depth(st.rt.depth->format) && st.rt.depth->format != 0x31;
        bool has_stencil = st.rt.depth && renderer_format_has_stencil(st.rt.depth->format);
        bool depth_test = st.ds[0] && has_depth;
        sc_set_depth(depth_test ? 1 : 0, cf(st.ds[2]), st.ds[1] ? 1 : 0);
        int st_active = (st.ds[3] && has_stencil) ? 1 : 0;
        GLenum st_ops[2][3]; GLenum st_funcs[2]; GLint st_refs[2]; GLuint st_vm[2], st_wm[2];
        memset(st_ops, 0, sizeof st_ops); memset(st_funcs, 0, sizeof st_funcs); memset(st_refs, 0, sizeof st_refs);
        memset(st_vm, 0, sizeof st_vm); memset(st_wm, 0, sizeof st_wm);
        if (st_active) {
            for (int f = 0; f < 2; f++) {
                uint32_t ops = st.ds[5] | st.ds[6] << 8 | st.ds[7] << 16;
                uint32_t o = f ? ops >> 12 : ops;
                st_ops[f][0] = so(o & 0xF); st_ops[f][1] = so((o >> 8) & 0xF); st_ops[f][2] = so((o >> 4) & 0xF);
                st_funcs[f] = cf(f ? st.ds[4] >> 4 : st.ds[4] & 0xF);
                st_refs[f] = (GLint)st.stencil_ref[f];
                st_vm[f] = f ? st.stencil_vmask[1] : st.stencil_vmask[0];
                st_wm[f] = f ? st.stencil_mask[1] : st.stencil_mask[0];
            }
        }
        sc_set_stencil(st_active, (const GLenum (*)[3])st_ops, (const GLenum *)st_funcs, (const GLint *)st_refs, (const GLuint *)st_vm, (const GLuint *)st_wm);
    }
    DIAGCHK("ds");
    // polygon: cull, fill, offset
    {
        static const uint32_t culls[4] = {0, GL_FRONT, GL_BACK, GL_FRONT_AND_BACK};
        uint32_t cull = st.poly[0] < 4 ? culls[st.poly[0]] : 0;
        // (the shader's clip-space Y mirror (flip_y = 1) reverses the winding: front face is ccw != flip_y,
        // as the Vulkan path's front_ccw)
        sc_set_cull_poly(cull ? 1 : 0, (GLenum)cull, st.poly[1] == 1 ? GL_CW : GL_CCW,
                         (st.poly[3] & 4) ? 1 : 0, st.poly_offset[0], st.poly_offset[1]);
    }
    sc_line_width1();

    if (dbgfs_hash() && pr->code[1] == dbgfs_hash()) {
        // (dbgfs probe: which fixed-function gate is rejecting these fragments? bit0 = drop depth test, bit1 = drop cull)
        int off = getenv("MHGU_DBGFS_OFF") ? atoi(getenv("MHGU_DBGFS_OFF")) : 3;
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glDisable(GL_BLEND);
        if (off & 1) glDisable(GL_DEPTH_TEST);
        if (off & 2) glDisable(GL_CULL_FACE);
        static int dbgstate_n;
        if (dbgstate_n++ < 4) LOG("[gles] dbgfs state: off %d cull %d frontccw %d\n", off, (int)st.poly[0], (int)st.poly[1]);
        sc_invalidate_raster();
    }
    // ---- viewport / scissor (flip_y = 1 in the shader: GL window rows == the guest's Y rows, no conversion)
    {
        float *vp = st.viewport[0];
        float zn = st.depth_range[0][0], zf = st.depth_range[0][1];
        float x = vp[0], y = vp[1], w = vp[2], h = vp[3];
        if (w <= 0) w = 1;
        if (h == 0) h = 1;
        int sx = st.scissor[0][0], sy = st.scissor[0][1], sw = st.scissor[0][2], sh = st.scissor[0][3];
        if (pass_lw && pass_lh && (pass_w != pass_lw || pass_h != pass_lh)) {
            // (scene RT scaled: guest viewport/scissor are in logical coords; map them onto the smaller physical RT)
            float kx = (float)pass_w / (float)pass_lw, ky = (float)pass_h / (float)pass_lh;
            x *= kx; w *= kx; y *= ky; h *= ky;
            sx = (int)roundf((float)sx * kx); sw = (int)roundf((float)sw * kx);
            sy = (int)roundf((float)sy * ky); sh = (int)roundf((float)sh * ky);
        }
        if (sx < 0) { sw += sx; sx = 0; }
        if (sy < 0) { sh += sy; sy = 0; }
        if (sw < 0 || sh < 0) { sw = 0; sh = 0; }
        if ((uint32_t)(sx + sw) > pass_w) sw = (int)pass_w - sx;
        if ((uint32_t)(sy + sh) > pass_h) sh = (int)pass_h - sy;
        if (sx + sw > (int)pass_w || sy + sh > (int)pass_h || sw <= 0 || sh <= 0) { sw = 0; sh = 0; }
        GLint vpx[4] = {(GLint)roundf(x), (GLint)roundf(y), (GLsizei)roundf(w), (GLsizei)roundf(h)};
        GLint scx[4] = {sx, sy, sw, sh};
        sc_set_view_scissor(vpx, zn < 0 ? 0 : zn > 1 ? 1 : zn, zf < 0 ? 0 : zf > 1 ? 1 : zf, scx);
    }

    DIAGCHK("vp");
    // ---- textures
    g_perf_s_ubo += plat_now_ns() - t_perf;
    t_perf = plat_now_ns();
    for (int i = 0; i < pr->fi->ntex && i < 32; i++) {
        NvnSamplerDesc *sd = NULL;
        NvnTexture *t = shader_texture(1, &pr->fi->tex[i], &sd);
        sc_active_tex(i);
        if (!t) continue;
        TexBackend *b = tex_backend(t);
        if (!b->tex) tex_create(t, b);
        uint64_t tq0 = plat_now_ns();
        sc_bind_tex(b->target, b->tex);
        uint64_t tq = plat_now_ns();
        if (!b->gpu_owned) tex_upload(t, b);
        uint64_t tq2 = plat_now_ns();
        tex_apply_sampler(b, sd);
        uint64_t tq3 = plat_now_ns();
        g_perf_txup_ns += tq2 - tq; g_perf_tsamp_ns += tq3 - tq2; g_perf_tbind_ns += tq - tq0;
    }
    for (int i = 0; i < pr->vi->ntex && i < 16; i++) {
        NvnSamplerDesc *sd = NULL;
        NvnTexture *t = shader_texture(0, &pr->vi->tex[i], &sd);
        int unit = 16 + i;  // (vertex textures: units past the fragment side's range)
        if (16 + pr->vi->ntex > 32) break;
        sc_active_tex(unit);
        if (!t) continue;
        TexBackend *b = tex_backend(t);
        if (!b->tex) tex_create(t, b);
        uint64_t tq0 = plat_now_ns();
        sc_bind_tex(b->target, b->tex);
        uint64_t tq = plat_now_ns();
        if (!b->gpu_owned) tex_upload(t, b);
        uint64_t tq2 = plat_now_ns();
        tex_apply_sampler(b, sd);
        uint64_t tq3 = plat_now_ns();
        g_perf_txup_ns += tq2 - tq; g_perf_tsamp_ns += tq3 - tq2; g_perf_tbind_ns += tq - tq0;
    }
    sc_active_tex(0);
    {  // (diagnostic: what each program samples - once per program)
        static int nseen;
        int fresh = 1;
        for (int k = 0; k < g_nseen; k++)
            if (g_seen[k] == st.program) { fresh = 0; break; }
        if (fresh && g_nseen < 160) {
            g_seen[g_nseen++] = st.program;
            int pid = g_nseen;
            g_seen_fsh[pid - 1] = (uint32_t)pr->code[1];
            nseen = g_nseen;
            LOG("[gles] bind: prog %d fi.ntex %d vi.ntex %d vs %llx fs %llx rt %ux%u fmt %x @%llx depth fmt %x @%llx\n", pid, pr->fi->ntex,
                pr->vi->ntex, (unsigned long long)pr->code[0], (unsigned long long)pr->code[1],
                st.rt.color[0] ? st.rt.color[0]->width : 0, st.rt.color[0] ? st.rt.color[0]->height : 0,
                st.rt.color[0] ? st.rt.color[0]->format : 0,
                (unsigned long long)(st.rt.color[0] ? st.rt.color[0]->addr : 0), st.rt.depth ? st.rt.depth->format : 0,
                (unsigned long long)(st.rt.depth ? st.rt.depth->addr : 0));
            for (int i = 0; i < pr->vi->ntex && i < 16; i++) {
                NvnSamplerDesc *sd = NULL;
                NvnTexture *t = shader_texture(0, &pr->vi->tex[i], &sd);
                int slot = ((int)pr->vi->tex[i].handle_offset - 0x20) / 8;
                TexBackend *tb = t ? tex_backend(t) : NULL;
                LOG("[gles]   vs[%d] unit %d off %x slot %d h %llx tex %p %ux%u fmt %x addr %llx up %d gpu %d gl %u sd %d minf %u magf %u wrap %u,%u cmp %u/%u\n",
                    i, 16 + i, (unsigned)pr->vi->tex[i].handle_offset, slot,
                    (unsigned long long)((slot >= 0 && slot < 32) ? st.tex[0][slot] : 0), (void *)t,
                    t ? t->width : 0, t ? t->height : 0, t ? t->format : 0, t ? (unsigned long long)t->addr : 0,
                    tb ? tb->uploaded : 0, tb ? tb->gpu_owned : 0, tb ? tb->tex : 0, sd != NULL,
                    sd ? sd->min_filter : 0, sd ? sd->mag_filter : 0, sd ? sd->wrap[0] : 0, sd ? sd->wrap[1] : 0,
                    sd ? sd->compare_mode : 0, sd ? sd->compare_func : 0);
                if (t && t->addr) {
                    float gm[8] = {0};
                    const uint8_t *p = (const uint8_t *)G2H((uint32_t)t->addr);
                    if (p) memcpy(gm, p, sizeof gm);
                    LOG("[gles]   vs[%d] flags %x stride %llu levels %u | guest floats: %.5g %.5g %.5g %.5g | %.5g %.5g %.5g %.5g\n",
                        i, t->flags, (unsigned long long)t->stride, t->levels, gm[0], gm[1], gm[2], gm[3], gm[4], gm[5], gm[6], gm[7]);
                }
            }
            for (int i = 0; i < pr->fi->ntex && i < 32; i++) {
                NvnSamplerDesc *sd = NULL;
                NvnTexture *t = shader_texture(1, &pr->fi->tex[i], &sd);
                int slot = ((int)pr->fi->tex[i].handle_offset - 0x20) / 8;
                unsigned px = 0;
                if (t && tex_backend(t)->tex && !tex_backend(t)->depth_fmt) {
                    TexBackend *tb = tex_backend(t);
                    GLuint fb = 0;
                    glGenFramebuffers(1, &fb);
                    glBindFramebuffer(GL_READ_FRAMEBUFFER, fb);  // (read-side only: keeps the pass's DRAW fbo)
                    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tb->tex, 0);
                    if (glCheckFramebufferStatus(GL_READ_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
                        unsigned char c[4] = {0};
                        while (glGetError()) {}
                        glReadPixels((GLint)(tb->width / 2), (GLint)(tb->height / 2), 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, c);
                        if (!glGetError()) px = (unsigned)c[0] | (unsigned)c[1] << 8 | (unsigned)c[2] << 16 | (unsigned)c[3] << 24;
                        else px = 0xDEADBEEF;
                    }
                    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
                    glDeleteFramebuffers(1, &fb);
                    while (glGetError()) {}
                }
                LOG("[gles]   fs[%d] slot %d h %llx tex %p %ux%u fmt %x addr %llx up %d gpu %d px %08x sd %d cmp %u/%u\n", i, slot,
                    (unsigned long long)((slot >= 0 && slot < 32) ? st.tex[1][slot] : 0), (void *)t,
                    t ? t->width : 0, t ? t->height : 0, t ? t->format : 0, t ? (unsigned long long)t->addr : 0,
                    t ? tex_backend(t)->uploaded : 0, t ? tex_backend(t)->gpu_owned : 0, px,
                    sd != NULL, sd ? sd->compare_mode : 0, sd ? sd->compare_func : 0);
            }
        }
        (void)nseen;
    }
    int diag_pid = 0;
    for (int k = 0; k < g_nseen; k++) if (g_seen[k] == st.program) { diag_pid = k + 1; break; }
    if (diag_pid && diag_pid < 160) g_prog_draws[diag_pid]++;
    rt_stat_add(st.rt.color[0], diag_pid ? diag_pid : 199);

    DIAGCHK("tex");
    // ---- indices (client pointers into guest memory; widened 8-bit and expanded strips go through idx_buf)
    g_perf_s_tex += plat_now_ns() - t_perf;
    t_perf = plat_now_ns();
    uint32_t mode = (uint32_t)r->x[0];
    bool native;
    GLenum topo = topo_gl(mode, &native);
    uint32_t count = (uint32_t)r->x[2];
    uint32_t inst = 1, base_inst = 0, first = 0;
    int32_t base_vertex = 0;
    GLenum itype_gl = GL_UNSIGNED_INT;
    const void *iptr = NULL;
    uint32_t icount = 0;
    bool use_index = indexed || !native;
    static uint32_t *expanded;  // (freed below)
    expanded = NULL;
    bool raw_in_buf = false;
    const uint8_t *isrc = NULL;  // (opt) CPU-side index data before it goes into the element ring
    uint32_t isrc_n = 0;
    unsigned isrc_sz = 4;
    uint32_t itype_k = 0;
    uint64_t iaddr_k = 0;
    if (!indexed) {
        first = (uint32_t)r->x[1]; base_inst = (uint32_t)r->x[3];
        inst = (uint32_t)r->x[4] ? (uint32_t)r->x[4] : 1;
    } else {
        itype_k = (uint32_t)r->x[1];
        iaddr_k = r->x[3];
        base_vertex = (int32_t)r->x[4];
        base_inst = (uint32_t)r->x[5];
        inst = (uint32_t)r->x[6] ? (uint32_t)r->x[6] : 1;
    }
    if (pr->code[1] == 0x7af34100ull && getenv("MHGU_P8LOG")) {
        static int p8n;
        if (p8n < 16) {
            p8n++;
            uint32_t a1 = st.nattrib > 1 ? st.attrib[1] : 0, st1 = (st.nattrib > 1 ? (st.attrib[1] >> 8) & 0x1F : 0), o1 = st.nattrib > 1 ? st.attrib[1] >> 13 : 0;
            uint32_t stride = st1 < st.nstream ? st.stream[st1][0] : 0;
            if (st1 >= 16) stride = 0;
            Range v = st1 < 16 ? st.vbuf[st1] : (Range){0, 0};
            LOG("[gles] p8log n%d count %u icount %u idx %d basev %d nattr %d attr1 %x fmt %x stream %u off %u stride %u vbuf %llx/%llx cstate %x alpha %g blend %u,%u,%u,%u,%u,%u\n",
                p8n, count, icount, (int)use_index, (int)base_vertex, st.nattrib, a1, a1 & 0xFF, st1, o1, stride,
                (unsigned long long)v.addr, (unsigned long long)v.size, st.color_state[0], (double)st.alpha_ref,
                st.blend[0][1], st.blend[0][2], st.blend[0][3], st.blend[0][4], st.blend[0][5], st.blend[0][6]);
            if (v.addr && stride) {
                const uint8_t *base = G2H((uint32_t)v.addr);
                for (int k = 0; k < 4; k++) {
                    uint64_t o = (uint64_t)(base_vertex > 0 ? base_vertex : 0) * stride + (uint64_t)k * stride + o1;
                    if (o + 16 > v.size) break;
                    const uint32_t *w = (const uint32_t *)(base + o);
                    LOG("[gles] p8v%d words %08x %08x %08x %08x floats %.5f %.5f %.5f %.5f\n", k, w[0], w[1], w[2], w[3],
                        (double)((const float *)w)[0], (double)((const float *)w)[1], (double)((const float *)w)[2], (double)((const float *)w)[3]);
                }
            }
        }
    }
    // ---- P3 static mesh cache lookup (key = draw state + guest source ranges; pages checked by write tracking)
    int mc_mode = mesh_mode();
    uint32_t mc_attr_mask = pr->vi ? pr->vi->attr_mask : 0;
    bool mc_elig = mc_mode > 0 && inst == 1 && base_vertex == 0 && mc_attr_mask != 0 && vbo_ring_enabled();
    MeshEnt *mc_ent = NULL, *mc_slot = NULL;
    MeshKey mc_key; uint64_t mc_hash = 0;
    bool mc_have = false, mc_use = false, mc_skip_idx = false;
    memset(&mc_key, 0, sizeof mc_key);
    if (mc_elig) {
        mesh_make_key(&mc_key, mc_attr_mask, mode, count, first, base_inst, inst, indexed ? 1u : 0u, itype_k, base_vertex, iaddr_k);
        mc_hash = mesh_hash_key(&mc_key);
        g_mesh_lookups++;
        MeshEnt *e = mesh_lookup(&mc_key, mc_hash, &mc_slot);
        if (e) {
            if (e->state == 1) {
                if (mesh_ent_valid(e)) { mc_ent = e; mc_have = true; }
                else { e->state = 2; g_mesh_demotes++; }
            } else g_mesh_dyn++;
        }
        if (mc_ent && mc_mode >= 2) {
            if (!use_index) mc_skip_idx = true;  // non-indexed native: VAO alone is the whole cache
            else if (mc_ent->has_idx) mc_skip_idx = true;
        }
    }
    if (!mc_skip_idx) {
        if (!indexed) {
            if (!native) {
                expanded = expand_indices(mode, count, NULL, 0, first, &icount);
                itype_gl = GL_UNSIGNED_INT;
                isrc = (const uint8_t *)expanded; isrc_n = icount; isrc_sz = 4;
            }
        } else {
            uint32_t itype = itype_k;
            uint64_t iaddr = iaddr_k;
            uint32_t isz = itype == 0 ? 1 : itype == 1 ? 2 : 4;
            if (!GUEST_OK(iaddr, (uint64_t)count * isz)) return;
            const void *src = G2H((uint32_t)iaddr);
            if (!native) {  // quad lists / fans: expand to triangles
                expanded = expand_indices(mode, count, src, (int)itype, 0, &icount);
                itype_gl = GL_UNSIGNED_INT;
                isrc = (const uint8_t *)expanded; isrc_n = icount; isrc_sz = 4;
            } else if (itype == 0) {  // 8-bit indices: widened to 16
                uint16_t *w16 = malloc((uint64_t)count * 2);
                const uint8_t *s8 = src;
                for (uint32_t i = 0; i < count; i++) w16[i] = s8[i] == 0xFF && st.prim_restart ? 0xFFFF : s8[i];
                expanded = (uint32_t *)w16;
                itype_gl = GL_UNSIGNED_SHORT;
                icount = count;
                isrc = (const uint8_t *)w16; isrc_n = count; isrc_sz = 2;
            } else {
                icount = count;
                itype_gl = itype == 1 ? GL_UNSIGNED_SHORT : GL_UNSIGNED_INT;
                isrc = (const uint8_t *)src; isrc_n = count; isrc_sz = isz;
            }
        }
    }
    // (opt) vertex range this draw actually touches -> used by the vertex ring below AND passed to
    //      glDrawRangeElements (opt MHGU_RANGE, default on): Panfrost (Bifrost, arch 7) scans the whole index
    //      buffer on the CPU per draw when GLES has no bounds (info->index_bounds_valid=false ->
    //      panfrost_get_index_buffer_bounded -> u_vbuf_get_minmax_index: ~0.25 us per index, 75 ms/frame here).
    //      glDrawRangeElements supplies min/max index directly, which skips that scan.
    bool vbmode = false;
    uint32_t vmin = 0, vmax = 0;
    bool have_bounds = false;
    if (mc_skip_idx) {
        free(expanded); expanded = NULL;
        mc_use = true; g_mesh_hits++; g_mesh_skip_idx++;
        iptr = use_index ? (const void *)(uintptr_t)mc_ent->idx_off : NULL;
        itype_gl = mc_ent->itype_gl;
        icount = mc_ent->draw_icount;
        vbmode = true; have_bounds = true; vmin = 0; vmax = mc_ent->range_hi;
        raw_in_buf = true;
    } else {
        if (inst == 1 && base_vertex == 0) {
            bool have = false;
            if (isrc && isrc_n) {
                const uint32_t restarts = itype_gl == GL_UNSIGNED_SHORT ? 0xFFFFu : 0xFFFFFFFFu;
                const bool pr_on = st.prim_restart;  // (only an enabled FIXED_INDEX restart makes 0xFFFF/0xFFFFFFFF a break)
                uint32_t lo = 0xFFFFFFFFu, hi = 0; int any = 0;
                if (isrc_sz == 2) {
                    const uint16_t *q = (const uint16_t *)isrc;
                    for (uint32_t i = 0; i < isrc_n; i++) { uint32_t v = q[i]; if (pr_on && v == restarts) continue; if (!any++) lo = hi = v; else { if (v < lo) lo = v; if (v > hi) hi = v; } }
                } else {
                    const uint32_t *q = (const uint32_t *)isrc;
                    for (uint32_t i = 0; i < isrc_n; i++) { uint32_t v = q[i]; if (pr_on && v == restarts) continue; if (!any++) lo = hi = v; else { if (v < lo) lo = v; if (v > hi) hi = v; } }
                }
                if (any) { have = true; vmin = lo; vmax = hi; }
            } else if (!use_index && count) {
                have = true; vmin = first; vmax = first + count - 1;
            }
            if (have && vmax >= vmin) { vbmode = vbo_ring_enabled(); have_bounds = use_index; }
        }
        // (ES 3.x: no client-side indices - the indices must live in the bound element buffer; materialize the
        //  final index bytes once, then either cache them in the mesh cache or append them to the index ring)
        const void *idx_payload = NULL;
        uint32_t idx_payload_bytes = 0;
        uint8_t *idx_tmpbuf = NULL;
        if (expanded) {
            uint32_t isz2 = itype_gl == GL_UNSIGNED_SHORT ? 2 : 4;
            uint32_t n = icount ? icount : count;
            if (vbmode && vmin > 0) {  // rebase to 0 so the vertex ring starts at vertex vmin
                uint8_t *tmp = malloc((size_t)n * isz2);
                if (isz2 == 2) { const uint16_t *q = (const uint16_t *)expanded; uint16_t *o = (uint16_t *)tmp; for (uint32_t i = 0; i < n; i++) o[i] = q[i] == 0xFFFF ? 0xFFFF : (uint16_t)(q[i] - vmin); }
                else { const uint32_t *q = expanded; uint32_t *o = (uint32_t *)tmp; for (uint32_t i = 0; i < n; i++) o[i] = q[i] == 0xFFFFFFFFu ? 0xFFFFFFFFu : q[i] - vmin; }
                idx_tmpbuf = tmp; idx_payload = tmp;
            } else idx_payload = expanded;
            idx_payload_bytes = n * isz2;
        } else if (use_index && isrc) {
            if (vbmode && vmin > 0) {
                uint8_t *tmp = malloc((size_t)isrc_n * isrc_sz);
                if (isrc_sz == 2) { const uint16_t *q = (const uint16_t *)isrc; uint16_t *o = (uint16_t *)tmp; for (uint32_t i = 0; i < isrc_n; i++) o[i] = q[i] == 0xFFFF ? 0xFFFF : (uint16_t)(q[i] - vmin); }
                else { const uint32_t *q = (const uint32_t *)isrc; uint32_t *o = (uint32_t *)tmp; for (uint32_t i = 0; i < isrc_n; i++) o[i] = q[i] == 0xFFFFFFFFu ? 0xFFFFFFFFu : q[i] - vmin; }
                idx_tmpbuf = tmp; idx_payload = tmp;
            } else idx_payload = isrc;
            idx_payload_bytes = isrc_n * isrc_sz;
        }
        bool idx_cached = false;
        if (mc_elig && vbmode && (!use_index || (have_bounds && idx_payload))) {
            if (mc_have) {  // (mode 1 vertex-only hit: index bytes still go to the ring below)
                mc_use = true; g_mesh_hits++;
            } else if (mc_slot) {
                int cache_idx = (mc_mode >= 2) && use_index;
                MeshEnt *ne = mesh_try_create(&mc_key, mc_hash, mc_slot, vmin, vmax, use_index ? 1 : 0, cache_idx ? 1 : 0,
                                              idx_payload, idx_payload_bytes, icount, itype_gl, mc_attr_mask);
                if (ne) {
                    mc_use = true; mc_ent = ne;
                    if (use_index && cache_idx) { iptr = (const void *)(uintptr_t)ne->idx_off; idx_cached = true; }
                }
            }
        }
        if (!idx_cached && idx_payload) {
            iptr = idx_upload(idx_payload, idx_payload_bytes);
            raw_in_buf = true;
        }
        free(idx_tmpbuf);
        free(expanded); expanded = NULL;
    }
    (void)raw_in_buf; (void)raw_in_buf;
    if (gles_diag()) {  // (diagnostic: first draw of each program - topology / sizes)
        static uint8_t dumped1d[200]; static int n1d;
        if (diag_pid > 0 && diag_pid < 200 && !dumped1d[diag_pid] && n1d < 60) {
            dumped1d[diag_pid] = 1; n1d++;
            LOG("[gles] d1: pid %d topo %x count %u icount %u idx %d itype %x native %d iptr %llx\n", diag_pid, (unsigned)topo, count, icount, (int)indexed, (unsigned)itype_gl, (int)native, (unsigned long long)(uintptr_t)iptr);
        }
    }

    // ---- vertex attributes (opt: the used range of each stream goes into the vertex ring and attributes point
    //      into the bound array buffer; MHGU_VBORING=0 falls back to client pointers straight into guest memory)
    g_perf_s_idx += plat_now_ns() - t_perf;
    t_perf = plat_now_ns();
    static int dd_mode = -1, dd_done = 0; static uint64_t dd_frame = 0;
    if (dd_mode < 0) { const char *s = getenv("MHGU_DRAWDUMP"); dd_mode = s ? atoi(s) : 0; }
    int dd_on = 0;
    if (dd_mode > 0 && !dd_done) {
        if (!dd_frame && g_frame_id >= 1500) dd_frame = g_frame_id;
        if (dd_frame) { if (g_frame_id == dd_frame) dd_on = 1; else dd_done = 1; }
    }
    char dd_buf[1024]; int dd_n = 0; dd_buf[0] = 0;
    if (!mc_use) {   // (opt MHGU_DRAWDUMP: one steady-state frame's full per-draw state, to reproduce heavy draws in a microbenchmark)
        sc_bind_vao(0);  // (state cache attributes/element binding describe the default VAO)
        // zero constant stream for unbound attributes
        static const float zero[4] = {0, 0, 0, 1};
        uint64_t ring_off[16][4];
        uint8_t ring_tried[16][4];
        bool ring_any = false;
        int bad_align = 0;
        for (int s = 0; s < 16; s++) for (int r = 0; r < 4; r++) { ring_off[s][r] = UINT64_MAX; ring_tried[s][r] = 0; }
        for (int i = 0; i < 32; i++)
            if (pr->vi->attr_mask & (1u << i)) {
                uint32_t a = i < st.nattrib ? st.attrib[i] : 0x2E;
                uint32_t fmt = a & 0xFF, stream = (a >> 8) & 0x1F, off = a >> 13;
                if (i >= st.nattrib || fmt == 0 || stream >= 16) {
                    sc_bind_array_buffer(0);
                    sc_attr_apply((GLuint)i, 0, 0, 4, GL_FLOAT, GL_FALSE, 0, zero, 0);
                    continue;
                }
                uint32_t stride = stream < st.nstream ? st.stream[stream][0] : 0;
                uint32_t divisor = stream < st.nstream && stride ? st.stream[stream][1] : 0;
                Range v = st.vbuf[stream];
                bool ring_attr = false;
                uint32_t res = off & 3;
                if (vbmode && stride && !divisor && v.addr) {
                    if (!ring_tried[stream][res]) {
                        ring_tried[stream][res] = 1;
                        uint64_t start = (uint64_t)v.addr + (uint64_t)vmin * stride;
                        uint64_t len = (uint64_t)(vmax - vmin + 1) * stride;
                        if (GUEST_OK(start, len)) {
                            uint64_t ro = valign_enabled() ? vbo_ring_push_stream(G2H((uint32_t)start), vmax - vmin + 1, stride, res) : vbo_ring_push(G2H((uint32_t)start), len);
                            if (ro != UINT64_MAX) ring_off[stream][res] = ro;
                        }
                    }
                    ring_attr = ring_off[stream][res] != UINT64_MAX;
                }
                if (vbmode && !ring_attr) vbo_ring_fallbacks++;
                const void *ptr;
                uint32_t vstride = stride;
                if (ring_attr) {
                    sc_bind_array_buffer(vbo_ring);
                    ring_any = true;
                    ptr = (const void *)(uintptr_t)(ring_off[stream][res] + off);
                    if (valign_enabled()) vstride = (stride + 3) & ~3u;
                } else {
                    sc_bind_array_buffer(0);
                    uint64_t bv = (base_vertex > 0 && !divisor && stride) ? (uint64_t)base_vertex * stride : 0;
                    ptr = v.addr ? G2H((uint32_t)(v.addr + off + bv)) : zero;
                }
                GLenum vtype;
                int vsize, kind = 0;
                bool integer = false;
                if (fmt >= 0x51 && fmt <= 0x6C) {
                    // integer-to-float vertex formats: read as their type, normalized to float
                    int bytes = ifvf_size(fmt);
                    int comps = bytes / (bytes >= 8 ? 4 : bytes >= 6 ? 2 : bytes >= 3 ? 1 : 1);
                    vtype = GL_FLOAT;
                    (void)comps;
                    // (rare: log and feed zero)
                    static uint8_t logged[256];
                    if (!logged[fmt & 0xFF]++) LOG("[gles] vertex format %#x (int-to-float) approximated as vec4\n", fmt);
                    sc_bind_array_buffer(0);
                    sc_attr_apply((GLuint)i, 0, 0, 4, GL_FLOAT, GL_FALSE, 0, zero, 0);
                    continue;
                }
                vertex_size_type(fmt, &vtype, &vsize, &integer, &kind);
                if (stride && ((stride & 3) || (((uintptr_t)ptr) & 3))) {
                    bad_align = 1;
                    if (g_align_log < 24) { g_align_log++; LOG("[gles] alignbad: pid %d attr %d fmt %x stream %u off %u stride %u ring %d ptr%%4 %u\n", diag_pid, i, fmt, stream, off, stride, (int)ring_attr, (unsigned)(((uintptr_t)ptr) & 3)); }
                }
                sc_attr_apply((GLuint)i, 1, integer ? 1 : 0, vsize, vtype, GL_TRUE, (GLsizei)vstride, ptr, divisor);
                if (dd_on && dd_n < 800) dd_n += snprintf(dd_buf + dd_n, sizeof(dd_buf) - dd_n, " %d:f%02x/%x%d%s/s%u/v%u/d%u/%s/o%u@p%u", i, fmt, (unsigned)vtype, vsize, integer ? "i" : "n", stride, vstride, divisor, ring_attr ? "R" : (v.addr ? "C" : "Z"), off, (unsigned)((uintptr_t)ptr & 15));
            }
        // (no trailing bind 0: every attribute path binds its buffer before touching pointers, so the ring stays bound)
        if (vbmode) { vbo_ring_draws++; if (ring_any) g_stat_vbring++; }
        g_align_tot++;
        if (bad_align) { g_align_bad++; if (diag_pid > 0 && diag_pid < 256) g_align_pid[diag_pid]++; }
    }
    if (vbmode && !use_index) first = 0;  // (ring base = vertex vmin: draw vertices 0..count-1 relative to it)

    DIAGCHK("attr");
    // ---- draw
    g_perf_s_attr += plat_now_ns() - t_perf;
    t_perf = plat_now_ns();
    if (gles_diag()) {  // (diagnostic: the first draws' full state - why does nothing rasterize?)
        static int dumpn, dump11, board7;
        int dwant = dumpn < 2;
        if (!dwant && diag_pid == 11 && dump11 < 1) { dwant = 1; dump11++; }
        if (!dwant && diag_pid == 12 && dump11 < 1) { dwant = 1; dump11++; }
        if (dwant && dumpn++ < 3) {
            GLint vp[4] = {0}, sc[4] = {0};
            glGetIntegerv(GL_VIEWPORT, vp);
            glGetIntegerv(GL_SCISSOR_BOX, sc);
            LOG("[gles] draw dump: topo %x count %u idx %d inst %u nattrib %d nstream %d cbuf_mask v%x f%x attr_mask v%x f%x\n",
                topo, count, use_index, inst, st.nattrib, st.nstream, pr->vi->cbuf_mask, pr->fi ? pr->fi->cbuf_mask : 0,
                pr->vi->attr_mask, pr->fi ? pr->fi->attr_mask : 0);
            LOG("[gles]   vp %d,%d,%d,%d scissor %d,%d,%d,%d cull %u dtest %u dmask %u ntex f%d v%d\n",
                vp[0], vp[1], vp[2], vp[3], sc[0], sc[1], sc[2], sc[3], st.poly[0], st.ds[0], st.ds[1],
                pr->fi->ntex, pr->vi->ntex);
            for (int i = 0; i < st.nattrib && i < 6; i++) {
                uint32_t a = st.attrib[i];
                uint32_t stream = (a >> 8) & 0x1F, off = a >> 13;
                uint32_t stride = stream < st.nstream ? st.stream[stream][0] : 0;
                Range v = st.vbuf[stream];
                LOG("[gles]   attr[%d] fmt %02x stream %u off %u stride %u vbuf %llx size %llx\n", i, a & 0xFF,
                    stream, off, stride, (unsigned long long)v.addr, (unsigned long long)v.size);
                if (i == 0 && v.addr && GUEST_OK(v.addr + off, stride * 4)) {  // (the first vertices, raw)
                    const unsigned char *vp = G2H((uint32_t)(v.addr + off));
                    LOG("[gles]   v0..3: %08x %08x %08x %08x | %08x %08x %08x %08x | %08x %08x %08x %08x | %08x %08x %08x %08x\n",
                        (unsigned)((const uint32_t *)vp)[0], (unsigned)((const uint32_t *)vp)[1], (unsigned)((const uint32_t *)vp)[2], (unsigned)((const uint32_t *)vp)[3],
                        (unsigned)((const uint32_t *)vp)[4], (unsigned)((const uint32_t *)vp)[5], (unsigned)((const uint32_t *)vp)[6], (unsigned)((const uint32_t *)vp)[7],
                        (unsigned)((const uint32_t *)vp)[8], (unsigned)((const uint32_t *)vp)[9], (unsigned)((const uint32_t *)vp)[10], (unsigned)((const uint32_t *)vp)[11],
                        (unsigned)((const uint32_t *)vp)[12], (unsigned)((const uint32_t *)vp)[13], (unsigned)((const uint32_t *)vp)[14], (unsigned)((const uint32_t *)vp)[15]);
                }
            }
            if (st.rt.color[0])
                LOG("[gles]   rt %ux%u fmt %x depth fmt %x\n", st.rt.color[0]->width, st.rt.color[0]->height,
                    st.rt.color[0]->format, st.rt.depth ? st.rt.depth->format : 0);
            if (dumpn == 2) {  // (red-board test: is anything rasterized at all?)
                while (glGetError()) {}
                glDisable(GL_SCISSOR_TEST);
                glDisable(GL_BLEND);
                glDisable(GL_DEPTH_TEST);
                glDisable(GL_STENCIL_TEST);
                glDisable(GL_CULL_FACE);
                glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                glClearColor(1.f, 0.f, 0.f, 1.f);
                glClear(GL_COLOR_BUFFER_BIT);
                unsigned char cb0[4] = {0};
                glBindFramebuffer(GL_READ_FRAMEBUFFER, cur_fbo);
                glReadPixels(pass_w / 2, pass_h / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, cb0);
                GLenum e3 = glGetError();
                glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
                LOG("[gles] board: cleared red on rt %llx, center px %02x%02x%02x%02x err %x; the draw follows\n",
                    (unsigned long long)(st.rt.color[0] ? st.rt.color[0]->addr : 0), cb0[0], cb0[1], cb0[2], cb0[3], e3);
                sc_invalidate_raster();
            }
        }
        if (diag_pid == 7 && (board7 < 2 || (board7 < 4 && g_frame_id >= 580))) {  // (same red-board probe on the window composite: does the draw write anything?)
            board7++;
            while (glGetError()) {}
            unsigned char cb0[4] = {0};
            GLint vp[4] = {0}, sc[4] = {0};
            glGetIntegerv(GL_VIEWPORT, vp);
            glGetIntegerv(GL_SCISSOR_BOX, sc);
            glDisable(GL_SCISSOR_TEST);
            glDisable(GL_BLEND);
            glDisable(GL_DEPTH_TEST);
            glDisable(GL_STENCIL_TEST);
            glDisable(GL_CULL_FACE);
            glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            glClearColor(1.f, 0.f, 0.f, 1.f);
            glClear(GL_COLOR_BUFFER_BIT);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, cur_fbo);
            glReadPixels(pass_w / 2, pass_h / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, cb0);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
            LOG("[gles] board7: rt %llx vp %d,%d,%d,%d sc %d,%d,%d,%d st.vp %g,%g,%g,%g st.sc %d,%d,%d,%d cleared %02x%02x%02x%02x; draw follows\n",
                (unsigned long long)(st.rt.color[0] ? st.rt.color[0]->addr : 0), vp[0], vp[1], vp[2], vp[3], sc[0], sc[1], sc[2], sc[3],
                st.viewport[0][0], st.viewport[0][1], st.viewport[0][2], st.viewport[0][3],
                st.scissor[0][0], st.scissor[0][1], st.scissor[0][2], st.scissor[0][3], cb0[0], cb0[1], cb0[2], cb0[3]);
            if (pr->fi->ntex) {  // (what does the composite sample? - source contents + the texture state in force)
                NvnSamplerDesc *sd0 = NULL;
                NvnTexture *t0 = shader_texture(1, &pr->fi->tex[0], &sd0);
                if (t0) {
                    TexBackend *b0 = tex_backend(t0);
                    GLuint tf = 0;
                    glGenFramebuffers(1, &tf);
                    glBindFramebuffer(GL_READ_FRAMEBUFFER, tf);
                    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, b0->tex, 0);
                    unsigned char s0[4] = {0};
                    GLenum stt = glCheckFramebufferStatus(GL_READ_FRAMEBUFFER);
                    while (glGetError()) {}
                    glReadPixels((GLint)(b0->width / 2), (GLint)(b0->height / 2), 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, s0);
                    GLenum e0 = glGetError();
                    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
                    glDeleteFramebuffers(1, &tf);
                    GLint swz[4] = {0}, minf = 0, cmpm = 0, wrapS = 0;
                    sc_bind_tex(b0->target, b0->tex);
                    glGetTexParameteriv(b0->target, GL_TEXTURE_SWIZZLE_RGBA, swz);
                    glGetTexParameteriv(b0->target, GL_TEXTURE_MIN_FILTER, &minf);
                    glGetTexParameteriv(b0->target, GL_TEXTURE_COMPARE_MODE, &cmpm);
                    glGetTexParameteriv(b0->target, GL_TEXTURE_WRAP_S, &wrapS);
                    LOG("[gles] board7 src: %llx tex %u %ux%u fmt %x lv %u sd %d target %x complete %x read %02x%02x%02x%02x e %x swz %x,%x,%x,%x minf %x cmp %x wrap %x key %llx\n",
                        (unsigned long long)t0->addr, b0->tex, b0->width, b0->height, t0->format, b0->levels, sd0 != NULL, b0->target,
                        (unsigned)stt, s0[0], s0[1], s0[2], s0[3], e0, (unsigned)swz[0], (unsigned)swz[1], (unsigned)swz[2], (unsigned)swz[3],
                        (unsigned)minf, (unsigned)cmpm, (unsigned)wrapS, (unsigned long long)b0->sampler_key);
                    GLint tb = 0, active = 0, tex0u = 0;
                    sc_active_tex(0);
                    glGetIntegerv(GL_TEXTURE_BINDING_2D, &tb);
                    glGetIntegerv(GL_ACTIVE_TEXTURE, &active);
                    glGetIntegerv(GL_CURRENT_PROGRAM, &active);
                    {  // (which sampler unit does tf0 resolve to? - read the active program's uniform via glGetUniformiv needs loc; use tf0=0 anyway)
                        GLint pcur = 0;
                        glGetIntegerv(GL_CURRENT_PROGRAM, &pcur);
                        GLint loc = glGetUniformLocation((GLuint)pcur, "tf0");
                        if (loc >= 0) glGetUniformiv((GLuint)pcur, loc, &tex0u);
                        glGetError();
                    }
                    {  // (the vertices of this composite quad: a0 raw floats)
                        uint32_t a = st.attrib[0], stream = (a >> 8) & 0x1F, off = a >> 13;
                        uint32_t stride = stream < st.nstream ? st.stream[stream][0] : 0;
                        Range v = st.vbuf[stream];
                        const float *fv = (const float *)G2H((uint32_t)(v.addr + off));
                        LOG("[gles] board7 vtx: attr0 fmt %02x stride %u vtx0 %.3f %.3f %.3f %.3f | v1 %.3f %.3f %.3f %.3f | v2 %.3f %.3f %.3f %.3f | v3 %.3f %.3f %.3f %.3f | binding2d %d curprog %d tf0 %d\n",
                            a & 0xFF, stride, fv[0], fv[1], fv[2], fv[3], fv[4], fv[5], fv[6], fv[7], fv[8], fv[9], fv[10], fv[11],
                            fv[12], fv[13], fv[14], fv[15], tb, active, tex0u);
                    }
                }
            }
            sc_invalidate_raster();
        }
    }
    if (gles_diag() && st.rt.depth && diag_pid > 40) {  // (diagnostic: town state isolation - v0 normal, v1 full colour mask, v2 + no cull, v3 + no depth test/blend)
        uint32_t v = 0;  // (run25/v3 experiment done: it ruled out depth/cull/cmask/blend - back to the real state now)
        if (v >= 1) glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        if (v >= 2) glDisable(GL_CULL_FACE);
        if (v >= 3) { glDisable(GL_DEPTH_TEST); glDisable(GL_BLEND); }
        sc_invalidate_raster();
    }
    // (ES 3.x primitive restart is NOT always on: GL_PRIMITIVE_RESTART_FIXED_INDEX must be enabled. Without it a
    // restart index (0xFFFF / 0xFFFFFFFF, NVN's restart value) is a real vertex reference -> strips bridge across
    // to vertex 65535: the garbage triangle fans on the title screen. The fixed index is the max of the type.)
    sc_set_prim_restart(st.prim_restart ? 1 : 0);
    if (mc_use) sc_bind_vao(mc_ent->vao);
    int gpl_ground = gpl_mode() == 1 && pr->code[1] == 0x7aaf1500ull;  // (ground/terrain shader; mode 2 = coarse, no ground split)
    if (gpl_ground) gpl_ground_begin();
    uint64_t t_gd = plat_now_ns();
    if (!use_index) {
        if (inst > 1) glDrawArraysInstanced(topo, (GLint)first, (GLsizei)count, (GLsizei)inst);
        else glDrawArrays(topo, (GLint)first, (GLsizei)count);
    } else if (have_bounds && inst == 1 && base_vertex == 0 && iptr) {
        uint32_t rebased = (vbmode && vmin > 0);
        if (range_enabled())
            glDrawRangeElements(topo, rebased ? 0u : vmin, rebased ? (vmax - vmin) : vmax, (GLsizei)icount, itype_gl, iptr);
        else
            glDrawElements(topo, (GLsizei)icount, itype_gl, iptr);
    } else if (iptr || expanded != NULL || true) {
        const void *ip = iptr;  // (offset into the index ring)
        if (inst > 1 && base_vertex)
            glDrawElementsInstancedBaseVertex(topo, (GLsizei)icount, itype_gl, ip, (GLsizei)inst, base_vertex);
        else if (inst > 1)
            glDrawElementsInstanced(topo, (GLsizei)icount, itype_gl, ip, (GLsizei)inst);
        else if (base_vertex)
            glDrawElementsBaseVertex(topo, (GLsizei)icount, itype_gl, ip, base_vertex);
        else
            glDrawElements(topo, (GLsizei)icount, itype_gl, ip);
    }
    uint64_t t_after_gd = plat_now_ns();
    if (dd_on)
        LOG("[gles] dd f=%llu pid=%d gd=%llu topo=%x idx=%d ic=%u cnt=%u inst=%u it=%x bv=%d pr=%d nat=%d nst=%d vmin=%u vmax=%u iptr=%x|%s\n",
            (unsigned long long)g_frame_id, diag_pid, (unsigned long long)(t_after_gd - t_gd), (unsigned)topo, (int)(iptr != NULL),
            icount, count, inst, (unsigned)itype_gl, (int)base_vertex, (int)st.prim_restart, st.nattrib, st.nstream, vmin, vmax,
            (unsigned)(uintptr_t)iptr, dd_buf);
    g_perf_t_draw += t_after_gd - t_perf;
    if (gpl_enabled()) gpl_draw_done(t_after_gd - t_gd, gpl_ground, diag_pid, (uint32_t)pr->code[1]);
    if (gles_prof()) {
        uint64_t dt_gd = t_after_gd - t_gd;
        uint32_t vc = use_index ? icount : count;
        int b = 0;
        while (b < PROF_NB - 1 && vc > prof_thr[b]) b++;
        g_prof_gd_ns[b] += dt_gd;
        g_prof_tot_ns[b] += t_after_gd - t_entry;
        g_prof_cnt[b]++;
        if (diag_pid > 0 && diag_pid < 256) {
            g_prof_prog_ns[diag_pid] += dt_gd; g_prof_prog_cnt[diag_pid]++;
            g_prof_prog_h[diag_pid][usb(dt_gd)]++;
            g_prof_prog_vc[diag_pid] += vc;
            if (vc > g_prof_prog_vmax[diag_pid]) g_prof_prog_vmax[diag_pid] = vc;
            if (st.rt.color[0]) { g_prof_prog_rt[diag_pid] = (uint32_t)st.rt.color[0]->addr; g_prof_prog_fmt[diag_pid] = st.rt.color[0]->format; }
            else if (st.rt.depth) { g_prof_prog_rt[diag_pid] = (uint32_t)st.rt.depth->addr; g_prof_prog_fmt[diag_pid] = 0xD0000000u | st.rt.depth->format; }
            g_prof_prog_ntex[diag_pid] = (uint8_t)(pr->fi->ntex + pr->vi->ntex);
            if (diag_pid != g_prof_last_pid) g_prof_prog_sw[diag_pid]++;
            g_prof_all_ns += dt_gd; g_prof_all_cnt++;
        }
        g_prof_last_pid = diag_pid;
        {   // (exp2: hazard classification: same-frame RAW vs prev-frame vs stale/never + per-RT producer/consumer table + timeline trace)
            int hz = 0; TexBackend *sampb = NULL; uint32_t saddr = 0;
            for (int i = 0; i < pr->fi->ntex && i < 32; i++) {
                NvnSamplerDesc *sd2 = NULL;
                NvnTexture *t2 = shader_texture(1, &pr->fi->tex[i], &sd2);
                if (t2 && tex_backend(t2)->gpu_owned) { hz = 1; sampb = tex_backend(t2); saddr = (uint32_t)t2->addr; break; }
            }
            int pass_first = (g_pass_seq != g_hz_last_pass);
            g_hz_ns[hz ? 1 : 0] += dt_gd; g_hz_cnt[hz ? 1 : 0]++;
            if (pass_first) { g_hz_ns[2] += dt_gd; g_hz_cnt[2]++; }
            if (hz && sampb) {
                int cl = (sampb->last_wf_frame == (int)g_frame_id) ? 3 : (sampb->last_wf_frame == (int)g_frame_id - 1) ? 4 : 5;
                g_hz_ns[cl] += dt_gd; g_hz_cnt[cl]++;
                if (cl == 3) {
                    if (gpl_enabled()) {
                        gpl_note_raw(saddr, dt_gd);
                        uint32_t cons = st.rt.color[0] ? (uint32_t)st.rt.color[0]->addr : (st.rt.depth ? (uint32_t)st.rt.depth->addr : 0);
                        int ei = -1;
                        for (int e = 0; e < g_gpl_edge_n; e++) if (g_gpl_edge[e].prod == saddr && g_gpl_edge[e].cons == cons) { ei = e; break; }
                        if (ei < 0 && g_gpl_edge_n < GPL_EDGE_N) { ei = g_gpl_edge_n++; g_gpl_edge[ei].prod = saddr; g_gpl_edge[ei].cons = cons; g_gpl_edge[ei].cnt = 0; g_gpl_edge[ei].ns = 0; }
                        if (ei >= 0) { g_gpl_edge[ei].cnt++; g_gpl_edge[ei].ns += dt_gd; }
                    }
                    if (pass_first) { g_hz_ns[6] += dt_gd; g_hz_cnt[6]++; g_hz_ns[7] += dt_gd; g_hz_cnt[7]++; }
                    int ri = hzrt_idx(saddr, sampb->width, sampb->height, 0);
                    if (ri >= 0) {
                        g_hzrt[ri].raw_cnt++; g_hzrt[ri].raw_ns += dt_gd;
                        if (pass_first) {
                            g_hzrt[ri].fc_cnt++; g_hzrt[ri].fc_ns += dt_gd;
                            if (sampb->last_wr_end_ns && t_gd > sampb->last_wr_end_ns) { g_hzrt[ri].gap_ns += t_gd - sampb->last_wr_end_ns; g_hzrt[ri].gap_n++; }
                        }
                    }
                    if (tr_armed()) {
                        int seen = 0;
                        for (int e = 0; e < tr_edge_n; e++) if (tr_edge_a[e] == saddr) seen = 1;
                        if (!seen && tr_edge_n < 16) {
                            tr_edge_a[tr_edge_n++] = saddr;
                            LOG("[gles] trace edge: f%llu producer_rt=%08x -> consumer_rt=%08x draw#%d gap=%.2fms cons_dt=%.2fms\n",
                                (unsigned long long)g_frame_id, saddr, st.rt.color[0] ? (uint32_t)st.rt.color[0]->addr : (st.rt.depth ? (uint32_t)st.rt.depth->addr : 0),
                                tr_n + 1, sampb->last_wr_end_ns && t_gd > sampb->last_wr_end_ns ? (double)(t_gd - sampb->last_wr_end_ns) / 1e6 : -1.0, dt_gd / 1e6);
                        }
                    }
                }
            }
            g_hz_last_fbo = cur_fbo; g_hz_last_pass = g_pass_seq;
            for (int i = 0; i < st.rt.ncolor && i < 8; i++) if (st.rt.color[i] && tex_backend(st.rt.color[i])->tex) {
                NvnTexture *tw = st.rt.color[i]; TexBackend *bw = tex_backend(tw);
                bw->last_wf_frame = (int)g_frame_id; bw->last_wr_end_ns = t_after_gd;
                int ri = hzrt_idx((uint32_t)tw->addr, bw->width, bw->height, tw->format);
                if (ri >= 0) { g_hzrt[ri].wr_cnt++; g_hzrt[ri].wr_ns += dt_gd; }
            }
            if (st.rt.depth && tex_backend(st.rt.depth)->tex) {
                NvnTexture *tw = st.rt.depth; TexBackend *bw = tex_backend(tw);
                bw->last_wf_frame = (int)g_frame_id; bw->last_wr_end_ns = t_after_gd;
                int ri = hzrt_idx((uint32_t)tw->addr, bw->width, bw->height, 0xD0000000u | tw->format);
                if (ri >= 0) { g_hzrt[ri].wr_cnt++; g_hzrt[ri].wr_ns += dt_gd; }
            }
            if (tr_armed()) {
                if (!tr_have_pass || g_pass_seq != tr_pass_seq) {
                    tr_flush();
                    tr_have_pass = 1; tr_fbo = cur_fbo; tr_pass_seq = g_pass_seq; tr_n = 0; tr_first_ns = 0; tr_sum_ns = 0; tr_max_ns = 0; tr_vsum = 0;
                    tr_addr = st.rt.color[0] ? (uint32_t)st.rt.color[0]->addr : (st.rt.depth ? (uint32_t)st.rt.depth->addr : 0);
                    tr_w = st.rt.color[0] ? st.rt.color[0]->width : (st.rt.depth ? st.rt.depth->width : 0);
                    tr_h = st.rt.color[0] ? st.rt.color[0]->height : (st.rt.depth ? st.rt.depth->height : 0);
                    if (!tr_t0_ns) tr_t0_ns = t_gd;
                    tr_t_start = t_gd;
                    tr_first_ns = dt_gd;
                }
                tr_n++; tr_sum_ns += dt_gd; if (dt_gd > tr_max_ns) tr_max_ns = dt_gd; tr_vsum += vc; tr_t_end = t_after_gd;
            }
        }
        if (dt_gd > 600000 && g_frame_id >= 2500) {  // (slow glDraw in steady state: what is it?)
            static int cnt;
            if (cnt < 80) { cnt++;
                LOG("[gles] slowdraw: f%llu pid %d dt %.2fms indexed %d mode %x n %u itype %x inst %u bv %d attrs %u streams %u rt %ux%u fmt %x prog %llx\n",
                    (unsigned long long)g_frame_id, diag_pid, dt_gd / 1e6, (int)use_index, mode, vc, (unsigned)itype_gl, inst, base_vertex, st.nattrib, st.nstream,
                    st.rt.color[0] ? st.rt.color[0]->width : 0, st.rt.color[0] ? st.rt.color[0]->height : 0,
                    st.rt.color[0] ? st.rt.color[0]->format : 0, (unsigned long long)st.program);
            }
        }
        { g_prof_hist[usb(dt_gd)]++; }
    }
    {  // (one-shot uniform dump for ground-shader rewrite / any MHGU_GFX_HASH program)
        const char *gxh = getenv("MHGU_GFX_HASH");
        uint64_t gfh = gxh ? strtoull(gxh, NULL, 16) : 0x7aaf1500ull;
        static uint64_t gfd_done[8]; static int gfd_n;
        int gfd_seen = 0;
        for (int gi = 0; gi < gfd_n; gi++) if (gfd_done[gi] == pr->code[1]) { gfd_seen = 1; break; }
        if (getenv("MHGU_GFX_DUMP") && pr->code[1] == gfh && !gfd_seen && g_frame_id > 800 && gfd_n < 8) {
            gfd_done[gfd_n++] = pr->code[1];
            LOG("[gles] gfxdump f%llu pid %d fs %llx alpha_ref %.4f\n", (unsigned long long)g_frame_id, diag_pid, (unsigned long long)pr->code[1], (double)st.alpha_ref);
            for (int k = 3; k <= 12; k++) {
                if (!(pr->fi->cbuf_mask & (1u << k))) continue;
                Range rb = st.ubuf[1][k - 3];
                if (!rb.addr || !GUEST_OK(rb.addr, 32)) continue;
                const float *fv = (const float *)G2H((uint32_t)rb.addr);
                int nf = (int)(rb.size / 4); if (nf > 128) nf = 128;
                if (!GUEST_OK(rb.addr, (uint64_t)nf * 4)) continue;
                for (int q = 0; q < nf; q += 4)
                    LOG("[gles] gfxdump fcb%d[%d]: %.4f %.4f %.4f %.4f\n", k, q / 4, fv[q], fv[q+1], fv[q+2], fv[q+3]);
            }
        }
    }
    stat_draws++;
    if (g_gq_cur >= 0) g_gq[g_gq_cur].draws++;
    GLenum diag_draw_err = gles_diag() ? glGetError() : 0;
    if (getenv("MHGU_DBGFS") && pr->code[1] == strtoull(getenv("MHGU_DBGFS"), NULL, 16)) {
        // (dbgfs: read the draw's own target back right after the draw - did the pixels land anywhere?)
        static int dd_n;
        if (dd_n++ < 6) {
            unsigned char c[4] = {0};
            static unsigned char buf[320 * 200 * 4];
            glBindFramebuffer(GL_READ_FRAMEBUFFER, cur_fbo);
            while (glGetError()) {}
            glReadPixels(pass_w / 2, pass_h / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, c);
            GLenum er1 = glGetError();
            int rw = pass_w < 320 ? pass_w : 320, rh = pass_h < 200 ? pass_h : 200;
            memset(buf, 0, sizeof buf);
            glReadPixels(0, 0, rw, rh, GL_RGBA, GL_UNSIGNED_BYTE, buf);
            GLenum er2 = glGetError();
            int mgn = 0;
            for (int q = 0; q < rw * rh; q++)
                if (buf[q * 4] > 200 && buf[q * 4 + 1] < 60 && buf[q * 4 + 2] > 200) mgn++;
            glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
            LOG("[gles] dbgfs post: pid %d count %u center %02x%02x%02x%02x err %x/%x magenta %d/%d fbo %u pass %dx%d cur_prog_ext %x\n", diag_pid,
                count, c[0], c[1], c[2], c[3], (unsigned)er1, (unsigned)er2, mgn, rw * rh, cur_fbo, pass_w, pass_h,
                (unsigned)glGetError());
        }
    }
    if (gles_diag() && diag_pid > 40 && st.rt.depth) {  // (diagnostic: first 3D-scene draws in detail)
        static uint8_t dumped3d[200];
        static int n3d;
        if (diag_pid < 200 && !dumped3d[diag_pid] && n3d < 48) {
            dumped3d[diag_pid] = 1;
            n3d++;
            LOG("[gles] 3d#%d: pid %d rt %llx depth %llx topo %x count %u icount %u idx %d inst %u basev %d itype %x nattr %d nstream %d err %x\n", n3d, diag_pid,
                (unsigned long long)(st.rt.color[0] ? st.rt.color[0]->addr : 0), (unsigned long long)st.rt.depth->addr,
                (unsigned)topo, count, icount, (int)use_index, inst, base_vertex, (unsigned)itype_gl, st.nattrib, st.nstream, diag_draw_err);
            LOG("[gles]   vp %g,%g,%g,%g sc %d,%d,%d,%d dr %g,%g dtest %u dmask %u dfunc %u blend %x bf %u,%u,%u,%u/%u,%u cmask %x cstate %x poly %u,%u alpha %g\n",
                st.viewport[0][0], st.viewport[0][1], st.viewport[0][2], st.viewport[0][3],
                st.scissor[0][0], st.scissor[0][1], st.scissor[0][2], st.scissor[0][3],
                st.depth_range[0][0], st.depth_range[0][1], st.ds[0], st.ds[1], st.ds[2],
                st.color_state[0], st.blend[0][1], st.blend[0][2], st.blend[0][3], st.blend[0][4], st.blend[0][5], st.blend[0][6],
                st.channel_mask & 0xF, st.color_state[0], st.poly[0], st.poly[1], st.alpha_ref);
            for (int i = 0; i < st.nattrib && i < 8; i++) {
                if (!(pr->vi->attr_mask & (1u << i))) continue;
                uint32_t a = st.attrib[i];
                uint32_t fm = a & 0xFF, stream = (a >> 8) & 0x1F, off = a >> 13;
                uint32_t stride = stream < st.nstream ? st.stream[stream][0] : 0;
                uint32_t div = stream < st.nstream ? st.stream[stream][1] : 0;
                Range v = st.vbuf[stream];
                LOG("[gles]   attr[%d] fmt %02x st %u off %u stride %u div %u vbuf %llx+%llx attrmask %x\n", i, fm, stream, off, stride, div,
                    (unsigned long long)v.addr, (unsigned long long)v.size, pr->vi->attr_mask);
            }
            for (int s = 0; s < st.nstream && s < 4; s++) {
                Range v = st.vbuf[s];
                if (v.addr && GUEST_OK(v.addr, 64)) {
                    const float *fv = (const float *)G2H((uint32_t)v.addr);
                    LOG("[gles]   vbuf[%d]: %.3f %.3f %.3f %.3f | %.3f %.3f %.3f %.3f | %.3f %.3f %.3f %.3f\n", s,
                        fv[0], fv[1], fv[2], fv[3], fv[4], fv[5], fv[6], fv[7], fv[8], fv[9], fv[10], fv[11]);
                }
            }
            for (int k = 3; k < 18; k++) {
                if (!(pr->vi->cbuf_mask & (1u << k))) continue;
                Range rb = st.ubuf[0][k - 3];
                if (rb.addr && GUEST_OK(rb.addr, 32)) {
                    const float *fv = (const float *)G2H((uint32_t)rb.addr);
                    int nf = (int)(rb.size / 4);
                    if (nf > 20) nf = 20;
                    if (!GUEST_OK(rb.addr, (uint64_t)nf * 4)) nf = 12;
                    char lb[256];
                    int lp = snprintf(lb, sizeof lb, "[gles]   vcb%d @%llx sz %llu:", k, (unsigned long long)rb.addr, (unsigned long long)rb.size);
                    for (int q = 0; q < nf && lp < 220; q++) lp += snprintf(lb + lp, sizeof lb - (size_t)lp, "%s%.3f", (q % 4) ? " " : " | ", fv[q]);
                    LOG("%s\n", lb);
                } else LOG("[gles]   vcb%d empty addr %llx sz %llu\n", k, (unsigned long long)rb.addr, (unsigned long long)rb.size);
            }
            for (int k = 3; k < 18; k++) {  // (fragment-side constant buffers: are they populated?)
                if (!(pr->fi->cbuf_mask & (1u << k))) continue;
                Range rb = st.ubuf[1][k - 3];
                if (rb.addr && GUEST_OK(rb.addr, 32)) {
                    const float *fv = (const float *)G2H((uint32_t)rb.addr);
                    int nf = (int)(rb.size / 4);
                    if (nf > 16) nf = 16;
                    if (!GUEST_OK(rb.addr, (uint64_t)nf * 4)) nf = 8;
                    char lb[256];
                    int lp = snprintf(lb, sizeof lb, "[gles]   fcb%d @%llx sz %llu:", k, (unsigned long long)rb.addr, (unsigned long long)rb.size);
                    for (int q = 0; q < nf && lp < 220; q++) lp += snprintf(lb + lp, sizeof lb - (size_t)lp, "%s%.4f", (q % 4) ? " " : " | ", fv[q]);
                    LOG("%s\n", lb);
                    if (k == 5 && GUEST_OK(rb.addr, 384)) {
                        LOG("[gles]   fcb5[16..19]: %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f\n",
                            fv[64], fv[65], fv[66], fv[67], fv[68], fv[69], fv[70], fv[71], fv[72], fv[73], fv[74], fv[75], fv[76], fv[77], fv[78], fv[79]);
                        LOG("[gles]   fcb5[20..23]: %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f\n",
                            fv[80], fv[81], fv[82], fv[83], fv[84], fv[85], fv[86], fv[87], fv[88], fv[89], fv[90], fv[91], fv[92], fv[93], fv[94], fv[95]);
                    }
                } else LOG("[gles]   fcb%d empty addr %llx sz %llu\n", k, (unsigned long long)rb.addr, (unsigned long long)rb.size);
            }
            if (use_index) {  // (diagnostic: first indices and the vertices they pick - is the geometry sane?)
                uint32_t it_i = (uint32_t)r->x[1];
                uint64_t ia_i = r->x[3];
                uint32_t isz = it_i == 0 ? 1 : it_i == 1 ? 2 : 4;
                uint32_t n = r->x[2] < 12 ? (uint32_t)r->x[2] : 12;
                if (ia_i && GUEST_OK(ia_i, (uint64_t)n * isz)) {
                    const unsigned char *ip0 = G2H((uint32_t)ia_i);
                    uint32_t idxs[12] = {0};
                    for (uint32_t q = 0; q < n; q++)
                        idxs[q] = it_i == 0 ? ip0[q] : it_i == 1 ? ((const uint16_t *)ip0)[q] : ((const uint32_t *)ip0)[q];
                    LOG("[gles]   idx[0..%u]: %u %u %u %u %u %u %u %u %u %u %u %u\n", n,
                        idxs[0], idxs[1], idxs[2], idxs[3], idxs[4], idxs[5], idxs[6], idxs[7], idxs[8], idxs[9], idxs[10], idxs[11]);
                    uint32_t a0v = st.attrib[0];
                    uint32_t s0 = (a0v >> 8) & 0x1F, o0 = a0v >> 13;
                    uint32_t str0 = s0 < st.nstream ? st.stream[s0][0] : 0;
                    Range v0 = st.vbuf[s0];
                    if (v0.addr && str0) {
                        for (uint32_t q = 0; q < 3 && q < n; q++) {
                            uint64_t va = (uint64_t)v0.addr + o0 + (uint64_t)idxs[q] * str0;
                            if (GUEST_OK(va, 12)) {
                                const float *p = (const float *)G2H((uint32_t)va);
                                LOG("[gles]   idx[%u]=%u pos %.3f %.3f %.3f\n", q, idxs[q], p[0], p[1], p[2]);
                            }
                        }
                        LOG("[gles]   vbuf0 %llx+%llx off0 %u stride0 %u\n", (unsigned long long)v0.addr, (unsigned long long)v0.size, o0, str0);
                    }
                }
            }
        }
    }
    if (gles_diag2()) {  // (diagnostic: per-draw trace - which draw leaves content in which RT?)
        static int tr_n, tr_frame;
        static uint64_t tr_last_frame, tr_movie_frame;
        if (g_frame_id != tr_last_frame) { tr_last_frame = g_frame_id; tr_frame++; }
        if (!tr_movie_frame && diag_pid >= 11) tr_movie_frame = g_frame_id;
        int want = tr_frame <= 3 ||
                   (tr_movie_frame && g_frame_id >= tr_movie_frame && g_frame_id <= tr_movie_frame + 2) ||
                   (g_frame_id && (g_frame_id % 600) == 0);
        if (want && tr_n++ < 160) {
            unsigned px = 0;
            unsigned char c[4] = {0};
            glBindFramebuffer(GL_READ_FRAMEBUFFER, cur_fbo);
            while (glGetError()) {}
            glReadPixels((GLint)(pass_w / 2), (GLint)(pass_h / 2), 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, c);
            GLenum er = glGetError();
            glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
            if (!er) px = (unsigned)c[0] | (unsigned)c[1] << 8 | (unsigned)c[2] << 16 | (unsigned)c[3] << 24;
            uint64_t tex0 = 0;
            if (pr->fi->ntex) {
                NvnSamplerDesc *tsd = NULL;
                NvnTexture *t0 = shader_texture(1, &pr->fi->tex[0], &tsd);
                if (t0) tex0 = t0->addr;
            }
            LOG("[gles] tr f%llu prog %d rt %llx %ux%u fmt %x depth %llx ntex %d tex0 %llx blend %x cmask %x ds %x/%x/%x/%x cull %x->%x topo %x cnt %u idx %d -> px %08x err %x\n",
                (unsigned long long)g_frame_id, diag_pid,
                (unsigned long long)(st.rt.color[0] ? st.rt.color[0]->addr : 0), pass_w, pass_h,
                st.rt.color[0] ? st.rt.color[0]->format : 0, (unsigned long long)(st.rt.depth ? st.rt.depth->addr : 0),
                pr->fi->ntex, (unsigned long long)tex0, (unsigned)st.color_state[0], (unsigned)((st.channel_mask >> 0) & 0xF),
                st.ds[0], st.ds[1], st.ds[2], st.ds[3], (unsigned)st.poly[0], (unsigned)st.poly[1], (unsigned)topo,
                (unsigned)count, (int)use_index, px, er);
            LOG("[gles]   drawerr %x\n", diag_draw_err);
        }
    }
    {  // (diagnostic: sample the FS texture's guest memory once in a while)
        static uint64_t pn;
        if (gles_diag() && pr->fi->ntex && (++pn & 0x3FFF) == 0) {
            NvnSamplerDesc *sd = NULL;
            NvnTexture *ft = shader_texture(1, &pr->fi->tex[0], &sd);
            if (ft && ft->addr && GUEST_OK(ft->addr, 16)) {
                const uint32_t *q = (const uint32_t *)G2H((uint32_t)ft->addr);
                LOG("[gles] probe: fs tex0 %ux%u fmt %x @%llx: %08x %08x %08x %08x\n",
                    ft->width, ft->height, ft->format, (unsigned long long)ft->addr,
                    (unsigned)q[0], (unsigned)q[1], (unsigned)q[2], (unsigned)q[3]);
            } else {
                LOG("[gles] probe: fs tex0 none (ntex %d)\n", pr->fi->ntex);
            }
        }
    }
}

// ================================================================== clears / copies
static void clear_region(int index, uint32_t mask, const float *color, bool depth, float dval, bool stencil, uint32_t sval, uint32_t smask, bool whole) {
    begin_pass();
    int sx, sy, sw, sh;
    if (whole) {  // (NVN clears clear the whole attachment: the game issues them with whatever scissor an earlier pass left behind - a 16x16 shadow-tile rect was leaving the depth buffer un-cleared and every LEQUAL test failing)
        sx = 0; sy = 0; sw = (int)pass_w; sh = (int)pass_h;
    } else {
        sx = st.scissor[0][0]; sy = st.scissor[0][1]; sw = st.scissor[0][2]; sh = st.scissor[0][3];
    }
    if (sw > (int)pass_w) sw = (int)pass_w;
    if (sh > (int)pass_h) sh = (int)pass_h;
    if (sx + sw > (int)pass_w) sw = (int)pass_w - sx;
    if (sy + sh > (int)pass_h) sh = (int)pass_h - sy;
    if (sx < 0) { sw += sx; sx = 0; }
    if (sy < 0) { sh += sy; sy = 0; }
    if (sw <= 0 || sh <= 0) return;
    glDisable(GL_SCISSOR_TEST);
    glEnable(GL_SCISSOR_TEST);
    glScissor(sx, sy, sw, sh);  // (GL rows == the guest's Y rows: flip_y = 1 in the shaders)
    uint32_t bits = 0;
    if (index >= 0 && st.rt.ncolor > index && st.rt.color[index]) {
        uint32_t wm = mask & 0xF;
        glColorMaski((GLuint)index, wm & 1, (wm >> 1) & 1, (wm >> 2) & 1, (wm >> 3) & 1);
        glClearColor(color[0], color[1], color[2], color[3]);
        bits |= GL_COLOR_BUFFER_BIT;
    }
    if (depth && st.rt.depth) {
        bool has_depth = st.rt.depth->format != 0x31;
        if (has_depth) {
            glClearDepthf(dval);
            glDepthMask(GL_TRUE);
            bits |= GL_DEPTH_BUFFER_BIT;
        }
    }
    if (stencil && st.rt.depth && renderer_format_has_stencil(st.rt.depth->format)) {
        glClearStencil((GLint)(sval & 0xFF));
        glStencilMaskSeparate(GL_FRONT_AND_BACK, smask & 0xFF);
        bits |= GL_STENCIL_BUFFER_BIT;
    }
    if (bits) glClear(bits);
    {  // (diagnostic: distinct clear colours per RT address)
        static struct { uint32_t addr, sig; } seen[128];
        static int nsn;
        uint32_t a = (index >= 0 && st.rt.ncolor > index && st.rt.color[index]) ? (uint32_t)st.rt.color[index]->addr
                     : (st.rt.depth ? (uint32_t)st.rt.depth->addr : 0);
        uint32_t sig = bits * 2654435761u;
        if (color) sig ^= (uint32_t)(color[0] * 255.f) & 0xFF | ((uint32_t)(color[1] * 255.f) & 0xFF) << 8 |
                          ((uint32_t)(color[2] * 255.f) & 0xFF) << 16 | ((uint32_t)(color[3] * 255.f) & 0xFF) << 24;
        int found = 0;
        for (int i = 0; i < nsn; i++) if (seen[i].addr == a && seen[i].sig == sig) { found = 1; break; }
        if (!found && nsn < 128) {
            seen[nsn].addr = a; seen[nsn].sig = sig; nsn++;
            LOG("[gles] clear2 rt %x idx %d bits %x color %s%.3f %.3f %.3f %.3f mask %x depth %.2f at %dx%d\n", a, index, bits,
                color ? "" : "none ", color ? color[0] : 0, color ? color[1] : 0, color ? color[2] : 0, color ? color[3] : 0, mask, dval, sw, sh);
        }
    }
    {  // (diagnostic: are the village's depth / colour clears issued every frame?)
        static int ncl2;
        if (gles_diag() && ncl2 < 24 && st.rt.depth && (uint32_t)st.rt.depth->addr == 0x36700200u) {
            ncl2++;
            LOG("[gles] clr20 f%u depth %d color %d mask %x idx %d dval %.2f rect %dx%d whole %d\n", g_frame_id, depth, color != NULL, mask, index, dval, sw, sh, whole);
        }
    }
    {  // (diagnostic: what does the game clear to?)
        static int n;
        if (n++ < 4) LOG("[gles] clear: color %.2f %.2f %.2f %.2f depth %.2f stencil %x bits %x at %ux%u\n",
                         color ? color[0] : -1, color ? color[1] : -1, color ? color[2] : -1, color ? color[3] : -1,
                         dval, sval, bits, pass_w, pass_h);
    }
    {  // (diagnostic: was a stale scissor clipping the whole-attachment clear?)
        static int ncl;
        if (whole && gles_diag() && ncl < 30 &&
            (st.scissor[0][0] || st.scissor[0][1] || st.scissor[0][2] != (int)pass_w || st.scissor[0][3] != (int)pass_h)) {
            ncl++;
            LOG("[gles] clear clipped by stale scissor: depth %d color %d stencil %d (idx %d) stale sc %d,%d %dx%d pass %ux%u frame %u\n",
                depth, color != NULL, stencil, index, st.scissor[0][0], st.scissor[0][1], st.scissor[0][2], st.scissor[0][3], pass_w, pass_h, g_frame_id);
        }
    }
    // (the next draw restores the masks / scissor it needs)
    sc_invalidate_raster();
}

// copy_texture / downsample: blit (aspect 1: glBlitFramebuffer scales and resolves colour)
static void copy_texture(const TexRef *a, const TexRef *b, uint64_t flags) {
    NvnTexture *ts = (NvnTexture *)(uintptr_t)a->tex, *td = (NvnTexture *)(uintptr_t)b->tex;
    if (!ts || !td) return;
    TexBackend *bs = tex_backend(ts), *bd = tex_backend(td);
    if (!bs->tex) tex_create(ts, bs);
    if (!bd->tex) tex_create(td, bd);
    renderer_mark_gpu_owned(ts);
    renderer_mark_gpu_owned(td);
    // (rendering to the source or sampling the target ends the pass first)
    end_pass();
    // (GLES keeps READ and DRAW framebuffers apart: the source goes on a READ fbo, the target on a DRAW one)
    GLuint rfbo = 0, dfbo = 0;
    glGenFramebuffers(1, &rfbo);
    glGenFramebuffers(1, &dfbo);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, rfbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, dfbo);
    int32_t srg[6], drg[6];
    memcpy(srg, a->region, sizeof srg);
    memcpy(drg, b->region, sizeof drg);
    uint32_t sw = srg[3] ? (uint32_t)srg[3] : ts->width, sh = srg[4] ? (uint32_t)srg[4] : ts->height;
    uint32_t dw = drg[3] ? (uint32_t)drg[3] : td->width, dh = drg[4] ? (uint32_t)drg[4] : td->height;
    static int cp_n;  // (diagnostic: copies are rare enough to log the first few)
    int logit = cp_n++ < 12;
    if (renderer_format_is_depth(ts->format)) {
        fbo_attach(GL_READ_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, bs, NULL, 0);
        fbo_attach(GL_DRAW_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, bd, &b->view, b->has_view);
        if (logit) LOG("[gles] copy depth %ux%u fmt %x @%llx -> %ux%u fmt %x @%llx (%d,%d %ux%u -> %d,%d %ux%u)\n",
                       ts->width, ts->height, ts->format, (unsigned long long)ts->addr, td->width, td->height, td->format,
                       (unsigned long long)td->addr, srg[0], srg[1], sw, sh, drg[0], drg[1], dw, dh);
        glBlitFramebuffer(srg[0], srg[1], (GLint)(srg[0] + sw), (GLint)(srg[1] + sh),
                          drg[0], drg[1], (GLint)(drg[0] + dw), (GLint)(drg[1] + dh), GL_DEPTH_BUFFER_BIT, GL_NEAREST);
    } else {
        fbo_attach(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, bs, &a->view, a->has_view);
        fbo_attach(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, bd, &b->view, b->has_view);
        if (logit) LOG("[gles] copy %ux%u fmt %x @%llx -> %ux%u fmt %x @%llx (%d,%d %ux%u -> %d,%d %ux%u) lin %d\n",
                       ts->width, ts->height, ts->format, (unsigned long long)ts->addr, td->width, td->height, td->format,
                       (unsigned long long)td->addr, srg[0], srg[1], sw, sh, drg[0], drg[1], dw, dh, (int)(flags ? 1 : 0));
        glBlitFramebuffer(srg[0], srg[1], (GLint)(srg[0] + sw), (GLint)(srg[1] + sh),
                          drg[0], drg[1], (GLint)(drg[0] + dw), (GLint)(drg[1] + dh),
                          GL_COLOR_BUFFER_BIT, flags ? GL_LINEAR : GL_NEAREST);
    }
    if (logit) {
        GLenum e = glGetError();
        LOG("[gles]   copy err %x rfbo %x dfbo %x\n", e,
            glCheckFramebufferStatus(GL_READ_FRAMEBUFFER), glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER));
    }
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &rfbo);
    glDeleteFramebuffers(1, &dfbo);
}

static void copy_buffer_to_texture(uint64_t src, const TexRef *ref) {
    NvnTexture *t = (NvnTexture *)(uintptr_t)ref->tex;
    if (!t || !t->addr) return;
    TexBackend *b = tex_backend(t);
    if (!b->tex) tex_create(t, b);
    renderer_mark_gpu_owned(t);
    const uint8_t *mem = (const uint8_t *)G2H((uint32_t)src);
    if (!mem) return;
    const FormatInfo *fi = t->layout.fmt;
    if (!fi) return;
    bool linear = (t->flags & 0x10) != 0;
    int32_t *rg = (int32_t *)ref->region;
    uint32_t layer = rg && rg[2] > 0 ? (uint32_t)rg[2] : 0;
    // (level 0 upload of the region's rows: the game copies whole levels or row ranges)
    uint32_t lv = rg && rg[5] > 0 ? (uint32_t)rg[5] : 0;
    if (lv >= b->levels) lv = 0;
    LevelLayout l = tegra_level(&t->layout, lv);
    uint32_t y0 = rg && rg[1] > 0 ? (uint32_t)rg[1] / fi->bh : 0;
    uint32_t h = rg && rg[4] > 0 ? ((uint32_t)rg[4] + fi->bh - 1) / fi->bh : l.hb;
    if (y0 + h > l.hb) h = l.hb - y0;
    uint64_t off = (uint64_t)y0 * (linear ? t->stride : 0);
    if (!linear) off = 0;  // (block-linear partial copies: the region covers whole blocks; upload from the level start)
    tex_upload_level(b, t, layer, lv, mem + off, linear);
    b->uploaded = true;
    b->dynamic = true;
    {  // (diagnostic: did the upload land? read a pixel back)
        static int n;
        if (n++ < 3) {
            GLuint fb = 0;
            glGenFramebuffers(1, &fb);
            glBindFramebuffer(GL_FRAMEBUFFER, fb);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, b->target == GL_TEXTURE_2D ? GL_TEXTURE_2D : GL_TEXTURE_2D, b->tex, 0);
            while (glGetError()) {}
            unsigned char px[8] = {0};
            glReadPixels((GLint)(b->width / 2), (GLint)(b->height / 2), 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
            GLenum e = glGetError();
            LOG("[gles] cbt: tex %ux%u fmt %x linear %d lv %u y0 %u h %u -> px %02x%02x%02x%02x err %x\n",
                b->width, b->height, t->format, linear, lv, y0, h, px[0], px[1], px[2], px[3], e);
            glDeleteFramebuffers(1, &fb);
            while (glGetError()) {}
        }
    }
}

static void copy_texture_to_buffer(const TexRef *src, uint64_t dst) {
    NvnTexture *t = (NvnTexture *)(uintptr_t)src->tex;
    if (!t) return;
    TexBackend *b = tex_backend(t);
    if (!b->tex) tex_create(t, b);
    if (b->depth_fmt) return;  // (depth readbacks: not used by the game outside debug)
    end_pass();
    GLuint fbo = 0;
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo);
    pass_fbo_attach(GL_COLOR_ATTACHMENT0, b, &src->view, src->has_view);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);  // (glReadPixels reads the READ framebuffer)
    if (glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) { glBindFramebuffer(GL_READ_FRAMEBUFFER, 0); glDeleteFramebuffers(1, &fbo); return; }
    int32_t *rg = (int32_t *)src->region;
    uint32_t x = rg && rg[0] > 0 ? (uint32_t)rg[0] : 0, y = rg && rg[1] > 0 ? (uint32_t)rg[1] : 0;
    uint32_t w = rg && rg[3] > 0 ? (uint32_t)rg[3] : b->width, h = rg && rg[4] > 0 ? (uint32_t)rg[4] : b->height;
    if (x + w > b->width) w = b->width - x;
    if (y + h > b->height) h = b->height - y;
    GlFmt g = fmt_gl(t->format);
    GLenum dformat = g.format == GL_BGRA ? GL_RGBA : g.format;
    const FormatInfo *fi = t->layout.fmt;
    uint32_t bpb = fi ? fi->bpb : 4;
    void *out = malloc((uint64_t)w * h * bpb);
    while (glGetError()) {}
    glReadPixels((GLint)x, (GLint)y, (GLsizei)w, (GLsizei)h, dformat, g.type, out);
    { static int n2; if (n2++ < 5) LOG("[gles] ctb: tex %ux%u fmt %x (%u,%u %ux%u) -> guest %llx err %x first %02x%02x%02x%02x\n",
        b->width, b->height, t->format, x, y, w, h, (unsigned long long)dst, glGetError(),
        ((uint8_t *)out)[0], ((uint8_t *)out)[1], ((uint8_t *)out)[2], ((uint8_t *)out)[3]); }
    memcpy(G2H((uint32_t)dst), out, (uint64_t)w * h * bpb);
    free(out);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    (void)dformat;
}

// ================================================================== present
static GLuint present_prog, present_vao_dummy;
static GLint present_loc_tex = -1, present_loc_flip = -1;
static void present_init(void) {
    char hdr[32];
    snprintf(hdr, sizeof hdr, "#version %d es\n", g_shader_ver);
    char vs_buf[640], fs_buf[640];
    snprintf(vs_buf, sizeof vs_buf,
        "%s" "precision highp float;\n"
        "const vec2 p[4] = vec2[4](vec2(-1, -1), vec2(1, -1), vec2(-1, 1), vec2(1, 1));\n"
        "out vec2 uv; void main() { vec2 q = p[gl_VertexID]; uv = q * 0.5 + 0.5; gl_Position = vec4(q, 0, 1); }\n", hdr);
    snprintf(fs_buf, sizeof fs_buf,
        "%s" "precision highp float; precision highp sampler2D;\n"
        "in vec2 uv; uniform sampler2D tex; uniform float flip; out vec4 c;\n"
        "void main() { c = texture(tex, vec2(uv.x, mix(uv.y, 1.0 - uv.y, flip))); }\n", hdr);
    const char *vs = vs_buf, *fs = fs_buf;
    GLuint v = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(v, 1, &vs, NULL);
    glCompileShader(v);
    GLuint f = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(f, 1, &fs, NULL);
    glCompileShader(f);
    present_prog = glCreateProgram();
    glAttachShader(present_prog, v);
    glAttachShader(present_prog, f);
    glLinkProgram(present_prog);
    glDeleteShader(v);
    glDeleteShader(f);
    GLint ok = 0;
    glGetProgramiv(present_prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[512];
        GLsizei n = 0;
        glGetProgramInfoLog(present_prog, sizeof log - 1, &n, log);
        log[n] = 0;
        LOG("[gles] present program failed:\n%.400s\n", log);
    }
    // (glUniform* applies to the program bound with glUseProgram: set the present uniforms at draw time in
    // backend_present - setting them here without glUseProgram went to whatever program was bound, so they
    // were never in effect)
    present_loc_tex = glGetUniformLocation(present_prog, "tex");
    present_loc_flip = glGetUniformLocation(present_prog, "flip");
    hud_init();
    sc_invalidate_all();
}

// ================================================================== FPS counter
// ([Performance] ShowFPS: the Vulkan path draws it with the ImGui overlay; the GLES path has no ImGui, so a tiny
// bitmap-font quad is drawn over the presented picture, top-left corner: "NN FPS  M.M ms".)
extern void glBlendFunc(GLenum, GLenum);
extern void glUniform2f(GLint, GLfloat, GLfloat);
extern void glUniform4f(GLint, GLfloat, GLfloat, GLfloat, GLfloat);
static GLuint hud_prog, hud_tex;
static GLint hud_loc_tex = -1, hud_loc_rect = -1, hud_loc_uvs = -1;
static char hud_text[40];
static int hud_dirty, hud_w;
static int hud_show = -1;
static void hud_init(void) {
    char hdr[32];
    snprintf(hdr, sizeof hdr, "#version %d es\n", g_shader_ver);
    char vs_buf[700], fs_buf[400];
    snprintf(vs_buf, sizeof vs_buf,
        "%s" "precision highp float;\n"
        "const vec2 p[4] = vec2[4](vec2(0, 0), vec2(1, 0), vec2(0, 1), vec2(1, 1));\n"
        "uniform vec4 rect; uniform vec2 uvs; out vec2 uv;\n"
        "void main() { vec2 q = p[gl_VertexID]; uv = vec2(q.x, 1.0 - q.y) * uvs;\n"
        "  gl_Position = vec4(mix(rect.x, rect.z, q.x), mix(rect.y, rect.w, q.y), 0.0, 1.0); }\n", hdr);
    snprintf(fs_buf, sizeof fs_buf,
        "%s" "precision highp float; precision highp sampler2D;\n"
        "in vec2 uv; uniform sampler2D tex; out vec4 c; void main() { c = texture(tex, uv); }\n", hdr);
    const char *vs = vs_buf, *fs = fs_buf;
    GLuint v = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(v, 1, &vs, NULL);
    glCompileShader(v);
    GLuint f = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(f, 1, &fs, NULL);
    glCompileShader(f);
    hud_prog = glCreateProgram();
    glAttachShader(hud_prog, v);
    glAttachShader(hud_prog, f);
    glLinkProgram(hud_prog);
    glDeleteShader(v);
    glDeleteShader(f);
    GLint ok = 0;
    glGetProgramiv(hud_prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[400];
        GLsizei n = 0;
        glGetProgramInfoLog(hud_prog, sizeof log - 1, &n, log);
        log[n] = 0;
        LOG("[gles] hud program failed:\n%.300s\n", log);
        hud_prog = 0;
        return;
    }
    hud_loc_tex = glGetUniformLocation(hud_prog, "tex");
    hud_loc_rect = glGetUniformLocation(hud_prog, "rect");
    hud_loc_uvs = glGetUniformLocation(hud_prog, "uvs");
    glGenTextures(1, &hud_tex);
    glBindTexture(GL_TEXTURE_2D, hud_tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 256, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);
    sc_invalidate_tex();
}
// 5x7 glyphs (bits 4..0 = left..right), row 0 = top
static const uint8_t hud_font[17][7] = {
    {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E},  // 0
    {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E},  // 1
    {0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F},  // 2
    {0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E},  // 3
    {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02},  // 4
    {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E},  // 5
    {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E},  // 6
    {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08},  // 7
    {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E},  // 8
    {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C},  // 9
    {0x1F, 0x10, 0x1E, 0x10, 0x10, 0x10, 0x10},  // F
    {0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10},  // P
    {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E},  // S
    {0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C},  // .
    {0x00, 0x00, 0x1A, 0x15, 0x15, 0x15, 0x15},  // m
    {0x00, 0x00, 0x0E, 0x10, 0x0E, 0x01, 0x1E},  // s
    {0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11},  // x
};
static int hud_glyph(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch == 'F') return 10;
    if (ch == 'P') return 11;
    if (ch == 'S') return 12;
    if (ch == '.') return 13;
    if (ch == 'm') return 14;
    if (ch == 's') return 15;
    if (ch == 'x') return 16;
    return -1;
}
static void hud_draw(int ww, int wh) {
    if (!hud_prog || !hud_tex) return;
    if (hud_dirty) {  // (rebuild the bitmap: backdrop 0,0,0,128 + white glyph pixels, 1-cell margin around)
        static uint8_t px[256 * 16 * 4];
        int n = (int)strlen(hud_text);
        if (n > 30) n = 30;
        for (int i = 0; i < 256 * 16; i++) { px[i * 4] = 0; px[i * 4 + 1] = 0; px[i * 4 + 2] = 0; px[i * 4 + 3] = 128; }
        for (int k = 0; k < n; k++) {
            int gi = hud_glyph(hud_text[k]);
            if (gi < 0) continue;
            for (int r = 0; r < 7; r++) {
                uint8_t row = hud_font[gi][r];
                for (int c = 0; c < 5; c++)
                    if (row & (0x10 >> c)) {
                        uint8_t *q = &px[((1 + r) * 256 + 6 + k * 6 + c) * 4];
                        q[0] = q[1] = q[2] = 255;
                        q[3] = 255;
                    }
            }
        }
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, hud_tex);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 256, 16, GL_RGBA, GL_UNSIGNED_BYTE, px);
        hud_w = (n + 2) * 6;
        hud_dirty = 0;
    }
    int sc = wh >= 400 ? 2 : 1;
    float x0 = 6.0f, ytop = 6.0f, w = (float)hud_w * sc, h = 9.0f * sc;
    float x0n = 2.0f * x0 / ww - 1.0f, x1n = 2.0f * (x0 + w) / ww - 1.0f;
    float y1n = 1.0f - 2.0f * ytop / wh, y0n = 1.0f - 2.0f * (ytop + h) / wh;
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_CULL_FACE);
    glDisable(GL_STENCIL_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glViewport(0, 0, ww, wh);
    glUseProgram(hud_prog);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, hud_tex);
    glUniform1i(hud_loc_tex, 0);
    glUniform4f(hud_loc_rect, x0n, y0n, x1n, y1n);
    glUniform2f(hud_loc_uvs, (float)hud_w / 256.0f, 9.0f / 16.0f);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glDisable(GL_BLEND);
    sc_invalidate_raster(); sc_invalidate_prog(); sc_invalidate_tex(); sc_invalidate_attr();
}

// (diagnostic: dump a texture's colour to "rtdump_<addr>[_<seq>].raw" (RGBA, glReadPixels order: row 0 = GL row 0 = v 0).
// MHGU_DUMP_RT=<hex guest addr>[,<addr>...]: dump those textures every 120 presents;
// MHGU_DUMP_ALL=1: dump every 640x400 colour texture every 120 presents - to see what each RT holds, and its orientation)
static void dump_tex_addr(uint32_t want, int seq) {
    for (int i = 0; i < ttab_n; i++) {
        if (!ttab[i].t || !ttab[i].b || !ttab[i].b->tex || !ttab[i].b->width) continue;
        if ((uint32_t)ttab[i].t->addr != want) continue;
        TexBackend *b = ttab[i].b;
        if (b->depth_fmt || b->target != GL_TEXTURE_2D) return;
        uint32_t w = b->width, h = b->height;
        if (w > 1024 || h > 1024) return;
        GLuint fb = 0;
        glGenFramebuffers(1, &fb);
        glBindFramebuffer(GL_FRAMEBUFFER, fb);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, b->tex, 0);
        while (glGetError()) {}
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            glDeleteFramebuffers(1, &fb);
            return;
        }
        unsigned char *buf = malloc((size_t)w * h * 4);
        if (buf) {
            glReadPixels(0, 0, (GLsizei)w, (GLsizei)h, GL_RGBA, GL_UNSIGNED_BYTE, buf);
            GLenum e = glGetError();
            if (!e) {
                char path[80];
                if (seq >= 0) snprintf(path, sizeof path, "rtdump_%x_%d.raw", want, seq);
                else snprintf(path, sizeof path, "rtdump_%x.raw", want);
                FILE *f = fopen(path, "wb");
                if (f) {
                    fwrite(buf, 1, (size_t)w * h * 4, f);
                    fclose(f);
                    LOG("[gles] dumped %s %ux%u\n", path, w, h);
                }
            }
            free(buf);
        }
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(1, &fb);
        while (glGetError()) {}
        return;
    }
}

void backend_present(NvnTexture *t) {
    pthread_mutex_lock(&gl_lock);
    gl_make_current();
    ro_poll();
    gq_poll();
    gpl_poll();
    uint64_t tp0 = plat_now_ns();  // (diagnostic: present self time)
    if (!t) return;
    TexBackend *b = tex_backend(t);
    if (!b->tex) tex_create(t, b);
    if (!b->gpu_owned) tex_upload(t, b);
    if (gles_diag()) {
        static int n;
        if ((n++ % 60) == 0) {
            GLuint fb = 0;
            glGenFramebuffers(1, &fb);
            glBindFramebuffer(GL_FRAMEBUFFER, fb);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, b->tex, 0);
            if (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
                unsigned char px[16];
                memset(px, 0, sizeof px);
                while (glGetError()) {}
                glReadPixels((GLint)(t->width / 2), (GLint)(t->height / 2), 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, px);
                GLenum e = glGetError();
                LOG("[gles] present tex %ux%u fmt %x @%llx gpu_owned %d center px %02x%02x%02x%02x %02x%02x%02x%02x err %x\n",
                    t->width, t->height, t->format, (unsigned long long)t->addr, b->gpu_owned,
                    px[0], px[1], px[2], px[3], px[4], px[5], px[6], px[7], e);
            } else {
                LOG("[gles] present tex %ux%u fmt %x: fbo incomplete\n", t->width, t->height, t->format);
            }
            glDeleteFramebuffers(1, &fb);
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            while (glGetError()) {}
        }
    }
    {   // (diagnostic: MHGU_DUMP_RT=<addr>[,<addr>...] / MHGU_DUMP_ALL=1: dump textures every ~120 presents, seq = round)
        const char *dr = getenv("MHGU_DUMP_RT");
        const char *da = getenv("MHGU_DUMP_ALL");
        static int dn, dseq;
        if (((dr && dr[0]) || (da && da[0])) && (dn++ % 120) == 0) {
            int seq = dseq++;
            if (dr && dr[0]) {
                char tmp[256];
                snprintf(tmp, sizeof tmp, "%s", dr);
                char *sv = NULL;
                for (char *tok = strtok_r(tmp, ",", &sv); tok; tok = strtok_r(NULL, ",", &sv))
                    dump_tex_addr((uint32_t)strtoul(tok, NULL, 16), seq);
            }
            if (da && da[0])
                for (int i = 0; i < ttab_n; i++)
                    if (ttab[i].t && ttab[i].b && ttab[i].b->width == 640 && ttab[i].b->height == 400)
                        dump_tex_addr((uint32_t)ttab[i].t->addr, seq);
        }
    }
    {  // (diagnostic: do the game's render targets hold content?)
        static int n;
        if (gles_diag() && st.rt.ncolor && st.rt.color[0] && tex_backend(st.rt.color[0])->tex) {
            n++;
            TexBackend *rb = tex_backend(st.rt.color[0]);
            GLuint fb = 0;
            glGenFramebuffers(1, &fb);
            glBindFramebuffer(GL_FRAMEBUFFER, fb);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, rb->tex, 0);
            while (glGetError()) {}
            if (n < 3 || (n % 20) == 0) {
                unsigned char px[16];
                memset(px, 0, sizeof px);
                glReadPixels((GLint)(st.rt.color[0]->width / 2), (GLint)(st.rt.color[0]->height / 2), 2, 2,
                             GL_RGBA, GL_UNSIGNED_BYTE, px);
                GLenum e = glGetError();
                LOG("[gles] rt0 %ux%u fmt %x @%llx ncolor %d px %02x%02x%02x%02x %02x%02x%02x%02x err %x\n",
                    st.rt.color[0]->width, st.rt.color[0]->height, st.rt.color[0]->format,
                    (unsigned long long)st.rt.color[0]->addr, st.rt.ncolor,
                    px[0], px[1], px[2], px[3], px[4], px[5], px[6], px[7], e);
            }
            if ((n % 20) == 0 && st.rt.color[0]->width <= 640) {  // (periodic full dump of the RT to look at)
                uint32_t w = st.rt.color[0]->width, h = st.rt.color[0]->height;
                unsigned char *buf = malloc((size_t)w * h * 4);
                if (!buf) LOG("[gles] rt dump: malloc failed\n");
                if (buf) {
                    while (glGetError()) {}
                    glReadPixels(0, 0, (GLsizei)w, (GLsizei)h, GL_RGBA, GL_UNSIGNED_BYTE, buf);
                    GLenum de = glGetError();
                    if (de) LOG("[gles] rt dump: readPixels error %x\n", de);
                    else {
                        FILE *f = fopen("rt_dump.raw", "wb");
                        if (!f) LOG("[gles] rt dump: fopen failed\n");
                        if (f) { fwrite(buf, 1, (size_t)w * h * 4, f); fclose(f); LOG("[gles] rt dumped %ux%u\n", w, h); }
                    }
                    free(buf);
                }
            }
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            glDeleteFramebuffers(1, &fb);
            while (glGetError()) {}
        }
    }
    {  // (diagnostic: is texture data being loaded into guest memory at all?)
        static NvnTexture *pt[3];
        static int pn, pnn;
        if (!gles_diag()) goto no_guest_probe;
        if (!pnn) {
            for (int i = 0; i < ttab_n && pnn < 3; i++)
                if (ttab[i].b && ttab[i].b->width >= 32 && !ttab[i].b->gpu_owned && ttab[i].t->addr &&
                    !renderer_format_is_depth(ttab[i].t->format)) {
                    pt[pnn++] = ttab[i].t;
                    LOG("[gles] probe tex[%d]: %ux%u fmt %x @%llx\n", pnn - 1, ttab[i].t->width, ttab[i].t->height,
                        ttab[i].t->format, (unsigned long long)ttab[i].t->addr);
                }
        }
        if (pnn && (pn++ % 10) == 0) {
            for (int k = 0; k < pnn; k++) {
                NvnTexture *t = pt[k];
                if (!t->addr || !GUEST_OK(t->addr, 1024)) continue;
                const uint32_t *q = (const uint32_t *)G2H((uint32_t)t->addr);
                uint32_t s = 0;
                for (int i = 0; i < 256; i++) s ^= q[i] * 2654435761u;
                LOG("[gles] probe: tex %ux%u f%x @%llx hash %08x %08x %08x %08x\n",
                    t->width, t->height, t->format, (unsigned long long)t->addr, s,
                    (unsigned)q[0], (unsigned)q[1], (unsigned)q[2]);
            }
        }
    }
no_guest_probe:
    end_pass();
    int ww = 0, wh = 0;
    SDL_GetWindowSizeInPixels(ui_window(), &ww, &wh);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    // (the default framebuffer's draw buffer is context state, not FBO state: a stray glDrawBuffers(GL_NONE)
    // issued while DRAW was 0 (a diagnostic FBO bound to READ only) leaves the window FB with no draw buffer ->
    // glClear/glDraw silently do nothing and the screen stays black with no GL error. Re-arm it every present.)
    glDrawBuffers(1, (GLenum[]){GL_BACK});
    glReadBuffer(GL_BACK);
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_CULL_FACE);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glViewport(0, 0, ww, wh);
    // (diagnostic: green board; the present quad must paint over it)
    static int skipquad = -1;
    if (skipquad < 0) skipquad = getenv("MHGU_PRESENT_SKIPQUAD") ? 1 : 0;
    glClearColor(0, gles_diag() ? 1.0f : 0.0f, skipquad ? 1.0f : 0.0f, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    if (gles_diag()) {  // (diagnostic: did the clear reach the window's default framebuffer?)
        static int cn;
        if (cn++ % 60 == 0) {
            GLint db = -1, vp[4] = {0}, cm[4] = {0}, sc[4] = {0}, dbu = -2, rbu = -2;
            unsigned char c[4] = {0}, c2[4] = {0};
            GLenum e0 = glGetError();
            glGetIntegerv(0x8CA6, &db);
            glGetIntegerv(0x8829 /*GL_DRAW_BUFFER0*/, &dbu);
            glGetIntegerv(0x0C02 /*GL_READ_BUFFER*/, &rbu);
            glGetIntegerv(0x0BA2, vp);
            glGetIntegerv(0x0C23, cm);
            glGetIntegerv(0x0C10, sc);
            GLboolean sen = glIsEnabled(0x0C11);
            {
                EGLint sw = -1, sh = -1;
                eglQuerySurface(eglGetCurrentDisplay(), eglGetCurrentSurface(0x3059), 0x3057, &sw);
                eglQuerySurface(eglGetCurrentDisplay(), eglGetCurrentSurface(0x3059), 0x3056, &sh);
                LOG("[gles] surface: egl %dx%d\n", sw, sh);
            }
            glReadPixels(ww / 2, wh / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, c);
            glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, c2);
            LOG("[gles] present afterclear: drawfb %x dbuf %x rbuf %x vp %d,%d,%d,%d cm %d%d%d%d scis %d sbox %d,%d,%d,%d px %02x%02x%02x%02x bl %02x%02x%02x%02x err %x/%x samewin %d\n",
                db, dbu, rbu, vp[0], vp[1], vp[2], vp[3], cm[0], cm[1], cm[2], cm[3], (int)sen, sc[0], sc[1], sc[2], sc[3],
                c[0], c[1], c[2], c[3], c2[0], c2[1], c2[2], c2[3], e0, glGetError(), SDL_GL_GetCurrentWindow() == gl_win);
        }
    }
    double s = fmin((double)ww / t->width, (double)wh / t->height);
    double vw = t->width * s, vh = t->height * s;
    if (!skipquad) {
    glViewport((GLint)((ww - vw) / 2), (GLint)((wh - vh) / 2), (GLsizei)vw, (GLsizei)vh);
    glActiveTexture(GL_TEXTURE0);
    tex_apply_sampler(b, NULL);
    glBindTexture(GL_TEXTURE_2D, b->tex);
    glUseProgram(present_prog);
    {
        // (on this GLES backend the RT texture rows come out bottom-up relative to NVN's top-down screen:
        // flip by default, MHGU_GLES_FLIP=0 turns it off)
        const char *fl = getenv("MHGU_GLES_FLIP");
        if (present_loc_tex >= 0) glUniform1i(present_loc_tex, 0);
        if (present_loc_flip >= 0) glUniform1f(present_loc_flip, (fl && fl[0] == '0') ? 0.0f : 1.0f);
    }
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    }
    if (gles_diag()) {  // (diagnostic: did the present quad actually paint the window?)
        static int pn;
        if ((pn++ % 60) == 0) {
            unsigned char c[4] = {0};
            glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
            while (glGetError()) {}
            glReadPixels((GLint)(ww / 2), (GLint)(wh / 2), 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, c);
            LOG("[gles] present: window %dx%d center px %02x%02x%02x%02x err %x (tex %ux%u)\n", ww, wh,
                c[0], c[1], c[2], c[3], glGetError(), t->width, t->height);
        }
    }
    glViewport(0, 0, ww, wh);
    {  // (FPS counter: [Performance] ShowFPS, as saved in the ini; MHGU_GLES_FPS=1 forces it on)
        if (hud_show < 0) hud_show = (config_show_fps() || getenv("MHGU_GLES_FPS")) ? 1 : 0;
        if (hud_show) {
            static uint64_t ht0;
            static int hn;
            uint64_t now = plat_now_ns();
            hn++;
            if (!ht0) ht0 = now;
            if (now - ht0 >= 2000000000ull) {
                int hfps = (int)((float)hn * 1e9f / (float)(now - ht0) + 0.5f);
                float hms = (float)(now - ht0) / 1e6f / (float)hn;
                ht0 = now;
                hn = 0;
                char nt[40];
                snprintf(nt, sizeof nt, "%d FPS %.1f ms", hfps, hms);
                if (strcmp(nt, hud_text)) {
                    snprintf(hud_text, sizeof hud_text, "%s", nt);
                    hud_dirty = 1;
                }
            }
            if (hud_w || hud_dirty) hud_draw(ww, wh);
        }
    }
    {  // (diagnostic: MHGU_SYNC=1 blocks here until the GPU has finished the frame - splits CPU issue time from GPU time)
        static int sp = -1;
        if (sp < 0) sp = getenv("MHGU_SYNC") ? 1 : 0;
        if (sp) {
            uint64_t tg = plat_now_ns();
            unsigned char c[4] = {0};
            glFinish();
            glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, c);
            g_perf_gpuwait_ns += plat_now_ns() - tg;
        }
    }
    gpl_frame_end();
    uint64_t ts0 = plat_now_ns();
    bool swok = SDL_GL_SwapWindow(gl_win);
    if (gles_diag()) {
        static int sn;
        if (sn++ % 60 == 0) {
            int dw = 0, dh = 0, ww2 = 0, wh2 = 0;
            SDL_GetWindowSizeInPixels(gl_win, &dw, &dh);
            SDL_GetWindowSize(gl_win, &ww2, &wh2);
            LOG("[gles] swap: ok %d err '%s' win %dx%d drawable %dx%d flags %x\n",
                (int)swok, SDL_GetError(), ww2, wh2, dw, dh, (unsigned)SDL_GetWindowFlags(gl_win));
        }
    }
    g_perf_swap_ns += plat_now_ns() - ts0;
    g_perf_present_ns += plat_now_ns() - tp0;
    if (tr_armed()) { tr_flush(); tr_t0_ns = 0; if (g_ro.trace_frame && g_frame_id == (uint64_t)g_ro.trace_frame) g_ro.trace_frame = 0; }
    g_frames++;
    if (g_frames % 60 == 0) {
        LOG("[gles] stat: frames %llu draws %llu (no program %llu, no prog object %llu)\n",
            (unsigned long long)g_frames, (unsigned long long)g_stat_draws,
            (unsigned long long)g_stat_noprog, (unsigned long long)g_stat_noprogram);
        {  // (diagnostic: memory: estimated GL texture storage, programs, process RSS/swap)
            long rss = 0, swp = 0;
            FILE *sf = fopen("/proc/self/status", "r");
            if (sf) {
                char ln[128];
                while (fgets(ln, sizeof ln, sf)) {
                    if (!strncmp(ln, "VmRSS:", 6)) rss = atol(ln + 6);
                    else if (!strncmp(ln, "VmSwap:", 7)) swp = atol(ln + 7);
                }
                fclose(sf);
            }
            LOG("[gles] mem: tex %d %.1f MB | progs %d | rss %ld kB swap %ld kB\n",
                g_tex_n, (double)g_tex_bytes / 1048576.0, g_prog_n, rss, swp);
        }
        {  // (diagnostic: what the frames consist of)
            char hb[600];
            int o = 0;
            for (int i = 0; i < CMD_COUNT && o < 520; i++)
                if (g_cmd_hist[i]) o += snprintf(hb + o, sizeof hb - (size_t)o, " %d:%u", i, g_cmd_hist[i]);
            hb[o < (int)sizeof hb ? o : (int)sizeof hb - 1] = 0;
            LOG("[gles] cmds:%s\n", hb);
            o = 0;
            for (int i = 1; i < 160 && o < 520; i++)
                if (g_prog_draws[i]) o += snprintf(hb + o, sizeof hb - (size_t)o, " %d:%u", i, g_prog_draws[i]);
            hb[o < (int)sizeof hb ? o : (int)sizeof hb - 1] = 0;
            LOG("[gles] prog draws:%s\n", hb);
            memset(g_cmd_hist, 0, sizeof g_cmd_hist);
            memset(g_prog_draws, 0, sizeof g_prog_draws);
        }
        {  // (diagnostic: per-RT draws + center pixel of each RT touched in this window)
            char hb[2600];
            int o = 0, covn = 0;
            for (int i = 0; i < g_rt_stat_n && o < 2300; i++) {
                uint32_t px = 0;
                for (int k = 0; k < ttab_n; k++)
                    if (ttab[k].t->addr == g_rt_stat[i].addr) {
                        px = tex_center_px(ttab[k].b);
                        if (g_frames % 60 == 0 && g_rt_stat[i].draws >= 30 && g_rt_stat[i].w * g_rt_stat[i].h <= 1024 * 1024 && covn < 8) { covn++; rt_coverage(ttab[k].b, g_rt_stat[i].addr); }
                        if (g_frames % 60 == 0 && g_rt_stat[i].draws >= 30 && g_rt_stat[i].daddr && covn < 8) {
                            for (int q = 0; q < ttab_n; q++) if (ttab[q].t->addr == g_rt_stat[i].daddr) { rt_depth_cov(ttab[q].b, g_rt_stat[i].daddr, ttab[q].t->format); break; }
                        }
                        break;
                    }
                o += snprintf(hb + o, sizeof hb - (size_t)o, " %x(%ux%u f%x):%u p%08x [", g_rt_stat[i].addr,
                              g_rt_stat[i].w, g_rt_stat[i].h, g_rt_stat[i].fmt, g_rt_stat[i].draws, px);
                for (int j = 0; j < g_rt_stat[i].np && o < 2300; j++)
                    o += snprintf(hb + o, sizeof hb - (size_t)o, "%s%d:%u", j ? " " : "", g_rt_stat[i].pid[j], g_rt_stat[i].pcnt[j]);
                if (o < 2300) o += snprintf(hb + o, sizeof hb - (size_t)o, "] |");
            }
            hb[o < (int)sizeof hb ? o : (int)sizeof hb - 1] = 0;
            LOG("[gles] rt draws:%s\n", hb);
            g_rt_stat_n = 0;
        }
    }
    {  // (diagnostic: where the frame time goes)
        const int win = 20;
        static uint64_t last_draws;
        if (!g_perf_last_ns) g_perf_last_ns = tp0;
        if (g_frames % win == 0) {
            uint64_t now = plat_now_ns();
            double dt = (double)(now - g_perf_last_ns) / 1e6 / win;
            LOG("[gles] perf: %.1f ms/frame | exec %.1f ms (%llu lists, %.2f ms each) | present %.1f ms "
                "(swap %.1f ms) | draws/frame %.1f\n",
                dt, (double)g_perf_exec_ns / 1e6 / win, (unsigned long long)g_perf_calls,
                g_perf_calls ? (double)g_perf_exec_ns / 1e6 / (double)g_perf_calls : 0.0,
                (double)g_perf_present_ns / 1e6 / win, (double)g_perf_swap_ns / 1e6 / win,
                (double)(g_stat_draws - last_draws) / win);
            {
                double winf = (double)win;
                double b_pass = (double)g_perf_t_pass / 1e6 / winf, b_fix = (double)g_perf_s_fix / 1e6 / winf,
                       b_ubo = (double)g_perf_s_ubo / 1e6 / winf, b_tex = (double)g_perf_s_tex / 1e6 / winf,
                       b_idx = (double)g_perf_s_idx / 1e6 / winf, b_attr = (double)g_perf_s_attr / 1e6 / winf,
                       b_draw = (double)g_perf_t_draw / 1e6 / winf, b_exec = (double)g_perf_exec_ns / 1e6 / winf;
                LOG("[gles] perf2: ms/frame: pass %.2f | fix(raster) %.2f | ubo(uniform) %.2f | tex %.2f | idx(vert) %.2f | attr(vert) %.2f | glDraw %.2f | bucket_sum %.2f | exec %.2f | other %.2f\n",
                    b_pass, b_fix, b_ubo, b_tex, b_idx, b_attr, b_draw,
                    b_pass + b_fix + b_ubo + b_tex + b_idx + b_attr + b_draw, b_exec,
                    b_exec - (b_pass + b_fix + b_ubo + b_tex + b_idx + b_attr + b_draw));
            }
            (void)0;
            {
                static uint64_t last_nort;
                LOG("[gles] perf3: gpuwait %.1f ms/frame | noRT skipped %.1f/frame (of %.1f issued) | tex up %.1f/frame | vbring %.1f/frame %.2f MB/frame fb %.0f\n",
                    (double)g_perf_gpuwait_ns / 1e6 / win,
                    (double)(g_stat_nort - last_nort) / win, (double)(g_stat_draws - last_draws) / win,
                    (double)g_txup_total / win,
                    (double)g_stat_vbring / win, (double)vbo_ring_bytes / 1048576.0 / win, (double)vbo_ring_fallbacks / win);
                LOG("[gles] perf4: tex ms/frame: upload %.2f | sampler %.2f | bind %.2f\n",
                    (double)g_perf_txup_ns / 1e6 / win, (double)g_perf_tsamp_ns / 1e6 / win, (double)g_perf_tbind_ns / 1e6 / win);
                LOG("[gles] perf7: meshcache mode %d | lookups %llu hit %llu create %llu demote %llu dyn %llu full %llu skipidx %llu | cacheup %.2f MB/f (tot %.1f MB) | vao_sw %.1f/f | gl_attrptr %.1f/f | entries %d vbo %.1fMB ibo %.1fMB | val %.3fms/f q %.1f/f fast %.1f/f rng %.1f/f scanpg %.1f/f writepg %.1f/f | glerr %x\n",
                    mesh_mode(),
                    (unsigned long long)g_mesh_lookups, (unsigned long long)g_mesh_hits, (unsigned long long)g_mesh_creates,
                    (unsigned long long)g_mesh_demotes, (unsigned long long)g_mesh_dyn, (unsigned long long)g_mesh_full,
                    (unsigned long long)g_mesh_skip_idx,
                    (double)g_mesh_upbytes / 1048576.0 / win, (double)g_mesh_upbytes_total / 1048576.0,
                    (double)g_mesh_vao_sw / win, (double)g_attrptr_calls / win,
                    g_mesh_tab_used, (double)g_mesh_vbo_used / 1048576.0, (double)g_mesh_ibo_used / 1048576.0,
                    (double)g_val_ns / 1e6 / win, (double)g_val_full / win, (double)g_val_fast / win, (double)g_val_ranges / win,
                    (double)g_val_scan_pages / win, (double)g_val_written_pages / win, glGetError());
                g_mesh_lookups = g_mesh_hits = g_mesh_creates = g_mesh_demotes = g_mesh_dyn = g_mesh_full = g_mesh_skip_idx = 0;
                g_mesh_upbytes = 0; g_mesh_vao_sw = 0; g_attrptr_calls = 0;
                g_val_ns = g_val_calls = g_val_ranges = g_val_scan_pages = g_val_written_pages = 0;
                g_val_full = g_val_fast = 0;
                LOG("[gles] perf6: state_cache mode %d | prog %llu/%llu tex %llu/%llu unit %llu/%llu attr %llu/ptrupd %llu/miss %llu buf %llu/%llu raster %llu/%llu ubo %llu/%llu glerr %x\n",
                    sc_mode(),
                    (unsigned long long)g_sc.hit[0], (unsigned long long)g_sc.miss[0],
                    (unsigned long long)g_sc.hit[1], (unsigned long long)g_sc.miss[1],
                    (unsigned long long)g_sc.hit[2], (unsigned long long)g_sc.miss[2],
                    (unsigned long long)g_sc.hit[3], (unsigned long long)g_sc.hit[7], (unsigned long long)g_sc.miss[3],
                    (unsigned long long)g_sc.hit[4], (unsigned long long)g_sc.miss[4],
                    (unsigned long long)g_sc.hit[5], (unsigned long long)g_sc.miss[5],
                    (unsigned long long)g_sc.hit[6], (unsigned long long)g_sc.miss[6], glGetError());
                sc_clear_counters();
                LOG("[gles] perf5: texup split ms/frame: hash %.2f | rename %.2f | gl %.2f | whole %.2f (%.0f calls/f) | opts alt%d skS%d skD%d pAlt%d skSm%d ren%d nh%d rt=%08x/%08x pid=%d/%d\n",
                    (double)g_perf_txh_ns / 1e6 / win, (double)g_perf_txr_ns / 1e6 / win, (double)g_perf_txgl_ns / 1e6 / win,
                    (double)g_perf_txe_ns / 1e6 / win, (double)g_stat_texup / win,
                    g_ro.shadow_alt, g_ro.skip_shadow, g_ro.skip_depth640, g_ro.post_alt, g_ro.skip_small, g_ro.tex_rename, g_ro.tex_nohash,
                    g_ro.skip_rt, g_ro.skip_rt2, g_ro.skip_pid, g_ro.skip_pid2);
                LOG("[gles] perf5b: tex upload-level ms/f: prep %.2f | glsub %.2f | loop %.2f | bytes %.2f MB/f | calls %.0f/f\n",
                    (double)g_perf_txprep_ns / 1e6 / win, (double)g_perf_txsub_ns / 1e6 / win,
                    (double)g_perf_txgl_ns / 1e6 / win, (double)g_tx_bytes / 1048576.0 / win, (double)g_txup_total / win);
                g_perf_txprep_ns = g_perf_txsub_ns = 0; g_tx_bytes = 0;
                gpl_log(win);
                {  // (GPU time per RT: timer-query aggregates over the window)
                    char tb3[700];
                    int to = 0;
                    for (int k = 0; k < g_gpurts_n && to < 620; k++)
                        to += snprintf(tb3 + to, sizeof tb3 - (size_t)to, " %08x(%ux%u)x%.0f gpu%.1fms d%.0f|", g_gpurts[k].addr, g_gpurts[k].w, g_gpurts[k].h,
                                       (double)g_gpurts[k].passes / win, (double)g_gpurts[k].gpu_ns / 1e6 / win, (double)g_gpurts[k].draws / win);
                    if (g_gpurts_n) LOG("[gles] gpurts tq%d:%s\n", g_tq_ok, tb3);
                    memset(g_gpurts, 0, sizeof g_gpurts);
                    g_gpurts_n = 0;
                }
                g_perf_txh_ns = g_perf_txr_ns = g_perf_txgl_ns = g_perf_txe_ns = 0;
                g_perf_txup_ns = g_perf_tsamp_ns = g_perf_tbind_ns = 0;
                g_stat_vbring = 0;
                vbo_ring_bytes = 0;
                vbo_ring_fallbacks = 0;
                if (g_txup_total) {
                    char tb2[600];
                    int to = 0;
                    for (int k = 0; k < 8 && k < (int)g_txup_n; k++) {
                        int bi = -1;
                        for (uint32_t i = 0; i < g_txup_n; i++)
                            if (g_txup[i].cnt && (bi < 0 || g_txup[i].cnt > g_txup[bi].cnt)) bi = (int)i;
                        if (bi < 0) break;
                        to += snprintf(tb2 + to, sizeof tb2 - (size_t)to, " %ux%u f%x@%llx x%u", g_txup[bi].w, g_txup[bi].h,
                                       g_txup[bi].fmt, (unsigned long long)g_txup[bi].addr, g_txup[bi].cnt);
                        g_txup[bi].cnt = 0;
                    }
                    LOG("[gles] texup: total %u/window (+%u other):%s\n", g_txup_total, g_txup_other, tb2);
                }
                g_txup_total = 0; g_txup_n = 0; g_txup_other = 0;
                g_perf_gpuwait_ns = 0;
                g_stat_texup = 0;
                last_nort = g_stat_nort;
            }
            if (gles_prof()) {
                char pb[1200];
                int po = 0;
                for (int b = 0; b < PROF_NB; b++)
                    if (g_prof_cnt[b])
                        po += snprintf(pb + po, sizeof pb - (size_t)po, " [v<=%u: n%u avg %.2fms tot %.1fms all %.1fms]",
                                       b == PROF_NB - 1 ? 999999u : prof_thr[b], g_prof_cnt[b],
                                       (double)g_prof_gd_ns[b] / 1e6 / g_prof_cnt[b], (double)g_prof_gd_ns[b] / 1e6,
                                       (double)g_prof_tot_ns[b] / 1e6);
                LOG("[gles] prof sizes:%s | passes %u\n", pb, g_prof_passes);
                po = 0;
                for (int k = 0; k < 8; k++) {
                    int best = -1;
                    for (int i = 1; i < 256; i++)
                        if (g_prof_prog_cnt[i] && (best < 0 || g_prof_prog_ns[i] > g_prof_prog_ns[best])) best = i;
                    if (best < 0) break;
                    po += snprintf(pb + po, sizeof pb - (size_t)po, " %d:n%u %.1fms", best, g_prof_prog_cnt[best],
                                   (double)g_prof_prog_ns[best] / 1e6);
                }
                LOG("[gles] prof topProg: %s\n", pb);
                LOG("[gles] prof hist(<40/<80/<150/<300/<600/<1500/<4000/>4000us): %d %d %d %d %d %d %d %d\n",
                    g_prof_hist[0], g_prof_hist[1], g_prof_hist[2], g_prof_hist[3], g_prof_hist[4], g_prof_hist[5], g_prof_hist[6], g_prof_hist[7]);
                {   // detailed per-program table (sorted by cpu_total)
                    int order[256], no = 0;
                    for (int i = 1; i < 256; i++) if (g_prof_prog_cnt[i]) order[no++] = i;
                    for (int a = 1; a < no; a++) { int v = order[a], k = a - 1; while (k >= 0 && g_prof_prog_ns[order[k]] < g_prof_prog_ns[v]) { order[k + 1] = order[k]; k--; } order[k + 1] = v; }
                    LOG("[gles] program_total: draws %u cpu %.1fms (%.3f ms/draw) over %d frames\n", g_prof_all_cnt, g_prof_all_ns / 1e6, g_prof_all_cnt ? g_prof_all_ns / 1e6 / g_prof_all_cnt : 0.0, win);
                    LOG("[gles] hazard: noSampledRT n=%u avg=%.3fms tot=%.1f | sampledRT n=%u avg=%.3fms tot=%.1f | passFirst n=%u avg=%.3fms tot=%.1f\n",
                        g_hz_cnt[0], g_hz_cnt[0] ? g_hz_ns[0] / 1e6 / g_hz_cnt[0] : 0.0, g_hz_ns[0] / 1e6,
                        g_hz_cnt[1], g_hz_cnt[1] ? g_hz_ns[1] / 1e6 / g_hz_cnt[1] : 0.0, g_hz_ns[1] / 1e6,
                        g_hz_cnt[2], g_hz_cnt[2] ? g_hz_ns[2] / 1e6 / g_hz_cnt[2] : 0.0, g_hz_ns[2] / 1e6);
                    LOG("[gles] hazard2: sameFrameRAW n=%u avg=%.3fms tot=%.1f | prevFrameRAW n=%u avg=%.3fms tot=%.1f | stale/never n=%u avg=%.3fms tot=%.1f | rawPassFirst n=%u avg=%.3fms tot=%.1f\n",
                        g_hz_cnt[3], g_hz_cnt[3] ? g_hz_ns[3] / 1e6 / g_hz_cnt[3] : 0.0, g_hz_ns[3] / 1e6,
                        g_hz_cnt[4], g_hz_cnt[4] ? g_hz_ns[4] / 1e6 / g_hz_cnt[4] : 0.0, g_hz_ns[4] / 1e6,
                        g_hz_cnt[5], g_hz_cnt[5] ? g_hz_ns[5] / 1e6 / g_hz_cnt[5] : 0.0, g_hz_ns[5] / 1e6,
                        g_hz_cnt[6], g_hz_cnt[6] ? g_hz_ns[6] / 1e6 / g_hz_cnt[6] : 0.0, g_hz_ns[6] / 1e6);
                    LOG("[gles] align: draws=%llu bad=%llu\n", (unsigned long long)g_align_tot, (unsigned long long)g_align_bad);
                    { char ab[300]; int ao = 0; for (int i = 1; i < 256 && ao < 260; i++) if (g_align_pid[i]) ao += snprintf(ab + ao, sizeof ab - (size_t)ao, " %d:%u", i, g_align_pid[i]); ab[ao < (int)sizeof ab ? ao : (int)sizeof ab - 1] = 0; LOG("[gles] alignpid:%s\n", ab); }
                    {   // per-RT producer/consumer table, sorted by same-frame consumer total
                        int o2[HZ_RT_N], n2 = g_hzrt_n;
                        for (int i = 0; i < n2; i++) o2[i] = i;
                        for (int a = 1; a < n2; a++) { int v = o2[a], k = a - 1; while (k >= 0 && g_hzrt[o2[k]].raw_ns < g_hzrt[v].raw_ns) { o2[k + 1] = o2[k]; k--; } o2[k + 1] = v; }
                        for (int k = 0; k < n2 && k < 10; k++) {
                            int i = o2[k];
                            if (g_hzrt[i].wr_cnt < 20 && g_hzrt[i].raw_cnt < 5) continue;
                            LOG("[gles] hazrt: rt=%08x %ux%u fmt=%x wr=%u wr_avg=%.3f wr_tot=%.1fms | raw=%u raw_avg=%.3f raw_tot=%.1fms | firstCons=%u fc_avg=%.3f gap_avg=%.2fms\n",
                                g_hzrt[i].addr, g_hzrt[i].w, g_hzrt[i].h, g_hzrt[i].fmt, g_hzrt[i].wr_cnt,
                                g_hzrt[i].wr_cnt ? (double)g_hzrt[i].wr_ns / 1e6 / g_hzrt[i].wr_cnt : 0.0, g_hzrt[i].wr_ns / 1e6,
                                g_hzrt[i].raw_cnt, g_hzrt[i].raw_cnt ? (double)g_hzrt[i].raw_ns / 1e6 / g_hzrt[i].raw_cnt : 0.0, g_hzrt[i].raw_ns / 1e6,
                                g_hzrt[i].fc_cnt, g_hzrt[i].fc_cnt ? (double)g_hzrt[i].fc_ns / 1e6 / g_hzrt[i].fc_cnt : 0.0,
                                g_hzrt[i].gap_n ? (double)g_hzrt[i].gap_ns / 1e6 / g_hzrt[i].gap_n : 0.0);
                        }
                    }
                    static const int ub[8] = {40, 80, 150, 300, 600, 1500, 4000, 100000};
                    uint64_t cum = 0;
                    for (int k = 0; k < no && k < 14; k++) {
                        int i = order[k], n = (int)g_prof_prog_cnt[i];
                        uint64_t ns = g_prof_prog_ns[i]; cum += ns;
                        int c = 0, p50 = ub[7], p95 = ub[7];
                        for (int b = 0; b < 8; b++) { c += g_prof_prog_h[i][b]; if (p50 == ub[7] && c * 2 >= n) p50 = ub[b]; if (c * 20 >= n * 19) { p95 = ub[b]; break; } }
                        LOG("[gles] program_profile: pid=%d draws=%d/f cpu_total=%.1fms cpu_avg=%.3f cpu_p50<=%dus cpu_p95<=%dus v_avg=%u v_max=%u tex=%u rt=%08x fmt=%x sw=%d share=%.0f%% cum=%.0f%%\n",
                            i, n, ns / 1e6, n ? ns / 1e6 / n : 0.0, p50, p95, (unsigned)(g_prof_prog_vc[i] / (n ? n : 1)), g_prof_prog_vmax[i],
                            g_prof_prog_ntex[i], g_prof_prog_rt[i], g_prof_prog_fmt[i], (int)g_prof_prog_sw[i],
                            100.0 * ns / (g_prof_all_ns ? g_prof_all_ns : 1), 100.0 * cum / (g_prof_all_ns ? g_prof_all_ns : 1));
                    }
                    int rest = no > 14 ? no - 14 : 0;
                    if (rest) LOG("[gles] program_profile: +%d more programs, rest share %.0f%%\n", rest, 100.0 * (g_prof_all_ns - cum) / (g_prof_all_ns ? g_prof_all_ns : 1));
                }
                prof_reset_win();
                memset(g_prof_hist, 0, sizeof g_prof_hist);
                memset(g_prof_gd_ns, 0, sizeof g_prof_gd_ns);
                memset(g_prof_tot_ns, 0, sizeof g_prof_tot_ns);
                memset(g_prof_cnt, 0, sizeof g_prof_cnt);
                memset(g_prof_prog_ns, 0, sizeof g_prof_prog_ns);
                memset(g_prof_prog_cnt, 0, sizeof g_prof_prog_cnt);
                g_prof_passes = 0;
            }
            g_perf_t_pass = g_perf_t_state = g_perf_t_draw = 0;
            g_perf_s_fix = g_perf_s_ubo = g_perf_s_tex = g_perf_s_idx = g_perf_s_attr = 0;
            g_perf_exec_ns = g_perf_calls = g_perf_present_ns = g_perf_swap_ns = 0;
            sc_clear_counters();
            g_perf_last_ns = now;
            last_draws = g_stat_draws;
        }
    }
    g_present_count = g_frames;
    g_frame_id = g_frames;
    arena_frame();
    sc_invalidate_all();
    gl_release();
    pthread_mutex_unlock(&gl_lock);
}

// ================================================================== backend interface
static uint64_t fence_seq = 1;
uint64_t renderer_fence_seq(void) { return fence_seq; }
void renderer_wait_seq(uint64_t seq) { (void)seq; }  // (GL runs inline)
void renderer_sync(void) { gl_make_current(); glFinish(); }
void renderer_flush(void) {}
void backend_loading_screen(void) {}
bool shader_prewarm_progress(uint64_t *done, uint64_t *total) {
    if (done) *done = 0;
    if (total) *total = 0;
    return false;
}
void backend_photo_requested(void) {}

static void *exec_thread;

void backend_execute(uint64_t handle) {
    pthread_mutex_lock(&gl_lock);
    gl_make_current();
    uint64_t t_perf = plat_now_ns();  // (diagnostic: time in the command list)
    g_perf_depth++;
    if (gl_ctx && gl_thread == pthread_self()) {
        // (normal path)
    }
    exec_thread = (void *)pthread_self();
    arena_frame();
    uint64_t p = handle;
    for (int guard = 0; guard < 10000000; guard++) {
        CmdRec *r = (CmdRec *)cmd_ptr(p);
        if (r->op < CMD_COUNT) g_cmd_hist[r->op]++;
        void *x = r->extra;
        switch (r->op) {
        case CMD_END: goto done;
        case CMD_JUMP: p = r->x[0]; continue;
        case CMD_CALL: {
            const uint64_t *h = x;
            for (uint64_t i = 0; i < r->x[0] && i < 256; i++) backend_execute(h[i]);
            break;
        }
        case CMD_BIND_PROGRAM: st.program = (NvnProgram *)(uintptr_t)r->x[0]; break;
        case CMD_BIND_BLEND: { uint8_t *b = x; memcpy(st.blend[b[0] & 7], b, 8); break; }
        case CMD_BIND_CHANNEL_MASK: memcpy(&st.channel_mask, x, 4); break;
        case CMD_BIND_COLOR: memcpy(st.color_state, x, 4); break;
        case CMD_BIND_DEPTH_STENCIL: memcpy(st.ds, x, 8); break;
        case CMD_BIND_MULTISAMPLE: memcpy(st.ms, x, 0x18); break;
        case CMD_BIND_POLYGON: memcpy(st.poly, x, 4); break;
        case CMD_BIND_VERTEX_ATTRIB:
            st.nattrib = (int)r->x[0] > 16 ? 16 : (int)r->x[0];
            memcpy(st.attrib, x, st.nattrib * 4);
            break;
        case CMD_BIND_VERTEX_STREAM:
            st.nstream = (int)r->x[0] > 16 ? 16 : (int)r->x[0];
            memcpy(st.stream, x, st.nstream * 8);
            break;
        case CMD_BIND_VERTEX_BUFFERS:
            for (uint64_t i = 0; i < r->x[1] && r->x[0] + i < 16; i++) memcpy(&st.vbuf[r->x[0] + i], (uint8_t *)x + i * 16, 16);
            break;
        case CMD_BIND_UNIFORM_BUFFERS:
            for (uint64_t i = 0; i < r->x[2] && r->x[1] + i < 18 && r->x[0] < 6; i++)
                memcpy(&st.ubuf[r->x[0]][r->x[1] + i], (uint8_t *)x + i * 16, 16);
            break;
        case CMD_BIND_STORAGE_BUFFERS:
            for (uint64_t i = 0; i < r->x[2] && r->x[1] + i < 16 && r->x[0] < 6; i++)
                memcpy(&st.sbuf[r->x[0]][r->x[1] + i], (uint8_t *)x + i * 16, 16);
            break;
        case CMD_BIND_TEXTURES:
            for (uint64_t i = 0; i < r->x[2] && r->x[1] + i < 32 && r->x[0] < 6; i++)
                memcpy(&st.tex[r->x[0]][r->x[1] + i], (uint8_t *)x + i * 8, 8);
            break;
        case CMD_BIND_IMAGES: break;  // (storage images: unused by the game's frames)
        case CMD_SET_TEXTURE_POOL: st.tpool = (NvnDescPool *)(uintptr_t)r->x[0]; break;
        case CMD_SET_SAMPLER_POOL: st.spool = (NvnDescPool *)(uintptr_t)r->x[0]; break;
        case CMD_SET_RENDER_TARGETS: {
            const RtRec *rt = x;
            RtState prev = st.rt;
            memset(&st.rt, 0, sizeof st.rt);
            st.rt.ncolor = (int)r->x[0] > 8 ? 8 : (int)r->x[0];
            for (int i = 0; i < st.rt.ncolor; i++) {
                st.rt.color[i] = (NvnTexture *)(uintptr_t)rt->tex[i];
                st.rt.cview[i] = rt->views[i];
                st.rt.has_cview[i] = rt->has_view[i];
            }
            st.rt.depth = (NvnTexture *)(uintptr_t)rt->depth;
            st.rt.dview = rt->dview;
            st.rt.has_dview = rt->has_dview;
            if (memcmp(&prev, &st.rt, sizeof prev)) st.rt_dirty = true;
            break;
        }
        case CMD_SET_VIEWPORTS:
            for (uint64_t i = 0; i < r->x[1] && r->x[0] + i < 16; i++) memcpy(st.viewport[r->x[0] + i], (uint8_t *)x + i * 16, 16);
            break;
        case CMD_SET_SCISSORS:
            for (uint64_t i = 0; i < r->x[1] && r->x[0] + i < 16; i++) memcpy(st.scissor[r->x[0] + i], (uint8_t *)x + i * 16, 16);
            break;
        case CMD_SET_DEPTH_RANGES:
            for (uint64_t i = 0; i < r->x[1] && r->x[0] + i < 16; i++) memcpy(st.depth_range[r->x[0] + i], (uint8_t *)x + i * 8, 8);
            break;
        case CMD_SET_BLEND_COLOR: memcpy(st.blend_color, x, 16); break;
        case CMD_SET_STENCIL: {
            int face = (int)r->x[0];
            for (int f = 0; f < 2; f++) {
                if (!(face & (1 << f))) continue;
                if (r->x[6] == 0) st.stencil_ref[f] = (uint32_t)r->x[1];
                else if (r->x[6] == 1) st.stencil_mask[f] = (uint32_t)r->x[1];
                else st.stencil_vmask[f] = (uint32_t)r->x[1];
            }
            break;
        }
        case CMD_SET_POLYGON_OFFSET: memcpy(st.poly_offset, r->f, sizeof st.poly_offset); break;
        case CMD_SET_ALPHA_REF: st.alpha_ref = r->f[0]; break;
        case CMD_SET_PRIMITIVE_RESTART: st.prim_restart = r->x[0] != 0; st.restart_index = (uint32_t)r->x[1]; break;
        case CMD_SET_DEPTH_CLAMP: st.depth_clamp = r->x[0] != 0; break;
        case CMD_SET_LINE_WIDTH: case CMD_SET_POINT_SIZE: case CMD_SET_SAMPLE_MASK: break;
        case CMD_SET_RENDER_ENABLE: break;
        case CMD_SET_COPY_STRIDES: st.copy_row_stride = r->x[0]; st.copy_image_stride = r->x[1]; break;
        case CMD_CLEAR_COLOR: {
            int index = (int)r->x[0];
            if (index < st.rt.ncolor && st.rt.color[index])
                clear_region(index, (uint32_t)r->x[2], (const float *)x, false, 0, false, 0, 0xFF, true);
            break;
        }
        case CMD_CLEAR_TEXTURE: {
            const ClearTexRec *ct = x;
            NvnTexture *t = (NvnTexture *)(uintptr_t)ct->tex;
            if (!t) break;
            RtState saved = st.rt;
            int32_t sc[4];
            memcpy(sc, st.scissor[0], sizeof sc);
            end_pass();
            memset(&st.rt, 0, sizeof st.rt);
            st.rt.ncolor = 1;
            st.rt.color[0] = t;
            if (ct->has_view) { st.rt.cview[0] = ct->view; st.rt.has_cview[0] = 1; }
            st.rt_dirty = true;
            const int32_t *rg = ct->region;
            if (rg[3] > 0 && rg[4] > 0) { st.scissor[0][0] = rg[0]; st.scissor[0][1] = rg[1]; st.scissor[0][2] = rg[3]; st.scissor[0][3] = rg[4]; }
            else { st.scissor[0][0] = st.scissor[0][1] = 0; st.scissor[0][2] = st.scissor[0][3] = 16384; }
            clear_region(0, (uint32_t)r->x[4] ? (uint32_t)r->x[4] : 0xF, ct->color, false, 0, false, 0, 0xFF, false);
            end_pass();
            st.rt = saved;
            memcpy(st.scissor[0], sc, sizeof sc);
            st.rt_dirty = true;
            break;
        }
        case CMD_CLEAR_DEPTH_STENCIL:
            if (st.rt.depth)
                clear_region(-1, 0, NULL, r->x[0] != 0, r->f[0],
                             renderer_format_has_stencil(st.rt.depth->format) && r->x[2] != 0, (uint32_t)r->x[1], (uint32_t)r->x[2], true);
            break;
        case CMD_CLEAR_BUFFER: {
            uint64_t a = r->x[0], n = r->x[1] & ~3ull;
            uint32_t v = (uint32_t)r->x[2];
            if (GUEST_OK(a, n)) for (uint64_t i = 0; i < n; i += 4) ST32((uint32_t)(a + i), v);
            break;
        }
        case CMD_DISPATCH: case CMD_DISPATCH_INDIRECT:
            if (disp_logged < 5) { disp_logged++; LOG("[gles] compute dispatch skipped\n"); }
            break;
        case CMD_DRAW_ARRAYS: draw(r, false); break;
        case CMD_DRAW_ELEMENTS: draw(r, true); break;
        case CMD_DRAW_ARRAYS_INDIRECT: case CMD_DRAW_ELEMENTS_INDIRECT:
            if (ind_logged < 5) { ind_logged++; LOG("[gles] indirect draw skipped\n"); }
            break;
        case CMD_UPDATE_UNIFORM_BUFFER:
            if (GUEST_OK(r->x[0] + r->x[2], r->x[3])) memcpy(G2H((uint32_t)(r->x[0] + r->x[2])), x, r->x[3]);
            break;
        case CMD_FENCE_SYNC:
            if (r->x[1]) nvn_sync_set_seq(r->x[1], fence_seq);
            break;
        case CMD_WAIT_SYNC: break;  // (GL runs inline: everything the game fenced is done)
        case CMD_SIGNAL_EVENT: case CMD_WAIT_EVENT: break;
        case CMD_REPORT_COUNTER: {
            if (!r->x[1] || !GUEST_OK(r->x[1], 16)) break;
            uint64_t now = plat_now_ns();
            uint64_t ticks = now / 625 * 384 + now % 625 * 384 / 625;
            ST64((uint32_t)r->x[1], 0);
            ST64((uint32_t)r->x[1] + 8, ticks);
            break;
        }
        case CMD_COPY_TEXTURE_TO_TEXTURE: { const TexRef *t = x; copy_texture(&t[0], &t[1], r->x[6]); break; }
        case CMD_DOWNSAMPLE: { const TexRef *t = x; copy_texture(&t[0], &t[1], 1); break; }
        case CMD_COPY_BUFFER_TO_TEXTURE: copy_buffer_to_texture(r->x[0], (const TexRef *)x); break;
        case CMD_COPY_TEXTURE_TO_BUFFER: copy_texture_to_buffer((const TexRef *)x, r->x[3]); break;
        case CMD_RESOLVE_DEPTH: { const TexRef *t = x; copy_texture(&t[0], &t[1], 0); break; }
        case CMD_DRAW_TEXTURE: break;
        case CMD_COPY_BUFFER_TO_BUFFER:
            if (GUEST_OK(r->x[0], r->x[2]) && GUEST_OK(r->x[1], r->x[2]))
                memmove(G2H((uint32_t)r->x[1]), G2H((uint32_t)r->x[0]), r->x[2]);
            break;
        case CMD_DISCARD_COLOR: case CMD_DISCARD_DEPTH_STENCIL: break;
        default: break;
        }
        p += r->size;
    }
done:
    if (--g_perf_depth <= 0) {  // (diagnostic: only the outermost list counts)
        g_perf_exec_ns += plat_now_ns() - t_perf;
        g_perf_calls++;
        g_perf_depth = 0;
    }
    gl_release();
    pthread_mutex_unlock(&gl_lock);
}

static EGLDisplay g_egl_dpy;
static EGLSurface g_egl_surf;
static EGLConfig g_egl_cfg;
static EGLint gl_major_e, gl_minor_e;

void backend_init(void) {
    st_defaults();
    static bool inited;
    if (inited) return;
    inited = true;
    gl_win = ui_window();
    LOG("[gles] EGL context made on the first use (the game's graphics thread)\n");
}
