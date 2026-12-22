////////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2016-2019, Intel Corporation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to
// deal in the Software without restriction, including without limitation the
// rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
// sell copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
// IN THE SOFTWARE.
////////////////////////////////////////////////////////////////////////////////

#pragma once

#include <stdbool.h>
#include <stdint.h>

#if !defined(ISPC_TEXCOMP_SHARED)
#    define ISPC_TEXCOMP_API
#elif defined(_WIN32)
#    define ISPC_TEXCOMP_API __declspec(dllimport)
#elif defined(__GNUC__) || defined(__clang__)
#    define ISPC_TEXCOMP_API __attribute__((visibility("default")))
#else
#    define ISPC_TEXCOMP_API
#endif

#ifdef __cplusplus
extern "C"
{
#endif

typedef struct rgba_surface
{
    uint8_t* pixels;
    int32_t width;
    int32_t height;
    int32_t stride; // Bytes between consecutive rows.
} rgba_surface;

// Copy from (start_x, start_y), repeating the last column and row to fill dst_surface.
// Coordinates must be nonnegative and bits_per_pixel must be a positive multiple of 8.
// For in-place padding, start dst_surface at the selected pixel and reserve space for the padded image.
ISPC_TEXCOMP_API void ReplicateBorders(
    rgba_surface* dst_surface,
    const rgba_surface* src_surface,
    int32_t start_x,
    int32_t start_y,
    int32_t bits_per_pixel);

// Pad the input to whole blocks and initialize any settings with the matching
// GetProfile function. Output blocks are packed in row-major order without padding.
//
// Format  Input    Block Size  Bytes Per Block
// BC1     RGBA8    4x4          8
// BC3     RGBA8    4x4         16
// BC4     R8       4x4          8
// BC5     RG8      4x4         16
// BC6H    RGBA16F  4x4         16
// BC7     RGBA8    4x4         16
// ETC1    RGBA8    4x4          8
// ASTC    RGBA8    Varies      16

// BC1 ignores alpha. BC3 encodes it separately.
ISPC_TEXCOMP_API void CompressBlocks_BC1(
    const rgba_surface* src_surface,
    uint8_t* dst_blocks);

ISPC_TEXCOMP_API void CompressBlocks_BC3(
    const rgba_surface* src_surface,
    uint8_t* dst_blocks);

ISPC_TEXCOMP_API void CompressBlocks_BC4(
    const rgba_surface* src_surface,
    uint8_t* dst_blocks);

ISPC_TEXCOMP_API void CompressBlocks_BC5(
    const rgba_surface* src_surface,
    uint8_t* dst_blocks);

// Unsigned BC6H ignores alpha. Negative values and NaNs become zero.
// Positive infinity becomes the largest finite half.
typedef struct bc6h_enc_settings
{
    bool slow_mode;
    bool fast_mode;
    int32_t refine_iterations_1p; // One-subset modes.
    int32_t refine_iterations_2p; // Two-subset modes.
    int32_t fast_skip_threshold; // Partitions to try, from 0 to 32. Zero skips two-subset modes.
} bc6h_enc_settings;

ISPC_TEXCOMP_API void GetProfile_BC6H_VeryFast(
    bc6h_enc_settings* settings);

ISPC_TEXCOMP_API void GetProfile_BC6H_Fast(
    bc6h_enc_settings* settings);

ISPC_TEXCOMP_API void GetProfile_BC6H_Basic(
    bc6h_enc_settings* settings);

ISPC_TEXCOMP_API void GetProfile_BC6H_Slow(
    bc6h_enc_settings* settings);

ISPC_TEXCOMP_API void GetProfile_BC6H_VerySlow(
    bc6h_enc_settings* settings);

ISPC_TEXCOMP_API void CompressBlocks_BC6H(
    const rgba_surface* src_surface,
    uint8_t* dst_blocks,
    const bc6h_enc_settings* settings);

// BC7
typedef struct bc7_enc_settings
{
    bool mode_selection[4]; // Enables mode groups {0, 2}, {1, 3, 7}, {4, 5} and {6}, in order.
    int32_t refine_iterations[8]; // Indexed by mode.

    bool skip_mode2;

    // Number of partitions to try per mode, from 0 to 64. Zero skips that mode.
    int32_t fast_skip_threshold_mode1;
    int32_t fast_skip_threshold_mode3;
    int32_t fast_skip_threshold_mode7;

    int32_t mode45_first_channel; // First channel to try separately in RGBA order, starting at 0.
    int32_t refine_iterations_channel;

    int32_t channels; // 3 for RGB or 4 for RGBA.
} bc7_enc_settings;

// RGB profiles ignore alpha.
ISPC_TEXCOMP_API void GetProfile_UltraFast(
    bc7_enc_settings* settings);

ISPC_TEXCOMP_API void GetProfile_VeryFast(
    bc7_enc_settings* settings);

ISPC_TEXCOMP_API void GetProfile_Fast(
    bc7_enc_settings* settings);

ISPC_TEXCOMP_API void GetProfile_Basic(
    bc7_enc_settings* settings);

ISPC_TEXCOMP_API void GetProfile_Slow(
    bc7_enc_settings* settings);

// RGBA profiles encode alpha.
ISPC_TEXCOMP_API void GetProfile_Alpha_UltraFast(
    bc7_enc_settings* settings);

ISPC_TEXCOMP_API void GetProfile_Alpha_VeryFast(
    bc7_enc_settings* settings);

ISPC_TEXCOMP_API void GetProfile_Alpha_Fast(
    bc7_enc_settings* settings);

ISPC_TEXCOMP_API void GetProfile_Alpha_Basic(
    bc7_enc_settings* settings);

ISPC_TEXCOMP_API void GetProfile_Alpha_Slow(
    bc7_enc_settings* settings);

ISPC_TEXCOMP_API void CompressBlocks_BC7(
    const rgba_surface* src_surface,
    uint8_t* dst_blocks,
    const bc7_enc_settings* settings);

// ETC1 ignores alpha.
typedef struct etc1_enc_settings
{
    int32_t fast_skip_threshold; // Candidates per half-block, from 1 to 165.
} etc1_enc_settings;

ISPC_TEXCOMP_API void GetProfile_ETC1_Slow(
    etc1_enc_settings* settings);

ISPC_TEXCOMP_API void CompressBlocks_ETC1(
    const rgba_surface* src_surface,
    uint8_t* dst_blocks,
    const etc1_enc_settings* settings);

// ASTC supports 4x4, 5x4, 5x5, 6x5, 6x6, 8x5, 8x6 and 8x8 blocks.
// Pass the block width first. Rectangular footprints cannot be transposed.
typedef struct astc_enc_settings
{
    int32_t block_width;
    int32_t block_height;
    int32_t channels; // 3 for RGB or 4 for RGBA.

    int32_t fast_skip_threshold; // Candidates per block, from 1 to 64.
    int32_t refine_iterations; // Nonnegative. Zero disables refinement.
} astc_enc_settings;

ISPC_TEXCOMP_API void GetProfile_ASTC_Fast(
    astc_enc_settings* settings,
    int32_t block_width,
    int32_t block_height);

ISPC_TEXCOMP_API void GetProfile_ASTC_Alpha_Fast(
    astc_enc_settings* settings,
    int32_t block_width,
    int32_t block_height);

ISPC_TEXCOMP_API void GetProfile_ASTC_Alpha_Slow(
    astc_enc_settings* settings,
    int32_t block_width,
    int32_t block_height);

// Dimensions must be positive. The absolute stride must cover a full row.
// Byte offsets from pixels must fit in int32_t, including for negative strides.
// Returns true on success. On invalid input or allocation failure, returns false without writing to dst_blocks.
ISPC_TEXCOMP_API bool CompressBlocks_ASTC(
    const rgba_surface* src_surface,
    uint8_t* dst_blocks,
    const astc_enc_settings* settings);

#ifdef __cplusplus
} // extern "C"
#endif
