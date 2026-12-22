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

// Shared helpers

inline float reciprocal(
    float x)
{
    return 1.0f / x;
}

inline float reciprocal_sqrt(
    float x)
{
    return 1.0f / sqrt(x);
}

template <typename T>
inline void swap_values(
    T& a,
    T& b)
{
    T temp = a;
    a = b;
    b = temp;
}

template <typename T>
inline void swap_arrays(
    T a[],
    T b[],
    uniform int32 count)
{
    for (uniform int32 i = 0; i < count; i++)
    {
        swap_values(a[i], b[i]);
    }
}

inline float sq(
    float v)
{
    return v * v;
}

inline float clamp(
    float v,
    int32 a,
    int32 b)
{
    return clamp(v, (float)a, (float)b);
}

// These table indices vary by lane. Keep gather and scatter warnings enabled elsewhere.

inline uint32 gather_uint(
    const uniform uint32* const uniform ptr,
    int32 idx)
{
#pragma ignore warning(perf)
    return ptr[idx];
}

inline uint32 gather_uint(
    const varying uint32* const uniform ptr,
    int32 idx)
{
#pragma ignore warning(perf)
    return ptr[idx];
}

inline int32 gather_int(
    const uniform int32* const uniform ptr,
    int32 idx)
{
#pragma ignore warning(perf)
    return ptr[idx];
}

inline void scatter_uint(
    uniform uint32* uniform ptr,
    int32 idx,
    uint32 value)
{
#pragma ignore warning(perf)
    ptr[idx] = value;
}

inline void scatter_int(
    varying int32* uniform ptr,
    int32 idx,
    int32 value)
{
#pragma ignore warning(perf)
    ptr[idx] = value;
}

// Block input and output

struct rgba_surface
{
    uint8* pixels;
    int32 width;
    int32 height;
    int32 stride;
};

inline uniform bool aligned_rows(
    uniform const rgba_surface* uniform src)
{
    return (((uniform uintptr_t)src->pixels | src->stride) & 3) == 0;
}

// Callers can pass unaligned buffers. Loads take byte offsets and stores take word indices.
inline uint32 load_word(
    uniform const rgba_surface* uniform src,
    int32 offset)
{
    if (aligned_rows(src))
    {
        return gather_uint((uniform uint32 * uniform) src->pixels, offset >> 2);
    }

    uint32 word = 0;
    for (uniform int32 i = 0; i < 4; i++)
    {
#pragma ignore warning(perf)
        word |= (uint32)src->pixels[offset + i] << (8 * i);
    }
    return word;
}

inline void store_word(
    uniform uint8 dst[],
    int32 index,
    uint32 word)
{
    if (((uniform uintptr_t)dst & 3) == 0)
    {
        scatter_uint((uniform uint32 * uniform) dst, index, word);
        return;
    }

    for (uniform int32 i = 0; i < 4; i++)
    {
#pragma ignore warning(perf)
        dst[4 * index + i] = (uint8)(word >> (8 * i));
    }
}

inline uniform int32 count_blocks_4x4(
    uniform const rgba_surface* uniform src)
{
    return max(src->width / 4, 0) * max(src->height / 4, 0);
}

// Each lane owns one 4x4 block. Gather row y of consecutive blocks into scratch
// only when the group crosses a block row or the source is unaligned.
inline uniform int32* uniform load_block_row(
    uniform int32 scratch[],
    uniform const rgba_surface* uniform src,
    uniform int32 first_block,
    uniform int32 y,
    uniform int32 words_per_block)
{
    uniform int32 blocks_x = src->width / 4;
    uniform int32 block_y = first_block / blocks_x;
    uniform int32 block_x = first_block - block_y * blocks_x;
    uniform int32 block_size = 4 * words_per_block;
    if (blocks_x - block_x >= programCount)
    {
        uniform uint8* uniform row = &src->pixels[(4 * block_y + y) * src->stride + block_x * block_size];
        if (aligned_rows(src))
        {
            return (uniform int32 * uniform) row;
        }
        memcpy(scratch, row, programCount * block_size);
        return scratch;
    }

    uniform int32 copied = 0;
    while (copied < programCount && block_y < src->height / 4)
    {
        uniform int32 count = min(blocks_x - block_x, programCount - copied);
        uniform uint8* uniform row = &src->pixels[(4 * block_y + y) * src->stride + block_x * block_size];
        memcpy(scratch + copied * words_per_block, row, count * block_size);
        copied += count;
        block_x = 0;
        block_y++;
    }
    // Inactive output lanes still run the encoder and need finite inputs.
    if (copied < programCount)
    {
        memset(scratch + copied * words_per_block, 0, (programCount - copied) * block_size);
    }
    return scratch;
}

// The 4x4 encoders keep each channel in a separate plane of 16 pixels per lane.
inline void load_block_rgba8(
    float block[],
    uniform const rgba_surface* uniform src,
    uniform int32 first_block,
    uniform int32 channels)
{
    for (uniform int32 y = 0; y < 4; y++)
    {
        uniform int32 scratch[4 * programCount];
        uniform int32* uniform row = load_block_row(scratch, src, first_block, y, 4);
        int32 pixels[4];
        aos_to_soa4(row, &pixels[0], &pixels[1], &pixels[2], &pixels[3]);

        for (uniform int32 x = 0; x < 4; x++)
        {
            for (uniform int32 p = 0; p < channels; p++)
            {
                block[16 * p + y * 4 + x] = (int32)(((uint32)pixels[x] >> (8 * p)) & 255);
            }
        }
    }
}

// In unsigned bit order, negative half values and NaNs all follow +infinity (0x7c00).
inline int32 bc6h_unsigned_half(
    uint32 bits)
{
    if (bits > 0x7c00u)
    {
        return 0;
    }
    return (int32)min(bits, 0x7bffu);
}

inline void load_block_rgba16f(
    float block[64],
    uniform const rgba_surface* uniform src,
    uniform int32 first_block)
{
    for (uniform int32 y = 0; y < 4; y++)
    {
        uniform int32 scratch[8 * programCount];
        uniform int32* uniform row = load_block_row(scratch, src, first_block, y, 8);
        for (uniform int32 x = 0; x < 4; x++)
        {
            int32 index = 8 * programIndex + 2 * x;
            uint32 rg = gather_int(row, index);
            uint32 ba = gather_int(row, index + 1);
            uniform int32 pixel = y * 4 + x;
            block[pixel] = bc6h_unsigned_half(rg & 0xffffu);
            block[16 + pixel] = bc6h_unsigned_half(rg >> 16);
            block[32 + pixel] = bc6h_unsigned_half(ba & 0xffffu);
            block[48 + pixel] = 0;
        }
    }
}

inline void load_block_r8(
    float block[16],
    uniform const rgba_surface* uniform src,
    uniform int32 first_block)
{
    for (uniform int32 y = 0; y < 4; y++)
    {
        uniform int32 scratch[programCount];
        uniform int32* uniform row = load_block_row(scratch, src, first_block, y, 1);
        uint32 pixels = (uint32)row[programIndex];
        for (uniform int32 x = 0; x < 4; x++)
        {
            block[y * 4 + x] = (int32)((pixels >> (8 * x)) & 255);
        }
    }
}

inline void load_block_rg8(
    float block[32],
    uniform const rgba_surface* uniform src,
    uniform int32 first_block)
{
    for (uniform int32 y = 0; y < 4; y++)
    {
        uniform int32 scratch[2 * programCount];
        uniform int32* uniform row = load_block_row(scratch, src, first_block, y, 2);
        int32 pairs[2];
        aos_to_soa2(row, &pairs[0], &pairs[1]);
        for (uniform int32 pair = 0; pair < 2; pair++)
        {
            uint32 pixels = (uint32)pairs[pair];
            uniform int32 i = y * 4 + pair * 2;
            block[i] = (int32)(pixels & 255);
            block[i + 1] = (int32)((pixels >> 16) & 255);
            block[16 + i] = (int32)((pixels >> 8) & 255);
            block[16 + i + 1] = (int32)(pixels >> 24);
        }
    }
}

// The transpose writes a full SIMD group. Stage partial or unaligned stores in scratch.
inline void store_block(
    uniform uint8 dst[],
    uniform int32 first_block,
    uniform int32 remaining,
    uint32 data[],
    uniform int32 words_per_block)
{
    uniform int32 block_size = 4 * words_per_block;
    uniform uint8* uniform row = &dst[first_block * block_size];
    uniform int32 scratch[4 * programCount];
    uniform int32* uniform blocks = scratch;
    if (remaining >= programCount && ((uniform uintptr_t)row & 3) == 0)
    {
        blocks = (uniform int32 * uniform) row;
    }
    if (words_per_block == 2)
    {
        soa_to_aos2((int32)data[0], (int32)data[1], blocks);
    }
    else
    {
        soa_to_aos4((int32)data[0], (int32)data[1], (int32)data[2], (int32)data[3], blocks);
    }

    if (blocks == scratch)
    {
        memcpy(row, scratch, min(remaining, programCount) * block_size);
    }
}

// Both RGB and RGBA use the same packed upper triangle. RGB skips the alpha terms.
// RR RG RB RA | GG GB GA | BB BA | AA
inline void multiply_covariance(
    float result[4],
    float covar[10],
    float v[4],
    uniform int32 channels)
{
    result[0] = covar[0] * v[0] + covar[1] * v[1] + covar[2] * v[2];
    result[1] = covar[1] * v[0] + covar[4] * v[1] + covar[5] * v[2];
    result[2] = covar[2] * v[0] + covar[5] * v[1] + covar[7] * v[2];
    if (channels == 4)
    {
        result[0] += covar[3] * v[3];
        result[1] += covar[6] * v[3];
        result[2] += covar[8] * v[3];
        result[3] = covar[3] * v[0] + covar[6] * v[1] + covar[8] * v[2] + covar[9] * v[3];
    }
}

inline void compute_axis(
    float axis[4],
    float covar[10],
    uniform const int32 power_iterations,
    uniform int32 channels,
    float regularization)
{
    float vec[4] = {1, 1, 1, 1};

    // Two power iterations bring the result back to vec for normalization.
    assert(power_iterations % 2 == 0);
    for (uniform int32 i = 0; i < power_iterations; i += 2)
    {
        multiply_covariance(axis, covar, vec, channels);

        if (i == 0)
        {
            // Colors with equal channel sums have no contrast along the initial axis.
            // If only regularization and roundoff remain, restart on the highest-variance channel.
            float variance = max(covar[0], max(covar[4], covar[7]));
            float magnitude = max(abs(axis[0]), max(abs(axis[1]), abs(axis[2])));
            if (channels == 4)
            {
                variance = max(variance, covar[9]);
                magnitude = max(magnitude, abs(axis[3]));
            }
            if (variance > regularization && magnitude <= regularization + variance * 1.0e-5f)
            {
                for (uniform int32 p = 0; p < channels; p++)
                {
                    axis[p] = 0;
                }
                if (variance == covar[0])
                {
                    axis[0] = 1;
                }
                else if (variance == covar[4])
                {
                    axis[1] = 1;
                }
                else if (variance == covar[7])
                {
                    axis[2] = 1;
                }
                else
                {
                    axis[3] = 1;
                }
            }
        }

        multiply_covariance(vec, covar, axis, channels);
        float norm_sq = sq(vec[0]) + sq(vec[1]) + sq(vec[2]);
        if (channels == 4)
        {
            norm_sq += sq(vec[3]);
        }
        float rnorm = reciprocal_sqrt(max(norm_sq, FLT_MIN));
        for (uniform int32 p = 0; p < channels; p++)
        {
            vec[p] *= rnorm;
        }
    }

    for (uniform int32 p = 0; p < channels; p++)
    {
        axis[p] = vec[p];
    }
}

// BC1, BC3, BC4 and BC5 encoding

inline int32 stb_mul_8_bit(
    int32 a,
    int32 b)
{
    int32 t = a * b + 128;
    return (t + (t >> 8)) >> 8;
}

inline uint16 stb_as_16_bit(
    int32 r,
    int32 g,
    int32 b)
{
    return (stb_mul_8_bit(r, 31) << 11) + (stb_mul_8_bit(g, 63) << 5) + stb_mul_8_bit(b, 31);
}

inline uint16 enc_rgb565(
    float c[3])
{
    return stb_as_16_bit((int32)c[0], (int32)c[1], (int32)c[2]);
}

inline void dec_rgb565(
    float c[3],
    int32 p)
{
    int32 c2 = (p >> 0) & 31;
    int32 c1 = (p >> 5) & 63;
    int32 c0 = (p >> 11) & 31;

    c[0] = (c0 << 3) + (c0 >> 2);
    c[1] = (c1 << 2) + (c1 >> 4);
    c[2] = (c2 << 3) + (c2 >> 2);
}

inline void pick_endpoints(
    float c0[3],
    float c1[3],
    float block[48],
    float axis[4],
    float dc[3])
{
    float min_dot = 256 * 256;
    float max_dot = 0;

    for (uniform int32 y = 0; y < 4; y++)
    {
        for (uniform int32 x = 0; x < 4; x++)
        {
            float dot = 0;
            for (uniform int32 p = 0; p < 3; p++)
            {
                dot += (block[p * 16 + y * 4 + x] - dc[p]) * axis[p];
            }

            min_dot = min(min_dot, dot);
            max_dot = max(max_dot, dot);
        }
    }

    if (max_dot - min_dot < 1.0f)
    {
        min_dot -= 0.5f;
        max_dot += 0.5f;
    }

    float norm_sq = 0;
    for (uniform int32 p = 0; p < 3; p++)
    {
        norm_sq += axis[p] * axis[p];
    }

    float rnorm_sq = reciprocal(max(norm_sq, FLT_MIN));
    for (uniform int32 p = 0; p < 3; p++)
    {
        c0[p] = clamp(dc[p] + min_dot * rnorm_sq * axis[p], 0, 255);
        c1[p] = clamp(dc[p] + max_dot * rnorm_sq * axis[p], 0, 255);
    }
}

inline float bc1_quant_axis(
    float dir[3],
    int32 p0,
    int32 p1)
{
    float c0[3];
    float c1[3];
    dec_rgb565(c0, p0);
    dec_rgb565(c1, p1);

    for (uniform int32 p = 0; p < 3; p++)
    {
        dir[p] = c1[p] - c0[p];
    }

    float sq_norm = 0;
    for (uniform int32 p = 0; p < 3; p++)
    {
        sq_norm += sq(dir[p]);
    }

    // Equal endpoints give a zero direction. A unit divisor keeps that projection finite.
    float rsq_norm = reciprocal(max(sq_norm, 1.0f));

    for (uniform int32 p = 0; p < 3; p++)
    {
        dir[p] *= rsq_norm * 3;
    }

    float bias = 0.5;
    for (uniform int32 p = 0; p < 3; p++)
    {
        bias -= c0[p] * dir[p];
    }

    return bias;
}

inline int32 bc1_quant_pixel(
    float block[48],
    uniform int32 k,
    float dir[3],
    float bias)
{
    float dot = 0;
    for (uniform int32 p = 0; p < 3; p++)
    {
        dot += block[k + 16 * p] * dir[p];
    }
    return clamp((int32)(dot + bias), 0, 3);
}

inline uint32 fast_quant(
    float block[48],
    int32 p0,
    int32 p1)
{
    float dir[3];
    float bias = bc1_quant_axis(dir, p0, p1);
    uint32 bits = 0;
    for (uniform int32 k = 0; k < 16; k++)
    {
        bits |= (uint32)bc1_quant_pixel(block, k, dir, bias) << (2 * k);
    }
    return bits;
}

inline void compute_bc1_covar_dc(
    float covar[10],
    float dc[3],
    float block[48])
{
    for (uniform int32 p = 0; p < 3; p++)
    {
        // Byte samples sum exactly in float, so reducing by row preserves the mean.
        float rows[4];
        for (uniform int32 y = 0; y < 4; y++)
        {
            uniform int32 i = p * 16 + y * 4;
            rows[y] = (block[i] + block[i + 1]) + (block[i + 2] + block[i + 3]);
        }
        dc[p] = ((rows[0] + rows[1]) + (rows[2] + rows[3])) / 16;
    }

    for (uniform int32 k = 0; k < 16; k++)
    {
        float r = block[k] - dc[0];
        float g = block[16 + k] - dc[1];
        float b = block[32 + k] - dc[2];
        covar[0] += r * r;
        covar[1] += r * g;
        covar[2] += r * b;
        covar[4] += g * g;
        covar[5] += g * b;
        covar[7] += b * b;
    }
}

// Hold the indices fixed and fit both endpoints by least squares.
// Each pixel contributes weights (3 - q) / 3 and q / 3 to the two endpoints.
inline void bc1_refine(
    int32 pe[2],
    float block[48],
    float dc[3])
{
    float dir[3];
    float bias = bc1_quant_axis(dir, pe[0], pe[1]);
    float atb1[3] = {0, 0, 0};
    float sum_q = 0;
    float sum_qq = 0;
    for (uniform int32 k = 0; k < 16; k++)
    {
        float q = bc1_quant_pixel(block, k, dir, bias);
        sum_q += q;
        sum_qq += q * q;
        for (uniform int32 p = 0; p < 3; p++)
        {
            atb1[p] += (3 - q) * block[k + p * 16];
        }
    }

    float c_xx = 16 * sq(3) - 2 * 3 * sum_q + sum_qq;
    float c_yy = sum_qq;
    float c_xy = 3 * sum_q - sum_qq;
    float determinant = c_xx * c_yy - c_xy * c_xy;
    float scale = 3.0f * reciprocal(max(determinant, 1.0f));

    // A single index gives a singular fit. Use the mean for both endpoints.
    float c0[3];
    float c1[3];
    for (uniform int32 p = 0; p < 3; p++)
    {
        // The two unscaled weights sum to 3 at each of the 16 pixels.
        float atb2 = 48 * dc[p] - atb1[p];
        float fit0 = (atb1[p] * c_yy - atb2 * c_xy) * scale;
        float fit1 = (atb2 * c_xx - atb1[p] * c_xy) * scale;
        c0[p] = select(determinant == 0, dc[p], clamp(fit0, 0, 255));
        c1[p] = select(determinant == 0, dc[p], clamp(fit1, 0, 255));
    }

    pe[0] = enc_rgb565(c0);
    pe[1] = enc_rgb565(c1);
}

// Map the four positions along the color ramp to BC1 selectors 0, 2, 3, 1 in parallel.
inline uint32 fix_qbits(
    uint32 qbits)
{
    uniform const uint32 mask_01b = 0x55555555;
    uniform const uint32 mask_10b = 0xAAAAAAAA;

    uint32 qbits0 = qbits & mask_01b;
    uint32 qbits1 = qbits & mask_10b;
    qbits = (qbits1 >> 1) + (qbits1 ^ (qbits0 << 1));

    return qbits;
}

inline void compress_block_bc1_core(
    float block[48],
    uint32 data[2])
{
    uniform const int32 power_iterations = 4;

    float covar[10] = {0};
    float dc[3];
    compute_bc1_covar_dc(covar, dc, block);

    if (all(covar[0] + covar[4] + covar[7] == 0))
    {
        data[0] = 0x10001u * enc_rgb565(dc);
        data[1] = 0;
        return;
    }

    float eps = 0.001;
    covar[0] += eps;
    covar[4] += eps;
    covar[7] += eps;

    float axis[4];
    compute_axis(axis, covar, power_iterations, 3, eps);

    float c0[3];
    float c1[3];
    pick_endpoints(c0, c1, block, axis, dc);

    int32 a = enc_rgb565(c0);
    int32 b = enc_rgb565(c1);
    int32 endpoints[2] = {max(a, b), min(a, b)};
    bc1_refine(endpoints, block, dc);

    // BC1 uses the four-color palette when the larger RGB565 endpoint comes first.
    int32 high = max(endpoints[0], endpoints[1]);
    int32 low = min(endpoints[0], endpoints[1]);
    data[0] = ((uint32)low << 16) | high;
    data[1] = fix_qbits(fast_quant(block, high, low));
}

// BC4 uses the BC3 alpha encoding for red. BC5 also uses it for green.
inline void compress_block_bc3_alpha(
    float block[16],
    uint32 data[2])
{
    float ep[2] = {255, 0};

    for (uniform int32 k = 0; k < 16; k++)
    {
        ep[0] = min(ep[0], block[k]);
        ep[1] = max(ep[1], block[k]);
    }

    uint32 qblock[2] = {0, 0};
    float scale = 7.0f / max(ep[1] - ep[0], 1.0f);

    // Constant shifts let the compiler pack both index words in registers.
#pragma unroll
    for (uniform int32 k = 0; k < 16; k++)
    {
        float v = block[k];
        float proj = (v - ep[0]) * scale + 0.5f;

        // From minimum to maximum, the selectors are 1, 7, 6, 5, 4, 3, 2, 0.
        int32 q = (8 - (int32)proj) & 7;
        q ^= (int32)(q < 2);

        qblock[k / 8] |= q << ((k % 8) * 3);
    }

    data[0] = (int32)ep[0] * 256 + (int32)ep[1];
    data[0] |= qblock[0] << 16;
    data[1] = qblock[0] >> 16;
    data[1] |= qblock[1] << 8;
}

inline void compress_block_bc1(
    uniform const rgba_surface src[],
    uniform int32 first_block,
    uniform int32 remaining,
    uniform uint8 dst[])
{
    float block[48];
    uint32 data[2];

    load_block_rgba8(block, src, first_block, 3);
    compress_block_bc1_core(block, data);
    store_block(dst, first_block, remaining, data, 2);
}

inline void compress_block_bc3(
    uniform const rgba_surface src[],
    uniform int32 first_block,
    uniform int32 remaining,
    uniform uint8 dst[])
{
    float block[64];
    uint32 data[4];

    load_block_rgba8(block, src, first_block, 4);
    compress_block_bc3_alpha(&block[48], &data[0]);
    compress_block_bc1_core(block, &data[2]);
    store_block(dst, first_block, remaining, data, 4);
}

inline void compress_block_bc4(
    uniform const rgba_surface src[],
    uniform int32 first_block,
    uniform int32 remaining,
    uniform uint8 dst[])
{
    float block[16];
    uint32 data[2];

    load_block_r8(block, src, first_block);

    compress_block_bc3_alpha(block, data);

    store_block(dst, first_block, remaining, data, 2);
}

inline void compress_block_bc5(
    uniform const rgba_surface src[],
    uniform int32 first_block,
    uniform int32 remaining,
    uniform uint8 dst[])
{
    float block[32];
    uint32 data[4];

    load_block_rg8(block, src, first_block);

    compress_block_bc3_alpha(block, data);
    compress_block_bc3_alpha(&block[16], &data[2]);

    store_block(dst, first_block, remaining, data, 4);
}

// BC7 encoding

struct bc7_enc_settings
{
    bool mode_selection[4];
    int32 refine_iterations[8];

    bool skip_mode2;
    int32 fast_skip_threshold_mode1;
    int32 fast_skip_threshold_mode3;
    int32 fast_skip_threshold_mode7;

    int32 mode45_first_channel;
    int32 refine_iterations_channel;

    int32 channels;
};

struct bc7_enc_state
{
    float block[64];

    float opaque_err; // Squared error when decoding alpha as 255.
    float best_err;
    uint32 best_data[5]; // The fifth word holds overflow until we remove the anchor bits.

    uniform bc7_enc_settings settings;
};

struct mode45_parameters
{
    int32 qep[8];
    uint32 qblock[2];
    int32 alpha_endpoints[2];
    uint32 alpha_indices[2];
    int32 rotation;
    int32 swap_indices;
};

static void pack_bc7_partitions(
    uint32 data[5],
    int32 qep[],
    uint32 qblock[2],
    int32 part_id,
    uniform int32 mode);

static void pack_bc7_mode45(
    uint32 data[5],
    mode45_parameters params[],
    uniform int32 mode);

static void pack_bc7_mode6(
    uint32 data[5],
    int32 qep[8],
    uint32 qblock[2]);

// BC7 format data

struct bc7_mode_info
{
    int32 subsets;
    int32 channels;
    int32 index_bits;
    int32 endpoint_bits;
    int32 p_bits;
    int32 alpha_index_bits;
    int32 alpha_endpoint_bits;
};

// A P-bit supplies the low bit of every channel in an endpoint. Mode 1 shares it across both endpoints.
// The last two columns give the index and endpoint widths of the separate channel in modes 4 and 5.
static const uniform bc7_mode_info bc7_modes[8] = {
    {3, 3, 3, 4, 1, 0, 0}, // Mode 0
    {2, 3, 3, 6, 1, 0, 0}, // Mode 1
    {3, 3, 2, 5, 0, 0, 0}, // Mode 2
    {2, 3, 2, 7, 1, 0, 0}, // Mode 3
    {1, 3, 2, 5, 0, 3, 6}, // Mode 4
    {1, 3, 2, 7, 0, 2, 8}, // Mode 5
    {1, 4, 4, 7, 1, 0, 0}, // Mode 6
    {2, 4, 2, 5, 1, 0, 0}, // Mode 7
};

inline int32 unquant_weight(
    int32 q,
    uniform int32 bits)
{
    assert(bits >= 2 && bits <= 4);
    // Reconstruct the BC6H and BC7 interpolation weights on the 0 to 64 scale.
    if (bits == 2)
    {
        return 21 * q + (q >> 1);
    }
    if (bits == 3)
    {
        return 9 * q + (q >> 2);
    }
    return 4 * q + ((q + 2) >> 2);
}

// BC6H and BC7 partitions

// Patterns 0 to 63 have two subsets. Patterns 64 to 127 have three.
// Each word stores two bits per pixel, starting with the top-left pixel in the low bits.
inline uint32 get_pattern(
    int32 part_id)
{
    static uniform const uint32 pattern_table[] = {
        0x50505050u, 0x40404040u, 0x54545454u, 0x54505040u, 0x50404000u, 0x55545450u, 0x55545040u, 0x54504000u,
        0x50400000u, 0x55555450u, 0x55544000u, 0x54400000u, 0x55555440u, 0x55550000u, 0x55555500u, 0x55000000u,
        0x55150100u, 0x00004054u, 0x15010000u, 0x00405054u, 0x00004050u, 0x15050100u, 0x05010000u, 0x40505054u,
        0x00404050u, 0x05010100u, 0x14141414u, 0x05141450u, 0x01155440u, 0x00555500u, 0x15014054u, 0x05414150u,
        0x44444444u, 0x55005500u, 0x11441144u, 0x05055050u, 0x05500550u, 0x11114444u, 0x41144114u, 0x44111144u,
        0x15055054u, 0x01055040u, 0x05041050u, 0x05455150u, 0x14414114u, 0x50050550u, 0x41411414u, 0x00141400u,
        0x00041504u, 0x00105410u, 0x10541000u, 0x04150400u, 0x50410514u, 0x41051450u, 0x05415014u, 0x14054150u,
        0x41050514u, 0x41505014u, 0x40011554u, 0x54150140u, 0x50505500u, 0x00555050u, 0x15151010u, 0x54540404u,
        0xAA685050u, 0x6A5A5040u, 0x5A5A4200u, 0x5450A0A8u, 0xA5A50000u, 0xA0A05050u, 0x5555A0A0u, 0x5A5A5050u,
        0xAA550000u, 0xAA555500u, 0xAAAA5500u, 0x90909090u, 0x94949494u, 0xA4A4A4A4u, 0xA9A59450u, 0x2A0A4250u,
        0xA5945040u, 0x0A425054u, 0xA5A5A500u, 0x55A0A0A0u, 0xA8A85454u, 0x6A6A4040u, 0xA4A45000u, 0x1A1A0500u,
        0x0050A4A4u, 0xAAA59090u, 0x14696914u, 0x69691400u, 0xA08585A0u, 0xAA821414u, 0x50A4A450u, 0x6A5A0200u,
        0xA9A58000u, 0x5090A0A8u, 0xA8A09050u, 0x24242424u, 0x00AA5500u, 0x24924924u, 0x24499224u, 0x50A50A50u,
        0x500AA550u, 0xAAAA4444u, 0x66660000u, 0xA5A0A5A0u, 0x50A050A0u, 0x69286928u, 0x44AAAA44u, 0x66666600u,
        0xAA444444u, 0x54A854A8u, 0x95809580u, 0x96969600u, 0xA85454A8u, 0x80959580u, 0xAA141414u, 0x96960000u,
        0xAAAA1414u, 0xA05050A0u, 0xA0A5A5A0u, 0x96000000u, 0x40804080u, 0xA9A8A9A8u, 0xAAAAAA44u, 0x2A4A5254u,
    };

    return gather_uint(pattern_table, part_id);
}

// Each half-word marks the pixels in one subset. The third subset gets the remaining pixels.
inline int32 get_pattern_mask(
    int32 part_id,
    int32 j)
{
    static uniform const uint32 pattern_mask_table[] = {
        0xCCCC3333u, 0x88887777u, 0xEEEE1111u, 0xECC81337u, 0xC880377Fu, 0xFEEC0113u, 0xFEC80137u, 0xEC80137Fu,
        0xC80037FFu, 0xFFEC0013u, 0xFE80017Fu, 0xE80017FFu, 0xFFE80017u, 0xFF0000FFu, 0xFFF0000Fu, 0xF0000FFFu,
        0xF71008EFu, 0x008EFF71u, 0x71008EFFu, 0x08CEF731u, 0x008CFF73u, 0x73108CEFu, 0x3100CEFFu, 0x8CCE7331u,
        0x088CF773u, 0x3110CEEFu, 0x66669999u, 0x366CC993u, 0x17E8E817u, 0x0FF0F00Fu, 0x718E8E71u, 0x399CC663u,
        0xAAAA5555u, 0xF0F00F0Fu, 0x5A5AA5A5u, 0x33CCCC33u, 0x3C3CC3C3u, 0x55AAAA55u, 0x96966969u, 0xA55A5AA5u,
        0x73CE8C31u, 0x13C8EC37u, 0x324CCDB3u, 0x3BDCC423u, 0x69969669u, 0xC33C3CC3u, 0x99666699u, 0x0660F99Fu,
        0x0272FD8Du, 0x04E4FB1Bu, 0x4E40B1BFu, 0x2720D8DFu, 0xC93636C9u, 0x936C6C93u, 0x39C6C639u, 0x639C9C63u,
        0x93366CC9u, 0x9CC66339u, 0x817E7E81u, 0xE71818E7u, 0xCCF0330Fu, 0x0FCCF033u, 0x774488BBu, 0xEE2211DDu,
        0x08CC0133u, 0x8CC80037u, 0xCC80006Fu, 0xEC001331u, 0x330000FFu, 0x00CC3333u, 0xFF000033u, 0xCCCC0033u,
        0x0F0000FFu, 0x0FF0000Fu, 0x00F0000Fu, 0x44443333u, 0x66661111u, 0x22221111u, 0x136C0013u, 0x008C8C63u,
        0x36C80137u, 0x08CEC631u, 0x3330000Fu, 0xF0000333u, 0x00EE1111u, 0x88880077u, 0x22C0113Fu, 0x443088CFu,
        0x0C22F311u, 0x03440033u, 0x69969009u, 0x9960009Fu, 0x03303443u, 0x00660699u, 0xC22C3113u, 0x8C0000EFu,
        0x1300007Fu, 0xC4003331u, 0x004C1333u, 0x22229999u, 0x00F0F00Fu, 0x24929249u, 0x29429429u, 0xC30C30C3u,
        0xC03C3C03u, 0x00AA0055u, 0xAA0000FFu, 0x30300303u, 0xC0C03333u, 0x90900909u, 0xA00A5005u, 0xAAA0000Fu,
        0x0AAA0555u, 0xE0E01111u, 0x70700707u, 0x6660000Fu, 0x0EE01111u, 0x07707007u, 0x06660999u, 0x660000FFu,
        0x00660099u, 0x0CC03333u, 0x03303003u, 0x60000FFFu, 0x80807777u, 0x10100101u, 0x000A0005u, 0x08CE8421u,
    };

    uint32 mask_packed = gather_uint(pattern_mask_table, part_id);
    int32 mask0 = mask_packed & 0xFFFF;
    int32 mask1 = mask_packed >> 16;

    if (j == 2)
    {
        return (~mask0) & (~mask1);
    }
    if (j == 0)
    {
        return mask0;
    }
    return mask1;
}

// Each subset has one anchor pixel whose index omits its high bit.
// Subset zero always starts at pixel zero. The two nibbles locate the other anchors.
inline void get_skips(
    int32 skips[3],
    int32 part_id)
{
    static uniform const int32 skip_table[] = {
        0xf0u, 0xf0u, 0xf0u, 0xf0u, 0xf0u, 0xf0u, 0xf0u, 0xf0u, 0xf0u, 0xf0u, 0xf0u, 0xf0u, 0xf0u, 0xf0u, 0xf0u, 0xf0u,
        0xf0u, 0x20u, 0x80u, 0x20u, 0x20u, 0x80u, 0x80u, 0xf0u, 0x20u, 0x80u, 0x20u, 0x20u, 0x80u, 0x80u, 0x20u, 0x20u,
        0xf0u, 0xf0u, 0x60u, 0x80u, 0x20u, 0x80u, 0xf0u, 0xf0u, 0x20u, 0x80u, 0x20u, 0x20u, 0x20u, 0xf0u, 0xf0u, 0x60u,
        0x60u, 0x20u, 0x60u, 0x80u, 0xf0u, 0xf0u, 0x20u, 0x20u, 0xf0u, 0xf0u, 0xf0u, 0xf0u, 0xf0u, 0x20u, 0x20u, 0xf0u,
        0x3fu, 0x38u, 0xf8u, 0xf3u, 0x8fu, 0x3fu, 0xf3u, 0xf8u, 0x8fu, 0x8fu, 0x6fu, 0x6fu, 0x6fu, 0x5fu, 0x3fu, 0x38u,
        0x3fu, 0x38u, 0x8fu, 0xf3u, 0x3fu, 0x38u, 0x6fu, 0xa8u, 0x53u, 0x8fu, 0x86u, 0x6au, 0x8fu, 0x5fu, 0xfau, 0xf8u,
        0x8fu, 0xf3u, 0x3fu, 0x5au, 0x6au, 0xa8u, 0x89u, 0xfau, 0xf6u, 0x3fu, 0xf8u, 0x5fu, 0xf3u, 0xf6u, 0xf6u, 0xf8u,
        0x3fu, 0xf3u, 0x5fu, 0x5fu, 0x5fu, 0x8fu, 0x5fu, 0xafu, 0x5fu, 0xafu, 0x8fu, 0xdfu, 0xf3u, 0xcfu, 0x3fu, 0x38u,
    };

    int32 skip_packed = gather_int(skip_table, part_id);
    skips[0] = 0;
    skips[1] = skip_packed >> 4;
    skips[2] = skip_packed & 15;
}

// Subset statistics for principal component analysis

// Store ten sums of channel products, four channel sums and the pixel count.
// These quantities are additive, so the other half of a split costs only a subtraction.
inline void compute_stats_masked(
    float stats[15],
    float block[64],
    int32 mask,
    uniform int32 channels)
{
    for (uniform int32 i = 0; i < 15; i++)
    {
        stats[i] = 0;
    }

    for (uniform int32 k = 0; k < 16; k++)
    {
        float weight = (mask >> k) & 1;
        float r = block[k] * weight;
        float g = block[k + 16] * weight;
        float b = block[k + 32] * weight;

        stats[14] += weight;
        stats[10] += r;
        stats[11] += g;
        stats[12] += b;

        stats[0] += r * r;
        stats[1] += r * g;
        stats[2] += r * b;
        stats[4] += g * g;
        stats[5] += g * b;
        stats[7] += b * b;

        if (channels == 4)
        {
            float a = block[k + 48] * weight;
            stats[13] += a;
            stats[3] += r * a;
            stats[6] += g * a;
            stats[8] += b * a;
            stats[9] += a * a;
        }
    }
}

inline void covar_from_stats(
    float covar[10],
    float stats[15],
    uniform int32 channels)
{
    covar[0] = stats[0] - stats[10 + 0] * stats[10 + 0] / stats[14];
    covar[1] = stats[1] - stats[10 + 0] * stats[10 + 1] / stats[14];
    covar[2] = stats[2] - stats[10 + 0] * stats[10 + 2] / stats[14];

    covar[4] = stats[4] - stats[10 + 1] * stats[10 + 1] / stats[14];
    covar[5] = stats[5] - stats[10 + 1] * stats[10 + 2] / stats[14];

    covar[7] = stats[7] - stats[10 + 2] * stats[10 + 2] / stats[14];

    if (channels == 4)
    {
        covar[3] = stats[3] - stats[10 + 0] * stats[10 + 3] / stats[14];
        covar[6] = stats[6] - stats[10 + 1] * stats[10 + 3] / stats[14];
        covar[8] = stats[8] - stats[10 + 2] * stats[10 + 3] / stats[14];
        covar[9] = stats[9] - stats[10 + 3] * stats[10 + 3] / stats[14];
    }
    else
    {
        covar[3] = covar[6] = covar[8] = covar[9] = 0;
    }
}

inline void compute_covar_dc_masked(
    float covar[10],
    float dc[4],
    float block[64],
    int32 mask,
    uniform int32 channels)
{
    float stats[15];
    compute_stats_masked(stats, block, mask, channels);

    covar_from_stats(covar, stats, channels);
    for (uniform int32 p = 0; p < channels; p++)
    {
        dc[p] = stats[10 + p] / stats[14];
    }
}

static void block_pca_axis(
    float axis[4],
    float dc[4],
    float block[64],
    int32 mask,
    uniform int32 channels)
{
    uniform const int32 power_iterations = 8;

    float covar[10];
    compute_covar_dc_masked(covar, dc, block, mask, channels);

    float inv_var = 1.0 / (256 * 256);
    for (uniform int32 k = 0; k < 10; k++)
    {
        covar[k] *= inv_var;
    }

    float eps = sq(0.001);
    covar[0] += eps;
    covar[4] += eps;
    covar[7] += eps;
    covar[9] += eps;

    compute_axis(axis, covar, power_iterations, channels, eps);
}

static void block_segment_core(
    float ep[],
    float block[64],
    int32 mask,
    uniform int32 channels)
{
    float axis[4];
    float dc[4];
    block_pca_axis(axis, dc, block, mask, channels);

    float ext[2];
    ext[0] = FLT_MAX;
    ext[1] = -FLT_MAX;

    for (uniform int32 k = 0; k < 16; k++)
    {
        float dot = 0;
        for (uniform int32 p = 0; p < channels; p++)
        {
            dot += axis[p] * (block[16 * p + k] - dc[p]);
        }

        bool included = ((mask >> k) & 1) != 0;
        ext[0] = select(included, min(ext[0], dot), ext[0]);
        ext[1] = select(included, max(ext[1], dot), ext[1]);
    }

    // Keep a minimum span for a nearly constant subset.
    if (ext[1] - ext[0] < 1.0f)
    {
        ext[0] -= 0.5f;
        ext[1] += 0.5f;
    }

    for (uniform int32 i = 0; i < 2; i++)
    {
        for (uniform int32 p = 0; p < channels; p++)
        {
            ep[4 * i + p] = ext[i] * axis[p] + dc[p];
        }
        if (channels == 3)
        {
            ep[4 * i + 3] = 255;
        }
    }
}

static void block_segment(
    float ep[],
    float block[64],
    int32 mask,
    uniform int32 channels)
{
    block_segment_core(ep, block, mask, channels);

    for (uniform int32 i = 0; i < 2; i++)
    {
        for (uniform int32 p = 0; p < channels; p++)
        {
            ep[4 * i + p] = clamp(ep[4 * i + p], 0, 255);
        }
    }
}

// Estimate the squared error left after fitting a line through the mean.
// Subtract the variation along the principal axis from the total variation (the trace).
static float get_pca_bound(
    float covar[10],
    uniform int32 channels)
{
    uniform const int32 power_iterations = 4;

    float inv_var = 1.0 / (256 * 256);
    for (uniform int32 k = 0; k < 10; k++)
    {
        covar[k] *= inv_var;
    }

    float eps = sq(0.001);
    covar[0] += eps;
    covar[4] += eps;
    covar[7] += eps;

    float axis[4];
    compute_axis(axis, covar, power_iterations, channels, eps);

    float vec[4];
    multiply_covariance(vec, covar, axis, channels);

    float sq_sum = 0.0f;
    for (uniform int32 p = 0; p < channels; p++)
    {
        sq_sum += sq(vec[p]);
    }
    float lambda = sqrt(sq_sum);

    float bound = covar[0] + covar[4] + covar[7];
    if (channels == 4)
    {
        bound += covar[9];
    }
    bound -= lambda;
    bound = max(bound, 0.0);

    return bound;
}

static float block_pca_bound_split(
    float block[64],
    int32 mask,
    float full_stats[15],
    uniform int32 channels)
{
    float stats[15];
    compute_stats_masked(stats, block, mask, channels);

    float covar1[10];
    covar_from_stats(covar1, stats, channels);

    for (uniform int32 i = 0; i < 15; i++)
    {
        stats[i] = full_stats[i] - stats[i];
    }

    float covar2[10];
    covar_from_stats(covar2, stats, channels);

    float bound = 0.0f;
    bound += get_pca_bound(covar1, channels);
    bound += get_pca_bound(covar2, channels);

    return sqrt(bound) * 256;
}

// BC7 endpoint quantization

inline int32 unpack_to_byte(
    int32 v,
    uniform const int32 bits)
{
    assert(bits >= 4 && bits <= 8);
    uint32 high = (uint32)v << (8 - bits);
    return (int32)(high | (high >> bits));
}

static void quantize_endpoint_p_bits(
    int32 qep[],
    float ep[],
    uniform int32 mode,
    uniform int32 channels)
{
    uniform int32 bits = bc7_modes[mode].endpoint_bits;
    uniform int32 max_code = (1 << (bits + 1)) - 1;

    for (uniform int32 i = 0; i < 2; i++)
    {
        int32 qep_b[8];

        for (uniform int32 b = 0; b < 2; b++)
        {
            for (uniform int32 p = 0; p < 4; p++)
            {
                int32 v = (int32)((ep[i * 4 + p] / 255.0f * max_code - b) / 2 + 0.5) * 2 + b;
                qep_b[b * 4 + p] = clamp(v, b, max_code - 1 + b);
            }
        }

        // Compare both P-bit choices in the decoded 8-bit color space.
        float err0 = 0.0f;
        float err1 = 0.0f;
        for (uniform int32 p = 0; p < channels; p++)
        {
            err0 += sq(ep[i * 4 + p] - unpack_to_byte(qep_b[p], bits + 1));
            err1 += sq(ep[i * 4 + p] - unpack_to_byte(qep_b[4 + p], bits + 1));
        }

        for (uniform int32 p = 0; p < 4; p++)
        {
            if (err0 < err1)
            {
                qep[i * 4 + p] = qep_b[p];
            }
            else
            {
                qep[i * 4 + p] = qep_b[4 + p];
            }
        }
    }
}

static void quantize_shared_p_bit(
    int32 qep[],
    float ep[])
{
    int32 qep_b[16];

    for (uniform int32 b = 0; b < 2; b++)
    {
        for (uniform int32 i = 0; i < 8; i++)
        {
            int32 v = ((int32)((ep[i] / 255.0f * 127.0f - b) / 2 + 0.5)) * 2 + b;
            qep_b[b * 8 + i] = clamp(v, b, 126 + b);
        }
    }

    float ep_b[16];
    for (uniform int32 k = 0; k < 16; k++)
    {
        ep_b[k] = unpack_to_byte(qep_b[k], 7);
    }

    float err0 = 0.0f;
    float err1 = 0.0f;
    for (uniform int32 j = 0; j < 2; j++)
    {
        for (uniform int32 p = 0; p < 3; p++)
        {
            err0 += sq(ep[j * 4 + p] - ep_b[0 + j * 4 + p]);
            err1 += sq(ep[j * 4 + p] - ep_b[8 + j * 4 + p]);
        }
    }

    for (uniform int32 i = 0; i < 8; i++)
    {
        if (err0 < err1)
        {
            qep[i] = qep_b[i];
        }
        else
        {
            qep[i] = qep_b[8 + i];
        }
    }
}

static void quantize_plain_endpoints(
    int32 qep[],
    float ep[],
    uniform int32 mode)
{
    uniform int32 bits = bc7_modes[mode].endpoint_bits;
    uniform int32 levels = 1 << bits;

    for (uniform int32 i = 0; i < 8; i++)
    {
        int32 v = ((int32)(ep[i] / 255.0f * (levels - 1) + 0.5));
        qep[i] = clamp(v, 0, levels - 1);
    }
}

static void quantize_bc7_endpoints(
    int32 qep[],
    float ep[],
    uniform int32 mode,
    uniform int32 channels)
{
    assert(mode >= 0 && mode < 8);
    uniform bc7_mode_info info = bc7_modes[mode];
    for (uniform int32 i = 0; i < info.subsets; i++)
    {
        uniform int32 offset = i * 8;
        if (mode == 1)
        {
            quantize_shared_p_bit(&qep[offset], &ep[offset]);
        }
        else if (info.p_bits != 0)
        {
            quantize_endpoint_p_bits(&qep[offset], &ep[offset], mode, channels);
        }
        else
        {
            quantize_plain_endpoints(&qep[offset], &ep[offset], mode);
        }
    }

    for (uniform int32 i = 0; i < 8 * info.subsets; i++)
    {
        ep[i] = unpack_to_byte(qep[i], info.endpoint_bits + info.p_bits);
    }
}

// BC6H and BC7 pixel indices

// Each subset occupies eight floats. Selecting among three pairs keeps the endpoints in registers.
inline float subset_endpoint(
    float ep[],
    int32 subset,
    uniform int32 pairs)
{
    float value = ep[0];
    if (pairs > 1)
    {
        value = select(subset == 1, ep[8], value);
    }
    if (pairs > 2)
    {
        value = select(subset == 2, ep[16], value);
    }
    return value;
}

inline float block_quant(
    uint32 qblock[2],
    float block[64],
    uniform int32 bits,
    float ep[],
    uint32 pattern,
    uniform int32 pairs,
    uniform int32 channels)
{
    float total_err = 0;
    uniform int32 levels = 1 << bits;
    for (uniform int32 k = 0; k < 2; k++)
    {
        qblock[k] = 0;
    }

    uint32 pattern_shifted = pattern;
    for (uniform int32 k = 0; k < 16; k++)
    {
        int32 subset = pattern_shifted & 3;
        pattern_shifted >>= 2;

        float base[4];
        float delta[4];
        float proj = 0;
        float div = 0;
        for (uniform int32 p = 0; p < channels; p++)
        {
            base[p] = subset_endpoint(&ep[p], subset, pairs);
            delta[p] = subset_endpoint(&ep[4 + p], subset, pairs) - base[p];
            proj += (block[k + p * 16] - base[p]) * delta[p];
            div += sq(delta[p]);
        }

        // Integer endpoints are either identical or at least one unit apart.
        proj /= max(div, 1.0f);

        // Use projection to pick two adjacent indices, then compare their decoded colors.
        int32 q1 = (int32)(proj * levels + 0.5);
        q1 = clamp(q1, 1, levels - 1);

        float err0 = 0;
        float err1 = 0;
        int32 w0 = unquant_weight(q1 - 1, bits);
        int32 w1 = unquant_weight(q1, bits);

        for (uniform int32 p = 0; p < channels; p++)
        {
            // Endpoints are integers up to 65535, so these weighted sums are exact in float.
            float offset = 64 * base[p] + 32;
            float dec_v0 = floor((offset + w0 * delta[p]) / 64);
            float dec_v1 = floor((offset + w1 * delta[p]) / 64);
            err0 += sq(dec_v0 - block[k + p * 16]);
            err1 += sq(dec_v1 - block[k + p * 16]);
        }

        float best_err = min(err0, err1);
        int32 best_q = select(err0 < err1, q1 - 1, q1);

        assert(best_q >= 0 && best_q <= levels - 1);

        // Keep one nibble per index until packing, even for 2-bit and 3-bit modes.
        qblock[k / 8] += ((uint32)best_q) << 4 * (k % 8);
        // HDR error can exceed int32. Round down in float to preserve whole-unit scoring.
        total_err += floor(best_err);
    }

    return total_err;
}

// For a fixed index q, the unscaled endpoint weights are levels - 1 - q and q.
// All channels share the same 2x2 least squares system.
static void opt_endpoints(
    float ep[],
    float block[64],
    uniform int32 bits,
    uint32 qblock[2],
    int32 mask,
    uniform int32 channels)
{
    uniform int32 levels = 1 << bits;
    if (channels == 3)
    {
        ep[3] = ep[7] = 255;
    }

    float atb1[4] = {0, 0, 0, 0};
    float sum_q = 0;
    float sum_qq = 0;
    float sum[5] = {0, 0, 0, 0, 0};

    for (uniform int32 k = 0; k < 16; k++)
    {
        float weight = (mask >> k) & 1;
        float q = (int32)((qblock[k / 8] >> (4 * (k % 8))) & 15) * weight;
        float x = (levels - 1) * weight - q;
        sum_q += q;
        sum_qq += q * q;
        sum[4] += weight;
        for (uniform int32 p = 0; p < channels; p++)
        {
            float sample = block[k + p * 16];
            sum[p] += weight * sample;
            atb1[p] += x * sample;
        }
    }

    float atb2[4];
    for (uniform int32 p = 0; p < channels; p++)
    {
        atb2[p] = (levels - 1) * sum[p] - atb1[p];
    }

    float c_xx = sum[4] * sq(levels - 1) - 2 * (levels - 1) * sum_q + sum_qq;
    float c_yy = sum_qq;
    float c_xy = (levels - 1) * sum_q - sum_qq;
    float determinant = c_xx * c_yy - c_xy * c_xy;
    float scale = (levels - 1) / max(determinant, 1.0f);

    for (uniform int32 p = 0; p < channels; p++)
    {
        ep[0 + p] = (atb1[p] * c_yy - atb2[p] * c_xy) * scale;
        ep[4 + p] = (atb2[p] * c_xx - atb1[p] * c_xy) * scale;
    }

    if (determinant == 0)
    {
        for (uniform int32 p = 0; p < channels; p++)
        {
            ep[0 + p] = sum[p] / sum[4];
            ep[4 + p] = ep[0 + p];
        }
    }
}

// BC7 mode and partition search

static float compute_opaque_err(
    float block[64],
    uniform int32 channels)
{
    if (channels == 3)
    {
        return 0;
    }
    float err = 0.0f;
    for (uniform int32 k = 0; k < 16; k++)
    {
        err += sq(block[48 + k] - 255);
    }

    return err;
}

static float evaluate_bc7_partition(
    int32 qep[24],
    uint32 qblock[2],
    float block[64],
    int32 part_id,
    uniform int32 mode)
{
    uint32 pattern = get_pattern(part_id);
    uniform int32 bits = bc7_modes[mode].index_bits;
    uniform int32 pairs = bc7_modes[mode].subsets;
    uniform int32 channels = bc7_modes[mode].channels;

    float ep[24];
    for (uniform int32 j = 0; j < pairs; j++)
    {
        int32 mask = get_pattern_mask(part_id, j);
        block_segment(&ep[j * 8], block, mask, channels);
    }

    quantize_bc7_endpoints(qep, ep, mode, channels);

    float total_err = block_quant(qblock, block, bits, ep, pattern, pairs, channels);
    return total_err;
}

static void encode_bc7_partitions(
    bc7_enc_state state[],
    uniform int32 mode,
    int32 part_list[],
    uniform int32 part_count)
{
    if (part_count == 0)
    {
        return;
    }
    uniform int32 bits = bc7_modes[mode].index_bits;
    uniform int32 pairs = bc7_modes[mode].subsets;
    uniform int32 channels = bc7_modes[mode].channels;

    int32 best_qep[24];
    uint32 best_qblock[2];
    int32 best_part_id = -1;
    float best_err = FLT_MAX;

    for (uniform int32 part = 0; part < part_count; part++)
    {
        int32 part_id = part_list[part] & 63;
        if (pairs == 3)
        {
            part_id += 64;
        }

        int32 qep[24];
        uint32 qblock[2];
        float err = evaluate_bc7_partition(qep, qblock, state->block, part_id, mode);

        if (err < best_err)
        {
            for (uniform int32 i = 0; i < 8 * pairs; i++)
            {
                best_qep[i] = qep[i];
            }
            for (uniform int32 k = 0; k < 2; k++)
            {
                best_qblock[k] = qblock[k];
            }
            best_part_id = part_id;
            best_err = err;
        }
    }

    // Refine only the winning partition, alternating between fitting endpoints and choosing indices.
    uniform int32 refine_iterations = state->settings.refine_iterations[mode];
    for (uniform int32 iteration = 0; iteration < refine_iterations; iteration++)
    {
        float ep[24];
        for (uniform int32 j = 0; j < pairs; j++)
        {
            int32 mask = get_pattern_mask(best_part_id, j);
            opt_endpoints(&ep[j * 8], state->block, bits, best_qblock, mask, channels);
        }

        int32 qep[24];
        uint32 qblock[2];

        quantize_bc7_endpoints(qep, ep, mode, channels);

        uint32 pattern = get_pattern(best_part_id);
        float err = block_quant(qblock, state->block, bits, ep, pattern, pairs, channels);

        if (err < best_err)
        {
            for (uniform int32 i = 0; i < 8 * pairs; i++)
            {
                best_qep[i] = qep[i];
            }
            for (uniform int32 k = 0; k < 2; k++)
            {
                best_qblock[k] = qblock[k];
            }
            best_err = err;
        }
    }

    if (mode != 7)
    {
        best_err += state->opaque_err;
    }

    if (best_err < state->best_err)
    {
        state->best_err = best_err;
        pack_bc7_partitions(state->best_data, best_qep, best_qblock, best_part_id, mode);
    }
}

static void partial_sort_list(
    int32 list[],
    uniform int32 length,
    uniform int32 partial_count)
{
    for (uniform int32 k = 0; k < partial_count; k++)
    {
        int32 best_idx = k;
        int32 best_value = list[k];
        for (uniform int32 i = k + 1; i < length; i++)
        {
            if (best_value > list[i])
            {
                best_value = list[i];
                best_idx = i;
            }
        }

        scatter_int(list, best_idx, list[k]);
        list[k] = best_value;
    }
}

static void bc7_enc_mode02(
    bc7_enc_state state[])
{
    int32 part_list[64];
    for (uniform int32 part = 0; part < 64; part++)
    {
        part_list[part] = part;
    }

    encode_bc7_partitions(state, 0, part_list, 16);
    if (!state->settings.skip_mode2)
    {
        encode_bc7_partitions(state, 2, part_list, 64);
    }
}

static void bc7_enc_mode13(
    bc7_enc_state state[])
{
    if (state->settings.fast_skip_threshold_mode1 == 0 && state->settings.fast_skip_threshold_mode3 == 0)
    {
        return;
    }

    float full_stats[15];
    compute_stats_masked(full_stats, state->block, -1, 3);

    // The low six bits carry the partition ID and break ties between equal error estimates.
    int32 part_list[64];
    for (uniform int32 part = 0; part < 64; part++)
    {
        int32 mask = get_pattern_mask(part + 0, 0);
        float bound12 = block_pca_bound_split(state->block, mask, full_stats, 3);
        int32 bound = (int32)(bound12);
        part_list[part] = part + bound * 64;
    }

    partial_sort_list(
        part_list, 64, max(state->settings.fast_skip_threshold_mode1, state->settings.fast_skip_threshold_mode3));
    encode_bc7_partitions(state, 1, part_list, state->settings.fast_skip_threshold_mode1);
    encode_bc7_partitions(state, 3, part_list, state->settings.fast_skip_threshold_mode3);
}

static void bc7_enc_mode7(
    bc7_enc_state state[])
{
    if (state->settings.fast_skip_threshold_mode7 == 0)
    {
        return;
    }

    float full_stats[15];
    compute_stats_masked(full_stats, state->block, -1, state->settings.channels);

    int32 part_list[64];
    for (uniform int32 part = 0; part < 64; part++)
    {
        int32 mask = get_pattern_mask(part + 0, 0);
        float bound12 = block_pca_bound_split(state->block, mask, full_stats, state->settings.channels);
        int32 bound = (int32)(bound12);
        part_list[part] = part + bound * 64;
    }

    partial_sort_list(part_list, 64, state->settings.fast_skip_threshold_mode7);
    encode_bc7_partitions(state, 7, part_list, state->settings.fast_skip_threshold_mode7);
}

static void channel_quant_dequant(
    int32 qep[2],
    float ep[2],
    uniform int32 endpoint_bits)
{
    uniform int32 endpoint_levels = 1 << endpoint_bits;

    for (uniform int32 i = 0; i < 2; i++)
    {
        int32 v = ((int32)(ep[i] / 255.0f * (endpoint_levels - 1) + 0.5));
        qep[i] = clamp(v, 0, endpoint_levels - 1);
        ep[i] = unpack_to_byte(qep[i], endpoint_bits);
    }
}

static void channel_opt_endpoints(
    float ep[2],
    float block[16],
    uniform int32 bits,
    uint32 qblock[2])
{
    uniform int32 levels = 1 << bits;

    float atb1 = 0;
    float sum_q = 0;
    float sum_qq = 0;
    float sum = 0;

    for (uniform int32 k1 = 0; k1 < 2; k1++)
    {
        uint32 qbits_shifted = qblock[k1];
        for (uniform int32 k2 = 0; k2 < 8; k2++)
        {
            uniform int32 k = k1 * 8 + k2;
            float q = (int32)(qbits_shifted & 15);
            qbits_shifted >>= 4;

            int32 x = (levels - 1) - q;

            sum_q += q;
            sum_qq += q * q;

            sum += block[k];
            atb1 += x * block[k];
        }
    }

    float atb2 = (levels - 1) * sum - atb1;

    float c_xx = 16 * sq(levels - 1) - 2 * (levels - 1) * sum_q + sum_qq;
    float c_yy = sum_qq;
    float c_xy = (levels - 1) * sum_q - sum_qq;
    float determinant = c_xx * c_yy - c_xy * c_xy;
    float scale = (levels - 1) / max(determinant, 1.0f);

    ep[0] = (atb1 * c_yy - atb2 * c_xy) * scale;
    ep[1] = (atb2 * c_xx - atb1 * c_xy) * scale;

    ep[0] = clamp(ep[0], 0, 255);
    ep[1] = clamp(ep[1], 0, 255);

    if (determinant == 0)
    {
        ep[0] = sum / 16;
        ep[1] = ep[0];
    }
}

static float channel_opt_quant(
    uint32 qblock[2],
    float block[16],
    uniform int32 bits,
    float ep[])
{
    uniform int32 levels = 1 << bits;

    qblock[0] = 0;
    qblock[1] = 0;

    float total_err = 0;

    for (uniform int32 k = 0; k < 16; k++)
    {
        float proj = (block[k] - ep[0]) / (ep[1] - ep[0] + 0.001f);

        int32 q1 = (int32)(proj * levels + 0.5);
        q1 = clamp(q1, 1, levels - 1);

        float err0 = 0;
        float err1 = 0;
        int32 w0 = unquant_weight(q1 - 1, bits);
        int32 w1 = unquant_weight(q1, bits);

        float dec_v0 = (int32)(((64 - w0) * ep[0] + w0 * ep[1] + 32) / 64);
        float dec_v1 = (int32)(((64 - w1) * ep[0] + w1 * ep[1] + 32) / 64);
        err0 += sq(dec_v0 - block[k]);
        err1 += sq(dec_v1 - block[k]);

        int32 best_err = err1;
        int32 best_q = q1;
        if (err0 < err1)
        {
            best_err = err0;
            best_q = q1 - 1;
        }

        qblock[k / 8] += ((uint32)best_q) << 4 * (k % 8);
        total_err += best_err;
    }

    return total_err;
}

static float opt_channel(
    bc7_enc_state state[],
    uint32 qblock[2],
    int32 qep[2],
    float block[16],
    uniform int32 bits,
    uniform int32 endpoint_bits)
{
    float ep[2] = {255, 0};

    for (uniform int32 k = 0; k < 16; k++)
    {
        ep[0] = min(ep[0], block[k]);
        ep[1] = max(ep[1], block[k]);
    }

    channel_quant_dequant(qep, ep, endpoint_bits);
    float err = channel_opt_quant(qblock, block, bits, ep);

    uniform const int32 refine_iterations = state->settings.refine_iterations_channel;
    for (uniform int32 i = 0; i < refine_iterations; i++)
    {
        channel_opt_endpoints(ep, block, bits, qblock);
        channel_quant_dequant(qep, ep, endpoint_bits);
        err = channel_opt_quant(qblock, block, bits, ep);
    }

    return err;
}

static void bc7_enc_mode45_candidate(
    bc7_enc_state state[],
    mode45_parameters best_candidate[],
    float best_err[],
    uniform int32 mode,
    uniform int32 rotation,
    uniform int32 swap_indices)
{
    uniform int32 bits = bc7_modes[mode].index_bits;
    uniform int32 alpha_index_bits = bc7_modes[mode].alpha_index_bits;
    uniform int32 alpha_endpoint_bits = bc7_modes[mode].alpha_endpoint_bits;
    if (swap_indices == 1)
    {
        bits = bc7_modes[mode].alpha_index_bits;
        alpha_index_bits = bc7_modes[mode].index_bits;
    }

    // Rotation gives one channel its own index stream. Alpha takes its place in the color fit.
    float block[48];
    for (uniform int32 k = 0; k < 16; k++)
    {
        for (uniform int32 p = 0; p < 3; p++)
        {
            block[k + p * 16] = state->block[k + p * 16];
        }

        if (rotation < 3)
        {
            if (state->settings.channels == 4)
            {
                block[k + rotation * 16] = state->block[k + 3 * 16];
            }
            if (state->settings.channels == 3)
            {
                block[k + rotation * 16] = 255;
            }
        }
    }

    float ep[8];
    block_segment(ep, block, -1, 3);

    int32 qep[8];
    quantize_bc7_endpoints(qep, ep, mode, 3);

    uint32 qblock[2];
    float err = block_quant(qblock, block, bits, ep, 0, 1, 3);

    uniform int32 refine_iterations = state->settings.refine_iterations[mode];
    for (uniform int32 i = 0; i < refine_iterations; i++)
    {
        opt_endpoints(ep, block, bits, qblock, -1, 3);
        quantize_bc7_endpoints(qep, ep, mode, 3);
        err = block_quant(qblock, block, bits, ep, 0, 1, 3);
    }

    int32 alpha_endpoints[2];
    uint32 alpha_indices[2];
    err += opt_channel(
        state, alpha_indices, alpha_endpoints, &state->block[rotation * 16], alpha_index_bits, alpha_endpoint_bits);

    if (err < *best_err)
    {
        swap_arrays(best_candidate->qep, qep, 8);
        swap_arrays(best_candidate->qblock, qblock, 2);
        swap_arrays(best_candidate->alpha_endpoints, alpha_endpoints, 2);
        swap_arrays(best_candidate->alpha_indices, alpha_indices, 2);
        best_candidate->rotation = rotation;
        best_candidate->swap_indices = swap_indices;
        *best_err = err;
    }
}

static void bc7_enc_mode45(
    bc7_enc_state state[])
{
    mode45_parameters best_candidate;
    float best_err = state->best_err;

    memset(&best_candidate, 0, sizeof(mode45_parameters));

    // Mode 4 can give the extra index bit to either stream. Mode 5 uses two bits for both.
    uniform int32 first_channel = state->settings.mode45_first_channel;
    for (uniform int32 p = first_channel; p < state->settings.channels; p++)
    {
        bc7_enc_mode45_candidate(state, &best_candidate, &best_err, 4, p, 0);
        bc7_enc_mode45_candidate(state, &best_candidate, &best_err, 4, p, 1);
    }

    if (best_err < state->best_err)
    {
        state->best_err = best_err;
        pack_bc7_mode45(state->best_data, &best_candidate, 4);
    }

    for (uniform int32 p = first_channel; p < state->settings.channels; p++)
    {
        bc7_enc_mode45_candidate(state, &best_candidate, &best_err, 5, p, 0);
    }

    if (best_err < state->best_err)
    {
        state->best_err = best_err;
        pack_bc7_mode45(state->best_data, &best_candidate, 5);
    }
}

static void bc7_enc_mode6(
    bc7_enc_state state[])
{
    uniform int32 mode = 6;
    uniform int32 bits = 4;
    float ep[8];
    block_segment(ep, state->block, -1, state->settings.channels);

    int32 qep[8];
    quantize_bc7_endpoints(qep, ep, mode, state->settings.channels);

    uint32 qblock[2];
    float err = block_quant(qblock, state->block, bits, ep, 0, 1, state->settings.channels);

    uniform int32 refine_iterations = state->settings.refine_iterations[mode];
    for (uniform int32 i = 0; i < refine_iterations; i++)
    {
        opt_endpoints(ep, state->block, bits, qblock, -1, state->settings.channels);
        quantize_bc7_endpoints(qep, ep, mode, state->settings.channels);
        err = block_quant(qblock, state->block, bits, ep, 0, 1, state->settings.channels);
    }

    if (err < state->best_err)
    {
        state->best_err = err;
        pack_bc7_mode6(state->best_data, qep, qblock);
    }
}

// BC6H and BC7 index packing

// The decoder assumes a zero high bit at each anchor. Swapping endpoints and
// reversing every index in the subset preserves the colors and clears that bit.
static void orient_endpoints(
    int32 qep[],
    uniform int32 channels,
    uint32 qblock[2],
    uniform int32 bits)
{
    uniform int32 levels = 1 << bits;
    if ((qblock[0] & 15) >= levels / 2)
    {
        swap_arrays(&qep[0], &qep[channels], channels);

        for (uniform int32 k = 0; k < 2; k++)
        {
            qblock[k] = (uint32)(0x11111111 * (levels - 1)) - qblock[k];
        }
    }

    assert((qblock[0] & 15) < levels / 2);
}

static int32 orient_partition_endpoints(
    int32 qep[],
    uint32 qblock[2],
    uniform int32 bits,
    uniform int32 pairs,
    int32 part_id)
{
    // Record one bit per pixel so pack_indices can reverse all affected indices together.
    int32 flips = 0;
    uniform int32 levels = 1 << bits;
    int32 skips[3];
    get_skips(skips, part_id);

    for (uniform int32 j = 0; j < pairs; j++)
    {
        int32 k0 = skips[j];
        int32 q = ((gather_uint(qblock, k0 >> 3) << (28 - (k0 & 7) * 4)) >> 28);

        if (q >= levels / 2)
        {
            swap_arrays(&qep[8 * j], &qep[8 * j + 4], 4);
            uint32 pmask = get_pattern_mask(part_id, j);
            flips |= pmask;
        }
    }

    return flips;
}

static void put_bits(
    uint32 data[5],
    uniform int32* uniform pos,
    uniform int32 bits,
    uint32 v)
{
    assert(v < (1u << bits));
    data[*pos / 32] |= v << (*pos % 32);
    if (*pos % 32 + bits > 32)
    {
        data[*pos / 32 + 1] |= v >> (32 - *pos % 32);
    }
    *pos += bits;
}

inline void remove_anchor_bit(
    uint32 data[5],
    int32 bit)
{
    // Split the mask at bit 16. A varying shift by 31 can raise FE_INVALID
    // when ISPC implements the shift with a multiplier on SSE2 or AVX.
    uint32 mask = (1u << (bit & 15)) - 1u;
    mask = select((bit & 16) != 0, (mask << 16) | 0xffffu, mask);

    // Storing only the first 128 bits already drops any anchor beyond the payload.
    if (bit < 96)
    {
        assert(bit >= 64);

        uint32 shifted = (data[2] >> 1) | (data[3] << 31);
        data[2] = (mask & data[2]) | (~mask & shifted);
        data[3] = (data[3] >> 1) | (data[4] << 31);
        data[4] = data[4] >> 1;
    }
    else if (bit < 128)
    {
        uint32 shifted = (data[3] >> 1) | (data[4] << 31);
        data[3] = (mask & data[3]) | (~mask & shifted);
        data[4] = data[4] >> 1;
    }
}

inline void pack_indices(
    uint32 data[5],
    uniform int32* uniform pos,
    uint32 qblock[2],
    uniform int32 bits,
    int32 flips)
{
    uniform uint32 max_index = (1u << bits) - 1;
    uniform uint32 mask = 0x1111u * max_index;
    for (uniform int32 group = 0; group < 4; group++)
    {
        uint32 indices = qblock[group / 2] >> (16 * (group % 2));
        // Spread four flip flags across four nibbles, then fill the used bits of each flagged index.
        uint32 flip_bits = pdep32((uint32)flips >> (4 * group), 0x1111u);
        indices ^= flip_bits * max_index;
        if (group == 0)
        {
            // Pixel zero is always an anchor, so omit its high bit as we compact the indices.
            put_bits(data, pos, 4 * bits - 1, pext32(indices, mask ^ (1u << (bits - 1))));
        }
        else
        {
            put_bits(data, pos, 4 * bits, pext32(indices, mask));
        }
    }
}

static void remove_partition_anchor_bits(
    uint32 data[5],
    uniform int32 bits,
    uniform int32 pairs,
    int32 part_id)
{
    int32 skips[3];
    get_skips(skips, part_id);

    // Remove the highest bit first so the remaining anchor positions stay valid.
    if (pairs > 2 && skips[1] < skips[2])
    {
        swap_values(skips[1], skips[2]);
    }

    for (uniform int32 j = 1; j < pairs; j++)
    {
        int32 anchor_bit = 127 + (pairs - 1) - (15 - skips[j]) * bits;
        remove_anchor_bit(data, anchor_bit);
    }
}

// BC7 bit packing

static void pack_bc7_partitions(
    uint32 data[5],
    int32 qep[],
    uint32 qblock[2],
    int32 part_id,
    uniform int32 mode)
{
    uniform int32 bits = bc7_modes[mode].index_bits;
    uniform int32 pairs = bc7_modes[mode].subsets;
    uniform int32 channels = bc7_modes[mode].channels;

    int32 flips = orient_partition_endpoints(qep, qblock, bits, pairs, part_id);

    for (uniform int32 k = 0; k < 5; k++)
    {
        data[k] = 0;
    }
    uniform int32 pos = 0;

    // The mode prefix is a run of zero bits followed by a one.
    put_bits(data, &pos, mode + 1, 1 << mode);

    // Mode 0 can select only the first 16 three-subset partitions.
    if (mode == 0)
    {
        put_bits(data, &pos, 4, part_id & 15);
    }
    else
    {
        put_bits(data, &pos, 6, part_id & 63);
    }

    // The bitstream groups endpoints by channel and stores their P-bits separately.
    for (uniform int32 p = 0; p < channels; p++)
    {
        for (uniform int32 j = 0; j < pairs * 2; j++)
        {
            int32 value = qep[j * 4 + p] >> bc7_modes[mode].p_bits;
            put_bits(data, &pos, bc7_modes[mode].endpoint_bits, value);
        }
    }

    if (mode == 1)
    {
        for (uniform int32 j = 0; j < 2; j++)
        {
            put_bits(data, &pos, 1, qep[j * 8] & 1);
        }
    }
    else if (bc7_modes[mode].p_bits != 0)
    {
        for (uniform int32 j = 0; j < pairs * 2; j++)
        {
            put_bits(data, &pos, 1, qep[j * 4] & 1);
        }
    }

    pack_indices(data, &pos, qblock, bits, flips);
    remove_partition_anchor_bits(data, bits, pairs, part_id);
}

static void pack_bc7_mode45(
    uint32 data[5],
    mode45_parameters params[],
    uniform int32 mode)
{
    mode45_parameters candidate = *params;
    int32 rotation = candidate.rotation;
    int32 swap_indices = candidate.swap_indices;

    uniform int32 bits = bc7_modes[mode].index_bits;
    uniform int32 alpha_index_bits = bc7_modes[mode].alpha_index_bits;
    uniform int32 endpoint_bits = bc7_modes[mode].endpoint_bits;
    uniform int32 alpha_endpoint_bits = bc7_modes[mode].alpha_endpoint_bits;

    if (!swap_indices)
    {
        orient_endpoints(candidate.qep, 4, candidate.qblock, bits);
        orient_endpoints(candidate.alpha_endpoints, 1, candidate.alpha_indices, alpha_index_bits);
    }
    else
    {
        swap_arrays(candidate.qblock, candidate.alpha_indices, 2);
        orient_endpoints(candidate.alpha_endpoints, 1, candidate.qblock, bits);
        orient_endpoints(candidate.qep, 4, candidate.alpha_indices, alpha_index_bits);
    }

    for (uniform int32 k = 0; k < 5; k++)
    {
        data[k] = 0;
    }
    uniform int32 pos = 0;

    put_bits(data, &pos, mode + 1, 1 << mode);

    // Internal channels are RGBA. The bitstream numbers the separate channel in ARGB order.
    put_bits(data, &pos, 2, (rotation + 1) & 3);

    if (mode == 4)
    {
        put_bits(data, &pos, 1, swap_indices);
    }

    for (uniform int32 p = 0; p < 3; p++)
    {
        put_bits(data, &pos, endpoint_bits, candidate.qep[0 + p]);
        put_bits(data, &pos, endpoint_bits, candidate.qep[4 + p]);
    }

    put_bits(data, &pos, alpha_endpoint_bits, candidate.alpha_endpoints[0]);
    put_bits(data, &pos, alpha_endpoint_bits, candidate.alpha_endpoints[1]);

    pack_indices(data, &pos, candidate.qblock, bits, 0);
    pack_indices(data, &pos, candidate.alpha_indices, alpha_index_bits, 0);
}

static void pack_bc7_mode6(
    uint32 data[5],
    int32 qep[8],
    uint32 qblock[2])
{
    orient_endpoints(qep, 4, qblock, 4);

    for (uniform int32 k = 0; k < 5; k++)
    {
        data[k] = 0;
    }
    uniform int32 pos = 0;

    put_bits(data, &pos, 7, 64);

    for (uniform int32 p = 0; p < 4; p++)
    {
        put_bits(data, &pos, 7, qep[0 + p] >> 1);
        put_bits(data, &pos, 7, qep[4 + p] >> 1);
    }

    // Each endpoint shares its low bit across all four channels.
    put_bits(data, &pos, 1, qep[0] & 1);
    put_bits(data, &pos, 1, qep[4] & 1);

    pack_indices(data, &pos, qblock, 4, 0);
}

// BC7 core

inline void compress_block_bc7_core(
    bc7_enc_state state[])
{
    if (state->settings.mode_selection[0])
    {
        bc7_enc_mode02(state);
    }
    if (state->settings.mode_selection[1])
    {
        bc7_enc_mode13(state);
        bc7_enc_mode7(state);
    }
    if (state->settings.mode_selection[2])
    {
        bc7_enc_mode45(state);
    }
    if (state->settings.mode_selection[3])
    {
        bc7_enc_mode6(state);
    }
}

inline void compress_block_bc7(
    uniform const rgba_surface src[],
    uniform int32 first_block,
    uniform int32 remaining,
    uniform uint8 dst[],
    uniform const bc7_enc_settings settings[])
{
    bc7_enc_state state_storage;
    varying bc7_enc_state* uniform state = &state_storage;

    state->settings = *settings;
    load_block_rgba8(state->block, src, first_block, 4);
    state->best_err = FLT_MAX;
    state->opaque_err = compute_opaque_err(state->block, state->settings.channels);

    compress_block_bc7_core(state);

    store_block(dst, first_block, remaining, state->best_data, 4);
}

// BC6H encoding

struct bc6h_enc_settings
{
    bool slow_mode;
    bool fast_mode;
    int32 refine_iterations_1p;
    int32 refine_iterations_2p;
    int32 fast_skip_threshold;
};

struct bc6h_enc_state
{
    float block[64];

    float best_err;
    uint32 best_data[5]; // The fifth word holds overflow until we remove the anchor bits.

    int32 part_list[32];
    float rgb_bounds[6];
    float max_span;
    int32 max_span_idx;

    int32 mode;
    int32 epb;
    int32 qbounds[8];

    uniform bc6h_enc_settings settings;
};

static void pack_bc6h_two_subsets(
    uint32 data[5],
    int32 qep[],
    uint32 qblock[2],
    int32 part_id,
    int32 mode);

static void pack_bc6h_one_subset(
    uint32 data[5],
    int32 qep[8],
    uint32 qblock[2],
    int32 mode);

// BC6H format data

inline uniform int32 get_mode_prefix(
    uniform int32 mode)
{
    static uniform const int32 mode_prefix_table[] = {0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15};

    return mode_prefix_table[mode];
}

// Each entry estimates the channel span a mode can cover without overflowing its signed deltas.
// Modes 3, 4, 7 and 8 inherit the span of their red-channel variant (2 or 6).
inline uniform float get_span(
    uniform int32 mode)
{
    static uniform const float span_table[] = {
        0.9 * 0xFFFF / 64, // Mode 0
        0.9 * 0xFFFF / 4, // Mode 1
        0.8 * 0xFFFF / 256, // Modes 2 to 4
        -1,
        -1,
        0.9 * 0xFFFF / 32, // Mode 5
        0.9 * 0xFFFF / 16, // Modes 6 to 8
        -1,
        -1,
        0xFFFF, // Mode 9 stores absolute endpoints.
        0xFFFF, // Mode 10 stores absolute endpoints.
        0.95 * 0xFFFF / 8, // Mode 11
        0.95 * 0xFFFF / 32, // Mode 12
        6, // Mode 13
    };

    uniform int32 span = span_table[mode];
    assert(span > 0);
    return span;
}

inline uniform int32 get_mode_bits(
    uniform int32 mode)
{
    static uniform const int32 mode_bits_table[] = {
        10, 7, 11, -1, -1, 9, 8, -1, -1, 6, 10, 11, 12, 16,
    };

    uniform int32 mode_bits = mode_bits_table[mode];
    assert(mode_bits > 0);
    return mode_bits;
}

// BC6H endpoint quantization

inline int32 unpack_to_uf16(
    uint32 v,
    int32 bits)
{
    if (bits >= 15)
    {
        return v;
    }
    if (v == 0)
    {
        return 0;
    }
    if (v == (1 << bits) - 1)
    {
        return 0xFFFF;
    }

    return (v * 2 + 1) << (15 - bits);
}

static void ep_quant_bc6h(
    int32 qep[],
    float ep[],
    int32 bits,
    uniform int32 pairs)
{
    int32 levels = 1 << bits;

    for (uniform int32 i = 0; i < 2 * pairs; i++)
    {
        for (uniform int32 p = 0; p < 3; p++)
        {
            uniform int32 index = 4 * i + p;
            int32 v = (int32)(ep[index] / 65535.0f * (levels - 1) + 0.5f);
            qep[index] = clamp(v, 0, levels - 1);
        }
        qep[4 * i + 3] = 0;
    }
}

static void ep_dequant_bc6h(
    float ep[],
    int32 qep[],
    int32 bits,
    uniform int32 pairs)
{
    for (uniform int32 i = 0; i < 8 * pairs; i++)
    {
        ep[i] = unpack_to_uf16(qep[i], bits);
    }
}

static void ep_quant_dequant_bc6h(
    bc6h_enc_state state[],
    int32 qep[],
    float ep[],
    uniform int32 pairs)
{
    int32 bits = state->epb;
    ep_quant_bc6h(qep, ep, bits, pairs);

    for (uniform int32 i = 0; i < 2 * pairs; i++)
    {
        for (uniform int32 p = 0; p < 3; p++)
        {
            qep[i * 4 + p] = clamp(qep[i * 4 + p], state->qbounds[p], state->qbounds[4 + p]);
        }
    }

    ep_dequant_bc6h(ep, qep, bits, pairs);
}

// BC6H mode and partition search

static float bc6h_enc_2p_part_fast(
    bc6h_enc_state state[],
    int32 qep[16],
    uint32 qblock[2],
    int32 part_id)
{
    uint32 pattern = get_pattern(part_id);
    uniform int32 bits = 3;
    uniform int32 pairs = 2;
    uniform int32 channels = 3;

    float ep[16];
    for (uniform int32 j = 0; j < pairs; j++)
    {
        int32 mask = get_pattern_mask(part_id, j);
        block_segment_core(&ep[j * 8], state->block, mask, channels);
    }

    ep_quant_dequant_bc6h(state, qep, ep, 2);

    float total_err = block_quant(qblock, state->block, bits, ep, pattern, pairs, channels);
    return total_err;
}

static void bc6h_enc_2p(
    bc6h_enc_state state[])
{
    uniform int32 part_count = state->settings.fast_skip_threshold;
    if (part_count == 0)
    {
        return;
    }
    uniform int32 bits = 3;
    uniform int32 pairs = 2;
    uniform int32 channels = 3;

    int32 best_qep[24];
    uint32 best_qblock[2];
    int32 best_part_id = -1;
    float best_err = FLT_MAX;

    for (uniform int32 part = 0; part < part_count; part++)
    {
        int32 part_id = state->part_list[part] & 31;

        int32 qep[24];
        uint32 qblock[2];
        float err = bc6h_enc_2p_part_fast(state, qep, qblock, part_id);

        if (err < best_err)
        {
            for (uniform int32 i = 0; i < 8 * pairs; i++)
            {
                best_qep[i] = qep[i];
            }
            for (uniform int32 k = 0; k < 2; k++)
            {
                best_qblock[k] = qblock[k];
            }
            best_part_id = part_id;
            best_err = err;
        }
    }

    uniform int32 refine_iterations = state->settings.refine_iterations_2p;
    for (uniform int32 iteration = 0; iteration < refine_iterations; iteration++)
    {
        float ep[24];
        for (uniform int32 j = 0; j < pairs; j++)
        {
            int32 mask = get_pattern_mask(best_part_id, j);
            opt_endpoints(&ep[j * 8], state->block, bits, best_qblock, mask, channels);
        }

        int32 qep[24];
        uint32 qblock[2];
        ep_quant_dequant_bc6h(state, qep, ep, 2);

        uint32 pattern = get_pattern(best_part_id);
        float err = block_quant(qblock, state->block, bits, ep, pattern, pairs, channels);

        if (err < best_err)
        {
            for (uniform int32 i = 0; i < 8 * pairs; i++)
            {
                best_qep[i] = qep[i];
            }
            for (uniform int32 k = 0; k < 2; k++)
            {
                best_qblock[k] = qblock[k];
            }
            best_err = err;
        }
    }

    if (best_err < state->best_err)
    {
        state->best_err = best_err;
        pack_bc6h_two_subsets(state->best_data, best_qep, best_qblock, best_part_id, state->mode);
    }
}

static void bc6h_rank_partitions(
    bc6h_enc_state state[])
{
    float full_stats[15];
    compute_stats_masked(full_stats, state->block, -1, 3);

    for (uniform int32 part = 0; part < 32; part++)
    {
        int32 mask = get_pattern_mask(part, 0);
        float bound12 = block_pca_bound_split(state->block, mask, full_stats, 3);
        int32 bound = (int32)(bound12);
        state->part_list[part] = part + bound * 64;
    }

    partial_sort_list(state->part_list, 32, state->settings.fast_skip_threshold);
}

static void bc6h_enc_1p(
    bc6h_enc_state state[])
{
    float ep[8];
    block_segment_core(ep, state->block, -1, 3);

    int32 qep[8];
    ep_quant_dequant_bc6h(state, qep, ep, 1);

    uint32 qblock[2];
    float err = block_quant(qblock, state->block, 4, ep, 0, 1, 3);

    uniform int32 refine_iterations = state->settings.refine_iterations_1p;
    for (uniform int32 i = 0; i < refine_iterations; i++)
    {
        opt_endpoints(ep, state->block, 4, qblock, -1, 3);
        ep_quant_dequant_bc6h(state, qep, ep, 1);
        err = block_quant(qblock, state->block, 4, ep, 0, 1, 3);
    }

    if (err < state->best_err)
    {
        state->best_err = err;
        pack_bc6h_one_subset(state->best_data, qep, qblock, state->mode);
    }
}

inline void compute_qbounds(
    bc6h_enc_state state[],
    float rgb_span[3])
{
    float bounds[8];
    for (uniform int32 p = 0; p < 3; p++)
    {
        float middle = (state->rgb_bounds[p] + state->rgb_bounds[3 + p]) / 2;

        bounds[p] = middle - rgb_span[p] / 2;
        bounds[4 + p] = middle + rgb_span[p] / 2;
    }

    ep_quant_bc6h(state->qbounds, bounds, state->epb, 1);
}

static void compute_qbounds(
    bc6h_enc_state state[],
    float span)
{
    float rgb_span[3] = {span, span, span};
    compute_qbounds(state, rgb_span);
}

static void compute_qbounds2(
    bc6h_enc_state state[],
    float span,
    int32 max_span_idx)
{
    float rgb_span[3] = {span, span, span};
    for (uniform int32 p = 0; p < 3; p++)
    {
        if (p == max_span_idx)
        {
            rgb_span[p] *= 2;
        }
    }
    compute_qbounds(state, rgb_span);
}

static void bc6h_test_mode(
    bc6h_enc_state state[],
    uniform int32 mode,
    uniform bool enc,
    uniform float margin)
{
    uniform int32 mode_bits = get_mode_bits(mode);
    uniform float span = get_span(mode);
    float max_span = state->max_span;
    int32 max_span_idx = state->max_span_idx;

    if (max_span * margin > span)
    {
        return;
    }

    if (mode >= 10)
    {
        state->epb = mode_bits;
        state->mode = mode;

        compute_qbounds(state, span);
        if (enc)
        {
            bc6h_enc_1p(state);
        }
    }
    else if (mode <= 1 || mode == 5 || mode == 9)
    {
        state->epb = mode_bits;
        state->mode = mode;

        compute_qbounds(state, span);
        if (enc)
        {
            bc6h_enc_2p(state);
        }
    }
    else
    {
        state->epb = mode_bits;
        // Modes 2 to 4 and 6 to 8 give one extra delta bit to red, green or blue.
        // Assign it to the channel with the widest range in this block.
        state->mode = mode + max_span_idx;

        compute_qbounds2(state, span, max_span_idx);
        if (enc)
        {
            bc6h_enc_2p(state);
        }
    }
}

// BC6H bit packing

static int32 bit_at(
    int32 v,
    uniform int32 pos)
{
    return (v >> pos) & 1;
}

static uint32 reverse_bits(
    uint32 v,
    uniform int32 bits)
{
    if (bits == 2)
    {
        return (v >> 1) + (v & 1) * 2;
    }
    assert(bits == 6);
    v = (v & 0x5555) * 2 + ((v >> 1) & 0x5555);
    return (v >> 4) + ((v >> 2) & 3) * 4 + (v & 3) * 16;
}

// Each row [i] shows packed[i] from low to high bits. Only modes 0 and 1
// share the prefix word [0] with endpoint bits. A slice [a:b] starts at bit b.
// The digit in r0, g1 or b2 selects the endpoint. Modes 9 and 10 store absolute
// values. All other modes store the first endpoint and signed deltas from it.
static void bc6h_pack(
    uint32 packed[],
    int32 qep[],
    int32 mode)
{
    if (mode == 0)
    {
        int32 pred_qep[16];
        for (uniform int32 p = 0; p < 3; p++)
        {
            pred_qep[p] = qep[p];
            pred_qep[4 + p] = (qep[4 + p] - qep[p]) & 31;
            pred_qep[8 + p] = (qep[8 + p] - qep[p]) & 31;
            pred_qep[12 + p] = (qep[12 + p] - qep[p]) & 31;
        }

        for (uniform int32 i = 1; i < 4; i++)
        {
            for (uniform int32 p = 0; p < 3; p++)
            {
                assert(qep[i * 4 + p] - qep[p] <= 15);
                assert(-16 <= qep[i * 4 + p] - qep[p]);
            }
        }

        // [0] prefix[1:0] | g2[4] b2[4] b3[4]
        // [1] r0[9:0] | g0[9:0] | b0[9:0]
        // [2] r1[4:0] g3[4] g2[3:0] | g1[4:0] b3[0] g3[3:0] | b1[4:0] b3[1] b2[3:0]
        // [3] r2[4:0] b3[2] | r3[4:0] b3[3]
        uint32 pqep[10];

        pqep[4] = pred_qep[4] + (pred_qep[8 + 1] & 15) * 64;
        pqep[5] = pred_qep[5] + (pred_qep[12 + 1] & 15) * 64;
        pqep[6] = pred_qep[6] + (pred_qep[8 + 2] & 15) * 64;

        pqep[4] += bit_at(pred_qep[12 + 1], 4) << 5;
        pqep[5] += bit_at(pred_qep[12 + 2], 0) << 5;
        pqep[6] += bit_at(pred_qep[12 + 2], 1) << 5;

        pqep[8] = pred_qep[8] + bit_at(pred_qep[12 + 2], 2) * 32;
        pqep[9] = pred_qep[12] + bit_at(pred_qep[12 + 2], 3) * 32;

        packed[0] = get_mode_prefix(0);
        packed[0] += bit_at(pred_qep[8 + 1], 4) << 2;
        packed[0] += bit_at(pred_qep[8 + 2], 4) << 3;
        packed[0] += bit_at(pred_qep[12 + 2], 4) << 4;

        packed[1] = (pred_qep[2] << 20) + (pred_qep[1] << 10) + pred_qep[0];
        packed[2] = (pqep[6] << 20) + (pqep[5] << 10) + pqep[4];
        packed[3] = (pqep[9] << 6) + pqep[8];
    }
    else if (mode == 1)
    {
        int32 pred_qep[16];
        for (uniform int32 p = 0; p < 3; p++)
        {
            pred_qep[p] = qep[p];
            pred_qep[4 + p] = (qep[4 + p] - qep[p]) & 63;
            pred_qep[8 + p] = (qep[8 + p] - qep[p]) & 63;
            pred_qep[12 + p] = (qep[12 + p] - qep[p]) & 63;
        }

        for (uniform int32 i = 1; i < 4; i++)
        {
            for (uniform int32 p = 0; p < 3; p++)
            {
                assert(qep[i * 4 + p] - qep[p] <= 31);
                assert(-32 <= qep[i * 4 + p] - qep[p]);
            }
        }

        // [0] prefix[1:0] | g2[5] g3[4] g3[5]
        // [1] r0[6:0] b3[0] b3[1] b2[4] | g0[6:0] b2[5] b3[2] g2[4] | b0[6:0] b3[3] b3[5] b3[4]
        // [2] r1[5:0] g2[3:0] | g1[5:0] g3[3:0] | b1[5:0] b2[3:0]
        // [3] r2[5:0] | r3[5:0]
        uint32 pqep[8];

        pqep[0] = pred_qep[0];
        pqep[0] += bit_at(pred_qep[12 + 2], 0) << 7;
        pqep[0] += bit_at(pred_qep[12 + 2], 1) << 8;
        pqep[0] += bit_at(pred_qep[8 + 2], 4) << 9;

        pqep[1] = pred_qep[1];
        pqep[1] += bit_at(pred_qep[8 + 2], 5) << 7;
        pqep[1] += bit_at(pred_qep[12 + 2], 2) << 8;
        pqep[1] += bit_at(pred_qep[8 + 1], 4) << 9;

        pqep[2] = pred_qep[2];
        pqep[2] += bit_at(pred_qep[12 + 2], 3) << 7;
        pqep[2] += bit_at(pred_qep[12 + 2], 5) << 8;
        pqep[2] += bit_at(pred_qep[12 + 2], 4) << 9;

        pqep[4] = pred_qep[4] + (pred_qep[8 + 1] & 15) * 64;
        pqep[5] = pred_qep[5] + (pred_qep[12 + 1] & 15) * 64;
        pqep[6] = pred_qep[6] + (pred_qep[8 + 2] & 15) * 64;

        packed[0] = get_mode_prefix(1);
        packed[0] += bit_at(pred_qep[8 + 1], 5) << 2;
        packed[0] += bit_at(pred_qep[12 + 1], 4) << 3;
        packed[0] += bit_at(pred_qep[12 + 1], 5) << 4;

        packed[1] = (pqep[2] << 20) + (pqep[1] << 10) + pqep[0];
        packed[2] = (pqep[6] << 20) + (pqep[5] << 10) + pqep[4];
        packed[3] = (pred_qep[12] << 6) + pred_qep[8];
    }
    else if (mode == 2 || mode == 3 || mode == 4)
    {
        // Modes 2 to 4 share an 11-bit base and give one channel a fifth delta bit.
        int32 dqep[16];
        for (uniform int32 p = 0; p < 3; p++)
        {
            int32 mask = 15;
            if (p == mode - 2)
            {
                mask = 31;
            }
            dqep[p] = qep[p];
            dqep[4 + p] = (qep[4 + p] - qep[p]) & mask;
            dqep[8 + p] = (qep[8 + p] - qep[p]) & mask;
            dqep[12 + p] = (qep[12 + p] - qep[p]) & mask;
        }

        for (uniform int32 i = 1; i < 4; i++)
        {
            for (uniform int32 p = 0; p < 3; p++)
            {
                int32 bits = 4;
                if (p == mode - 2)
                {
                    bits = 5;
                }
                int32 limit = 1 << (bits - 1);
                int32 delta = qep[i * 4 + p] - qep[p];
                assert(-limit <= delta && delta < limit);
            }
        }

        uint32 pqep[10];

        pqep[0] = dqep[0] & 1023;
        pqep[1] = dqep[1] & 1023;
        pqep[2] = dqep[2] & 1023;

        pqep[4] = dqep[4] + (dqep[8 + 1] & 15) * 64;
        pqep[5] = dqep[5] + (dqep[12 + 1] & 15) * 64;
        pqep[6] = dqep[6] + (dqep[8 + 2] & 15) * 64;

        pqep[8] = dqep[8];
        pqep[9] = dqep[12];

        if (mode == 2)
        {
            // [1] r0[9:0] | g0[9:0] | b0[9:0]
            // [2] r1[4:0] r0[10] g2[3:0] | g1[3:0] g0[10] b3[0] g3[3:0] | b1[3:0] b0[10] b3[1] b2[3:0]
            // [3] r2[4:0] b3[2] | r3[4:0] b3[3]
            packed[0] = get_mode_prefix(2);

            pqep[5] += bit_at(dqep[0 + 1], 10) << 4;
            pqep[6] += bit_at(dqep[0 + 2], 10) << 4;

            pqep[4] += bit_at(dqep[0 + 0], 10) << 5;
            pqep[5] += bit_at(dqep[12 + 2], 0) << 5;
            pqep[6] += bit_at(dqep[12 + 2], 1) << 5;
            pqep[8] += bit_at(dqep[12 + 2], 2) << 5;
            pqep[9] += bit_at(dqep[12 + 2], 3) << 5;
        }
        if (mode == 3)
        {
            // [1] r0[9:0] | g0[9:0] | b0[9:0]
            // [2] r1[3:0] r0[10] g3[4] g2[3:0] | g1[4:0] g0[10] g3[3:0] | b1[3:0] b0[10] b3[1] b2[3:0]
            // [3] r2[3:0] b3[0] b3[2] | r3[3:0] g2[4] b3[3]
            packed[0] = get_mode_prefix(3);

            pqep[4] += bit_at(dqep[0 + 0], 10) << 4;
            pqep[6] += bit_at(dqep[0 + 2], 10) << 4;
            pqep[8] += bit_at(dqep[12 + 2], 0) << 4;
            pqep[9] += bit_at(dqep[8 + 1], 4) << 4;

            pqep[4] += bit_at(dqep[12 + 1], 4) << 5;
            pqep[5] += bit_at(dqep[0 + 1], 10) << 5;
            pqep[6] += bit_at(dqep[12 + 2], 1) << 5;
            pqep[8] += bit_at(dqep[12 + 2], 2) << 5;
            pqep[9] += bit_at(dqep[12 + 2], 3) << 5;
        }
        if (mode == 4)
        {
            // [1] r0[9:0] | g0[9:0] | b0[9:0]
            // [2] r1[3:0] r0[10] b2[4] g2[3:0] | g1[3:0] g0[10] b3[0] g3[3:0] | b1[4:0] b0[10] b2[3:0]
            // [3] r2[3:0] b3[1] b3[2] | r3[3:0] b3[4] b3[3]
            packed[0] = get_mode_prefix(4);

            pqep[4] += bit_at(dqep[0 + 0], 10) << 4;
            pqep[5] += bit_at(dqep[0 + 1], 10) << 4;
            pqep[8] += bit_at(dqep[12 + 2], 1) << 4;
            pqep[9] += bit_at(dqep[12 + 2], 4) << 4;

            pqep[4] += bit_at(dqep[8 + 2], 4) << 5;
            pqep[5] += bit_at(dqep[12 + 2], 0) << 5;
            pqep[6] += bit_at(dqep[0 + 2], 10) << 5;
            pqep[8] += bit_at(dqep[12 + 2], 2) << 5;
            pqep[9] += bit_at(dqep[12 + 2], 3) << 5;
        }

        packed[1] = (pqep[2] << 20) + (pqep[1] << 10) + pqep[0];
        packed[2] = (pqep[6] << 20) + (pqep[5] << 10) + pqep[4];
        packed[3] = (pqep[9] << 6) + pqep[8];
    }
    else if (mode == 5)
    {
        int32 dqep[16];
        for (uniform int32 p = 0; p < 3; p++)
        {
            dqep[p] = qep[p];
            dqep[4 + p] = (qep[4 + p] - qep[p]) & 31;
            dqep[8 + p] = (qep[8 + p] - qep[p]) & 31;
            dqep[12 + p] = (qep[12 + p] - qep[p]) & 31;
        }

        for (uniform int32 i = 1; i < 4; i++)
        {
            for (uniform int32 p = 0; p < 3; p++)
            {
                assert(qep[i * 4 + p] - qep[p] <= 15);
                assert(-16 <= qep[i * 4 + p] - qep[p]);
            }
        }

        // [1] r0[8:0] b2[4] | g0[8:0] g2[4] | b0[8:0] b3[4]
        // [2] r1[4:0] g3[4] g2[3:0] | g1[4:0] b3[0] g3[3:0] | b1[4:0] b3[1] b2[3:0]
        // [3] r2[4:0] b3[2] | r3[4:0] b3[3]
        uint32 pqep[10];

        pqep[0] = dqep[0];
        pqep[1] = dqep[1];
        pqep[2] = dqep[2];
        pqep[4] = dqep[4] + (dqep[8 + 1] & 15) * 64;
        pqep[5] = dqep[5] + (dqep[12 + 1] & 15) * 64;
        pqep[6] = dqep[6] + (dqep[8 + 2] & 15) * 64;
        pqep[8] = dqep[8];
        pqep[9] = dqep[12];

        pqep[0] += bit_at(dqep[8 + 2], 4) << 9;
        pqep[1] += bit_at(dqep[8 + 1], 4) << 9;
        pqep[2] += bit_at(dqep[12 + 2], 4) << 9;

        pqep[4] += bit_at(dqep[12 + 1], 4) << 5;
        pqep[5] += bit_at(dqep[12 + 2], 0) << 5;
        pqep[6] += bit_at(dqep[12 + 2], 1) << 5;

        pqep[8] += bit_at(dqep[12 + 2], 2) << 5;
        pqep[9] += bit_at(dqep[12 + 2], 3) << 5;

        packed[0] = get_mode_prefix(5);

        packed[1] = (pqep[2] << 20) + (pqep[1] << 10) + pqep[0];
        packed[2] = (pqep[6] << 20) + (pqep[5] << 10) + pqep[4];
        packed[3] = (pqep[9] << 6) + pqep[8];
    }
    else if (mode == 6 || mode == 7 || mode == 8)
    {
        // Modes 6 to 8 share an 8-bit base and give one channel a sixth delta bit.
        int32 dqep[16];
        for (uniform int32 p = 0; p < 3; p++)
        {
            int32 mask = 31;
            if (p == mode - 6)
            {
                mask = 63;
            }
            dqep[p] = qep[p];
            dqep[4 + p] = (qep[4 + p] - qep[p]) & mask;
            dqep[8 + p] = (qep[8 + p] - qep[p]) & mask;
            dqep[12 + p] = (qep[12 + p] - qep[p]) & mask;
        }

        for (uniform int32 i = 1; i < 4; i++)
        {
            for (uniform int32 p = 0; p < 3; p++)
            {
                int32 bits = 5;
                if (p == mode - 6)
                {
                    bits = 6;
                }
                int32 limit = 1 << (bits - 1);
                int32 delta = qep[i * 4 + p] - qep[p];
                assert(-limit <= delta && delta < limit);
            }
        }

        uint32 pqep[10];

        pqep[0] = dqep[0];
        pqep[0] += bit_at(dqep[8 + 2], 4) << 9;

        pqep[1] = dqep[1];
        pqep[1] += bit_at(dqep[8 + 1], 4) << 9;

        pqep[2] = dqep[2];
        pqep[2] += bit_at(dqep[12 + 2], 4) << 9;

        pqep[4] = dqep[4] + (dqep[8 + 1] & 15) * 64;
        pqep[5] = dqep[5] + (dqep[12 + 1] & 15) * 64;
        pqep[6] = dqep[6] + (dqep[8 + 2] & 15) * 64;

        pqep[8] = dqep[8];
        pqep[9] = dqep[12];

        if (mode == 6)
        {
            // [1] r0[7:0] g3[4] b2[4] | g0[7:0] b3[2] g2[4] | b0[7:0] b3[3] b3[4]
            // [2] r1[5:0] g2[3:0] | g1[4:0] b3[0] g3[3:0] | b1[4:0] b3[1] b2[3:0]
            // [3] r2[5:0] | r3[5:0]
            packed[0] = get_mode_prefix(6);

            pqep[0] += bit_at(dqep[12 + 1], 4) << 8;
            pqep[1] += bit_at(dqep[12 + 2], 2) << 8;
            pqep[2] += bit_at(dqep[12 + 2], 3) << 8;
            pqep[5] += bit_at(dqep[12 + 2], 0) << 5;
            pqep[6] += bit_at(dqep[12 + 2], 1) << 5;
        }
        if (mode == 7)
        {
            // [1] r0[7:0] b3[0] b2[4] | g0[7:0] g2[5] g2[4] | b0[7:0] g3[5] b3[4]
            // [2] r1[4:0] g3[4] g2[3:0] | g1[5:0] g3[3:0] | b1[4:0] b3[1] b2[3:0]
            // [3] r2[4:0] b3[2] | r3[4:0] b3[3]
            packed[0] = get_mode_prefix(7);

            pqep[0] += bit_at(dqep[12 + 2], 0) << 8;
            pqep[1] += bit_at(dqep[8 + 1], 5) << 8;
            pqep[2] += bit_at(dqep[12 + 1], 5) << 8;
            pqep[4] += bit_at(dqep[12 + 1], 4) << 5;
            pqep[6] += bit_at(dqep[12 + 2], 1) << 5;
            pqep[8] += bit_at(dqep[12 + 2], 2) << 5;
            pqep[9] += bit_at(dqep[12 + 2], 3) << 5;
        }
        if (mode == 8)
        {
            // [1] r0[7:0] b3[1] b2[4] | g0[7:0] b2[5] g2[4] | b0[7:0] b3[5] b3[4]
            // [2] r1[4:0] g3[4] g2[3:0] | g1[4:0] b3[0] g3[3:0] | b1[5:0] b2[3:0]
            // [3] r2[4:0] b3[2] | r3[4:0] b3[3]
            packed[0] = get_mode_prefix(8);

            pqep[0] += bit_at(dqep[12 + 2], 1) << 8;
            pqep[1] += bit_at(dqep[8 + 2], 5) << 8;
            pqep[2] += bit_at(dqep[12 + 2], 5) << 8;
            pqep[4] += bit_at(dqep[12 + 1], 4) << 5;
            pqep[5] += bit_at(dqep[12 + 2], 0) << 5;
            pqep[8] += bit_at(dqep[12 + 2], 2) << 5;
            pqep[9] += bit_at(dqep[12 + 2], 3) << 5;
        }

        packed[1] = (pqep[2] << 20) + (pqep[1] << 10) + pqep[0];
        packed[2] = (pqep[6] << 20) + (pqep[5] << 10) + pqep[4];
        packed[3] = (pqep[9] << 6) + pqep[8];
    }
    else if (mode == 9)
    {
        // [1] r0[5:0] g3[4] b3[0] b3[1] b2[4] | g0[5:0] g2[5] b2[5] b3[2] g2[4] | b0[5:0] g3[5] b3[3] b3[5] b3[4]
        // [2] r1[5:0] g2[3:0] | g1[5:0] g3[3:0] | b1[5:0] b2[3:0]
        // [3] r2[5:0] | r3[5:0]
        uint32 pqep[10];

        pqep[0] = qep[0];
        pqep[0] += bit_at(qep[12 + 1], 4) << 6;
        pqep[0] += bit_at(qep[12 + 2], 0) << 7;
        pqep[0] += bit_at(qep[12 + 2], 1) << 8;
        pqep[0] += bit_at(qep[8 + 2], 4) << 9;

        pqep[1] = qep[1];
        pqep[1] += bit_at(qep[8 + 1], 5) << 6;
        pqep[1] += bit_at(qep[8 + 2], 5) << 7;
        pqep[1] += bit_at(qep[12 + 2], 2) << 8;
        pqep[1] += bit_at(qep[8 + 1], 4) << 9;

        pqep[2] = qep[2];
        pqep[2] += bit_at(qep[12 + 1], 5) << 6;
        pqep[2] += bit_at(qep[12 + 2], 3) << 7;
        pqep[2] += bit_at(qep[12 + 2], 5) << 8;
        pqep[2] += bit_at(qep[12 + 2], 4) << 9;

        pqep[4] = qep[4] + (qep[8 + 1] & 15) * 64;
        pqep[5] = qep[5] + (qep[12 + 1] & 15) * 64;
        pqep[6] = qep[6] + (qep[8 + 2] & 15) * 64;

        packed[0] = get_mode_prefix(9);
        packed[1] = (pqep[2] << 20) + (pqep[1] << 10) + pqep[0];
        packed[2] = (pqep[6] << 20) + (pqep[5] << 10) + pqep[4];
        packed[3] = (qep[12] << 6) + qep[8];
    }
    else if (mode == 10)
    {
        // [1] r0[9:0] | g0[9:0] | b0[9:0]
        // [2] r1[9:0] | g1[9:0] | b1[9:0]
        packed[0] = get_mode_prefix(10);
        packed[1] = (qep[2] << 20) + (qep[1] << 10) + qep[0];
        packed[2] = (qep[6] << 20) + (qep[5] << 10) + qep[4];
    }
    else if (mode == 11)
    {
        int32 dqep[8];
        for (uniform int32 p = 0; p < 3; p++)
        {
            dqep[p] = qep[p];
            dqep[4 + p] = (qep[4 + p] - qep[p]) & 511;
        }

        for (uniform int32 i = 1; i < 2; i++)
        {
            for (uniform int32 p = 0; p < 3; p++)
            {
                assert(qep[i * 4 + p] - qep[p] <= 255);
                assert(-256 <= qep[i * 4 + p] - qep[p]);
            }
        }

        // [1] r0[9:0] | g0[9:0] | b0[9:0]
        // [2] r1[8:0] r0[10] | g1[8:0] g0[10] | b1[8:0] b0[10]
        uint32 pqep[8];

        pqep[0] = dqep[0] & 1023;
        pqep[1] = dqep[1] & 1023;
        pqep[2] = dqep[2] & 1023;

        pqep[4] = dqep[4] + (dqep[0] >> 10) * 512;
        pqep[5] = dqep[5] + (dqep[1] >> 10) * 512;
        pqep[6] = dqep[6] + (dqep[2] >> 10) * 512;

        packed[0] = get_mode_prefix(11);
        packed[1] = (pqep[2] << 20) + (pqep[1] << 10) + pqep[0];
        packed[2] = (pqep[6] << 20) + (pqep[5] << 10) + pqep[4];
    }
    else if (mode == 12)
    {
        int32 dqep[8];
        for (uniform int32 p = 0; p < 3; p++)
        {
            dqep[p] = qep[p];
            dqep[4 + p] = (qep[4 + p] - qep[p]) & 255;
        }

        for (uniform int32 i = 1; i < 2; i++)
        {
            for (uniform int32 p = 0; p < 3; p++)
            {
                assert(qep[i * 4 + p] - qep[p] <= 127);
                assert(-128 <= qep[i * 4 + p] - qep[p]);
            }
        }

        // [1] r0[9:0] | g0[9:0] | b0[9:0]
        // [2] r1[7:0] r0[10:11] | g1[7:0] g0[10:11] | b1[7:0] b0[10:11]
        uint32 pqep[8];

        pqep[0] = dqep[0] & 1023;
        pqep[1] = dqep[1] & 1023;
        pqep[2] = dqep[2] & 1023;

        pqep[4] = dqep[4] + reverse_bits(dqep[0] >> 10, 2) * 256;
        pqep[5] = dqep[5] + reverse_bits(dqep[1] >> 10, 2) * 256;
        pqep[6] = dqep[6] + reverse_bits(dqep[2] >> 10, 2) * 256;

        packed[0] = get_mode_prefix(12);
        packed[1] = (pqep[2] << 20) + (pqep[1] << 10) + pqep[0];
        packed[2] = (pqep[6] << 20) + (pqep[5] << 10) + pqep[4];
    }
    else if (mode == 13)
    {
        int32 dqep[8];
        for (uniform int32 p = 0; p < 3; p++)
        {
            dqep[p] = qep[p];
            dqep[4 + p] = (qep[4 + p] - qep[p]) & 15;
        }

        for (uniform int32 i = 1; i < 2; i++)
        {
            for (uniform int32 p = 0; p < 3; p++)
            {
                assert(qep[i * 4 + p] - qep[p] <= 7);
                assert(-8 <= qep[i * 4 + p] - qep[p]);
            }
        }

        // [1] r0[9:0] | g0[9:0] | b0[9:0]
        // [2] r1[3:0] r0[10:15] | g1[3:0] g0[10:15] | b1[3:0] b0[10:15]
        uint32 pqep[8];

        pqep[0] = dqep[0] & 1023;
        pqep[1] = dqep[1] & 1023;
        pqep[2] = dqep[2] & 1023;

        pqep[4] = dqep[4] + reverse_bits(dqep[0] >> 10, 6) * 16;
        pqep[5] = dqep[5] + reverse_bits(dqep[1] >> 10, 6) * 16;
        pqep[6] = dqep[6] + reverse_bits(dqep[2] >> 10, 6) * 16;

        packed[0] = get_mode_prefix(13);
        packed[1] = (pqep[2] << 20) + (pqep[1] << 10) + pqep[0];
        packed[2] = (pqep[6] << 20) + (pqep[5] << 10) + pqep[4];
    }
    else
    {
        assert(false);
    }
}

static void pack_bc6h_two_subsets(
    uint32 data[5],
    int32 qep[],
    uint32 qblock[2],
    int32 part_id,
    int32 mode)
{
    uniform int32 bits = 3;

    int32 flips = orient_partition_endpoints(qep, qblock, bits, 2, part_id);

    for (uniform int32 k = 0; k < 5; k++)
    {
        data[k] = 0;
    }
    uniform int32 pos = 0;

    uint32 packed[4];
    bc6h_pack(packed, qep, mode);

    // Two subsets leave 46 bits for sixteen 3-bit indices after the two anchor bits are removed.
    put_bits(data, &pos, 5, packed[0]);
    put_bits(data, &pos, 30, packed[1]);
    put_bits(data, &pos, 30, packed[2]);
    put_bits(data, &pos, 12, packed[3]);
    put_bits(data, &pos, 5, part_id);

    pack_indices(data, &pos, qblock, bits, flips);
    remove_partition_anchor_bits(data, bits, 2, part_id);
}

static void pack_bc6h_one_subset(
    uint32 data[5],
    int32 qep[8],
    uint32 qblock[2],
    int32 mode)
{
    orient_endpoints(qep, 4, qblock, 4);

    for (uniform int32 k = 0; k < 5; k++)
    {
        data[k] = 0;
    }
    uniform int32 pos = 0;

    uint32 packed[4];
    bc6h_pack(packed, qep, mode);

    // One subset leaves 63 bits for sixteen 4-bit indices with one anchor.
    put_bits(data, &pos, 5, packed[0]);
    put_bits(data, &pos, 30, packed[1]);
    put_bits(data, &pos, 30, packed[2]);

    pack_indices(data, &pos, qblock, 4, 0);
}

// BC6H core

static void bc6h_setup(
    bc6h_enc_state state[])
{
    for (uniform int32 p = 0; p < 3; p++)
    {
        state->rgb_bounds[p] = 0xFFFF;
        state->rgb_bounds[3 + p] = 0;
    }

    // Undo the decoder's final 31/64 scale to fit endpoints in the interpolation domain.
    for (uniform int32 p = 0; p < 3; p++)
    {
        for (uniform int32 k = 0; k < 16; k++)
        {
            state->block[p * 16 + k] = (state->block[p * 16 + k] / 31) * 64;

            state->rgb_bounds[p] = min(state->rgb_bounds[p], state->block[p * 16 + k]);
            state->rgb_bounds[3 + p] = max(state->rgb_bounds[3 + p], state->block[p * 16 + k]);
        }
    }

    state->max_span = 0;
    state->max_span_idx = 0;

    for (uniform int32 p = 0; p < 3; p++)
    {
        float span = state->rgb_bounds[3 + p] - state->rgb_bounds[p];
        if (span > state->max_span)
        {
            state->max_span_idx = p;
            state->max_span = span;
        }
    }
}

inline void compress_block_bc6h_core(
    bc6h_enc_state state[])
{
    bc6h_setup(state);
    if (state->settings.fast_skip_threshold > 0)
    {
        bc6h_rank_partitions(state);
    }

    // With enc set, each trial encodes a block. Otherwise the last mode that
    // passes the span check sets the bounds for the next fit.
    if (state->settings.slow_mode)
    {
        bc6h_test_mode(state, 0, true, 0);
        bc6h_test_mode(state, 1, true, 0);
        bc6h_test_mode(state, 2, true, 0);
        bc6h_test_mode(state, 5, true, 0);
        bc6h_test_mode(state, 6, true, 0);
        bc6h_test_mode(state, 9, true, 0);
        bc6h_test_mode(state, 10, true, 0);
        bc6h_test_mode(state, 11, true, 0);
        bc6h_test_mode(state, 12, true, 0);
        bc6h_test_mode(state, 13, true, 0);
    }
    else
    {
        if (state->settings.fast_skip_threshold > 0)
        {
            bc6h_test_mode(state, 9, false, 0);
            if (state->settings.fast_mode)
            {
                bc6h_test_mode(state, 1, false, 1);
            }
            bc6h_test_mode(state, 6, false, 1 / 1.2);
            bc6h_test_mode(state, 5, false, 1 / 1.2);
            bc6h_test_mode(state, 0, false, 1 / 1.2);
            bc6h_test_mode(state, 2, false, 1);

            bc6h_enc_2p(state);
            if (!state->settings.fast_mode)
            {
                bc6h_test_mode(state, 1, true, 0);
            }
        }

        bc6h_test_mode(state, 10, false, 0);
        bc6h_test_mode(state, 11, false, 1);
        bc6h_test_mode(state, 12, false, 1);
        bc6h_test_mode(state, 13, false, 1);
        bc6h_enc_1p(state);
    }
}

inline void compress_block_bc6h(
    uniform const rgba_surface src[],
    uniform int32 first_block,
    uniform int32 remaining,
    uniform uint8 dst[],
    uniform const bc6h_enc_settings settings[])
{
    bc6h_enc_state state_storage;
    varying bc6h_enc_state* uniform state = &state_storage;

    state->settings = *settings;
    load_block_rgba16f(state->block, src, first_block);
    state->best_err = FLT_MAX;

    compress_block_bc6h_core(state);

    store_block(dst, first_block, remaining, state->best_data, 4);
}

// ETC1 encoding

static const uniform int32 max_etc1_candidates = 165;

struct etc1_enc_settings
{
    int32 fast_skip_threshold;
};

struct etc1_enc_state
{
    float block[64];
    float best_err;
    uint32 best_data[2];
    uniform etc1_enc_settings settings;
};

struct etc1_half
{
    float error;
    int32 table;
    int32 center[3];
    uint32 indices;
};

inline uniform int32 get_etc1_delta_y(
    uniform int32 table,
    uniform int32 q)
{
    static uniform const int32 etc1_codeword_table[8][4] = {
        {-8, -2, 2, 8},     {-17, -5, 5, 17},   {-29, -9, 9, 29},     {-42, -13, 13, 42},
        {-60, -18, 18, 60}, {-80, -24, 24, 80}, {-106, -33, 33, 106}, {-183, -47, 47, 183},
    };

    return etc1_codeword_table[table][q];
}

static int32 etc1_selector(
    int32 x)
{
    x -= 2;
    if (x < 0)
    {
        x = 1 - x;
    }
    return x;
}

static int32 extend_4to8bits(
    int32 value)
{
    return (value << 4) | value;
}

static int32 extend_5to8bits(
    int32 value)
{
    return (value << 3) | (value >> 2);
}

static int32 quantize_4bits(
    float value)
{
    return clamp((value / 255.0f) * 15 + 0.5, 0, 15);
}

static int32 quantize_5bits(
    float value)
{
    return clamp((value / 255.0f) * 31 + 0.5, 0, 31);
}

// Individual mode uses two 4-bit centers per channel. Differential mode stores
// the first center in 5 bits and the second as a signed 3-bit offset.
inline void quantize_etc1_center(
    int32 quantized[3],
    float decoded[3],
    float center[3],
    uniform bool differential,
    uniform bool second_half,
    int32 first_center[3])
{
    for (uniform int32 p = 0; p < 3; p++)
    {
        if (differential)
        {
            quantized[p] = quantize_5bits(center[p]);
            if (second_half)
            {
                quantized[p] = clamp(quantized[p], first_center[p] - 4, first_center[p] + 3);
            }
            decoded[p] = extend_5to8bits(quantized[p]);
        }
        else
        {
            quantized[p] = quantize_4bits(center[p]);
            decoded[p] = extend_4to8bits(quantized[p]);
        }
    }
}

static float optimize_center(
    float colors[4][10],
    uniform int32 p,
    uniform int32 table_level)
{
    float best_center = 0;
    for (uniform int32 q = 0; q < 4; q++)
    {
        best_center += (colors[q][7 + p] - get_etc1_delta_y(table_level, q)) * colors[q][3];
    }
    best_center /= 8;

    float best_err = 0;
    for (uniform int32 q = 0; q < 4; q++)
    {
        float delta_y = get_etc1_delta_y(table_level, q);
        best_err += sq(clamp(best_center + delta_y, 0, 255) - colors[q][7 + p]) * colors[q][3];
    }

    // Clipping can pull the fitted center away from the optimum. Refit without
    // one or two extreme buckets, then score each candidate against all four.
    for (uniform int32 branch = 0; branch < 4; branch++)
    {
        float new_center = 0;
        float sum = 0;
        for (uniform int32 q = 0; q < 4; q++)
        {
            if (branch <= 1 && q <= branch)
            {
                continue;
            }
            if (branch >= 2 && q >= branch)
            {
                continue;
            }
            new_center += (colors[q][7 + p] - get_etc1_delta_y(table_level, q)) * colors[q][3];
            sum += colors[q][3];
        }

        // Lanes with no remaining samples discard the candidate after scoring.
        new_center /= max(sum, 1.0f);

        float err = 0;
        for (uniform int32 q = 0; q < 4; q++)
        {
            float delta_y = get_etc1_delta_y(table_level, q);
            err += sq(clamp(new_center + delta_y, 0, 255) - colors[q][7 + p]) * colors[q][3];
        }

        if (sum > 0 && err < best_err)
        {
            best_err = err;
            best_center = new_center;
        }
    }

    return best_center;
}

// ETC1 adds the same modifier to R, G and B. Rank splits by average intensity
// first, then fit full RGB colors only for the most promising splits.
static void rank_etc1_half(
    int32 err_list[max_etc1_candidates],
    int32 y_sorted_inv[8],
    float half_pixels[],
    uniform int32 candidate_count)
{
    float y_sorted[8];

    {
        int32 y_sorted_idx[8];
        for (uniform int32 k = 0; k < 8; k++)
        {
            float value = 0;
            for (uniform int32 p = 0; p < 3; p++)
            {
                value += half_pixels[k + p * 16];
            }

            y_sorted_idx[k] = (((int32)value) << 4) + k;
        }

        partial_sort_list(y_sorted_idx, 8, 8);

        for (uniform int32 k = 0; k < 8; k++)
        {
            y_sorted_inv[k] = ((y_sorted_idx[k] & 0xF) << 4) + k;
        }

        for (uniform int32 k = 0; k < 8; k++)
        {
            y_sorted[k] = (y_sorted_idx[k] >> 4) / 3.0f;
        }

        // Sorting by original pixel position gives each pixel its rank in the low nibble.
        partial_sort_list(y_sorted_inv, 8, 8);
    }

    // Three ordered cuts split eight sorted pixels into four possibly empty buckets.
    // The 165 splits reuse 36 nonempty ranges. Prefix subtraction would change rounding.
    float sums[9][9];
    float squares[9][9];
    for (uniform int32 start = 0; start <= 8; start++)
    {
        sums[start][start] = 0;
        squares[start][start] = 0;
        for (uniform int32 end = start; end < 8; end++)
        {
            sums[start][end + 1] = sums[start][end] + y_sorted[end];
            squares[start][end + 1] = squares[start][end] + sq(y_sorted[end]);
        }
    }

    uniform int32 idx = -1;
    for (uniform int32 level1 = 0; level1 <= 8; level1++)
    {
        for (uniform int32 level2 = level1; level2 <= 8; level2++)
        {
            for (uniform int32 level3 = level2; level3 <= 8; level3++)
            {
                idx++;
                assert(idx < max_etc1_candidates);

                uniform int32 edges[5] = {0, level1, level2, level3, 8};
                uniform float count[4];
                float sum[4];
                float mean[4];
                float base_err = 0;
                for (uniform int32 q = 0; q < 4; q++)
                {
                    uniform int32 start = edges[q];
                    uniform int32 end = edges[q + 1];
                    count[q] = end - start;
                    uniform float inv_count = 1.0f / max(count[q], 1.0f);
                    sum[q] = sums[start][end];
                    mean[q] = sum[q] * inv_count;
                    base_err += squares[start][end] - sq(sum[q]) * inv_count;
                }

                float t_err = sq(256) * 8;
                for (uniform int32 table_level = 0; table_level < 8; table_level++)
                {
                    float center = 0;
                    for (uniform int32 q = 0; q < 4; q++)
                    {
                        center += sum[q] - get_etc1_delta_y(table_level, q) * count[q];
                    }
                    center /= 8;

                    float err = base_err;
                    for (uniform int32 q = 0; q < 4; q++)
                    {
                        err += sq(center + get_etc1_delta_y(table_level, q) - mean[q]) * count[q];
                    }

                    t_err = min(t_err, err);
                }

                // Sort by error while keeping the three cut positions in the low 12 bits.
                int32 packed = (level1 * 16 + level2) * 16 + level3;

                err_list[idx] = (((int32)t_err) << 12) + packed;
            }
        }
    }

    partial_sort_list(err_list, max_etc1_candidates, candidate_count);
}

static void compress_etc1_half(
    etc1_half halves[2][2],
    uniform int32 half,
    float half_pixels[],
    uniform int32 candidate_count)
{
    int32 err_list[max_etc1_candidates];
    int32 y_sorted_inv[8];
    rank_etc1_half(err_list, y_sorted_inv, half_pixels, candidate_count);

    for (uniform int32 diff = 0; diff < 2; diff++)
    {
        halves[diff][half].error = FLT_MAX;
    }

    for (uniform int32 i = 0; i < candidate_count; i++)
    {
        int32 packed = err_list[i] & 0xFFF;
        int32 level1 = (packed >> 8) & 0xF;
        int32 level2 = (packed >> 4) & 0xF;
        int32 level3 = (packed >> 0) & 0xF;

        // Each bucket holds RGB sums, a count, RGB sums of squares and RGB means.
        float colors[4][10];

        for (uniform int32 p = 0; p < 10; p++)
        {
            for (uniform int32 q = 0; q < 4; q++)
            {
                colors[q][p] = 0;
            }
        }

        uint32 qbits = 0;
        for (uniform int32 kk = 0; kk < 8; kk++)
        {
            int32 k = y_sorted_inv[kk] & 0xF;

            int32 bucket = 0;
            if (k >= level1)
            {
                bucket = 1;
            }
            if (k >= level2)
            {
                bucket = 2;
            }
            if (k >= level3)
            {
                bucket = 3;
            }

            uniform int32 xx = kk & 3;
            uniform int32 yy = kk >> 2;

            // ETC1 stores the two selector bits in separate 4x4 planes, in column order.
            int32 selector = etc1_selector(bucket);
            qbits |= (selector & 1) << (yy + xx * 4);
            qbits |= (selector >> 1) << (16 + yy + xx * 4);

            float qvec[4];
            for (uniform int32 q = 0; q < 4; q++)
            {
                qvec[q] = 0.0f;
                if (q == bucket)
                {
                    qvec[q] = 1.0f;
                }
                colors[q][3] += qvec[q];
            }

            for (uniform int32 p = 0; p < 3; p++)
            {
                float value = half_pixels[16 * p + kk];
                for (uniform int32 q = 0; q < 4; q++)
                {
                    colors[q][p] += value * qvec[q];
                    colors[q][4 + p] += sq(value) * qvec[q];
                }
            }
        }

        // The error within each bucket is constant. Only the distance from its
        // mean to the decoded color changes as we try different modifier tables.
        float base_err = 0;
        for (uniform int32 q = 0; q < 4; q++)
        {
            float count = colors[q][3];
            for (uniform int32 p = 0; p < 3; p++)
            {
                colors[q][7 + p] = colors[q][p] / max(count, 1.0f);
                base_err += colors[q][4 + p] - sq(colors[q][7 + p]) * count;
            }
        }

        for (uniform int32 table_level = 0; table_level < 8; table_level++)
        {
            float center[3];
            for (uniform int32 p = 0; p < 3; p++)
            {
                center[p] = optimize_center(colors, p, table_level);
            }

            for (uniform int32 diff = 0; diff < 2; diff++)
            {
                int32 quantized[3];
                float decoded[3];
                quantize_etc1_center(quantized, decoded, center, diff == 1, half == 1, halves[diff][0].center);

                float err = base_err;
                for (uniform int32 q = 0; q < 4; q++)
                {
                    uniform int32 delta_y = get_etc1_delta_y(table_level, q);
                    for (uniform int32 p = 0; p < 3; p++)
                    {
                        err += sq(clamp(decoded[p] + delta_y, 0, 255) - colors[q][7 + p]) * colors[q][3];
                    }
                }

                varying etc1_half* uniform best = &halves[diff][half];
                if (err < best->error)
                {
                    best->error = err;
                    best->table = table_level;
                    best->indices = qbits;
                    for (uniform int32 p = 0; p < 3; p++)
                    {
                        best->center[p] = quantized[p];
                    }
                }
            }
        }
    }
}

// ETC1 block assembly

inline uint32 bswap32(
    uint32 v)
{
    uint32 r = 0;
    r += ((v >> 24) & 255) << 0;
    r += ((v >> 16) & 255) << 8;
    r += ((v >> 8) & 255) << 16;
    r += ((v >> 0) & 255) << 24;
    return r;
}

static void etc1_pack(
    uint32 data[],
    etc1_half halves[2],
    uniform int32 diff,
    uniform int32 flip)
{
    for (uniform int32 k = 0; k < 2; k++)
    {
        data[k] = 0;
    }
    uniform int32 pos = 0;

    for (uniform int32 p = 0; p < 3; p++)
    {
        int32 first = halves[0].center[p];
        int32 second = halves[1].center[p];
        if (diff == 0)
        {
            put_bits(data, &pos, 4, second);
            put_bits(data, &pos, 4, first);
        }
        else
        {
            put_bits(data, &pos, 3, (second - first) & 7);
            put_bits(data, &pos, 5, first);
        }
    }

    put_bits(data, &pos, 1, flip);
    put_bits(data, &pos, 1, diff);
    put_bits(data, &pos, 3, halves[1].table);
    put_bits(data, &pos, 3, halves[0].table);

    uint32 all_qbits_flipped = (halves[1].indices << 2) | halves[0].indices;
    uint32 all_qbits = 0;

    if (flip != 0)
    {
        all_qbits = all_qbits_flipped;
    }

    // A left/right split used transposed input. Transpose both selector planes back.
    if (flip == 0)
    {
        for (uniform int32 k = 0; k < 2; k++)
        {
            for (uniform int32 y = 0; y < 4; y++)
            {
                for (uniform int32 x = 0; x < 4; x++)
                {
                    int32 bit = (all_qbits_flipped >> (k * 16 + x * 4 + y)) & 1;
                    all_qbits += bit << (k * 16 + y * 4 + x);
                }
            }
        }
    }

    data[1] = bswap32(all_qbits);
}

inline void compress_block_etc1_core(
    etc1_enc_state state[])
{
    // Transposing lets the same 4x2 encoder handle both split directions.
    float flipped_block[48];

    for (uniform int32 y = 0; y < 4; y++)
    {
        for (uniform int32 x = 0; x < 4; x++)
        {
            for (uniform int32 p = 0; p < 3; p++)
            {
                flipped_block[16 * p + x * 4 + y] = state->block[16 * p + y * 4 + x];
            }
        }
    }

    for (uniform int32 flip = 0; flip < 2; flip++)
    {
        varying float* uniform pixels = state->block;
        if (flip == 0)
        {
            pixels = flipped_block;
        }

        // Differential mode needs the first half's center before it can fit the second.
        etc1_half halves[2][2];
        for (uniform int32 half = 0; half < 2; half++)
        {
            compress_etc1_half(halves, half, &pixels[8 * half], state->settings.fast_skip_threshold);
        }

        // Prefer differential mode when the errors tie.
        for (uniform int32 diff = 1; diff >= 0; diff--)
        {
            float err = halves[diff][0].error + halves[diff][1].error;
            if (err < state->best_err)
            {
                state->best_err = err;
                etc1_pack(state->best_data, halves[diff], diff, flip);
            }
        }
    }
}

inline void compress_block_etc1(
    uniform const rgba_surface src[],
    uniform int32 first_block,
    uniform int32 remaining,
    uniform uint8 dst[],
    uniform const etc1_enc_settings settings[])
{
    etc1_enc_state state_storage;
    varying etc1_enc_state* uniform state = &state_storage;

    state->settings = *settings;
    load_block_rgba8(state->block, src, first_block, 3);
    state->best_err = FLT_MAX;

    compress_block_etc1_core(state);

    store_block(dst, first_block, remaining, state->best_data, 2);
}

// ASTC pixel layout and endpoint fitting

inline float dot3(
    float a[3],
    float b[3])
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline float dot4(
    float a[4],
    float b[4])
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

inline void set_pixel(
    float pixels[],
    uniform int32 p,
    uniform int32 x,
    uniform int32 y,
    float value);

inline void load_astc_block(
    float pixels[],
    uniform const rgba_surface src[],
    uint32 block_index,
    uniform int32 width,
    uniform int32 height)
{
    uniform uint32 blocks_x = src->width / width;
    // Blocks grouped by encoding mode can come from anywhere in the image.
#pragma ignore warning(perf)
    int32 block_y = block_index / blocks_x;
    int32 block_x = block_index - block_y * blocks_x;
    for (uniform int32 y = 0; y < height; y++)
    {
        for (uniform int32 x = 0; x < width; x++)
        {
            int32 offset = (block_y * height + y) * src->stride + (block_x * width + x) * 4;
            uint32 rgba = load_word(src, offset);
            set_pixel(pixels, 0, x, y, (int32)((rgba >> 0) & 255));
            set_pixel(pixels, 1, x, y, (int32)((rgba >> 8) & 255));
            set_pixel(pixels, 2, x, y, (int32)((rgba >> 16) & 255));
            set_pixel(pixels, 3, x, y, (int32)((rgba >> 24) & 255));
        }
    }
}

struct astc_enc_settings
{
    int32 block_width;
    int32 block_height;
    int32 channels;

    int32 fast_skip_threshold;
    int32 refine_iterations;
};

// Every footprint uses the same four 8x8 planes. Smaller blocks occupy the upper-left corner.
inline float get_pixel(
    float pixels[],
    uniform int32 p,
    uniform int32 x,
    uniform int32 y)
{
    uniform static const int32 ystride = 8;
    uniform static const int32 pstride = 64;

    return pixels[pstride * p + ystride * y + x];
}

inline void set_pixel(
    float pixels[],
    uniform int32 p,
    uniform int32 x,
    uniform int32 y,
    float value)
{
    uniform static const int32 ystride = 8;
    uniform static const int32 pstride = 64;

    pixels[pstride * p + ystride * y + x] = value;
}

struct pixel_set
{
    varying float* uniform pixels;

    uniform int32 width;
    uniform int32 height;
};

inline void clear_alpha(
    float pixels[],
    uniform int32 width,
    uniform int32 height)
{
    for (uniform int32 y = 0; y < height; y++)
    {
        for (uniform int32 x = 0; x < width; x++)
        {
            set_pixel(pixels, 3, x, y, 255);
        }
    }
}

// In dual-plane modes, move the independently weighted channel into the alpha slot.
static void rotate_plane(
    pixel_set block[],
    uniform int32 p)
{
    if (p == 3)
    {
        return;
    }
    for (uniform int32 y = 0; y < block->height; y++)
    {
        for (uniform int32 x = 0; x < block->width; x++)
        {
            float color = get_pixel(block->pixels, p, x, y);
            float alpha = get_pixel(block->pixels, 3, x, y);
            set_pixel(block->pixels, p, x, y, alpha);
            set_pixel(block->pixels, 3, x, y, color);
        }
    }
}

inline void compute_moments(
    float stats[15],
    pixel_set block[],
    uniform int32 channels)
{
    for (uniform int32 y = 0; y < block->height; y++)
    {
        for (uniform int32 x = 0; x < block->width; x++)
        {
            float rgba[4];
            for (uniform int32 p = 0; p < channels; p++)
            {
                rgba[p] = get_pixel(block->pixels, p, x, y);
            }

            stats[10] += rgba[0];
            stats[11] += rgba[1];
            stats[12] += rgba[2];

            stats[0] += rgba[0] * rgba[0];
            stats[1] += rgba[0] * rgba[1];
            stats[2] += rgba[0] * rgba[2];

            stats[4] += rgba[1] * rgba[1];
            stats[5] += rgba[1] * rgba[2];

            stats[7] += rgba[2] * rgba[2];

            if (channels == 4)
            {
                stats[13] += rgba[3];

                stats[3] += rgba[0] * rgba[3];
                stats[6] += rgba[1] * rgba[3];
                stats[8] += rgba[2] * rgba[3];
                stats[9] += rgba[3] * rgba[3];
            }
        }
    }

    stats[14] += block->height * block->width;
}

inline void compute_covar_dc(
    float covar[],
    float dc[],
    pixel_set block[],
    bool zero_based,
    uniform int32 channels)
{
    float stats[15] = {0};
    compute_moments(stats, block, channels);

    // RGB scale modes fit a line through black. Clearing the sums moves the origin
    // from the mean to zero while preserving the channel products.
    if (zero_based)
    {
        for (uniform int32 p = 0; p < 4; p++)
        {
            stats[10 + p] = 0;
        }
    }

    covar_from_stats(covar, stats, channels);
    for (uniform int32 p = 0; p < channels; p++)
    {
        dc[p] = stats[10 + p] / stats[14];
    }
}

static void compute_pca_endpoints(
    float ep[8],
    pixel_set block[],
    bool zero_based,
    uniform int32 channels)
{
    float dc[4];
    float cov[10];
    compute_covar_dc(cov, dc, block, zero_based, channels);

    uniform int32 power_iterations = 10;

    float eps = sq(0.001) * 1000;
    cov[0] += eps;
    cov[4] += eps;
    cov[7] += eps;
    cov[9] += eps;

    float dir[4];
    compute_axis(dir, cov, power_iterations, channels, eps);

    float ext[2] = {1000, -1000};

    for (uniform int32 y = 0; y < block->height; y++)
    {
        for (uniform int32 x = 0; x < block->width; x++)
        {
            float proj = 0;
            for (uniform int32 p = 0; p < channels; p++)
            {
                proj += (get_pixel(block->pixels, p, x, y) - dc[p]) * dir[p];
            }

            ext[0] = min(ext[0], proj);
            ext[1] = max(ext[1], proj);
        }
    }

    if (ext[1] - 1.0f < ext[0])
    {
        ext[1] += 0.5f;
        ext[0] -= 0.5f;
    }

    for (uniform int32 i = 0; i < 2; i++)
    {
        for (uniform int32 p = 0; p < channels; p++)
        {
            ep[p * 2 + i] = dc[p] + dir[p] * ext[i];
        }
    }
}

// ASTC integer ranges

// Each value has binary bits and optionally one base-3 digit (trit) or base-5 digit (quint).
// The columns give the number of bits, trits and quints, in that order.
uniform static const int32 range_table[][3] = {
    {1, 0, 0}, // 0..1
    {0, 1, 0}, // 0..2
    {2, 0, 0}, // 0..3

    {0, 0, 1}, // 0..4
    {1, 1, 0}, // 0..5
    {3, 0, 0}, // 0..7

    {1, 0, 1}, // 0..9
    {2, 1, 0}, // 0..11
    {4, 0, 0}, // 0..15

    {2, 0, 1}, // 0..19
    {3, 1, 0}, // 0..23
    {5, 0, 0}, // 0..31

    {3, 0, 1}, // 0..39
    {4, 1, 0}, // 0..47
    {6, 0, 0}, // 0..63

    {4, 0, 1}, // 0..79
    {5, 1, 0}, // 0..95
    {7, 0, 0}, // 0..127

    {5, 0, 1}, // 0..159
    {6, 1, 0}, // 0..191
    {8, 0, 0}, // 0..255
};

static uniform int32 range_radix(
    uniform int32 range)
{
    return 1 + 2 * range_table[range][1] + 4 * range_table[range][2];
}

static uniform int32 get_levels(
    uniform int32 range)
{
    return range_radix(range) << range_table[range][0];
}

// Squared spacing between normalized levels, 1 / (levels - 1)^2.
static uniform float get_sq_rcp_levels(
    uniform int32 range)
{
    uniform static const float table[] = {
        1.000000, 0.250000, 0.111111, 0.062500, 0.040000, 0.020408, 0.012346, 0.008264, 0.004444, 0.002770, 0.001890,
        0.001041, 0.000657, 0.000453, 0.000252, 0.000160, 0.000111, 0.000062, 0.000040, 0.000027, 0.000015,
    };

    return table[range];
}

// ASTC candidate ranking

static const uniform int32 max_astc_candidates = 64;

struct astc_rank_state
{
    float pixels[256];

    // Rows select a line through the mean or through zero. Column 0 uses one plane.
    // Columns 1 to 4 give R, G, B or A its own weight plane.
    float pca_error[2][5];
    float alpha_error[2][5];
    float sq_norm[2][5];
    float scale_error[7][7]; // Indexed by grid height and width, both offset by 2.

    float best_scores[max_astc_candidates];
    uint32 best_modes[max_astc_candidates];

    uniform int32 block_width;
    uniform int32 block_height;

    uniform int32 fast_skip_threshold;
};

struct astc_mode
{
    int32 width;
    int32 height;
    bool dual_plane;
    int32 weight_range;
    int32 color_component_selector;
    int32 partitions;
    int32 partition_id;
    int32 color_endpoint_pairs;
    int32 color_endpoint_modes[2];
    int32 endpoint_range;
};

// The 4-point and 6-point transforms pair mirrored samples. Even frequencies
// use the pair sums and odd frequencies use the differences.
static void dct_4(
    float values[],
    uniform int32 stride)
{
    uniform static const float scale[] = {0.5, 0.707106769};
    uniform static const float c[5] = {1, 0.923879533, 0.707106769, 0.382683432, 0};

    float data[4];
    for (uniform int32 i = 0; i < 2; i++)
    {
        float a = values[stride * i];
        float b = values[stride * (3 - i)];
        data[0 + i] = a + b;
        data[2 + i] = a - b;
    }

    for (uniform int32 i = 0; i < 4; i++)
    {
        float acc = 0;
        varying float* uniform input = &data[(i % 2) * 2];
        for (uniform int32 j = 0; j < 2; j++)
        {
            uniform int32 e = (2 * j + 1) * i;
            e = e % (4 * 4);
            uniform float w = 1;
            if (e > 8)
            {
                e = 16 - e;
            }
            if (e > 4)
            {
                w = -1;
                e = 8 - e;
            }
            w *= c[e];
            acc += w * input[j];
        }

        values[stride * i] = acc * scale[i > 0];
    }
}

static void dct_6(
    float values[],
    uniform int32 stride)
{
    uniform static const float scale[] = {0.408248290, 0.577350269};
    uniform static const float c[7] = {1, 0.965925813, 0.866025388, 0.707106769, 0.500000000, 0.258819044, 0};

    float data[6];
    for (uniform int32 i = 0; i < 3; i++)
    {
        float a = values[stride * i];
        float b = values[stride * (5 - i)];
        data[0 + i] = a + b;
        data[3 + i] = a - b;
    }

    for (uniform int32 i = 0; i < 6; i++)
    {
        float acc = 0;
        varying float* uniform input = &data[(i % 2) * 3];
        for (uniform int32 j = 0; j < 3; j++)
        {
            uniform int32 e = (2 * j + 1) * i;
            e = e % (4 * 6);
            uniform float w = 1;
            if (e > 12)
            {
                e = 24 - e;
            }
            if (e > 6)
            {
                w = -1;
                e = 12 - e;
            }
            w *= c[e];
            acc += w * input[j];
        }

        values[stride * i] = acc * scale[i > 0];
    }
}

static void dct_n(
    float values[],
    uniform int32 stride,
    uniform int32 n)
{
    uniform static const float pi = 3.14159265358979323846;

    assert(n <= 16);
    uniform float c[16 + 1];
    for (uniform int32 i = 0; i <= n; i++)
    {
        c[i] = cos((i / (4.0 * n) * 2 * pi));
    }

    uniform float scale[] = {
        1 / sqrt(1.0 * n),
        1 / sqrt(n / 2.0),
    };

    float data[16];
    for (uniform int32 i = 0; i < n; i++)
    {
        data[i] = values[stride * i];
    }

    for (uniform int32 i = 0; i < n; i++)
    {
        float acc = 0;
        for (uniform int32 j = 0; j < n; j++)
        {
            // Fold the angle into the first quadrant to reuse the n + 1 cosine samples.
            uniform int32 e = (2 * j + 1) * i;
            e = e % (4 * n);
            float w = 1;
            if (e > 2 * n)
            {
                e = 4 * n - e;
            }
            if (e > n)
            {
                w = -1;
                e = 2 * n - e;
            }
            assert(e <= n);
            w *= c[e];
            acc += w * data[j];
        }

        values[stride * i] = acc * scale[i > 0];
    }
}

static void dct(
    float values[],
    uniform int32 stride,
    uniform int32 n)
{
    if (n == 8)
    {
        dct_n(values, stride, 8);
    }
    else if (n == 6)
    {
        dct_6(values, stride);
    }
    else if (n == 5)
    {
        dct_n(values, stride, 5);
    }
    else if (n == 4)
    {
        dct_4(values, stride);
    }
    else
    {
        assert(false);
    }
}

static void compute_dct_inplace(
    pixel_set block[],
    uniform int32 channels)
{
    uniform static const int32 stride = 8;
    uniform static const int32 pitch = 64;

    for (uniform int32 p = 0; p < channels; p++)
    {
        for (uniform int32 y = 0; y < block->height; y++)
        {
            dct(&block->pixels[pitch * p + y * stride], 1, block->width);
        }

        for (uniform int32 x = 0; x < block->width; x++)
        {
            dct(&block->pixels[pitch * p + x], stride, block->height);
        }
    }
}

static void compute_metrics(
    astc_rank_state state[])
{
    float temp_pixels[256];
    pixel_set pset_storage;
    varying pixel_set* uniform pset = &pset_storage;
    pset->pixels = temp_pixels;
    pset->width = state->block_width;
    pset->height = state->block_height;

    for (uniform int32 p = 0; p < 4; p++)
    {
        for (uniform int32 y = 0; y < state->block_height; y++)
        {
            for (uniform int32 x = 0; x < state->block_width; x++)
            {
                float value = get_pixel(state->pixels, p, x, y);
                set_pixel(pset->pixels, p, x, y, value);
            }
        }
    }

    for (uniform int32 i = 0; i < 2; i++)
    {
        bool zero_based = (i == 1);
        float endpoints[8];
        compute_pca_endpoints(endpoints, pset, zero_based, 4);

        float base[4], dir[4];
        for (uniform int32 p = 0; p < 4; p++)
        {
            dir[p] = endpoints[p * 2 + 1] - endpoints[p * 2];
        }
        for (uniform int32 p = 0; p < 4; p++)
        {
            base[p] = endpoints[p * 2];
        }
        float sq_norm = dot4(dir, dir) + 0.00001;

        float pca_error = 0;
        float alpha_error = 0;
        float pca_alpha_error = 0;
        for (uniform int32 y = 0; y < state->block_height; y++)
        {
            for (uniform int32 x = 0; x < state->block_width; x++)
            {
                float pixel[4];
                for (uniform int32 p = 0; p < 4; p++)
                {
                    pixel[p] = get_pixel(pset->pixels, p, x, y) - base[p];
                }
                float proj = dot4(pixel, dir) / sq_norm;
                for (uniform int32 p = 0; p < 3; p++)
                {
                    pca_error += sq(get_pixel(pset->pixels, p, x, y) - (proj * dir[p] + base[p]));
                }
                pca_alpha_error += sq(get_pixel(pset->pixels, 3, x, y) - (proj * dir[3] + base[3]));
                alpha_error += sq(get_pixel(pset->pixels, 3, x, y) - 255);
            }
        }

        state->pca_error[i][0] = pca_error + pca_alpha_error;
        state->alpha_error[i][0] = alpha_error - pca_alpha_error;
        state->sq_norm[i][0] = sq_norm;
    }

    for (uniform int32 i = 0; i < 2; i++)
    {
        for (uniform int32 c = 1; c < 5; c++)
        {
            rotate_plane(pset, c - 1);

            bool zero_based = (i == 1);
            float endpoints[8];
            compute_pca_endpoints(endpoints, pset, zero_based, 3);

            float base[3], dir[3];
            for (uniform int32 p = 0; p < 3; p++)
            {
                dir[p] = endpoints[p * 2 + 1] - endpoints[p * 2];
            }
            for (uniform int32 p = 0; p < 3; p++)
            {
                base[p] = endpoints[p * 2];
            }
            float sq_norm = dot3(dir, dir) + 0.00001;

            float pca_error = 0;
            float alpha_error = 0;
            float pca_alpha_error = 0;
            float ext[2] = {1000, -1000};
            for (uniform int32 y = 0; y < state->block_height; y++)
            {
                for (uniform int32 x = 0; x < state->block_width; x++)
                {
                    float pixel[3];
                    for (uniform int32 p = 0; p < 3; p++)
                    {
                        pixel[p] = get_pixel(pset->pixels, p, x, y) - base[p];
                    }
                    float proj = dot3(pixel, dir) / sq_norm;
                    for (uniform int32 p = 0; p < 3; p++)
                    {
                        if (p == c - 1)
                        {
                            pca_alpha_error += sq(get_pixel(pset->pixels, p, x, y) - (proj * dir[p] + base[p]));
                            alpha_error += sq(get_pixel(pset->pixels, p, x, y) - 255);
                        }
                        else
                        {
                            pca_error += sq(get_pixel(pset->pixels, p, x, y) - (proj * dir[p] + base[p]));
                        }
                    }

                    float value = get_pixel(pset->pixels, 3, x, y);
                    ext[0] = min(ext[0], value);
                    ext[1] = max(ext[1], value);
                }
            }

            state->pca_error[i][c] = pca_error + pca_alpha_error;
            state->alpha_error[i][c] = alpha_error - pca_alpha_error;
            state->sq_norm[i][c] = sq_norm + sq(ext[1] - ext[0]);

            rotate_plane(pset, c - 1);
        }
    }

    // A smaller weight grid loses fine detail. Estimate that loss from the energy
    // outside the grid's low-frequency rectangle in the discrete cosine transform.
    compute_dct_inplace(pset, 4);

    for (uniform int32 h = 2; h <= state->block_height; h++)
    {
        for (uniform int32 w = 2; w <= state->block_width; w++)
        {
            uniform int32 stride = 8;
            uniform int32 pitch = 64;

            float sq_sum = 0;

            for (uniform int32 y = 0; y < state->block_height; y++)
            {
                for (uniform int32 x = 0; x < state->block_width; x++)
                {
                    if (y < h && x < w)
                    {
                        continue;
                    }

                    for (uniform int32 p = 0; p < 4; p++)
                    {
                        sq_sum += sq(pset->pixels[pitch * p + stride * y + x]);
                    }
                }
            }

            state->scale_error[h - 2][w - 2] = sq_sum;
        }
    }
}

static float estimate_error(
    astc_rank_state state[],
    uniform astc_mode mode[])
{
    uniform int32 c = 0;
    if (mode->dual_plane)
    {
        c = 1 + mode->color_component_selector;
    }

    float scale_error = state->scale_error[mode->height - 2][mode->width - 2];

    uniform bool zero_based = (mode->color_endpoint_modes[0] % 4) == 2;
    float pca_error = state->pca_error[zero_based][c];
    float sq_norm = state->sq_norm[zero_based][c];

    // RGB-only modes replace the fitted alpha error with the cost of decoding opaque alpha.
    if (mode->color_endpoint_modes[0] <= 8)
    {
        pca_error += state->alpha_error[zero_based][c];
    }

    uniform float sq_rcp_w_levels = get_sq_rcp_levels(mode->weight_range);
    uniform float sq_rcp_ep_levels = get_sq_rcp_levels(mode->endpoint_range);
    float quant_error = 0;

    // These coefficients rank candidates. Only the shortlisted modes get a full reconstruction.
    quant_error += 2 * sq_norm * sq_rcp_w_levels;
    quant_error += 9000 * (state->block_height * state->block_width) * sq_rcp_ep_levels;

    float error = 0;
    error += scale_error;
    error += pca_error;
    error += quant_error;

    return error;
}

// Each lane keeps an unsorted set of candidates. Carry the worse score through
// the array and discard it at the end, updating the cutoff for the next mode.
static void insert_element(
    astc_rank_state state[],
    float error,
    uint32 packed_mode,
    float threshold_error[])
{
    float max_error = 0;

    for (uniform int32 k = 0; k < state->fast_skip_threshold; k++)
    {
        if (state->best_scores[k] > error)
        {
            swap_values(state->best_scores[k], error);
            swap_values(state->best_modes[k], packed_mode);
        }

        max_error = max(max_error, state->best_scores[k]);
    }

    *threshold_error = max_error;
}

// Each entry describes one single-partition mode. The high 12 bits select its batch.
// [31:20] mode ID  [19] dual plane  [18:16] height - 2  [15:13] width - 2
// [12:8] endpoint range  [7:6] endpoint mode index  [5:4] component  [3:0] weight range
uniform static const int32 packed_modes_count = 3334;
uniform static const uint32 packed_modes[packed_modes_count] = {
    0x0006D400, 0x0016D340, 0x0026D380, 0x0036CDC0, 0x00469400, 0x00569401, 0x00668702, 0x00769440, 0x00868D41,
    0x00969480, 0x00A68D81, 0x00B693C0, 0x00C688C1, 0x00D4D400, 0x00E4D401, 0x00F4C702, 0x0104D440, 0x0114CD41,
    0x0124D480, 0x0134CD81, 0x0144D3C0, 0x0154C8C1, 0x01667400, 0x01767401, 0x01867302, 0x01966803, 0x01A67440,
    0x01B67341, 0x01C66B42, 0x01D66443, 0x01E67480, 0x01F67381, 0x02066B82, 0x02166483, 0x022674C0, 0x02366DC1,
    0x024667C2, 0x0253D400, 0x0263D401, 0x0273D302, 0x0283C803, 0x0293D440, 0x02A3D341, 0x02B3CB42, 0x02C3C443,
    0x02D3D480, 0x02E3D381, 0x02F3CB82, 0x0303C483, 0x0313D4C0, 0x0323CDC1, 0x0333C7C2, 0x03465400, 0x03565401,
    0x03665402, 0x03765403, 0x03865004, 0x03964705, 0x03A65440, 0x03B65441, 0x03C65342, 0x03D64E43, 0x03E64944,
    0x03F65480, 0x04065481, 0x04165382, 0x04264E83, 0x04364984, 0x044654C0, 0x045652C1, 0x04664DC2, 0x047649C3,
    0x048646C4, 0x049E5400, 0x04AE5240, 0x04BE5280, 0x04CE4DC0, 0x04DE5410, 0x04EE5250, 0x04FE5290, 0x050E4DD0,
    0x051E5420, 0x052E5260, 0x053E52A0, 0x054E4DE0, 0x055E52B0, 0x056E4DF0, 0x0572D400, 0x0582D401, 0x0592D402,
    0x05A2D403, 0x05B2D004, 0x05C2C705, 0x05D2D440, 0x05E2D441, 0x05F2D342, 0x0602CE43, 0x0612C944, 0x0622D480,
    0x0632D481, 0x0642D382, 0x0652CE83, 0x0662C984, 0x0672D4C0, 0x0682D2C1, 0x0692CDC2, 0x06A2C9C3, 0x06B2C6C4,
    0x06CAD400, 0x06DAD240, 0x06EAD280, 0x06FACDC0, 0x070AD410, 0x071AD250, 0x072AD290, 0x073ACDD0, 0x074AD420,
    0x075AD260, 0x076AD2A0, 0x077ACDE0, 0x078AD2B0, 0x079ACDF0, 0x07A63400, 0x07B63401, 0x07C63402, 0x07D63403,
    0x07E63404, 0x07F63405, 0x08063306, 0x08162E07, 0x08262708, 0x08363440, 0x08463441, 0x08563442, 0x08663443,
    0x08763444, 0x08862F45, 0x08962B46, 0x08A62847, 0x08B63480, 0x08C63481, 0x08D63482, 0x08E63483, 0x08F63484,
    0x09062F85, 0x09162B86, 0x09262887, 0x093634C0, 0x094634C1, 0x095633C2, 0x096630C3, 0x09762EC4, 0x09862AC5,
    0x099627C6, 0x09A625C7, 0x09BE3400, 0x09CE3401, 0x09DE2502, 0x09EE3440, 0x09FE2C41, 0x0A0E3480, 0x0A1E2C81,
    0x0A2E33C0, 0x0A3E28C1, 0x0A4E3410, 0x0A5E3411, 0x0A6E2512, 0x0A7E3450, 0x0A8E2C51, 0x0A9E3490, 0x0AAE2C91,
    0x0ABE33D0, 0x0ACE28D1, 0x0ADE3420, 0x0AEE3421, 0x0AFE2522, 0x0B0E3460, 0x0B1E2C61, 0x0B2E34A0, 0x0B3E2CA1,
    0x0B4E33E0, 0x0B5E28E1, 0x0B6E34B0, 0x0B7E2CB1, 0x0B8E33F0, 0x0B9E28F1, 0x0BA1D400, 0x0BB1D401, 0x0BC1D402,
    0x0BD1D403, 0x0BE1D404, 0x0BF1D405, 0x0C01D306, 0x0C11CE07, 0x0C21C708, 0x0C31D440, 0x0C41D441, 0x0C51D442,
    0x0C61D443, 0x0C71D444, 0x0C81CF45, 0x0C91CB46, 0x0CA1C847, 0x0CB1D480, 0x0CC1D481, 0x0CD1D482, 0x0CE1D483,
    0x0CF1D484, 0x0D01CF85, 0x0D11CB86, 0x0D21C887, 0x0D31D4C0, 0x0D41D4C1, 0x0D51D3C2, 0x0D61D0C3, 0x0D71CEC4,
    0x0D81CAC5, 0x0D91C7C6, 0x0DA1C5C7, 0x0DB9D400, 0x0DC9D401, 0x0DD9C502, 0x0DE9D440, 0x0DF9CC41, 0x0E09D480,
    0x0E19CC81, 0x0E29D3C0, 0x0E39C8C1, 0x0E49D410, 0x0E59D411, 0x0E69C512, 0x0E79D450, 0x0E89CC51, 0x0E99D490,
    0x0EA9CC91, 0x0EB9D3D0, 0x0EC9C8D1, 0x0ED9D420, 0x0EE9D421, 0x0EF9C522, 0x0F09D460, 0x0F19CC61, 0x0F29D4A0,
    0x0F39CCA1, 0x0F49D3E0, 0x0F59C8E1, 0x0F69D4B0, 0x0F79CCB1, 0x0F89D3F0, 0x0F99C8F1, 0x0FA61401, 0x0FB61402,
    0x0FC61403, 0x0FD61404, 0x0FE61405, 0x0FF61406, 0x10061407, 0x10161408, 0x10261409, 0x1036140A, 0x1046130B,
    0x10561441, 0x10661442, 0x10761443, 0x10861444, 0x10961445, 0x10A61446, 0x10B61447, 0x10C61348, 0x10D61049,
    0x10E60E4A, 0x10F60B4B, 0x11061481, 0x11161482, 0x11261483, 0x11361484, 0x11461485, 0x11561486, 0x11661487,
    0x11761388, 0x11861089, 0x11960E8A, 0x11A60B8B, 0x11B614C1, 0x11C614C2, 0x11D614C3, 0x11E614C4, 0x11F613C5,
    0x120611C6, 0x121610C7, 0x12260DC8, 0x12360BC9, 0x12460ACA, 0x125607CB, 0x126E1400, 0x127E1401, 0x128E1402,
    0x129E1403, 0x12AE0E04, 0x12BE0505, 0x12CE1440, 0x12DE1441, 0x12EE1242, 0x12FE0D43, 0x130E0844, 0x131E1480,
    0x132E1481, 0x133E1282, 0x134E0D83, 0x135E0884, 0x136E14C0, 0x137E11C1, 0x138E0DC2, 0x139E08C3, 0x13AE05C4,
    0x13BE1410, 0x13CE1411, 0x13DE1412, 0x13EE1413, 0x13FE0E14, 0x140E0515, 0x141E1450, 0x142E1451, 0x143E1252,
    0x144E0D53, 0x145E0854, 0x146E1490, 0x147E1491, 0x148E1292, 0x149E0D93, 0x14AE0894, 0x14BE14D0, 0x14CE11D1,
    0x14DE0DD2, 0x14EE08D3, 0x14FE05D4, 0x150E1420, 0x151E1421, 0x152E1422, 0x153E1423, 0x154E0E24, 0x155E0525,
    0x156E1460, 0x157E1461, 0x158E1262, 0x159E0D63, 0x15AE0864, 0x15BE14A0, 0x15CE14A1, 0x15DE12A2, 0x15EE0DA3,
    0x15FE08A4, 0x160E14E0, 0x161E11E1, 0x162E0DE2, 0x163E08E3, 0x164E05E4, 0x165E14B0, 0x166E14B1, 0x167E12B2,
    0x168E0DB3, 0x169E08B4, 0x16AE14F0, 0x16BE11F1, 0x16CE0DF2, 0x16DE08F3, 0x16EE05F4, 0x16F0D401, 0x1700D402,
    0x1710D403, 0x1720D404, 0x1730D405, 0x1740D406, 0x1750D407, 0x1760D408, 0x1770D409, 0x1780D40A, 0x1790D30B,
    0x17A0D441, 0x17B0D442, 0x17C0D443, 0x17D0D444, 0x17E0D445, 0x17F0D446, 0x1800D447, 0x1810D348, 0x1820D049,
    0x1830CE4A, 0x1840CB4B, 0x1850D481, 0x1860D482, 0x1870D483, 0x1880D484, 0x1890D485, 0x18A0D486, 0x18B0D487,
    0x18C0D388, 0x18D0D089, 0x18E0CE8A, 0x18F0CB8B, 0x1900D4C1, 0x1910D4C2, 0x1920D4C3, 0x1930D4C4, 0x1940D3C5,
    0x1950D1C6, 0x1960D0C7, 0x1970CDC8, 0x1980CBC9, 0x1990CACA, 0x19A0C7CB, 0x19B8D400, 0x19C8D401, 0x19D8D402,
    0x19E8D403, 0x19F8CE04, 0x1A08C505, 0x1A18D440, 0x1A28D441, 0x1A38D242, 0x1A48CD43, 0x1A58C844, 0x1A68D480,
    0x1A78D481, 0x1A88D282, 0x1A98CD83, 0x1AA8C884, 0x1AB8D4C0, 0x1AC8D1C1, 0x1AD8CDC2, 0x1AE8C8C3, 0x1AF8C5C4,
    0x1B08D410, 0x1B18D411, 0x1B28D412, 0x1B38D413, 0x1B48CE14, 0x1B58C515, 0x1B68D450, 0x1B78D451, 0x1B88D252,
    0x1B98CD53, 0x1BA8C854, 0x1BB8D490, 0x1BC8D491, 0x1BD8D292, 0x1BE8CD93, 0x1BF8C894, 0x1C08D4D0, 0x1C18D1D1,
    0x1C28CDD2, 0x1C38C8D3, 0x1C48C5D4, 0x1C58D420, 0x1C68D421, 0x1C78D422, 0x1C88D423, 0x1C98CE24, 0x1CA8C525,
    0x1CB8D460, 0x1CC8D461, 0x1CD8D262, 0x1CE8CD63, 0x1CF8C864, 0x1D08D4A0, 0x1D18D4A1, 0x1D28D2A2, 0x1D38CDA3,
    0x1D48C8A4, 0x1D58D4E0, 0x1D68D1E1, 0x1D78CDE2, 0x1D88C8E3, 0x1D98C5E4, 0x1DA8D4B0, 0x1DB8D4B1, 0x1DC8D2B2,
    0x1DD8CDB3, 0x1DE8C8B4, 0x1DF8D4F0, 0x1E08D1F1, 0x1E18CDF2, 0x1E28C8F3, 0x1E38C5F4, 0x1E449400, 0x1E549401,
    0x1E649402, 0x1E749003, 0x1E848804, 0x1E949440, 0x1EA49441, 0x1EB48F42, 0x1EC48943, 0x1ED48444, 0x1EE49480,
    0x1EF49481, 0x1F048F82, 0x1F148983, 0x1F248484, 0x1F3494C0, 0x1F4490C1, 0x1F548AC2, 0x1F6486C3, 0x1F747400,
    0x1F847401, 0x1F947402, 0x1FA47403, 0x1FB47404, 0x1FC46B05, 0x1FD47440, 0x1FE47441, 0x1FF47442, 0x20047043,
    0x20146C44, 0x20246645, 0x20347480, 0x20447481, 0x20547482, 0x20647083, 0x20746C84, 0x20846685, 0x209474C0,
    0x20A473C1, 0x20B46FC2, 0x20C46BC3, 0x20D468C4, 0x20E464C5, 0x20FC7400, 0x210C6501, 0x211C7440, 0x212C7480,
    0x213C6EC0, 0x214C7410, 0x215C6511, 0x216C7450, 0x217C7490, 0x218C6ED0, 0x219C7420, 0x21AC6521, 0x21BC7460,
    0x21CC74A0, 0x21DC6EE0, 0x21EC74B0, 0x21FC6EF0, 0x22039400, 0x22139401, 0x22239402, 0x22339403, 0x22439404,
    0x22538B05, 0x22639440, 0x22739441, 0x22839442, 0x22939043, 0x22A38C44, 0x22B38645, 0x22C39480, 0x22D39481,
    0x22E39482, 0x22F39083, 0x23038C84, 0x23138685, 0x232394C0, 0x233393C1, 0x23438FC2, 0x23538BC3, 0x236388C4,
    0x237384C5, 0x238B9400, 0x239B8501, 0x23AB9440, 0x23BB9480, 0x23CB8EC0, 0x23DB9410, 0x23EB8511, 0x23FB9450,
    0x240B9490, 0x241B8ED0, 0x242B9420, 0x243B8521, 0x244B9460, 0x245B94A0, 0x246B8EE0, 0x247B94B0, 0x248B8EF0,
    0x24937400, 0x24A37401, 0x24B37402, 0x24C37403, 0x24D37404, 0x24E37405, 0x24F37006, 0x25036B07, 0x25137440,
    0x25237441, 0x25337442, 0x25437443, 0x25537344, 0x25636E45, 0x25736946, 0x25836647, 0x25937480, 0x25A37481,
    0x25B37482, 0x25C37483, 0x25D37384, 0x25E36E85, 0x25F36986, 0x26036687, 0x261374C0, 0x262374C1, 0x263373C2,
    0x26436FC3, 0x26536DC4, 0x266369C5, 0x267366C6, 0x268364C7, 0x269B7400, 0x26AB7101, 0x26BB7440, 0x26CB6A41,
    0x26DB7480, 0x26EB6A81, 0x26FB72C0, 0x270B67C1, 0x271B7410, 0x272B7111, 0x273B7450, 0x274B6A51, 0x275B7490,
    0x276B6A91, 0x277B72D0, 0x278B67D1, 0x279B7420, 0x27AB7121, 0x27BB7460, 0x27CB6A61, 0x27DB74A0, 0x27EB6AA1,
    0x27FB72E0, 0x280B67E1, 0x281B74B0, 0x282B6AB1, 0x283B72F0, 0x284B67F1, 0x28545400, 0x28645401, 0x28745402,
    0x28845403, 0x28945404, 0x28A45405, 0x28B45306, 0x28C44E07, 0x28D44708, 0x28E45440, 0x28F45441, 0x29045442,
    0x29145443, 0x29245444, 0x29344F45, 0x29444B46, 0x29544847, 0x29645480, 0x29745481, 0x29845482, 0x29945483,
    0x29A45484, 0x29B44F85, 0x29C44B86, 0x29D44887, 0x29E454C0, 0x29F454C1, 0x2A0453C2, 0x2A1450C3, 0x2A244EC4,
    0x2A344AC5, 0x2A4447C6, 0x2A5445C7, 0x2A6C5400, 0x2A7C5401, 0x2A8C4502, 0x2A9C5440, 0x2AAC4C41, 0x2ABC5480,
    0x2ACC4C81, 0x2ADC53C0, 0x2AEC48C1, 0x2AFC5410, 0x2B0C5411, 0x2B1C4512, 0x2B2C5450, 0x2B3C4C51, 0x2B4C5490,
    0x2B5C4C91, 0x2B6C53D0, 0x2B7C48D1, 0x2B8C5420, 0x2B9C5421, 0x2BAC4522, 0x2BBC5460, 0x2BCC4C61, 0x2BDC54A0,
    0x2BEC4CA1, 0x2BFC53E0, 0x2C0C48E1, 0x2C1C54B0, 0x2C2C4CB1, 0x2C3C53F0, 0x2C4C48F1, 0x2C529400, 0x2C629401,
    0x2C729402, 0x2C829403, 0x2C929404, 0x2CA29405, 0x2CB29306, 0x2CC28E07, 0x2CD28708, 0x2CE29440, 0x2CF29441,
    0x2D029442, 0x2D129443, 0x2D229444, 0x2D328F45, 0x2D428B46, 0x2D528847, 0x2D629480, 0x2D729481, 0x2D829482,
    0x2D929483, 0x2DA29484, 0x2DB28F85, 0x2DC28B86, 0x2DD28887, 0x2DE294C0, 0x2DF294C1, 0x2E0293C2, 0x2E1290C3,
    0x2E228EC4, 0x2E328AC5, 0x2E4287C6, 0x2E5285C7, 0x2E6A9400, 0x2E7A9401, 0x2E8A8502, 0x2E9A9440, 0x2EAA8C41,
    0x2EBA9480, 0x2ECA8C81, 0x2EDA93C0, 0x2EEA88C1, 0x2EFA9410, 0x2F0A9411, 0x2F1A8512, 0x2F2A9450, 0x2F3A8C51,
    0x2F4A9490, 0x2F5A8C91, 0x2F6A93D0, 0x2F7A88D1, 0x2F8A9420, 0x2F9A9421, 0x2FAA8522, 0x2FBA9460, 0x2FCA8C61,
    0x2FDA94A0, 0x2FEA8CA1, 0x2FFA93E0, 0x300A88E1, 0x301A94B0, 0x302A8CB1, 0x303A93F0, 0x304A88F1, 0x30535401,
    0x30635402, 0x30735403, 0x30835404, 0x30935405, 0x30A35406, 0x30B35407, 0x30C35308, 0x30D34E09, 0x30E34A0A,
    0x30F35441, 0x31035442, 0x31135443, 0x31235444, 0x31335445, 0x31435246, 0x31534F47, 0x31634B48, 0x31734849,
    0x3183454A, 0x31935481, 0x31A35482, 0x31B35483, 0x31C35484, 0x31D35485, 0x31E35286, 0x31F34F87, 0x32034B88,
    0x32134889, 0x3223458A, 0x323354C1, 0x324354C2, 0x325354C3, 0x326352C4, 0x32734FC5, 0x32834CC6, 0x32934AC7,
    0x32A347C8, 0x32B345C9, 0x32CB5400, 0x32DB5401, 0x32EB5102, 0x32FB4703, 0x330B5440, 0x331B5241, 0x332B4A42,
    0x333B5480, 0x334B5281, 0x335B4A82, 0x336B54C0, 0x337B4DC1, 0x338B47C2, 0x339B5410, 0x33AB5411, 0x33BB5112,
    0x33CB4713, 0x33DB5450, 0x33EB5251, 0x33FB4A52, 0x340B5490, 0x341B5291, 0x342B4A92, 0x343B54D0, 0x344B4DD1,
    0x345B47D2, 0x346B5420, 0x347B5421, 0x348B5122, 0x349B4723, 0x34AB5460, 0x34BB5261, 0x34CB4A62, 0x34DB54A0,
    0x34EB52A1, 0x34FB4AA2, 0x350B54E0, 0x351B4DE1, 0x352B47E2, 0x353B54B0, 0x354B52B1, 0x355B4AB2, 0x356B54F0,
    0x357B4DF1, 0x358B47F2, 0x35927401, 0x35A27402, 0x35B27403, 0x35C27404, 0x35D27405, 0x35E27406, 0x35F27407,
    0x36027308, 0x36126E09, 0x36226A0A, 0x36327441, 0x36427442, 0x36527443, 0x36627444, 0x36727445, 0x36827246,
    0x36926F47, 0x36A26B48, 0x36B26849, 0x36C2654A, 0x36D27481, 0x36E27482, 0x36F27483, 0x37027484, 0x37127485,
    0x37227286, 0x37326F87, 0x37426B88, 0x37526889, 0x3762658A, 0x377274C1, 0x378274C2, 0x379274C3, 0x37A272C4,
    0x37B26FC5, 0x37C26CC6, 0x37D26AC7, 0x37E267C8, 0x37F265C9, 0x380A7400, 0x381A7401, 0x382A7102, 0x383A6703,
    0x384A7440, 0x385A7241, 0x386A6A42, 0x387A7480, 0x388A7281, 0x389A6A82, 0x38AA74C0, 0x38BA6DC1, 0x38CA67C2,
    0x38DA7410, 0x38EA7411, 0x38FA7112, 0x390A6713, 0x391A7450, 0x392A7251, 0x393A6A52, 0x394A7490, 0x395A7291,
    0x396A6A92, 0x397A74D0, 0x398A6DD1, 0x399A67D2, 0x39AA7420, 0x39BA7421, 0x39CA7122, 0x39DA6723, 0x39EA7460,
    0x39FA7261, 0x3A0A6A62, 0x3A1A74A0, 0x3A2A72A1, 0x3A3A6AA2, 0x3A4A74E0, 0x3A5A6DE1, 0x3A6A67E2, 0x3A7A74B0,
    0x3A8A72B1, 0x3A9A6AB2, 0x3AAA74F0, 0x3ABA6DF1, 0x3ACA67F2, 0x3AD25401, 0x3AE25402, 0x3AF25403, 0x3B025404,
    0x3B125405, 0x3B225406, 0x3B325407, 0x3B425408, 0x3B525409, 0x3B62540A, 0x3B72530B, 0x3B825441, 0x3B925442,
    0x3BA25443, 0x3BB25444, 0x3BC25445, 0x3BD25446, 0x3BE25447, 0x3BF25348, 0x3C025049, 0x3C124E4A, 0x3C224B4B,
    0x3C325481, 0x3C425482, 0x3C525483, 0x3C625484, 0x3C725485, 0x3C825486, 0x3C925487, 0x3CA25388, 0x3CB25089,
    0x3CC24E8A, 0x3CD24B8B, 0x3CE254C1, 0x3CF254C2, 0x3D0254C3, 0x3D1254C4, 0x3D2253C5, 0x3D3251C6, 0x3D4250C7,
    0x3D524DC8, 0x3D624BC9, 0x3D724ACA, 0x3D8247CB, 0x3D9A5400, 0x3DAA5401, 0x3DBA5402, 0x3DCA5403, 0x3DDA4E04,
    0x3DEA4505, 0x3DFA5440, 0x3E0A5441, 0x3E1A5242, 0x3E2A4D43, 0x3E3A4844, 0x3E4A5480, 0x3E5A5481, 0x3E6A5282,
    0x3E7A4D83, 0x3E8A4884, 0x3E9A54C0, 0x3EAA51C1, 0x3EBA4DC2, 0x3ECA48C3, 0x3EDA45C4, 0x3EEA5410, 0x3EFA5411,
    0x3F0A5412, 0x3F1A5413, 0x3F2A4E14, 0x3F3A4515, 0x3F4A5450, 0x3F5A5451, 0x3F6A5252, 0x3F7A4D53, 0x3F8A4854,
    0x3F9A5490, 0x3FAA5491, 0x3FBA5292, 0x3FCA4D93, 0x3FDA4894, 0x3FEA54D0, 0x3FFA51D1, 0x400A4DD2, 0x401A48D3,
    0x402A45D4, 0x403A5420, 0x404A5421, 0x405A5422, 0x406A5423, 0x407A4E24, 0x408A4525, 0x409A5460, 0x40AA5461,
    0x40BA5262, 0x40CA4D63, 0x40DA4864, 0x40EA54A0, 0x40FA54A1, 0x410A52A2, 0x411A4DA3, 0x412A48A4, 0x413A54E0,
    0x414A51E1, 0x415A4DE2, 0x416A48E3, 0x417A45E4, 0x418A54B0, 0x419A54B1, 0x41AA52B2, 0x41BA4DB3, 0x41CA48B4,
    0x41DA54F0, 0x41EA51F1, 0x41FA4DF2, 0x420A48F3, 0x421A45F4, 0x42243401, 0x42343402, 0x42443403, 0x42543404,
    0x42643405, 0x42743406, 0x42843407, 0x42943408, 0x42A43409, 0x42B4310A, 0x42C42B0B, 0x42D43441, 0x42E43442,
    0x42F43443, 0x43043444, 0x43143445, 0x43243446, 0x43343347, 0x43442F48, 0x43542C49, 0x43642A4A, 0x4374264B,
    0x43843481, 0x43943482, 0x43A43483, 0x43B43484, 0x43C43485, 0x43D43486, 0x43E43387, 0x43F42F88, 0x44042C89,
    0x44142A8A, 0x4424268B, 0x443434C1, 0x444434C2, 0x445434C3, 0x446434C4, 0x447431C5, 0x44842FC6, 0x44942DC7,
    0x44A42AC8, 0x44B428C9, 0x44C426CA, 0x44D424CB, 0x44EC3400, 0x44FC3401, 0x450C3402, 0x451C2E03, 0x452C2704,
    0x453C3440, 0x454C3441, 0x455C2E42, 0x456C2843, 0x457C3480, 0x458C3481, 0x459C2E82, 0x45AC2883, 0x45BC34C0,
    0x45CC2FC1, 0x45DC2AC2, 0x45EC25C3, 0x45FC3410, 0x460C3411, 0x461C3412, 0x462C2E13, 0x463C2714, 0x464C3450,
    0x465C3451, 0x466C2E52, 0x467C2853, 0x468C3490, 0x469C3491, 0x46AC2E92, 0x46BC2893, 0x46CC34D0, 0x46DC2FD1,
    0x46EC2AD2, 0x46FC25D3, 0x470C3420, 0x471C3421, 0x472C3422, 0x473C2E23, 0x474C2724, 0x475C3460, 0x476C3461,
    0x477C2E62, 0x478C2863, 0x479C34A0, 0x47AC34A1, 0x47BC2EA2, 0x47CC28A3, 0x47DC34E0, 0x47EC2FE1, 0x47FC2AE2,
    0x480C25E3, 0x481C34B0, 0x482C34B1, 0x483C2EB2, 0x484C28B3, 0x485C34F0, 0x486C2FF1, 0x487C2AF2, 0x488C25F3,
    0x48919401, 0x48A19402, 0x48B19403, 0x48C19404, 0x48D19405, 0x48E19406, 0x48F19407, 0x49019408, 0x49119409,
    0x4921910A, 0x49318B0B, 0x49419441, 0x49519442, 0x49619443, 0x49719444, 0x49819445, 0x49919446, 0x49A19347,
    0x49B18F48, 0x49C18C49, 0x49D18A4A, 0x49E1864B, 0x49F19481, 0x4A019482, 0x4A119483, 0x4A219484, 0x4A319485,
    0x4A419486, 0x4A519387, 0x4A618F88, 0x4A718C89, 0x4A818A8A, 0x4A91868B, 0x4AA194C1, 0x4AB194C2, 0x4AC194C3,
    0x4AD194C4, 0x4AE191C5, 0x4AF18FC6, 0x4B018DC7, 0x4B118AC8, 0x4B2188C9, 0x4B3186CA, 0x4B4184CB, 0x4B599400,
    0x4B699401, 0x4B799402, 0x4B898E03, 0x4B998704, 0x4BA99440, 0x4BB99441, 0x4BC98E42, 0x4BD98843, 0x4BE99480,
    0x4BF99481, 0x4C098E82, 0x4C198883, 0x4C2994C0, 0x4C398FC1, 0x4C498AC2, 0x4C5985C3, 0x4C699410, 0x4C799411,
    0x4C899412, 0x4C998E13, 0x4CA98714, 0x4CB99450, 0x4CC99451, 0x4CD98E52, 0x4CE98853, 0x4CF99490, 0x4D099491,
    0x4D198E92, 0x4D298893, 0x4D3994D0, 0x4D498FD1, 0x4D598AD2, 0x4D6985D3, 0x4D799420, 0x4D899421, 0x4D999422,
    0x4DA98E23, 0x4DB98724, 0x4DC99460, 0x4DD99461, 0x4DE98E62, 0x4DF98863, 0x4E0994A0, 0x4E1994A1, 0x4E298EA2,
    0x4E3988A3, 0x4E4994E0, 0x4E598FE1, 0x4E698AE2, 0x4E7985E3, 0x4E8994B0, 0x4E9994B1, 0x4EA98EB2, 0x4EB988B3,
    0x4EC994F0, 0x4ED98FF1, 0x4EE98AF2, 0x4EF985F3, 0x4F033401, 0x4F133402, 0x4F233403, 0x4F333404, 0x4F433405,
    0x4F533406, 0x4F633407, 0x4F733408, 0x4F833409, 0x4F93340A, 0x4FA3340B, 0x4FB33441, 0x4FC33442, 0x4FD33443,
    0x4FE33444, 0x4FF33445, 0x50033446, 0x50133447, 0x50233448, 0x50333349, 0x5043314A, 0x50532E4B, 0x50633481,
    0x50733482, 0x50833483, 0x50933484, 0x50A33485, 0x50B33486, 0x50C33487, 0x50D33488, 0x50E33389, 0x50F3318A,
    0x51032E8B, 0x511334C1, 0x512334C2, 0x513334C3, 0x514334C4, 0x515334C5, 0x516333C6, 0x517331C7, 0x51832FC8,
    0x51932DC9, 0x51A32BCA, 0x51B329CB, 0x51CB3400, 0x51DB3401, 0x51EB3402, 0x51FB3403, 0x520B3304, 0x521B2A05,
    0x522B3440, 0x523B3441, 0x524B3442, 0x525B2F43, 0x526B2B44, 0x527B2545, 0x528B3480, 0x529B3481, 0x52AB3482,
    0x52BB2F83, 0x52CB2B84, 0x52DB2585, 0x52EB34C0, 0x52FB33C1, 0x530B2EC2, 0x531B2AC3, 0x532B27C4, 0x533B3410,
    0x534B3411, 0x535B3412, 0x536B3413, 0x537B3314, 0x538B2A15, 0x539B3450, 0x53AB3451, 0x53BB3452, 0x53CB2F53,
    0x53DB2B54, 0x53EB2555, 0x53FB3490, 0x540B3491, 0x541B3492, 0x542B2F93, 0x543B2B94, 0x544B2595, 0x545B34D0,
    0x546B33D1, 0x547B2ED2, 0x548B2AD3, 0x549B27D4, 0x54AB3420, 0x54BB3421, 0x54CB3422, 0x54DB3423, 0x54EB3324,
    0x54FB2A25, 0x550B3460, 0x551B3461, 0x552B3462, 0x553B2F63, 0x554B2B64, 0x555B2565, 0x556B34A0, 0x557B34A1,
    0x558B34A2, 0x559B2FA3, 0x55AB2BA4, 0x55BB25A5, 0x55CB34E0, 0x55DB33E1, 0x55EB2EE2, 0x55FB2AE3, 0x560B27E4,
    0x561B34B0, 0x562B34B1, 0x563B34B2, 0x564B2FB3, 0x565B2BB4, 0x566B25B5, 0x567B34F0, 0x568B33F1, 0x569B2EF2,
    0x56AB2AF3, 0x56BB27F4, 0x56C17401, 0x56D17402, 0x56E17403, 0x56F17404, 0x57017405, 0x57117406, 0x57217407,
    0x57317408, 0x57417409, 0x5751740A, 0x5761740B, 0x57717441, 0x57817442, 0x57917443, 0x57A17444, 0x57B17445,
    0x57C17446, 0x57D17447, 0x57E17448, 0x57F17349, 0x5801714A, 0x58116E4B, 0x58217481, 0x58317482, 0x58417483,
    0x58517484, 0x58617485, 0x58717486, 0x58817487, 0x58917488, 0x58A17389, 0x58B1718A, 0x58C16E8B, 0x58D174C1,
    0x58E174C2, 0x58F174C3, 0x590174C4, 0x591174C5, 0x592173C6, 0x593171C7, 0x59416FC8, 0x59516DC9, 0x59616BCA,
    0x597169CB, 0x59897400, 0x59997401, 0x59A97402, 0x59B97403, 0x59C97304, 0x59D96A05, 0x59E97440, 0x59F97441,
    0x5A097442, 0x5A196F43, 0x5A296B44, 0x5A396545, 0x5A497480, 0x5A597481, 0x5A697482, 0x5A796F83, 0x5A896B84,
    0x5A996585, 0x5AA974C0, 0x5AB973C1, 0x5AC96EC2, 0x5AD96AC3, 0x5AE967C4, 0x5AF97410, 0x5B097411, 0x5B197412,
    0x5B297413, 0x5B397314, 0x5B496A15, 0x5B597450, 0x5B697451, 0x5B797452, 0x5B896F53, 0x5B996B54, 0x5BA96555,
    0x5BB97490, 0x5BC97491, 0x5BD97492, 0x5BE96F93, 0x5BF96B94, 0x5C096595, 0x5C1974D0, 0x5C2973D1, 0x5C396ED2,
    0x5C496AD3, 0x5C5967D4, 0x5C697420, 0x5C797421, 0x5C897422, 0x5C997423, 0x5CA97324, 0x5CB96A25, 0x5CC97460,
    0x5CD97461, 0x5CE97462, 0x5CF96F63, 0x5D096B64, 0x5D196565, 0x5D2974A0, 0x5D3974A1, 0x5D4974A2, 0x5D596FA3,
    0x5D696BA4, 0x5D7965A5, 0x5D8974E0, 0x5D9973E1, 0x5DA96EE2, 0x5DB96AE3, 0x5DC967E4, 0x5DD974B0, 0x5DE974B1,
    0x5DF974B2, 0x5E096FB3, 0x5E196BB4, 0x5E2965B5, 0x5E3974F0, 0x5E4973F1, 0x5E596EF2, 0x5E696AF3, 0x5E7967F4,
    0x5E823402, 0x5E923403, 0x5EA23404, 0x5EB23405, 0x5EC23406, 0x5ED23407, 0x5EE23408, 0x5EF23409, 0x5F02340A,
    0x5F12340B, 0x5F223442, 0x5F323443, 0x5F423444, 0x5F523445, 0x5F623446, 0x5F723447, 0x5F823448, 0x5F923449,
    0x5FA2344A, 0x5FB2344B, 0x5FC23482, 0x5FD23483, 0x5FE23484, 0x5FF23485, 0x60023486, 0x60123487, 0x60223488,
    0x60323489, 0x6042348A, 0x6052348B, 0x606234C2, 0x607234C3, 0x608234C4, 0x609234C5, 0x60A234C6, 0x60B234C7,
    0x60C233C8, 0x60D232C9, 0x60E230CA, 0x60F22FCB, 0x610A3400, 0x611A3401, 0x612A3402, 0x613A3403, 0x614A3404,
    0x615A3405, 0x616A3106, 0x617A2C07, 0x618A2508, 0x619A3440, 0x61AA3441, 0x61BA3442, 0x61CA3443, 0x61DA3344,
    0x61EA2E45, 0x61FA2A46, 0x620A2747, 0x621A3480, 0x622A3481, 0x623A3482, 0x624A3483, 0x625A3384, 0x626A2E85,
    0x627A2A86, 0x628A2787, 0x629A34C0, 0x62AA34C1, 0x62BA33C2, 0x62CA30C3, 0x62DA2DC4, 0x62EA2AC5, 0x62FA27C6,
    0x630A24C7, 0x631A3410, 0x632A3411, 0x633A3412, 0x634A3413, 0x635A3414, 0x636A3415, 0x637A3116, 0x638A2C17,
    0x639A2518, 0x63AA3450, 0x63BA3451, 0x63CA3452, 0x63DA3453, 0x63EA3354, 0x63FA2E55, 0x640A2A56, 0x641A2757,
    0x642A3490, 0x643A3491, 0x644A3492, 0x645A3493, 0x646A3394, 0x647A2E95, 0x648A2A96, 0x649A2797, 0x64AA34D0,
    0x64BA34D1, 0x64CA33D2, 0x64DA30D3, 0x64EA2DD4, 0x64FA2AD5, 0x650A27D6, 0x651A24D7, 0x652A3420, 0x653A3421,
    0x654A3422, 0x655A3423, 0x656A3424, 0x657A3425, 0x658A3126, 0x659A2C27, 0x65AA2528, 0x65BA3460, 0x65CA3461,
    0x65DA3462, 0x65EA3463, 0x65FA3364, 0x660A2E65, 0x661A2A66, 0x662A2767, 0x663A34A0, 0x664A34A1, 0x665A34A2,
    0x666A34A3, 0x667A33A4, 0x668A2EA5, 0x669A2AA6, 0x66AA27A7, 0x66BA34E0, 0x66CA34E1, 0x66DA33E2, 0x66EA30E3,
    0x66FA2DE4, 0x670A2AE5, 0x671A27E6, 0x672A24E7, 0x673A34B0, 0x674A34B1, 0x675A34B2, 0x676A34B3, 0x677A33B4,
    0x678A2EB5, 0x679A2AB6, 0x67AA27B7, 0x67BA34F0, 0x67CA34F1, 0x67DA33F2, 0x67EA30F3, 0x67FA2DF4, 0x680A2AF5,
    0x681A27F6, 0x682A24F7, 0x68315402, 0x68415403, 0x68515404, 0x68615405, 0x68715406, 0x68815407, 0x68915408,
    0x68A15409, 0x68B1540A, 0x68C1540B, 0x68D15442, 0x68E15443, 0x68F15444, 0x69015445, 0x69115446, 0x69215447,
    0x69315448, 0x69415449, 0x6951544A, 0x6961544B, 0x69715482, 0x69815483, 0x69915484, 0x69A15485, 0x69B15486,
    0x69C15487, 0x69D15488, 0x69E15489, 0x69F1548A, 0x6A01548B, 0x6A1154C2, 0x6A2154C3, 0x6A3154C4, 0x6A4154C5,
    0x6A5154C6, 0x6A6154C7, 0x6A7153C8, 0x6A8152C9, 0x6A9150CA, 0x6AA14FCB, 0x6AB95400, 0x6AC95401, 0x6AD95402,
    0x6AE95403, 0x6AF95404, 0x6B095405, 0x6B195106, 0x6B294C07, 0x6B394508, 0x6B495440, 0x6B595441, 0x6B695442,
    0x6B795443, 0x6B895344, 0x6B994E45, 0x6BA94A46, 0x6BB94747, 0x6BC95480, 0x6BD95481, 0x6BE95482, 0x6BF95483,
    0x6C095384, 0x6C194E85, 0x6C294A86, 0x6C394787, 0x6C4954C0, 0x6C5954C1, 0x6C6953C2, 0x6C7950C3, 0x6C894DC4,
    0x6C994AC5, 0x6CA947C6, 0x6CB944C7, 0x6CC95410, 0x6CD95411, 0x6CE95412, 0x6CF95413, 0x6D095414, 0x6D195415,
    0x6D295116, 0x6D394C17, 0x6D494518, 0x6D595450, 0x6D695451, 0x6D795452, 0x6D895453, 0x6D995354, 0x6DA94E55,
    0x6DB94A56, 0x6DC94757, 0x6DD95490, 0x6DE95491, 0x6DF95492, 0x6E095493, 0x6E195394, 0x6E294E95, 0x6E394A96,
    0x6E494797, 0x6E5954D0, 0x6E6954D1, 0x6E7953D2, 0x6E8950D3, 0x6E994DD4, 0x6EA94AD5, 0x6EB947D6, 0x6EC944D7,
    0x6ED95420, 0x6EE95421, 0x6EF95422, 0x6F095423, 0x6F195424, 0x6F295425, 0x6F395126, 0x6F494C27, 0x6F594528,
    0x6F695460, 0x6F795461, 0x6F895462, 0x6F995463, 0x6FA95364, 0x6FB94E65, 0x6FC94A66, 0x6FD94767, 0x6FE954A0,
    0x6FF954A1, 0x700954A2, 0x701954A3, 0x702953A4, 0x70394EA5, 0x70494AA6, 0x705947A7, 0x706954E0, 0x707954E1,
    0x708953E2, 0x709950E3, 0x70A94DE4, 0x70B94AE5, 0x70C947E6, 0x70D944E7, 0x70E954B0, 0x70F954B1, 0x710954B2,
    0x711954B3, 0x712953B4, 0x71394EB5, 0x71494AB6, 0x715947B7, 0x716954F0, 0x717954F1, 0x718953F2, 0x719950F3,
    0x71A94DF4, 0x71B94AF5, 0x71C947F6, 0x71D944F7, 0x71E13404, 0x71F13405, 0x72013406, 0x72113407, 0x72213408,
    0x72313409, 0x7241340A, 0x7251340B, 0x72613444, 0x72713445, 0x72813446, 0x72913447, 0x72A13448, 0x72B13449,
    0x72C1344A, 0x72D1344B, 0x72E13484, 0x72F13485, 0x73013486, 0x73113487, 0x73213488, 0x73313489, 0x7341348A,
    0x7351348B, 0x736134C4, 0x737134C5, 0x738134C6, 0x739134C7, 0x73A134C8, 0x73B134C9, 0x73C134CA, 0x73D134CB,
    0x73E93401, 0x73F93402, 0x74093403, 0x74193404, 0x74293405, 0x74393406, 0x74493407, 0x74593408, 0x74693309,
    0x74792F0A, 0x74892A0B, 0x74993441, 0x74A93442, 0x74B93443, 0x74C93444, 0x74D93445, 0x74E93446, 0x74F93247,
    0x75092E48, 0x75192B49, 0x7529294A, 0x7539254B, 0x75493481, 0x75593482, 0x75693483, 0x75793484, 0x75893485,
    0x75993486, 0x75A93287, 0x75B92E88, 0x75C92B89, 0x75D9298A, 0x75E9258B, 0x75F934C1, 0x760934C2, 0x761934C3,
    0x762933C4, 0x763930C5, 0x76492EC6, 0x76592CC7, 0x76692AC8, 0x767927C9, 0x768925CA, 0x76993411, 0x76A93412,
    0x76B93413, 0x76C93414, 0x76D93415, 0x76E93416, 0x76F93417, 0x77093418, 0x77193319, 0x77292F1A, 0x77392A1B,
    0x77493451, 0x77593452, 0x77693453, 0x77793454, 0x77893455, 0x77993456, 0x77A93257, 0x77B92E58, 0x77C92B59,
    0x77D9295A, 0x77E9255B, 0x77F93491, 0x78093492, 0x78193493, 0x78293494, 0x78393495, 0x78493496, 0x78593297,
    0x78692E98, 0x78792B99, 0x7889299A, 0x7899259B, 0x78A934D1, 0x78B934D2, 0x78C934D3, 0x78D933D4, 0x78E930D5,
    0x78F92ED6, 0x79092CD7, 0x79192AD8, 0x792927D9, 0x793925DA, 0x79493421, 0x79593422, 0x79693423, 0x79793424,
    0x79893425, 0x79993426, 0x79A93427, 0x79B93428, 0x79C93329, 0x79D92F2A, 0x79E92A2B, 0x79F93461, 0x7A093462,
    0x7A193463, 0x7A293464, 0x7A393465, 0x7A493466, 0x7A593267, 0x7A692E68, 0x7A792B69, 0x7A89296A, 0x7A99256B,
    0x7AA934A1, 0x7AB934A2, 0x7AC934A3, 0x7AD934A4, 0x7AE934A5, 0x7AF934A6, 0x7B0932A7, 0x7B192EA8, 0x7B292BA9,
    0x7B3929AA, 0x7B4925AB, 0x7B5934E1, 0x7B6934E2, 0x7B7934E3, 0x7B8933E4, 0x7B9930E5, 0x7BA92EE6, 0x7BB92CE7,
    0x7BC92AE8, 0x7BD927E9, 0x7BE925EA, 0x7BF934B1, 0x7C0934B2, 0x7C1934B3, 0x7C2934B4, 0x7C3934B5, 0x7C4934B6,
    0x7C5932B7, 0x7C692EB8, 0x7C792BB9, 0x7C8929BA, 0x7C9925BB, 0x7CA934F1, 0x7CB934F2, 0x7CC934F3, 0x7CD933F4,
    0x7CE930F5, 0x7CF92EF6, 0x7D092CF7, 0x7D192AF8, 0x7D2927F9, 0x7D3925FA, 0x7D441402, 0x7D541403, 0x7D641404,
    0x7D741405, 0x7D841406, 0x7D941407, 0x7DA41408, 0x7DB41409, 0x7DC4140A, 0x7DD4140B, 0x7DE41442, 0x7DF41443,
    0x7E041444, 0x7E141445, 0x7E241446, 0x7E341447, 0x7E441448, 0x7E541449, 0x7E64144A, 0x7E74144B, 0x7E841482,
    0x7E941483, 0x7EA41484, 0x7EB41485, 0x7EC41486, 0x7ED41487, 0x7EE41488, 0x7EF41489, 0x7F04148A, 0x7F14148B,
    0x7F2414C2, 0x7F3414C3, 0x7F4414C4, 0x7F5414C5, 0x7F6414C6, 0x7F7414C7, 0x7F8413C8, 0x7F9412C9, 0x7FA410CA,
    0x7FB40FCB, 0x7FCC1400, 0x7FDC1401, 0x7FEC1402, 0x7FFC1403, 0x800C1404, 0x801C1405, 0x802C1106, 0x803C0C07,
    0x804C0508, 0x805C1440, 0x806C1441, 0x807C1442, 0x808C1443, 0x809C1344, 0x80AC0E45, 0x80BC0A46, 0x80CC0747,
    0x80DC1480, 0x80EC1481, 0x80FC1482, 0x810C1483, 0x811C1384, 0x812C0E85, 0x813C0A86, 0x814C0787, 0x815C14C0,
    0x816C14C1, 0x817C13C2, 0x818C10C3, 0x819C0DC4, 0x81AC0AC5, 0x81BC07C6, 0x81CC04C7, 0x81DC1410, 0x81EC1411,
    0x81FC1412, 0x820C1413, 0x821C1414, 0x822C1415, 0x823C1116, 0x824C0C17, 0x825C0518, 0x826C1450, 0x827C1451,
    0x828C1452, 0x829C1453, 0x82AC1354, 0x82BC0E55, 0x82CC0A56, 0x82DC0757, 0x82EC1490, 0x82FC1491, 0x830C1492,
    0x831C1493, 0x832C1394, 0x833C0E95, 0x834C0A96, 0x835C0797, 0x836C14D0, 0x837C14D1, 0x838C13D2, 0x839C10D3,
    0x83AC0DD4, 0x83BC0AD5, 0x83CC07D6, 0x83DC04D7, 0x83EC1420, 0x83FC1421, 0x840C1422, 0x841C1423, 0x842C1424,
    0x843C1425, 0x844C1126, 0x845C0C27, 0x846C0528, 0x847C1460, 0x848C1461, 0x849C1462, 0x84AC1463, 0x84BC1364,
    0x84CC0E65, 0x84DC0A66, 0x84EC0767, 0x84FC14A0, 0x850C14A1, 0x851C14A2, 0x852C14A3, 0x853C13A4, 0x854C0EA5,
    0x855C0AA6, 0x856C07A7, 0x857C14E0, 0x858C14E1, 0x859C13E2, 0x85AC10E3, 0x85BC0DE4, 0x85CC0AE5, 0x85DC07E6,
    0x85EC04E7, 0x85FC14B0, 0x860C14B1, 0x861C14B2, 0x862C14B3, 0x863C13B4, 0x864C0EB5, 0x865C0AB6, 0x866C07B7,
    0x867C14F0, 0x868C14F1, 0x869C13F2, 0x86AC10F3, 0x86BC0DF4, 0x86CC0AF5, 0x86DC07F6, 0x86EC04F7, 0x86F09402,
    0x87009403, 0x87109404, 0x87209405, 0x87309406, 0x87409407, 0x87509408, 0x87609409, 0x8770940A, 0x8780940B,
    0x87909442, 0x87A09443, 0x87B09444, 0x87C09445, 0x87D09446, 0x87E09447, 0x87F09448, 0x88009449, 0x8810944A,
    0x8820944B, 0x88309482, 0x88409483, 0x88509484, 0x88609485, 0x88709486, 0x88809487, 0x88909488, 0x88A09489,
    0x88B0948A, 0x88C0948B, 0x88D094C2, 0x88E094C3, 0x88F094C4, 0x890094C5, 0x891094C6, 0x892094C7, 0x893093C8,
    0x894092C9, 0x895090CA, 0x89608FCB, 0x89789400, 0x89889401, 0x89989402, 0x89A89403, 0x89B89404, 0x89C89405,
    0x89D89106, 0x89E88C07, 0x89F88508, 0x8A089440, 0x8A189441, 0x8A289442, 0x8A389443, 0x8A489344, 0x8A588E45,
    0x8A688A46, 0x8A788747, 0x8A889480, 0x8A989481, 0x8AA89482, 0x8AB89483, 0x8AC89384, 0x8AD88E85, 0x8AE88A86,
    0x8AF88787, 0x8B0894C0, 0x8B1894C1, 0x8B2893C2, 0x8B3890C3, 0x8B488DC4, 0x8B588AC5, 0x8B6887C6, 0x8B7884C7,
    0x8B889410, 0x8B989411, 0x8BA89412, 0x8BB89413, 0x8BC89414, 0x8BD89415, 0x8BE89116, 0x8BF88C17, 0x8C088518,
    0x8C189450, 0x8C289451, 0x8C389452, 0x8C489453, 0x8C589354, 0x8C688E55, 0x8C788A56, 0x8C888757, 0x8C989490,
    0x8CA89491, 0x8CB89492, 0x8CC89493, 0x8CD89394, 0x8CE88E95, 0x8CF88A96, 0x8D088797, 0x8D1894D0, 0x8D2894D1,
    0x8D3893D2, 0x8D4890D3, 0x8D588DD4, 0x8D688AD5, 0x8D7887D6, 0x8D8884D7, 0x8D989420, 0x8DA89421, 0x8DB89422,
    0x8DC89423, 0x8DD89424, 0x8DE89425, 0x8DF89126, 0x8E088C27, 0x8E188528, 0x8E289460, 0x8E389461, 0x8E489462,
    0x8E589463, 0x8E689364, 0x8E788E65, 0x8E888A66, 0x8E988767, 0x8EA894A0, 0x8EB894A1, 0x8EC894A2, 0x8ED894A3,
    0x8EE893A4, 0x8EF88EA5, 0x8F088AA6, 0x8F1887A7, 0x8F2894E0, 0x8F3894E1, 0x8F4893E2, 0x8F5890E3, 0x8F688DE4,
    0x8F788AE5, 0x8F8887E6, 0x8F9884E7, 0x8FA894B0, 0x8FB894B1, 0x8FC894B2, 0x8FD894B3, 0x8FE893B4, 0x8FF88EB5,
    0x90088AB6, 0x901887B7, 0x902894F0, 0x903894F1, 0x904893F2, 0x905890F3, 0x90688DF4, 0x90788AF5, 0x908887F6,
    0x909884F7, 0x90A31403, 0x90B31404, 0x90C31405, 0x90D31406, 0x90E31407, 0x90F31408, 0x91031409, 0x9113140A,
    0x9123140B, 0x91331443, 0x91431444, 0x91531445, 0x91631446, 0x91731447, 0x91831448, 0x91931449, 0x91A3144A,
    0x91B3144B, 0x91C31483, 0x91D31484, 0x91E31485, 0x91F31486, 0x92031487, 0x92131488, 0x92231489, 0x9233148A,
    0x9243148B, 0x925314C3, 0x926314C4, 0x927314C5, 0x928314C6, 0x929314C7, 0x92A314C8, 0x92B314C9, 0x92C314CA,
    0x92D313CB, 0x92EB1401, 0x92FB1402, 0x930B1403, 0x931B1404, 0x932B1405, 0x933B1406, 0x934B1407, 0x935B1108,
    0x936B0C09, 0x937B080A, 0x938B1441, 0x939B1442, 0x93AB1443, 0x93BB1444, 0x93CB1445, 0x93DB1146, 0x93EB0E47,
    0x93FB0A48, 0x940B0749, 0x941B044A, 0x942B1481, 0x943B1482, 0x944B1483, 0x945B1484, 0x946B1485, 0x947B1186,
    0x948B0E87, 0x949B0A88, 0x94AB0789, 0x94BB048A, 0x94CB14C1, 0x94DB14C2, 0x94EB13C3, 0x94FB11C4, 0x950B0EC5,
    0x951B0BC6, 0x952B0AC7, 0x953B07C8, 0x954B04C9, 0x955B1411, 0x956B1412, 0x957B1413, 0x958B1414, 0x959B1415,
    0x95AB1416, 0x95BB1417, 0x95CB1118, 0x95DB0C19, 0x95EB081A, 0x95FB1451, 0x960B1452, 0x961B1453, 0x962B1454,
    0x963B1455, 0x964B1156, 0x965B0E57, 0x966B0A58, 0x967B0759, 0x968B045A, 0x969B1491, 0x96AB1492, 0x96BB1493,
    0x96CB1494, 0x96DB1495, 0x96EB1196, 0x96FB0E97, 0x970B0A98, 0x971B0799, 0x972B049A, 0x973B14D1, 0x974B14D2,
    0x975B13D3, 0x976B11D4, 0x977B0ED5, 0x978B0BD6, 0x979B0AD7, 0x97AB07D8, 0x97BB04D9, 0x97CB1421, 0x97DB1422,
    0x97EB1423, 0x97FB1424, 0x980B1425, 0x981B1426, 0x982B1427, 0x983B1128, 0x984B0C29, 0x985B082A, 0x986B1461,
    0x987B1462, 0x988B1463, 0x989B1464, 0x98AB1465, 0x98BB1166, 0x98CB0E67, 0x98DB0A68, 0x98EB0769, 0x98FB046A,
    0x990B14A1, 0x991B14A2, 0x992B14A3, 0x993B14A4, 0x994B14A5, 0x995B11A6, 0x996B0EA7, 0x997B0AA8, 0x998B07A9,
    0x999B04AA, 0x99AB14E1, 0x99BB14E2, 0x99CB13E3, 0x99DB11E4, 0x99EB0EE5, 0x99FB0BE6, 0x9A0B0AE7, 0x9A1B07E8,
    0x9A2B04E9, 0x9A3B14B1, 0x9A4B14B2, 0x9A5B14B3, 0x9A6B14B4, 0x9A7B14B5, 0x9A8B11B6, 0x9A9B0EB7, 0x9AAB0AB8,
    0x9ABB07B9, 0x9ACB04BA, 0x9ADB14F1, 0x9AEB14F2, 0x9AFB13F3, 0x9B0B11F4, 0x9B1B0EF5, 0x9B2B0BF6, 0x9B3B0AF7,
    0x9B4B07F8, 0x9B5B04F9, 0x9B607403, 0x9B707404, 0x9B807405, 0x9B907406, 0x9BA07407, 0x9BB07408, 0x9BC07409,
    0x9BD0740A, 0x9BE0740B, 0x9BF07443, 0x9C007444, 0x9C107445, 0x9C207446, 0x9C307447, 0x9C407448, 0x9C507449,
    0x9C60744A, 0x9C70744B, 0x9C807483, 0x9C907484, 0x9CA07485, 0x9CB07486, 0x9CC07487, 0x9CD07488, 0x9CE07489,
    0x9CF0748A, 0x9D00748B, 0x9D1074C3, 0x9D2074C4, 0x9D3074C5, 0x9D4074C6, 0x9D5074C7, 0x9D6074C8, 0x9D7074C9,
    0x9D8074CA, 0x9D9073CB, 0x9DA87401, 0x9DB87402, 0x9DC87403, 0x9DD87404, 0x9DE87405, 0x9DF87406, 0x9E087407,
    0x9E187108, 0x9E286C09, 0x9E38680A, 0x9E487441, 0x9E587442, 0x9E687443, 0x9E787444, 0x9E887445, 0x9E987146,
    0x9EA86E47, 0x9EB86A48, 0x9EC86749, 0x9ED8644A, 0x9EE87481, 0x9EF87482, 0x9F087483, 0x9F187484, 0x9F287485,
    0x9F387186, 0x9F486E87, 0x9F586A88, 0x9F686789, 0x9F78648A, 0x9F8874C1, 0x9F9874C2, 0x9FA873C3, 0x9FB871C4,
    0x9FC86EC5, 0x9FD86BC6, 0x9FE86AC7, 0x9FF867C8, 0xA00864C9, 0xA0187411, 0xA0287412, 0xA0387413, 0xA0487414,
    0xA0587415, 0xA0687416, 0xA0787417, 0xA0887118, 0xA0986C19, 0xA0A8681A, 0xA0B87451, 0xA0C87452, 0xA0D87453,
    0xA0E87454, 0xA0F87455, 0xA1087156, 0xA1186E57, 0xA1286A58, 0xA1386759, 0xA148645A, 0xA1587491, 0xA1687492,
    0xA1787493, 0xA1887494, 0xA1987495, 0xA1A87196, 0xA1B86E97, 0xA1C86A98, 0xA1D86799, 0xA1E8649A, 0xA1F874D1,
    0xA20874D2, 0xA21873D3, 0xA22871D4, 0xA2386ED5, 0xA2486BD6, 0xA2586AD7, 0xA26867D8, 0xA27864D9, 0xA2887421,
    0xA2987422, 0xA2A87423, 0xA2B87424, 0xA2C87425, 0xA2D87426, 0xA2E87427, 0xA2F87128, 0xA3086C29, 0xA318682A,
    0xA3287461, 0xA3387462, 0xA3487463, 0xA3587464, 0xA3687465, 0xA3787166, 0xA3886E67, 0xA3986A68, 0xA3A86769,
    0xA3B8646A, 0xA3C874A1, 0xA3D874A2, 0xA3E874A3, 0xA3F874A4, 0xA40874A5, 0xA41871A6, 0xA4286EA7, 0xA4386AA8,
    0xA44867A9, 0xA45864AA, 0xA46874E1, 0xA47874E2, 0xA48873E3, 0xA49871E4, 0xA4A86EE5, 0xA4B86BE6, 0xA4C86AE7,
    0xA4D867E8, 0xA4E864E9, 0xA4F874B1, 0xA50874B2, 0xA51874B3, 0xA52874B4, 0xA53874B5, 0xA54871B6, 0xA5586EB7,
    0xA5686AB8, 0xA57867B9, 0xA58864BA, 0xA59874F1, 0xA5A874F2, 0xA5B873F3, 0xA5C871F4, 0xA5D86EF5, 0xA5E86BF6,
    0xA5F86AF7, 0xA60867F8, 0xA61864F9, 0xA6221405, 0xA6321406, 0xA6421407, 0xA6521408, 0xA6621409, 0xA672140A,
    0xA682140B, 0xA6921445, 0xA6A21446, 0xA6B21447, 0xA6C21448, 0xA6D21449, 0xA6E2144A, 0xA6F2144B, 0xA7021485,
    0xA7121486, 0xA7221487, 0xA7321488, 0xA7421489, 0xA752148A, 0xA762148B, 0xA77214C5, 0xA78214C6, 0xA79214C7,
    0xA7A214C8, 0xA7B214C9, 0xA7C214CA, 0xA7D214CB, 0xA7EA1401, 0xA7FA1402, 0xA80A1403, 0xA81A1404, 0xA82A1405,
    0xA83A1406, 0xA84A1407, 0xA85A1408, 0xA86A1409, 0xA87A140A, 0xA88A110B, 0xA89A1441, 0xA8AA1442, 0xA8BA1443,
    0xA8CA1444, 0xA8DA1445, 0xA8EA1446, 0xA8FA1447, 0xA90A1248, 0xA91A0F49, 0xA92A0D4A, 0xA93A0A4B, 0xA94A1481,
    0xA95A1482, 0xA96A1483, 0xA97A1484, 0xA98A1485, 0xA99A1486, 0xA9AA1487, 0xA9BA1288, 0xA9CA0F89, 0xA9DA0D8A,
    0xA9EA0A8B, 0xA9FA14C1, 0xAA0A14C2, 0xAA1A14C3, 0xAA2A14C4, 0xAA3A13C5, 0xAA4A10C6, 0xAA5A0FC7, 0xAA6A0DC8,
    0xAA7A0AC9, 0xAA8A09CA, 0xAA9A07CB, 0xAAAA1411, 0xAABA1412, 0xAACA1413, 0xAADA1414, 0xAAEA1415, 0xAAFA1416,
    0xAB0A1417, 0xAB1A1418, 0xAB2A1419, 0xAB3A141A, 0xAB4A111B, 0xAB5A1451, 0xAB6A1452, 0xAB7A1453, 0xAB8A1454,
    0xAB9A1455, 0xABAA1456, 0xABBA1457, 0xABCA1258, 0xABDA0F59, 0xABEA0D5A, 0xABFA0A5B, 0xAC0A1491, 0xAC1A1492,
    0xAC2A1493, 0xAC3A1494, 0xAC4A1495, 0xAC5A1496, 0xAC6A1497, 0xAC7A1298, 0xAC8A0F99, 0xAC9A0D9A, 0xACAA0A9B,
    0xACBA14D1, 0xACCA14D2, 0xACDA14D3, 0xACEA14D4, 0xACFA13D5, 0xAD0A10D6, 0xAD1A0FD7, 0xAD2A0DD8, 0xAD3A0AD9,
    0xAD4A09DA, 0xAD5A07DB, 0xAD6A1421, 0xAD7A1422, 0xAD8A1423, 0xAD9A1424, 0xADAA1425, 0xADBA1426, 0xADCA1427,
    0xADDA1428, 0xADEA1429, 0xADFA142A, 0xAE0A112B, 0xAE1A1461, 0xAE2A1462, 0xAE3A1463, 0xAE4A1464, 0xAE5A1465,
    0xAE6A1466, 0xAE7A1467, 0xAE8A1268, 0xAE9A0F69, 0xAEAA0D6A, 0xAEBA0A6B, 0xAECA14A1, 0xAEDA14A2, 0xAEEA14A3,
    0xAEFA14A4, 0xAF0A14A5, 0xAF1A14A6, 0xAF2A14A7, 0xAF3A12A8, 0xAF4A0FA9, 0xAF5A0DAA, 0xAF6A0AAB, 0xAF7A14E1,
    0xAF8A14E2, 0xAF9A14E3, 0xAFAA14E4, 0xAFBA13E5, 0xAFCA10E6, 0xAFDA0FE7, 0xAFEA0DE8, 0xAFFA0AE9, 0xB00A09EA,
    0xB01A07EB, 0xB02A14B1, 0xB03A14B2, 0xB04A14B3, 0xB05A14B4, 0xB06A14B5, 0xB07A14B6, 0xB08A14B7, 0xB09A12B8,
    0xB0AA0FB9, 0xB0BA0DBA, 0xB0CA0ABB, 0xB0DA14F1, 0xB0EA14F2, 0xB0FA14F3, 0xB10A14F4, 0xB11A13F5, 0xB12A10F6,
    0xB13A0FF7, 0xB14A0DF8, 0xB15A0AF9, 0xB16A09FA, 0xB17A07FB, 0xB1805405, 0xB1905406, 0xB1A05407, 0xB1B05408,
    0xB1C05409, 0xB1D0540A, 0xB1E0540B, 0xB1F05445, 0xB2005446, 0xB2105447, 0xB2205448, 0xB2305449, 0xB240544A,
    0xB250544B, 0xB2605485, 0xB2705486, 0xB2805487, 0xB2905488, 0xB2A05489, 0xB2B0548A, 0xB2C0548B, 0xB2D054C5,
    0xB2E054C6, 0xB2F054C7, 0xB30054C8, 0xB31054C9, 0xB32054CA, 0xB33054CB, 0xB3485401, 0xB3585402, 0xB3685403,
    0xB3785404, 0xB3885405, 0xB3985406, 0xB3A85407, 0xB3B85408, 0xB3C85409, 0xB3D8540A, 0xB3E8510B, 0xB3F85441,
    0xB4085442, 0xB4185443, 0xB4285444, 0xB4385445, 0xB4485446, 0xB4585447, 0xB4685248, 0xB4784F49, 0xB4884D4A,
    0xB4984A4B, 0xB4A85481, 0xB4B85482, 0xB4C85483, 0xB4D85484, 0xB4E85485, 0xB4F85486, 0xB5085487, 0xB5185288,
    0xB5284F89, 0xB5384D8A, 0xB5484A8B, 0xB55854C1, 0xB56854C2, 0xB57854C3, 0xB58854C4, 0xB59853C5, 0xB5A850C6,
    0xB5B84FC7, 0xB5C84DC8, 0xB5D84AC9, 0xB5E849CA, 0xB5F847CB, 0xB6085411, 0xB6185412, 0xB6285413, 0xB6385414,
    0xB6485415, 0xB6585416, 0xB6685417, 0xB6785418, 0xB6885419, 0xB698541A, 0xB6A8511B, 0xB6B85451, 0xB6C85452,
    0xB6D85453, 0xB6E85454, 0xB6F85455, 0xB7085456, 0xB7185457, 0xB7285258, 0xB7384F59, 0xB7484D5A, 0xB7584A5B,
    0xB7685491, 0xB7785492, 0xB7885493, 0xB7985494, 0xB7A85495, 0xB7B85496, 0xB7C85497, 0xB7D85298, 0xB7E84F99,
    0xB7F84D9A, 0xB8084A9B, 0xB81854D1, 0xB82854D2, 0xB83854D3, 0xB84854D4, 0xB85853D5, 0xB86850D6, 0xB8784FD7,
    0xB8884DD8, 0xB8984AD9, 0xB8A849DA, 0xB8B847DB, 0xB8C85421, 0xB8D85422, 0xB8E85423, 0xB8F85424, 0xB9085425,
    0xB9185426, 0xB9285427, 0xB9385428, 0xB9485429, 0xB958542A, 0xB968512B, 0xB9785461, 0xB9885462, 0xB9985463,
    0xB9A85464, 0xB9B85465, 0xB9C85466, 0xB9D85467, 0xB9E85268, 0xB9F84F69, 0xBA084D6A, 0xBA184A6B, 0xBA2854A1,
    0xBA3854A2, 0xBA4854A3, 0xBA5854A4, 0xBA6854A5, 0xBA7854A6, 0xBA8854A7, 0xBA9852A8, 0xBAA84FA9, 0xBAB84DAA,
    0xBAC84AAB, 0xBAD854E1, 0xBAE854E2, 0xBAF854E3, 0xBB0854E4, 0xBB1853E5, 0xBB2850E6, 0xBB384FE7, 0xBB484DE8,
    0xBB584AE9, 0xBB6849EA, 0xBB7847EB, 0xBB8854B1, 0xBB9854B2, 0xBBA854B3, 0xBBB854B4, 0xBBC854B5, 0xBBD854B6,
    0xBBE854B7, 0xBBF852B8, 0xBC084FB9, 0xBC184DBA, 0xBC284ABB, 0xBC3854F1, 0xBC4854F2, 0xBC5854F3, 0xBC6854F4,
    0xBC7853F5, 0xBC8850F6, 0xBC984FF7, 0xBCA84DF8, 0xBCB84AF9, 0xBCC849FA, 0xBCD847FB, 0xBCE11408, 0xBCF11409,
    0xBD01140A, 0xBD11140B, 0xBD211448, 0xBD311449, 0xBD41144A, 0xBD51144B, 0xBD611488, 0xBD711489, 0xBD81148A,
    0xBD91148B, 0xBDA114C8, 0xBDB114C9, 0xBDC114CA, 0xBDD114CB, 0xBDE91402, 0xBDF91403, 0xBE091404, 0xBE191405,
    0xBE291406, 0xBE391407, 0xBE491408, 0xBE591409, 0xBE69140A, 0xBE79140B, 0xBE891442, 0xBE991443, 0xBEA91444,
    0xBEB91445, 0xBEC91446, 0xBED91447, 0xBEE91448, 0xBEF91449, 0xBF09144A, 0xBF19144B, 0xBF291482, 0xBF391483,
    0xBF491484, 0xBF591485, 0xBF691486, 0xBF791487, 0xBF891488, 0xBF991489, 0xBFA9148A, 0xBFB9148B, 0xBFC914C2,
    0xBFD914C3, 0xBFE914C4, 0xBFF914C5, 0xC00914C6, 0xC01914C7, 0xC02913C8, 0xC03911C9, 0xC04910CA, 0xC0590ECB,
    0xC0691412, 0xC0791413, 0xC0891414, 0xC0991415, 0xC0A91416, 0xC0B91417, 0xC0C91418, 0xC0D91419, 0xC0E9141A,
    0xC0F9141B, 0xC1091452, 0xC1191453, 0xC1291454, 0xC1391455, 0xC1491456, 0xC1591457, 0xC1691458, 0xC1791459,
    0xC189145A, 0xC199145B, 0xC1A91492, 0xC1B91493, 0xC1C91494, 0xC1D91495, 0xC1E91496, 0xC1F91497, 0xC2091498,
    0xC2191499, 0xC229149A, 0xC239149B, 0xC24914D2, 0xC25914D3, 0xC26914D4, 0xC27914D5, 0xC28914D6, 0xC29914D7,
    0xC2A913D8, 0xC2B911D9, 0xC2C910DA, 0xC2D90EDB, 0xC2E91422, 0xC2F91423, 0xC3091424, 0xC3191425, 0xC3291426,
    0xC3391427, 0xC3491428, 0xC3591429, 0xC369142A, 0xC379142B, 0xC3891462, 0xC3991463, 0xC3A91464, 0xC3B91465,
    0xC3C91466, 0xC3D91467, 0xC3E91468, 0xC3F91469, 0xC409146A, 0xC419146B, 0xC42914A2, 0xC43914A3, 0xC44914A4,
    0xC45914A5, 0xC46914A6, 0xC47914A7, 0xC48914A8, 0xC49914A9, 0xC4A914AA, 0xC4B914AB, 0xC4C914E2, 0xC4D914E3,
    0xC4E914E4, 0xC4F914E5, 0xC50914E6, 0xC51914E7, 0xC52913E8, 0xC53911E9, 0xC54910EA, 0xC5590EEB, 0xC56914B2,
    0xC57914B3, 0xC58914B4, 0xC59914B5, 0xC5A914B6, 0xC5B914B7, 0xC5C914B8, 0xC5D914B9, 0xC5E914BA, 0xC5F914BB,
    0xC60914F2, 0xC61914F3, 0xC62914F4, 0xC63914F5, 0xC64914F6, 0xC65914F7, 0xC66913F8, 0xC67911F9, 0xC68910FA,
    0xC6990EFB, 0xC6A03408, 0xC6B03409, 0xC6C0340A, 0xC6D0340B, 0xC6E03448, 0xC6F03449, 0xC700344A, 0xC710344B,
    0xC7203488, 0xC7303489, 0xC740348A, 0xC750348B, 0xC76034C8, 0xC77034C9, 0xC78034CA, 0xC79034CB, 0xC7A83402,
    0xC7B83403, 0xC7C83404, 0xC7D83405, 0xC7E83406, 0xC7F83407, 0xC8083408, 0xC8183409, 0xC828340A, 0xC838340B,
    0xC8483442, 0xC8583443, 0xC8683444, 0xC8783445, 0xC8883446, 0xC8983447, 0xC8A83448, 0xC8B83449, 0xC8C8344A,
    0xC8D8344B, 0xC8E83482, 0xC8F83483, 0xC9083484, 0xC9183485, 0xC9283486, 0xC9383487, 0xC9483488, 0xC9583489,
    0xC968348A, 0xC978348B, 0xC98834C2, 0xC99834C3, 0xC9A834C4, 0xC9B834C5, 0xC9C834C6, 0xC9D834C7, 0xC9E833C8,
    0xC9F831C9, 0xCA0830CA, 0xCA182ECB, 0xCA283412, 0xCA383413, 0xCA483414, 0xCA583415, 0xCA683416, 0xCA783417,
    0xCA883418, 0xCA983419, 0xCAA8341A, 0xCAB8341B, 0xCAC83452, 0xCAD83453, 0xCAE83454, 0xCAF83455, 0xCB083456,
    0xCB183457, 0xCB283458, 0xCB383459, 0xCB48345A, 0xCB58345B, 0xCB683492, 0xCB783493, 0xCB883494, 0xCB983495,
    0xCBA83496, 0xCBB83497, 0xCBC83498, 0xCBD83499, 0xCBE8349A, 0xCBF8349B, 0xCC0834D2, 0xCC1834D3, 0xCC2834D4,
    0xCC3834D5, 0xCC4834D6, 0xCC5834D7, 0xCC6833D8, 0xCC7831D9, 0xCC8830DA, 0xCC982EDB, 0xCCA83422, 0xCCB83423,
    0xCCC83424, 0xCCD83425, 0xCCE83426, 0xCCF83427, 0xCD083428, 0xCD183429, 0xCD28342A, 0xCD38342B, 0xCD483462,
    0xCD583463, 0xCD683464, 0xCD783465, 0xCD883466, 0xCD983467, 0xCDA83468, 0xCDB83469, 0xCDC8346A, 0xCDD8346B,
    0xCDE834A2, 0xCDF834A3, 0xCE0834A4, 0xCE1834A5, 0xCE2834A6, 0xCE3834A7, 0xCE4834A8, 0xCE5834A9, 0xCE6834AA,
    0xCE7834AB, 0xCE8834E2, 0xCE9834E3, 0xCEA834E4, 0xCEB834E5, 0xCEC834E6, 0xCED834E7, 0xCEE833E8, 0xCEF831E9,
    0xCF0830EA, 0xCF182EEB, 0xCF2834B2, 0xCF3834B3, 0xCF4834B4, 0xCF5834B5, 0xCF6834B6, 0xCF7834B7, 0xCF8834B8,
    0xCF9834B9, 0xCFA834BA, 0xCFB834BB, 0xCFC834F2, 0xCFD834F3, 0xCFE834F4, 0xCFF834F5, 0xD00834F6, 0xD01834F7,
    0xD02833F8, 0xD03831F9, 0xD04830FA, 0xD0582EFB,
};

static uniform int32 get_bits(
    uniform uint32 value,
    uniform int32 from,
    uniform int32 to)
{
    return (value >> from) & ((1 << (to + 1 - from)) - 1);
}

static void load_mode_parameters(
    uniform astc_mode* uniform mode,
    uniform uint32 packed_mode)
{
    mode->width = 2 + get_bits(packed_mode, 13, 15);
    mode->height = 2 + get_bits(packed_mode, 16, 18);
    mode->dual_plane = get_bits(packed_mode, 19, 19);
    mode->partitions = 1;
    mode->partition_id = 0;
    mode->weight_range = get_bits(packed_mode, 0, 3);
    mode->color_component_selector = get_bits(packed_mode, 4, 5);
    // Modes 6 and 8 encode scaled and direct RGB. Modes 10 and 12 add alpha.
    mode->color_endpoint_modes[0] = get_bits(packed_mode, 6, 7) * 2 + 6;
    mode->color_endpoint_pairs = 1 + mode->color_endpoint_modes[0] / 4;
    mode->endpoint_range = get_bits(packed_mode, 8, 12);
}

static uniform int32 astc_filter_modes(
    uniform uint32 eligible_modes[],
    uniform const astc_enc_settings settings[])
{
    uniform int32 count = 0;
    for (uniform int32 id = 0; id < packed_modes_count; id++)
    {
        uniform uint32 packed_mode = packed_modes[id];
        uniform astc_mode mode;
        load_mode_parameters(&mode, packed_mode);

        if (mode.height > settings->block_height || mode.width > settings->block_width)
        {
            continue;
        }
        if (settings->channels == 3 && mode.color_endpoint_modes[0] > 8)
        {
            continue;
        }

        eligible_modes[count++] = packed_mode;
    }
    return count;
}

static unmasked void astc_rank(
    uniform const rgba_surface src[],
    uniform int32 first_block,
    uniform int32 block_count,
    uniform uint32 mode_buffer[],
    uniform const uint32 eligible_modes[],
    uniform int32 eligible_count,
    uniform const astc_enc_settings settings[])
{
    astc_rank_state state_storage;
    varying astc_rank_state* uniform state = &state_storage;

    state->block_width = settings->block_width;
    state->block_height = settings->block_height;
    state->fast_skip_threshold = settings->fast_skip_threshold;

    assert(state->fast_skip_threshold <= max_astc_candidates);

    // Repeat the last valid block in unused lanes. The caller queues only real blocks.
    uint32 block_index = min(first_block + programIndex, block_count - 1);
    load_astc_block(state->pixels, src, block_index, state->block_width, state->block_height);
    if (settings->channels == 3)
    {
        clear_alpha(state->pixels, state->block_width, state->block_height);
    }

    compute_metrics(state);

    float threshold_error = 0;

    for (uniform int32 id = 0; id < eligible_count; id++)
    {
        uniform uint32 packed_mode = eligible_modes[id];

        uniform astc_mode mode_storage;
        uniform astc_mode* uniform mode = &mode_storage;
        load_mode_parameters(mode, packed_mode);

        float error = estimate_error(state, mode);

        if (id < state->fast_skip_threshold)
        {
            state->best_modes[id] = packed_mode;
            state->best_scores[id] = error;

            threshold_error = max(threshold_error, error);
        }
        else if (error < threshold_error)
        {
            insert_element(state, error, packed_mode, &threshold_error);
        }
    }

    assert(eligible_count > 0);

    for (uniform int32 i = 0; i < state->fast_skip_threshold; i++)
    {
        mode_buffer[programCount * i + programIndex] = state->best_modes[i];
    }
}

// ASTC candidate encoding

struct astc_block
{
    uniform int32 width;
    uniform int32 height;
    uniform uint8 dual_plane;
    uniform int32 weight_range;
    uint8 weights[64];
    uniform int32 color_component_selector;

    uniform int32 partitions;
    uniform int32 partition_id;
    uniform int32 color_endpoint_pairs;
    uniform int32 channels;
    uniform int32 color_endpoint_modes[4];
    uniform int32 endpoint_range;
    uint8 endpoints[18];
};

struct astc_enc_state
{
    float pixels[256];
    float scaled_pixels[256];
    uint32 data[4];

    uniform int32 block_width;
    uniform int32 block_height;

    uniform int32 refine_iterations;
};

// Each filter maps one axis of the pixel footprint to the smaller weight grid.
// Coefficients run by input sample, then by output sample.
uniform static const float filter_data[309] = {
    0.688356,  -0.188356, 0.414384,  0.085616,  0.085616,  0.414384,  -0.188356, 0.688356,  0.955516,  -0.227273,
    0.044484,  0.142349,  0.727273,  -0.142349, -0.142349, 0.727273,  0.142349,  0.044484,  -0.227273, 0.955516,
    0.600000,  -0.200000, 0.400000,  0.000000,  0.200000,  0.200000,  0.000000,  0.400000,  -0.200000, 0.600000,
    0.828571,  -0.142857, 0.028571,  0.342857,  0.285714,  -0.057143, -0.142857, 0.714286,  -0.142857, -0.057143,
    0.285714,  0.342857,  0.028571,  -0.142857, 0.828571,  0.985714,  -0.252381, 0.080952,  -0.014286, 0.057143,
    1.009524,  -0.323810, 0.057143,  -0.085714, 0.485714,  0.485714,  -0.085714, 0.057143,  -0.323810, 1.009524,
    0.057143,  -0.014286, 0.080952,  -0.252381, 0.985714,  0.510753,  -0.177419, 0.381720,  -0.048387, 0.252688,
    0.080645,  0.080645,  0.252688,  -0.048387, 0.381720,  -0.177419, 0.510753,  0.754228,  -0.194882, 0.052858,
    0.398312,  0.147638,  -0.040044, -0.016924, 0.547244,  -0.148431, -0.148431, 0.547244,  -0.016924, -0.040044,
    0.147638,  0.398312,  0.052858,  -0.194882, 0.754228,  0.921235,  -0.216677, 0.063615,  -0.013072, 0.210040,
    0.577804,  -0.169641, 0.034858,  -0.164122, 0.798726,  -0.053828, 0.011061,  0.011061,  -0.053828, 0.798726,
    -0.164122, 0.034858,  -0.169641, 0.577804,  0.210040,  -0.013072, 0.063615,  -0.216677, 0.921235,  0.996932,
    -0.209923, 0.069231,  -0.020846, 0.003068,  0.016362,  1.119589,  -0.369231, 0.111180,  -0.016362, -0.035452,
    0.240891,  0.800000,  -0.240891, 0.035452,  0.035452,  -0.240891, 0.800000,  0.240891,  -0.035452, -0.016362,
    0.111180,  -0.369231, 1.119589,  0.016362,  0.003068,  -0.020846, 0.069231,  -0.209923, 0.996932,  0.415909,
    -0.165909, 0.343182,  -0.093182, 0.234091,  0.015909,  0.161364,  0.088636,  0.088636,  0.161364,  0.015909,
    0.234091,  -0.093182, 0.343182,  -0.165909, 0.415909,  0.653807,  -0.172170, 0.058458,  0.395689,  0.040094,
    -0.013613, 0.189195,  0.209906,  -0.071270, -0.068923, 0.422170,  -0.143341, -0.143341, 0.422170,  -0.068923,
    -0.071270, 0.209906,  0.189195,  -0.013613, 0.040094,  0.395689,  0.058458,  -0.172170, 0.653807,  0.805363,
    -0.204713, 0.061406,  -0.016387, 0.363455,  0.220460,  -0.066129, 0.017647,  -0.078453, 0.645632,  -0.193664,
    0.051682,  -0.121551, 0.455481,  0.081527,  -0.021756, -0.021756, 0.081527,  0.455481,  -0.121551, 0.051682,
    -0.193664, 0.645632,  -0.078453, 0.017647,  -0.066129, 0.220460,  0.363455,  -0.016387, 0.061406,  -0.204713,
    0.805363,  0.881593,  -0.204539, 0.075065,  -0.021559, 0.004453,  0.270644,  0.467517,  -0.171576, 0.049278,
    -0.010179, -0.169588, 0.821023,  -0.159819, 0.045902,  -0.009481, -0.012311, 0.059603,  0.756331,  -0.217226,
    0.044870,  0.044870,  -0.217226, 0.756331,  0.059603,  -0.012311, -0.009481, 0.045902,  -0.159819, 0.821023,
    -0.169588, -0.010179, 0.049278,  -0.171576, 0.467517,  0.270644,  0.004453,  -0.021559, 0.075065,  -0.204539,
    0.881593,  0.967275,  -0.287351, 0.076902,  -0.018670, 0.005432,  -0.000959, 0.104719,  0.919524,  -0.246087,
    0.059743,  -0.017382, 0.003067,  -0.127990, 0.653915,  0.300773,  -0.073019, 0.021245,  -0.003749, 0.064956,
    -0.331864, 1.007366,  -0.105833, 0.030792,  -0.005434, -0.006723, 0.034349,  -0.104266, 0.996397,  -0.289905,
    0.051160,  -0.005112, 0.026120,  -0.079287, 0.323158,  0.571013,  -0.100767, 0.003834,  -0.019590, 0.059465,
    -0.242368, 0.905074,  0.075575,  -0.000959, 0.004898,  -0.014866, 0.060592,  -0.226268, 0.981106,
};

// Offsets into filter_data, indexed by [input size - 4][output size - 2].
// A matching size bypasses the filter. Unused combinations contain -1.
uniform static const int32 filterbank[5][5] = {
    {0, 8, -1, -1, -1}, {20, 30, 45, -1, -1}, {65, 77, 95, 119, -1}, {-1, -1, -1, -1, -1}, {149, 165, 189, 221, 261},
};

// Filter vertically into a single row, then horizontally into the grid.
static void scale_pixels(
    astc_enc_state state[],
    astc_block block[])
{
    uniform int32 channels = block->channels;

    for (uniform int32 y = 0; y < block->height; y++)
    {
        float line[8][4];

        if (state->block_height == block->height)
        {
            for (uniform int32 x = 0; x < state->block_width; x++)
            {
                for (uniform int32 p = 0; p < channels; p++)
                {
                    line[x][p] = get_pixel(state->pixels, p, x, y);
                }
            }
        }
        else
        {
            uniform const float* uniform yfilter = &filter_data[filterbank[state->block_height - 4][block->height - 2]];
            for (uniform int32 x = 0; x < state->block_width; x++)
            {
                uniform int32 n = block->height;

                for (uniform int32 p = 0; p < channels; p++)
                {
                    line[x][p] = 0;
                }

                for (uniform int32 k = 0; k < state->block_height; k++)
                {
                    for (uniform int32 p = 0; p < channels; p++)
                    {
                        line[x][p] += yfilter[k * n + y] * get_pixel(state->pixels, p, x, k);
                    }
                }
            }
        }

        if (state->block_width == block->width)
        {
            for (uniform int32 x = 0; x < block->width; x++)
            {
                for (uniform int32 p = 0; p < channels; p++)
                {
                    set_pixel(state->scaled_pixels, p, x, y, clamp(line[x][p], 0, 255));
                }
            }
        }
        else
        {
            uniform const float* uniform xfilter = &filter_data[filterbank[state->block_width - 4][block->width - 2]];
            for (uniform int32 x = 0; x < block->width; x++)
            {
                uniform int32 n = block->width;

                float value[4] = {0, 0, 0, 0};

                for (uniform int32 k = 0; k < state->block_width; k++)
                {
                    for (uniform int32 p = 0; p < channels; p++)
                    {
                        value[p] += xfilter[k * n + x] * line[k][p];
                    }
                }

                for (uniform int32 p = 0; p < channels; p++)
                {
                    set_pixel(state->scaled_pixels, p, x, y, clamp(value[p], 0, 255));
                }
            }
        }
    }
}

inline int32 clamp_unorm8(
    int32 value)
{
    if (value < 0)
    {
        return 0;
    }
    if (value > 255)
    {
        return 255;
    }
    return value;
}

inline void apply_blue_contract(
    int32& r,
    int32& g,
    int32& b)
{
    r = (r + b) >> 1;
    g = (g + b) >> 1;
}

static void decode_endpoints(
    float endpoints[8],
    uint8 coded_endpoints[],
    uniform int32 mode)
{
    if ((mode % 4) == 2)
    {
        int32 v0 = coded_endpoints[0];
        int32 v1 = coded_endpoints[1];
        int32 v2 = coded_endpoints[2];
        int32 v3 = coded_endpoints[3];
        int32 v4 = coded_endpoints[4];
        int32 v5 = coded_endpoints[5];

        endpoints[0] = (v0 * v3) >> 8;
        endpoints[1] = (v1 * v3) >> 8;
        endpoints[2] = (v2 * v3) >> 8;
        endpoints[3] = 0xFF;

        endpoints[4] = v0;
        endpoints[5] = v1;
        endpoints[6] = v2;
        endpoints[7] = 0xFF;

        if (mode > 8)
        {
            endpoints[3] = clamp_unorm8(v4);
            endpoints[7] = clamp_unorm8(v5);
        }
    }

    if ((mode % 4) == 0)
    {
        int32 v0 = coded_endpoints[0];
        int32 v1 = coded_endpoints[1];
        int32 v2 = coded_endpoints[2];
        int32 v3 = coded_endpoints[3];
        int32 v4 = coded_endpoints[4];
        int32 v5 = coded_endpoints[5];
        int32 v6 = coded_endpoints[6];
        int32 v7 = coded_endpoints[7];

        bool swap_endpoints = v1 + v3 + v5 < v0 + v2 + v4;

        if (swap_endpoints)
        {
            swap_values(v0, v1);
            swap_values(v2, v3);
            swap_values(v4, v5);
            swap_values(v6, v7);

            apply_blue_contract(v0, v2, v4);
            apply_blue_contract(v1, v3, v5);
        }

        endpoints[0] = clamp_unorm8(v0);
        endpoints[1] = clamp_unorm8(v2);
        endpoints[2] = clamp_unorm8(v4);
        endpoints[3] = 0xFF;

        endpoints[4] = clamp_unorm8(v1);
        endpoints[5] = clamp_unorm8(v3);
        endpoints[6] = clamp_unorm8(v5);
        endpoints[7] = 0xFF;

        if (mode > 8)
        {
            endpoints[3] = clamp_unorm8(v6);
            endpoints[7] = clamp_unorm8(v7);
        }
    }
}

static void dequant_decode_endpoints(
    float endpoints[8],
    uint8 block_endpoints[],
    uniform int32 mode,
    uniform int32 range)
{
    uniform int32 levels = get_levels(range);
    uniform int32 num_cem_pairs = 1 + mode / 4;

    uint8 dequant_endpoints[8] = {0};
    for (uniform int32 k = 0; k < 2 * num_cem_pairs; k++)
    {
        dequant_endpoints[k] = (int32)(((int32)block_endpoints[k]) * 255.0f / (levels - 1) + 0.5);
    }

    decode_endpoints(endpoints, dequant_endpoints, mode);
}

// The decoder applies blue contraction when the first endpoint has the larger RGB sum.
static bool compare_endpoints(
    uint8 endpoints[8],
    astc_block block[])
{
    int32 sum = 0;
    for (uniform int32 p = 0; p < 3; p++)
    {
        sum += endpoints[p * 2 + 0];
        sum -= endpoints[p * 2 + 1];
    }

    if (-2 <= sum && sum <= 2)
    {
        // Widen near ties before rounding can reverse the comparison.
        for (uniform int32 p = 0; p < 3; p++)
        {
            if (sum <= 0)
            {
                endpoints[p * 2 + 0] = clamp(endpoints[p * 2 + 0] - 1, 0, get_levels(block->endpoint_range) - 1);
            }
            if (sum > 0)
            {
                endpoints[p * 2 + 1] = clamp(endpoints[p * 2 + 1] - 1, 0, get_levels(block->endpoint_range) - 1);
            }
        }

        sum = 0;
        for (uniform int32 p = 0; p < 3; p++)
        {
            sum += endpoints[p * 2 + 0];
            sum -= endpoints[p * 2 + 1];
        }
    }

    return sum > 0;
}

static void reorder_endpoints(
    uint8 endpoints[8],
    astc_block block[],
    bool blue_contract)
{
    if (compare_endpoints(endpoints, block) == !blue_contract)
    {
        for (uniform int32 p = 0; p < block->channels; p++)
        {
            swap_values(endpoints[p * 2], endpoints[p * 2 + 1]);
        }
    }
}

inline int32 quant_endpoint(
    float value,
    int32 levels)
{
    return clamp(value / 255.0f * (levels - 1) + 0.5, 0, levels - 1);
}

static void quantize_endpoints_scale(
    astc_block block[],
    float endpoints[8])
{
    uniform int32 ep_levels = get_levels(block->endpoint_range);

    float near[3];
    float far[3];
    for (uniform int32 p = 0; p < 3; p++)
    {
        near[p] = endpoints[p * 2 + 0];
        far[p] = endpoints[p * 2 + 1];
    }

    for (uniform int32 p = 0; p < 3; p++)
    {
        block->endpoints[p] = quant_endpoint(far[p], ep_levels);
    }

    // Project the near color onto the far color to find the best scale factor.
    float sq_norm = dot3(far, far) + 0.00001;
    float scale = dot3(far, near) / sq_norm;

    block->endpoints[3] = quant_endpoint(scale * 256, ep_levels);

    if (block->color_endpoint_modes[0] > 8)
    {
        block->endpoints[4] = quant_endpoint(endpoints[3 * 2 + 0], ep_levels);
        block->endpoints[5] = quant_endpoint(endpoints[3 * 2 + 1], ep_levels);
    }
}

static void quantize_endpoints_pair(
    astc_block block[],
    float endpoints[8])
{
    uniform int32 ep_levels = get_levels(block->endpoint_range);

    // The decoder averages red and green with blue. Invert that transform only
    // when both endpoints stay in range, so no channel clips before quantization.
    bool blue_contract = true;

    float blue_compressed[6];
    for (uniform int32 i = 0; i < 2; i++)
    {
        blue_compressed[i + 0] = endpoints[i + 0] * 2 - endpoints[i + 4];
        blue_compressed[i + 2] = endpoints[i + 2] * 2 - endpoints[i + 4];
        blue_compressed[i + 4] = endpoints[i + 4];

        if (blue_compressed[i + 0] < 0)
        {
            blue_contract = false;
        }
        if (blue_compressed[i + 0] > 255)
        {
            blue_contract = false;
        }
        if (blue_compressed[i + 2] < 0)
        {
            blue_contract = false;
        }
        if (blue_compressed[i + 2] > 255)
        {
            blue_contract = false;
        }
    }

    if (blue_contract)
    {
        for (uniform int32 p = 0; p < 3; p++)
        {
            block->endpoints[p * 2 + 0] = quant_endpoint(blue_compressed[p * 2 + 0], ep_levels);
            block->endpoints[p * 2 + 1] = quant_endpoint(blue_compressed[p * 2 + 1], ep_levels);
        }
    }
    else
    {
        for (uniform int32 p = 0; p < 3; p++)
        {
            block->endpoints[p * 2 + 0] = quant_endpoint(endpoints[p * 2 + 0], ep_levels);
            block->endpoints[p * 2 + 1] = quant_endpoint(endpoints[p * 2 + 1], ep_levels);
        }
    }

    if (block->color_endpoint_modes[0] > 8)
    {
        block->endpoints[6] = quant_endpoint(endpoints[3 * 2 + 0], ep_levels);
        block->endpoints[7] = quant_endpoint(endpoints[3 * 2 + 1], ep_levels);
    }

    reorder_endpoints(block->endpoints, block, blue_contract);
}

static void quantize_endpoints(
    astc_block block[],
    float endpoints[])
{
    bool zero_based = (block->color_endpoint_modes[0] % 4) == 2;

    if (zero_based)
    {
        quantize_endpoints_scale(block, endpoints);
    }
    else
    {
        quantize_endpoints_pair(block, endpoints);
    }
}

static void opt_weights(
    float scaled_pixels[],
    astc_block block[])
{
    uniform int32 channels = 4;
    if (block->dual_plane)
    {
        channels = 3;
    }

    float rec_endpoints[8];
    dequant_decode_endpoints(rec_endpoints, block->endpoints, block->color_endpoint_modes[0], block->endpoint_range);

    uniform int32 w_levels = get_levels(block->weight_range);

    float dir[4];
    dir[3] = 0;
    for (uniform int32 p = 0; p < channels; p++)
    {
        dir[p] = rec_endpoints[4 + p] - rec_endpoints[0 + p];
    }
    float sq_norm = dot4(dir, dir) + 0.00001;
    for (uniform int32 p = 0; p < channels; p++)
    {
        dir[p] *= (w_levels - 1) / sq_norm;
    }

    for (uniform int32 y = 0; y < block->height; y++)
    {
        for (uniform int32 x = 0; x < block->width; x++)
        {
            float pixel[4];
            pixel[3] = 0;
            for (uniform int32 p = 0; p < channels; p++)
            {
                pixel[p] = get_pixel(scaled_pixels, p, x, y) - rec_endpoints[0 + p];
            }

            int32 q = clamp(dot4(pixel, dir) + 0.5, 0, w_levels - 1);

            block->weights[y * block->width + x] = q;
        }
    }
}

static bool sgesv2(
    float matrix[4],
    float x[2],
    float b[2])
{
    float determinant = matrix[0] * matrix[3] - matrix[1] * matrix[2];
    // A singular normal matrix has no unique fit. Keep the divisor nonzero in every lane.
    uniform const float tolerance = 1.0e-8f;
    float inverse = 1.0f / max(determinant, tolerance);
    x[0] = (b[0] * matrix[3] - b[1] * matrix[2]) * inverse;
    x[1] = (b[1] * matrix[0] - b[0] * matrix[1]) * inverse;
    return determinant > tolerance;
}

static void ls_refine_scale(
    float endpoints[8],
    float scaled_pixels[],
    astc_block block[])
{
    uniform int32 levels = get_levels(block->weight_range);
    float levels_rcp = 1.0f / (levels - 1);

    // Fit a scale s between the two RGB endpoints, then fit the far endpoint.
    // For weight w, the color is (s + (1 - s) * w) * far. Fitting the lengths
    // d = intercept + slope * w gives s = intercept / (intercept + slope).
    float sum_w = 0;
    float sum_ww = 0;
    float sum_d = 0;
    float sum_wd = 0;

    for (uniform int32 y = 0; y < block->height; y++)
    {
        for (uniform int32 x = 0; x < block->width; x++)
        {
            float w = (int32)block->weights[y * block->width + x] * levels_rcp;
            float d = 0;

            for (uniform int32 p = 0; p < 3; p++)
            {
                d += sq(get_pixel(scaled_pixels, p, x, y));
            }
            d = sqrt(d + 0.01f);

            sum_w += w;
            sum_ww += w * w;
            sum_d += d;
            sum_wd += w * d;
        }
    }

    float sum_1 = 1.0f * block->height * block->width;

    float coefficients[4] = {sum_1, sum_w, sum_w, sum_ww};
    float b[2] = {sum_d, sum_wd};
    float fit[2];

    // Equal weights leave the scale undetermined. Keep the constant color.
    float scale = 1.0f;
    if (sgesv2(coefficients, fit, b))
    {
        float far_length = fit[0] + fit[1];
        scale = clamp(fit[0] / max(far_length, 1.0f), 0.0f, 0.9999f);
        if (far_length < 1.0f)
        {
            scale = 0.9999f;
        }
    }

    // With z = s + (1 - s) * w, the least squares solution is sum(z * pixel) / sum(z * z).
    float sum_zz = 0;
    float sum_zp[3] = {0, 0, 0};

    for (uniform int32 y = 0; y < block->height; y++)
    {
        for (uniform int32 x = 0; x < block->width; x++)
        {
            float w = (int32)block->weights[y * block->width + x] * levels_rcp;
            float z = scale + (1 - scale) * w;

            sum_zz += z * z;
            for (uniform int32 p = 0; p < 3; p++)
            {
                sum_zp[p] += z * get_pixel(scaled_pixels, p, x, y);
            }
        }
    }

    for (uniform int32 p = 0; p < 3; p++)
    {
        endpoints[2 * p + 0] = scale * sum_zp[p] / sum_zz;
    }
    for (uniform int32 p = 0; p < 3; p++)
    {
        endpoints[2 * p + 1] = sum_zp[p] / sum_zz;
    }

    if (block->channels == 4)
    {
        float atb1 = 0;
        float sum_q = 0;
        float sum_qq = 0;
        float sum[2] = {0, 0};

        for (uniform int32 y = 0; y < block->height; y++)
        {
            for (uniform int32 x = 0; x < block->width; x++)
            {
                int32 q = block->weights[y * block->width + x];
                int32 z = (levels - 1) - q;

                sum_q += q;
                sum_qq += q * q;

                sum[1] += 1;
                sum[0] += get_pixel(scaled_pixels, 3, x, y);
                atb1 += z * get_pixel(scaled_pixels, 3, x, y);
            }
        }

        float atb2 = (levels - 1) * sum[0] - atb1;

        float c_xx = sum[1] * sq(levels - 1) - 2 * (levels - 1) * sum_q + sum_qq;
        float c_yy = sum_qq;
        float c_xy = (levels - 1) * sum_q - sum_qq;
        float determinant = c_xx * c_yy - c_xy * c_xy;
        float inverse = 1.0f / max(determinant, 1.0f);
        endpoints[6] = (levels - 1) * (atb1 * c_yy - atb2 * c_xy) * inverse;
        endpoints[7] = (levels - 1) * (atb2 * c_xx - atb1 * c_xy) * inverse;
        if (determinant <= 0)
        {
            endpoints[6] = endpoints[7] = sum[0] / sum[1];
        }
    }
}

static void ls_refine_pair(
    float endpoints[8],
    float scaled_pixels[],
    astc_block block[])
{
    uniform int32 channels = block->channels;
    uniform int32 levels = get_levels(block->weight_range);

    float atb1[4] = {0, 0, 0, 0};
    float sum_q = 0;
    float sum_qq = 0;
    float sum[5] = {0, 0, 0, 0, 0};

    for (uniform int32 y = 0; y < block->height; y++)
    {
        for (uniform int32 x = 0; x < block->width; x++)
        {
            int32 q = block->weights[y * block->width + x];

            int32 z = (levels - 1) - q;

            sum_q += q;
            sum_qq += q * q;

            sum[4] += 1;
            for (uniform int32 p = 0; p < channels; p++)
            {
                sum[p] += get_pixel(scaled_pixels, p, x, y);
            }
            for (uniform int32 p = 0; p < channels; p++)
            {
                atb1[p] += z * get_pixel(scaled_pixels, p, x, y);
            }
        }
    }

    float atb2[4];
    for (uniform int32 p = 0; p < channels; p++)
    {
        atb2[p] = (levels - 1) * sum[p] - atb1[p];
    }

    float c_xx = sum[4] * sq(levels - 1) - 2 * (levels - 1) * sum_q + sum_qq;
    float c_yy = sum_qq;
    float c_xy = (levels - 1) * sum_q - sum_qq;
    float determinant = c_xx * c_yy - c_xy * c_xy;
    float inverse = 1.0f / max(determinant, 1.0f);
    for (uniform int32 p = 0; p < channels; p++)
    {
        endpoints[2 * p] = (levels - 1) * (atb1[p] * c_yy - atb2[p] * c_xy) * inverse;
        endpoints[2 * p + 1] = (levels - 1) * (atb2[p] * c_xx - atb1[p] * c_xy) * inverse;
        if (determinant <= 0)
        {
            endpoints[2 * p] = endpoints[2 * p + 1] = sum[p] / sum[4];
        }
    }
}

static void ls_refine(
    float endpoints[],
    float scaled_pixels[],
    astc_block block[])
{
    if (block->color_endpoint_modes[0] % 4 == 2)
    {
        ls_refine_scale(endpoints, scaled_pixels, block);
    }
    else
    {
        ls_refine_pair(endpoints, scaled_pixels, block);
    }
}

static void optimize_alt_plane(
    uint8 alt_weights[],
    float scaled_pixels[],
    astc_block block[])
{
    uniform int32 ccs = block->color_component_selector;

    float ext[2] = {1000, -1000};

    for (uniform int32 y = 0; y < block->height; y++)
    {
        for (uniform int32 x = 0; x < block->width; x++)
        {
            float value = get_pixel(scaled_pixels, 3, x, y);
            ext[0] = min(ext[0], value);
            ext[1] = max(ext[1], value);
        }
    }

    float decoded[8];
    dequant_decode_endpoints(decoded, block->endpoints, block->color_endpoint_modes[0], block->endpoint_range);

    // Restore the original channel order and give the separate plane its own extrema.
    float endpoints[8];
    for (uniform int32 p = 0; p < 3; p++)
    {
        endpoints[p * 2] = decoded[p];
        endpoints[p * 2 + 1] = decoded[4 + p];
    }
    endpoints[6] = decoded[ccs];
    endpoints[7] = decoded[4 + ccs];
    endpoints[ccs * 2] = ext[0];
    endpoints[ccs * 2 + 1] = ext[1];

    quantize_endpoints(block, endpoints);

    float rec_endpoints[8];
    dequant_decode_endpoints(rec_endpoints, block->endpoints, block->color_endpoint_modes[0], block->endpoint_range);

    float base = rec_endpoints[0 + ccs];
    float dir = rec_endpoints[4 + ccs] - base;
    float sq_norm = sq(dir) + 0.00001;

    uniform int32 w_levels = get_levels(block->weight_range);
    dir *= (w_levels - 1) / sq_norm;

    for (uniform int32 y = 0; y < block->height; y++)
    {
        for (uniform int32 x = 0; x < block->width; x++)
        {
            float value = get_pixel(scaled_pixels, 3, x, y) - base;

            int32 q = clamp(value * dir + 0.5, 0, w_levels - 1);

            alt_weights[y * block->width + x] = q;
        }
    }

    // Requantization can swap the endpoints. Reverse the existing weights to match.
    if (dir < 0)
    {
        for (uniform int32 y = 0; y < block->height; y++)
        {
            for (uniform int32 x = 0; x < block->width; x++)
            {
                int32 q = block->weights[y * block->width + x];

                block->weights[y * block->width + x] = w_levels - 1 - q;
            }
        }
    }
}

static void optimize_block(
    float scaled_pixels[],
    astc_block block[],
    astc_enc_state state[])
{
    pixel_set pset;
    pset.pixels = scaled_pixels;
    pset.width = block->width;
    pset.height = block->height;

    float ep[8];
    bool zero_based = (block->color_endpoint_modes[0] % 4) == 2;
    compute_pca_endpoints(ep, &pset, zero_based, 4);

    quantize_endpoints(block, ep);
    opt_weights(scaled_pixels, block);

    for (uniform int32 i = 0; i < state->refine_iterations; i++)
    {
        ls_refine(ep, scaled_pixels, block);
        quantize_endpoints(block, ep);
        opt_weights(scaled_pixels, block);
    }

    if (block->dual_plane)
    {
        uint8 alt_weights[64];
        optimize_alt_plane(alt_weights, scaled_pixels, block);

        // Interleave back to front so unread main-plane weights stay intact.
        for (uniform int32 i = block->width * block->height - 1; i >= 0; i--)
        {
            block->weights[2 * i] = block->weights[i];
            block->weights[2 * i + 1] = alt_weights[i];
        }
    }
}

inline uniform int32 astc_weight_count(
    astc_block block[])
{
    uniform int32 count = block->width * block->height;
    if (block->dual_plane)
    {
        count *= 2;
    }
    return count;
}

inline int32 interpolate_weight(
    uint8 weights[],
    uniform int32 width,
    uniform int32 height,
    uniform int32 grid_x,
    uniform int32 grid_y)
{
    // Grid coordinates have four fractional bits. At the last row or column,
    // the unused neighbors have zero weight but must still be valid indices.
    uniform int32 x0 = grid_x >> 4;
    uniform int32 y0 = grid_y >> 4;
    uniform int32 x1 = min(x0 + 1, width - 1);
    uniform int32 y1 = min(y0 + 1, height - 1);
    uniform int32 fx = grid_x & 15;
    uniform int32 fy = grid_y & 15;
    uniform int32 w11 = (fx * fy + 8) >> 4;
    int32 sum = weights[width * y0 + x0] * (16 - fx - fy + w11);
    sum += weights[width * y0 + x1] * (fx - w11);
    sum += weights[width * y1 + x0] * (fy - w11);
    sum += weights[width * y1 + x1] * w11;
    return (sum + 8) >> 4;
}

// Score the reconstructed pixels at the original footprint, including any lost alpha.
static float measure_error(
    astc_block block[],
    astc_enc_state state[],
    uniform int32 input_channels)
{
    uniform int32 levels = get_levels(block->weight_range);
    uniform int32 planes = 1 + block->dual_plane;
    uint8 main_weights[64];
    uint8 alt_weights[64];
    for (uniform int32 i = 0; i < block->width * block->height; i++)
    {
        main_weights[i] = block->weights[planes * i] * 64.0f / (levels - 1) + 0.5f;
        if (block->dual_plane)
        {
            alt_weights[i] = block->weights[planes * i + 1] * 64.0f / (levels - 1) + 0.5f;
        }
    }

    float rgba_endpoints[8];
    dequant_decode_endpoints(rgba_endpoints, block->endpoints, block->color_endpoint_modes[0], block->endpoint_range);

    uniform int32 delta_s = (1024 + state->block_width / 2) / (state->block_width - 1);
    uniform int32 delta_t = (1024 + state->block_height / 2) / (state->block_height - 1);
    float sq_error = 0;

    for (uniform int32 y = 0; y < state->block_height; y++)
    {
        for (uniform int32 x = 0; x < state->block_width; x++)
        {
            uniform int32 grid_x = (x * delta_s * (block->width - 1) + 32) >> 6;
            uniform int32 grid_y = (y * delta_t * (block->height - 1) + 32) >> 6;
            int32 filled_weight = interpolate_weight(main_weights, block->width, block->height, grid_x, grid_y);
            int32 alt_filled_weight = 0;
            if (block->dual_plane)
            {
                alt_filled_weight = interpolate_weight(alt_weights, block->width, block->height, grid_x, grid_y);
            }

            for (uniform int32 p = 0; p < block->channels; p++)
            {
                int32 color0 = rgba_endpoints[0 + p] * 256 + 128;
                int32 color1 = rgba_endpoints[4 + p] * 256 + 128;
                int32 w = filled_weight;

                if (block->dual_plane && block->color_component_selector == p)
                {
                    w = alt_filled_weight;
                }

                int32 color = (color0 * (64 - w) + color1 * w + 32) >> 6;

                float diff = (color >> 8) - get_pixel(state->pixels, p, x, y);
                sq_error += diff * diff;
            }
            if (input_channels == 4 && block->channels == 3)
            {
                float diff = 255 - get_pixel(state->pixels, 3, x, y);
                sq_error += diff * diff;
            }
        }
    }

    return sq_error;
}

inline int32 code_value(
    int32 value,
    uniform int32 range)
{
    uniform int32 radix = range_radix(range);
    uniform int32 levels = get_levels(range);
    if (radix == 1 || levels <= 5)
    {
        return value;
    }

    // The low bit selects the upper half. Split the reflected index into
    // binary bits and a trit or quint using exact division for 8-bit inputs.
    int32 folded = min(value, levels - 1 - value);
    uniform int32 multiplier = 65536 / radix + 1;
    int32 quotient = (folded * multiplier) >> 16;
    int32 remainder = folded - quotient * radix;
    int32 coded = quotient * 2 + (remainder << range_table[range][0]);
    if (value >= levels / 2)
    {
        coded++;
    }
    return coded;
}

static void code_block(
    astc_block block[])
{
    uniform int32 num_weights = astc_weight_count(block);

    for (uniform int32 i = 0; i < num_weights; i++)
    {
        block->weights[i] = code_value(block->weights[i], block->weight_range);
    }

    for (uniform int32 i = 0; i < 2 * block->color_endpoint_pairs; i++)
    {
        block->endpoints[i] = code_value(block->endpoints[i], block->endpoint_range);
    }
}

// ASTC bit packing

static uniform bool can_store(
    uniform int32 value,
    uniform int32 bits)
{
    if (value < 0)
    {
        return false;
    }
    if (value >= 1 << bits)
    {
        return false;
    }
    return true;
}

static uniform int32 pack_block_mode(
    uniform astc_block* uniform block)
{
    uniform int32 block_mode = 0;

    uniform int32 dual_plane = block->dual_plane;
    uniform int32 high_range = block->weight_range >= 6;
    uniform int32 plane_and_range = dual_plane * 2 + high_range;
    uniform int32 range_bits = block->weight_range + 2;
    if (high_range > 0)
    {
        range_bits -= 6;
    }
    range_bits = range_bits / 2 + range_bits % 2 * 4;

    if (can_store(block->width - 4, 2) && can_store(block->height - 2, 2))
    {
        uniform int32 field_b = block->width - 4;
        uniform int32 field_a = block->height - 2;

        block_mode =
            (plane_and_range << 9) | (field_b << 7) | (field_a << 5) | ((range_bits & 4) << 2) | (range_bits & 3);
    }

    if (can_store(block->width - 8, 2) && can_store(block->height - 2, 2))
    {
        uniform int32 field_b = block->width - 8;
        uniform int32 field_a = block->height - 2;

        block_mode =
            (plane_and_range << 9) | (field_b << 7) | (field_a << 5) | ((range_bits & 4) << 2) | 4 | (range_bits & 3);
    }

    if (can_store(block->width - 2, 2) && can_store(block->height - 8, 2))
    {
        uniform int32 field_a = block->width - 2;
        uniform int32 field_b = block->height - 8;

        block_mode =
            (plane_and_range << 9) | (field_b << 7) | (field_a << 5) | ((range_bits & 4) << 2) | 8 | (range_bits & 3);
    }

    if (can_store(block->width - 2, 2) && can_store(block->height - 6, 1))
    {
        uniform int32 field_a = block->width - 2;
        uniform int32 field_b = block->height - 6;

        block_mode =
            (plane_and_range << 9) | (field_b << 7) | (field_a << 5) | ((range_bits & 4) << 2) | 12 | (range_bits & 3);
    }

    if (can_store(block->width - 2, 1) && can_store(block->height - 2, 2))
    {
        uniform int32 field_b = block->width;
        uniform int32 field_a = block->height - 2;

        block_mode =
            (plane_and_range << 9) | (field_b << 7) | (field_a << 5) | ((range_bits & 4) << 2) | 12 | (range_bits & 3);
    }

    if (plane_and_range == 0 && can_store(block->width - 6, 2) && can_store(block->height - 6, 2))
    {
        uniform int32 field_a = block->width - 6;
        uniform int32 field_b = block->height - 6;

        block_mode = (field_b << 9) | 256 | (field_a << 5) | (range_bits << 2);
    }

    return block_mode;
}

// Five trits share 8 bits and three quints share 7. Round up only the last partial group.
static uniform int32 sequence_bits(
    uniform int32 count,
    uniform int32 range)
{
    uniform int32 bits = count * range_table[range][0];
    bits += (count * range_table[range][1] * 8 + 4) / 5;
    bits += (count * range_table[range][2] * 7 + 2) / 3;
    return bits;
}

static void set_bits(
    uniform uint32 data[4],
    uniform int32* uniform pos,
    uniform int32 bits,
    uniform uint32 value)
{
    // Split fields that straddle a word boundary without unaligned loads.
    assert(bits <= 25);
    uniform int32 index = *pos / 32;
    uniform int32 offset = *pos % 32;
    data[index] |= value << offset;
    if (offset + bits > 32)
    {
        data[index + 1] |= value >> (32 - offset);
    }
    *pos += bits;
}

static uniform uint32 get_field(
    uniform uint32 input,
    uniform int32 a,
    uniform int32 b)
{
    assert(a >= b);
    return (input >> b) & ((1 << (a - b + 1)) - 1);
}

static uniform uint32 get_bit(
    uniform uint32 input,
    uniform int32 a)
{
    return get_field(input, a, a);
}

static void pack_five_trits(
    uniform uint32 data[4],
    uniform int32 sequence[5],
    uniform int32* uniform pos,
    uniform int32 n)
{
    uniform int32 t[5];
    uniform int32 m[5];

    for (uniform int32 i = 0; i < 5; i++)
    {
        t[i] = sequence[i] >> n;
        m[i] = sequence[i] - (t[i] << n);
    }

    uniform int32 code;

    if (t[1] == 2 && t[2] == 2)
    {
        code = 3 * 4 + t[0];
    }
    else if (t[2] == 2)
    {
        code = t[1] * 16 + t[0] * 4 + 3;
    }
    else
    {
        code = t[2] * 16 + t[1] * 4 + t[0];
    }

    uniform int32 trit_code;

    if (t[3] == 2 && t[4] == 2)
    {
        trit_code = get_field(code, 4, 2) * 32 + 7 * 4 + get_field(code, 1, 0);
    }
    else
    {
        trit_code = get_field(code, 4, 0);
        if (t[4] == 2)
        {
            trit_code += t[3] * 128 + 3 * 32;
        }
        else
        {
            trit_code += t[4] * 128 + t[3] * 32;
        }
    }

    // Interleave the 8-bit trit code with the five binary values in chunks of 2, 2, 1, 2 and 1 bits.
    uniform uint32 pack1 = 0;
    pack1 |= m[0];
    pack1 |= get_field(trit_code, 1, 0) << n;
    pack1 |= m[1] << (2 + n);

    uniform uint32 pack2 = 0;
    pack2 |= get_field(trit_code, 3, 2);
    pack2 |= m[2] << 2;
    pack2 |= get_field(trit_code, 4, 4) << (2 + n);
    pack2 |= m[3] << (3 + n);
    pack2 |= get_field(trit_code, 6, 5) << (3 + n * 2);
    pack2 |= m[4] << (5 + n * 2);
    pack2 |= get_field(trit_code, 7, 7) << (5 + n * 3);

    set_bits(data, pos, 2 + n * 2, pack1);
    set_bits(data, pos, 6 + n * 3, pack2);
}

static void pack_three_quints(
    uniform uint32 data[4],
    uniform int32 sequence[3],
    uniform int32* uniform pos,
    uniform int32 n)
{
    uniform int32 q[3];
    uniform int32 m[3];

    for (uniform int32 i = 0; i < 3; i++)
    {
        q[i] = sequence[i] >> n;
        m[i] = sequence[i] - (q[i] << n);
    }

    uniform int32 quint_code;

    if (q[0] == 4 && q[1] == 4)
    {
        quint_code = get_field(q[2], 1, 0) * 8 + 3 * 2 + get_bit(q[2], 2);
    }
    else
    {
        uniform int32 code;
        if (q[1] == 4)
        {
            code = (q[0] << 3) + 5;
        }
        else
        {
            code = (q[1] << 3) + q[0];
        }

        if (q[2] == 4)
        {
            quint_code = get_field(~code, 2, 1) * 32 + get_field(code, 4, 3) * 8 + 3 * 2 + get_bit(code, 0);
        }
        else
        {
            quint_code = q[2] * 32 + get_field(code, 4, 0);
        }
    }

    // Interleave the 7-bit quint code with the three binary values in chunks of 3, 2 and 2 bits.
    uniform uint32 pack = 0;
    pack |= m[0];
    pack |= get_field(quint_code, 2, 0) << n;
    pack |= m[1] << (3 + n);
    pack |= get_field(quint_code, 4, 3) << (3 + n * 2);
    pack |= m[2] << (5 + n * 2);
    pack |= get_field(quint_code, 6, 5) << (5 + n * 3);

    set_bits(data, pos, 7 + n * 3, pack);
}

static void pack_integer_sequence(
    uniform uint32 output_data[4],
    uniform uint8 sequence[],
    uniform int32 pos,
    uniform int32 count,
    uniform int32 range)
{
    uniform int32 n = range_table[range][0];
    uniform int32 bits = sequence_bits(count, range);
    uniform int32 pos0 = pos;

    // Pack the last group with zero padding, then mask off the extra bits before
    // merging it into the block. A padded group can spill into the fifth word.
    uniform uint32 data[5] = {0};
    if (range_table[range][1] == 1)
    {
        for (uniform int32 j = 0; j < (count + 4) / 5; j++)
        {
            uniform int32 temp[5] = {0};
            for (uniform int32 i = 0; i < min(count - j * 5, 5); i++)
            {
                temp[i] = sequence[j * 5 + i];
            }
            pack_five_trits(data, temp, &pos, n);
        }
    }
    else if (range_table[range][2] == 1)
    {
        for (uniform int32 j = 0; j < (count + 2) / 3; j++)
        {
            uniform int32 temp[3] = {0};
            for (uniform int32 i = 0; i < min(count - j * 3, 3); i++)
            {
                temp[i] = sequence[j * 3 + i];
            }
            pack_three_quints(data, temp, &pos, n);
        }
    }
    else
    {
        for (uniform int32 i = 0; i < count; i++)
        {
            set_bits(data, &pos, n, sequence[i]);
        }
    }

    if (pos0 + bits < 96)
    {
        data[3] = 0;
    }
    if (pos0 + bits < 64)
    {
        data[2] = 0;
    }
    if (pos0 + bits < 32)
    {
        data[1] = 0;
    }
    data[(pos0 + bits) / 32] &= (1 << ((pos0 + bits) % 32)) - 1;

    for (uniform int32 k = 0; k < 4; k++)
    {
        output_data[k] |= data[k];
    }
}

static uniform uint32 reverse_bits_32(
    uniform uint32 input)
{
    uniform uint32 t = input;
    t = (t << 16) | (t >> 16);
    t = ((t & 0x00FF00FF) << 8) | ((t & 0xFF00FF00) >> 8);
    t = ((t & 0x0F0F0F0F) << 4) | ((t & 0xF0F0F0F0) >> 4);
    t = ((t & 0x33333333) << 2) | ((t & 0xCCCCCCCC) >> 2);
    t = ((t & 0x55555555) << 1) | ((t & 0xAAAAAAAA) >> 1);

    return t;
}

static void pack_astc_block(
    uniform uint32 data[4],
    uniform astc_block* uniform block)
{
    for (uniform int32 i = 0; i < 4; i++)
    {
        data[i] = 0;
    }

    uniform int32 pos = 0;
    set_bits(data, &pos, 11, pack_block_mode(block));

    uniform int32 num_weights = block->width * block->height;
    if (block->dual_plane)
    {
        num_weights *= 2;
    }
    uniform int32 weight_bits = sequence_bits(num_weights, block->weight_range);
    uniform int32 extra_bits = 0;

    assert(num_weights <= 64);
    assert(24 <= weight_bits && weight_bits <= 96);

    set_bits(data, &pos, 2, block->partitions - 1);
    if (block->partitions > 1)
    {
        set_bits(data, &pos, 10, block->partition_id);

        uniform int32 min_cem = 16;
        uniform int32 max_cem = 0;
        for (uniform int32 j = 0; j < block->partitions; j++)
        {
            min_cem = min(min_cem, block->color_endpoint_modes[j]);
            max_cem = max(max_cem, block->color_endpoint_modes[j]);
        }
        assert(max_cem / 4 <= min_cem / 4 + 1);

        uniform int32 cem = block->color_endpoint_modes[0] << 2;
        if (max_cem != min_cem)
        {
            cem = min(3, min_cem / 4 + 1);
            for (uniform int32 j = 0; j < block->partitions; j++)
            {
                uniform int32 c = block->color_endpoint_modes[j] / 4 - ((cem & 3) - 1);
                uniform int32 m = block->color_endpoint_modes[j] % 4;
                assert(c == 0 || c == 1);
                cem |= c << (2 + j);
                cem |= m << (2 + block->partitions + 2 * j);
            }
            extra_bits = 3 * block->partitions - 4;
            uniform int32 pos2 = 128 - weight_bits - extra_bits;
            set_bits(data, &pos2, extra_bits, cem >> 6);
        }

        set_bits(data, &pos, 6, cem & 63);
    }
    else
    {
        set_bits(data, &pos, 4, block->color_endpoint_modes[0]);
    }

    if (block->dual_plane)
    {
        assert(block->partitions < 4);
        extra_bits += 2;
        uniform int32 pos2 = 128 - weight_bits - extra_bits;
        set_bits(data, &pos2, 2, block->color_component_selector);
    }

    uniform int32 config_bits = pos + extra_bits;
    uniform int32 remaining_bits = 128 - config_bits - weight_bits;

    uniform int32 num_cem_pairs = 0;
    for (uniform int32 j = 0; j < block->partitions; j++)
    {
        num_cem_pairs += 1 + block->color_endpoint_modes[j] / 4;
    }

    assert(num_cem_pairs <= 9);

    // The decoder infers the most precise endpoint range that fits after accounting for the header and weights.
    uniform int32 endpoint_range = -1;
    for (uniform int32 range = 20; range > 0; range--)
    {
        uniform int32 bits = sequence_bits(2 * num_cem_pairs, range);
        if (bits <= remaining_bits)
        {
            endpoint_range = range;
            break;
        }
    }

    assert(endpoint_range >= 4);
    assert(block->endpoint_range == endpoint_range);

    pack_integer_sequence(data, block->endpoints, pos, 2 * num_cem_pairs, endpoint_range);

    // Endpoints follow the header. Weights grow backward from bit 127,
    // so reverse both the word order and the bits within each word.
    uniform uint32 rdata[4] = {0, 0, 0, 0};
    pack_integer_sequence(rdata, block->weights, 0, num_weights, block->weight_range);

    for (uniform int32 i = 0; i < 4; i++)
    {
        data[i] |= reverse_bits_32(rdata[3 - i]);
    }
}

static void pack_block(
    astc_block block[],
    astc_enc_state state[])
{
    code_block(block);

    // Only lanes that improved their block need to run the scalar bit packer.
    foreach_active (instance)
    {
        uniform astc_block ublock;

        ublock.width = block->width;
        ublock.height = block->height;
        ublock.dual_plane = block->dual_plane;
        ublock.partitions = block->partitions;
        ublock.color_endpoint_pairs = block->color_endpoint_pairs;

        ublock.weight_range = block->weight_range;
        ublock.color_component_selector = block->color_component_selector;
        ublock.partition_id = block->partition_id;
        ublock.endpoint_range = block->endpoint_range;
        ublock.color_endpoint_modes[0] = block->color_endpoint_modes[0];

        uniform int32 num_weights = astc_weight_count(block);
        for (uniform int32 i = 0; i < num_weights; i++)
        {
            ublock.weights[i] = extract(block->weights[i], instance);
        }

        for (uniform int32 i = 0; i < 2 * block->color_endpoint_pairs; i++)
        {
            ublock.endpoints[i] = extract(block->endpoints[i], instance);
        }

        uniform uint32 data[4];
        pack_astc_block(data, &ublock);

        for (uniform int32 i = 0; i < 4; i++)
        {
            state->data[i] = insert(state->data[i], instance, data[i]);
        }
    }
}

static void load_block_parameters(
    astc_block block[],
    uniform uint32 packed_mode)
{
    uniform astc_mode mode;
    load_mode_parameters(&mode, packed_mode);
    block->width = mode.width;
    block->height = mode.height;
    block->dual_plane = mode.dual_plane;
    block->weight_range = mode.weight_range;
    block->color_component_selector = mode.color_component_selector;
    block->partitions = mode.partitions;
    block->partition_id = mode.partition_id;
    block->color_endpoint_pairs = mode.color_endpoint_pairs;
    block->channels = 3;
    if (mode.color_endpoint_modes[0] > 8)
    {
        block->channels = 4;
    }
    block->color_endpoint_modes[0] = mode.color_endpoint_modes[0];
    block->endpoint_range = mode.endpoint_range;
}

static unmasked void astc_encode(
    uniform const rgba_surface src[],
    uniform uint64 block_keys[],
    uniform uint8 dst[],
    uniform uint32 block_indices[],
    uniform int32 count,
    uniform uint32 mode,
    uniform const astc_enc_settings settings[])
{
    // Fill unused lanes from the first block. Only the requested lanes may update the output.
    uint32 block_index = block_indices[0];
    if (programIndex < count)
    {
        block_index = block_indices[programIndex];
    }

    astc_enc_state state_storage;
    varying astc_enc_state* uniform state = &state_storage;

    state->block_width = settings->block_width;
    state->block_height = settings->block_height;
    state->refine_iterations = settings->refine_iterations;

    load_astc_block(state->pixels, src, block_index, state->block_width, state->block_height);

    astc_block block_storage;
    varying astc_block* uniform block = &block_storage;

    load_block_parameters(block, mode);

    scale_pixels(state, block);
    if (block->channels == 3)
    {
        clear_alpha(state->scaled_pixels, block->width, block->height);
    }

    if (block->dual_plane)
    {
        pixel_set pset;
        pset.pixels = state->scaled_pixels;
        pset.width = block->width;
        pset.height = block->height;

        rotate_plane(&pset, block->color_component_selector);
    }

    optimize_block(state->scaled_pixels, block, state);
    float error = measure_error(block, state, settings->channels);

    // Nonnegative float bits sort in numerical order. The low word breaks ties
    // by mode so changing SIMD width or batch order cannot change the winner.
    uint64 key = ((uint64)intbits(error) << 32) | mode;

    // Each mode occurs once per block, so lanes in a batch write distinct destinations.
#pragma ignore warning(perf)
    if (programIndex < count && key < block_keys[block_index])
    {
        pack_block(block, state);

#pragma ignore warning(perf)
        block_keys[block_index] = key;

        for (uniform int32 i = 0; i < 4; i++)
        {
            store_word(dst, block_index * 4 + i, state->data[i]);
        }
    }
}

// Surface padding

export void ReplicateBorders(
    uniform rgba_surface* uniform dst_surface,
    uniform const rgba_surface* uniform src_surface,
    uniform int32 start_x,
    uniform int32 start_y,
    uniform int32 bits_per_pixel)
{
    if (src_surface->width <= 0
        || src_surface->height <= 0
        || dst_surface->width <= 0
        || dst_surface->height <= 0
        || start_x < 0
        || start_y < 0
        || bits_per_pixel <= 0
        || bits_per_pixel % 8 != 0)
    {
        return;
    }

    // A tile entirely beyond an edge still repeats the last available pixel.
    start_x = min(start_x, src_surface->width - 1);
    start_y = min(start_y, src_surface->height - 1);
    uniform int32 pixel_size = bits_per_pixel / 8;
    uniform int32 copy_width = min(dst_surface->width, src_surface->width - start_x);
    uniform int32 copy_height = min(dst_surface->height, src_surface->height - start_y);
    uniform uint8* uniform origin = &src_surface->pixels[start_y * src_surface->stride + start_x * pixel_size];

    // When expanding in place, copy backward so a wider row cannot overwrite the next source row.
    uniform bool reverse = origin == dst_surface->pixels && dst_surface->stride > src_surface->stride;
    for (uniform int32 row = 0; row < copy_height; row++)
    {
        uniform int32 y = row;
        if (reverse)
        {
            y = copy_height - row - 1;
        }

        uniform uint8* uniform src_row = origin + y * src_surface->stride;
        uniform uint8* uniform dst_row = dst_surface->pixels + y * dst_surface->stride;
        if (dst_row != src_row)
        {
            memmove(dst_row, src_row, copy_width * pixel_size);
        }
        for (uniform int32 x = copy_width; x < dst_surface->width; x++)
        {
            memcpy(dst_row + x * pixel_size, dst_row + (copy_width - 1) * pixel_size, pixel_size);
        }
    }

    uniform uint8* uniform last_row = dst_surface->pixels + (copy_height - 1) * dst_surface->stride;
    for (uniform int32 y = copy_height; y < dst_surface->height; y++)
    {
        memcpy(dst_surface->pixels + y * dst_surface->stride, last_row, dst_surface->width * pixel_size);
    }
}

// BC1, BC3, BC4 and BC5

export void CompressBlocks_BC1(
    uniform const rgba_surface* uniform src_surface,
    uniform uint8* uniform dst_blocks)
{
    uniform int32 count = count_blocks_4x4(src_surface);
    for (uniform int32 first_block = 0; first_block < count; first_block += programCount)
    {
        compress_block_bc1(src_surface, first_block, count - first_block, dst_blocks);
    }
}

export void CompressBlocks_BC3(
    uniform const rgba_surface* uniform src_surface,
    uniform uint8* uniform dst_blocks)
{
    uniform int32 count = count_blocks_4x4(src_surface);
    for (uniform int32 first_block = 0; first_block < count; first_block += programCount)
    {
        compress_block_bc3(src_surface, first_block, count - first_block, dst_blocks);
    }
}

export void CompressBlocks_BC4(
    uniform const rgba_surface* uniform src_surface,
    uniform uint8* uniform dst_blocks)
{
    uniform int32 count = count_blocks_4x4(src_surface);
    for (uniform int32 first_block = 0; first_block < count; first_block += programCount)
    {
        compress_block_bc4(src_surface, first_block, count - first_block, dst_blocks);
    }
}

export void CompressBlocks_BC5(
    uniform const rgba_surface* uniform src_surface,
    uniform uint8* uniform dst_blocks)
{
    uniform int32 count = count_blocks_4x4(src_surface);
    for (uniform int32 first_block = 0; first_block < count; first_block += programCount)
    {
        compress_block_bc5(src_surface, first_block, count - first_block, dst_blocks);
    }
}

// BC6H

export void GetProfile_BC6H_VeryFast(
    uniform bc6h_enc_settings* uniform settings)
{
    settings->slow_mode = false;
    settings->fast_mode = true;
    settings->fast_skip_threshold = 0;
    settings->refine_iterations_1p = 0;
    settings->refine_iterations_2p = 0;
}

export void GetProfile_BC6H_Fast(
    uniform bc6h_enc_settings* uniform settings)
{
    settings->slow_mode = false;
    settings->fast_mode = true;
    settings->fast_skip_threshold = 2;
    settings->refine_iterations_1p = 0;
    settings->refine_iterations_2p = 1;
}

export void GetProfile_BC6H_Basic(
    uniform bc6h_enc_settings* uniform settings)
{
    settings->slow_mode = false;
    settings->fast_mode = false;
    settings->fast_skip_threshold = 4;
    settings->refine_iterations_1p = 2;
    settings->refine_iterations_2p = 2;
}

export void GetProfile_BC6H_Slow(
    uniform bc6h_enc_settings* uniform settings)
{
    settings->slow_mode = true;
    settings->fast_mode = false;
    settings->fast_skip_threshold = 10;
    settings->refine_iterations_1p = 2;
    settings->refine_iterations_2p = 2;
}

export void GetProfile_BC6H_VerySlow(
    uniform bc6h_enc_settings* uniform settings)
{
    settings->slow_mode = true;
    settings->fast_mode = false;
    settings->fast_skip_threshold = 32;
    settings->refine_iterations_1p = 2;
    settings->refine_iterations_2p = 2;
}

export void CompressBlocks_BC6H(
    uniform const rgba_surface* uniform src_surface,
    uniform uint8* uniform dst_blocks,
    uniform const bc6h_enc_settings* uniform settings)
{
    uniform int32 count = count_blocks_4x4(src_surface);
    for (uniform int32 first_block = 0; first_block < count; first_block += programCount)
    {
        compress_block_bc6h(src_surface, first_block, count - first_block, dst_blocks, settings);
    }
}

// BC7

inline void set_bc7_defaults(
    uniform bc7_enc_settings* uniform settings,
    uniform int32 channels,
    uniform int32 iterations)
{
    settings->channels = channels;
    for (uniform int32 group = 0; group < 4; group++)
    {
        settings->mode_selection[group] = true;
    }
    for (uniform int32 mode = 0; mode < 8; mode++)
    {
        settings->refine_iterations[mode] = iterations;
    }

    settings->skip_mode2 = true;
    settings->fast_skip_threshold_mode1 = 12;
    settings->fast_skip_threshold_mode3 = 8;
    settings->fast_skip_threshold_mode7 = 8;
    settings->mode45_first_channel = 0;
    settings->refine_iterations_channel = iterations;

    if (channels == 3)
    {
        settings->fast_skip_threshold_mode7 = 0;
        settings->refine_iterations[7] = 0;
    }
}

inline void set_bc7_fast_rgb(
    uniform bc7_enc_settings* uniform settings)
{
    set_bc7_defaults(settings, 3, 2);
    settings->mode_selection[0] = false;
    settings->mode_selection[2] = false;
    settings->fast_skip_threshold_mode1 = 3;
    settings->fast_skip_threshold_mode3 = 1;
    settings->refine_iterations[3] = 1;
    settings->refine_iterations[6] = 1;
    settings->refine_iterations_channel = 0;
}

inline void set_bc7_fast_rgba(
    uniform bc7_enc_settings* uniform settings)
{
    set_bc7_defaults(settings, 4, 2);
    settings->mode_selection[0] = false;
    settings->fast_skip_threshold_mode1 = 0;
    settings->fast_skip_threshold_mode3 = 0;
    settings->fast_skip_threshold_mode7 = 4;
    settings->mode45_first_channel = 3;
    settings->refine_iterations[1] = 1;
    settings->refine_iterations[3] = 1;
}

inline void set_bc7_slow(
    uniform bc7_enc_settings* uniform settings,
    uniform int32 channels)
{
    set_bc7_defaults(settings, channels, 4);
    settings->skip_mode2 = false;
    settings->fast_skip_threshold_mode1 = 64;
    settings->fast_skip_threshold_mode3 = 64;
    if (channels == 4)
    {
        settings->fast_skip_threshold_mode7 = 64;
    }
}

export void GetProfile_UltraFast(
    uniform bc7_enc_settings* uniform settings)
{
    set_bc7_fast_rgb(settings);
    settings->mode_selection[1] = false;
}

export void GetProfile_VeryFast(
    uniform bc7_enc_settings* uniform settings)
{
    set_bc7_fast_rgb(settings);
}

export void GetProfile_Fast(
    uniform bc7_enc_settings* uniform settings)
{
    set_bc7_fast_rgb(settings);
    settings->fast_skip_threshold_mode1 = 12;
    settings->fast_skip_threshold_mode3 = 4;
    settings->refine_iterations[6] = 2;
}

export void GetProfile_Basic(
    uniform bc7_enc_settings* uniform settings)
{
    set_bc7_defaults(settings, 3, 2);
}

export void GetProfile_Slow(
    uniform bc7_enc_settings* uniform settings)
{
    set_bc7_slow(settings, 3);
}

export void GetProfile_Alpha_UltraFast(
    uniform bc7_enc_settings* uniform settings)
{
    set_bc7_fast_rgba(settings);
    settings->mode_selection[1] = false;
    settings->refine_iterations[4] = 1;
    settings->refine_iterations[5] = 1;
    settings->refine_iterations_channel = 1;
}

export void GetProfile_Alpha_VeryFast(
    uniform bc7_enc_settings* uniform settings)
{
    set_bc7_fast_rgba(settings);
}

export void GetProfile_Alpha_Fast(
    uniform bc7_enc_settings* uniform settings)
{
    set_bc7_fast_rgba(settings);
    settings->fast_skip_threshold_mode1 = 4;
    settings->fast_skip_threshold_mode3 = 4;
    settings->fast_skip_threshold_mode7 = 8;
}

export void GetProfile_Alpha_Basic(
    uniform bc7_enc_settings* uniform settings)
{
    set_bc7_defaults(settings, 4, 2);
}

export void GetProfile_Alpha_Slow(
    uniform bc7_enc_settings* uniform settings)
{
    set_bc7_slow(settings, 4);
}

export void CompressBlocks_BC7(
    uniform const rgba_surface* uniform src_surface,
    uniform uint8* uniform dst_blocks,
    uniform const bc7_enc_settings* uniform settings)
{
    uniform int32 count = count_blocks_4x4(src_surface);
    for (uniform int32 first_block = 0; first_block < count; first_block += programCount)
    {
        compress_block_bc7(src_surface, first_block, count - first_block, dst_blocks, settings);
    }
}

// ETC1

export void GetProfile_ETC1_Slow(
    uniform etc1_enc_settings* uniform settings)
{
    settings->fast_skip_threshold = 6;
}

export void CompressBlocks_ETC1(
    uniform const rgba_surface* uniform src_surface,
    uniform uint8* uniform dst_blocks,
    uniform const etc1_enc_settings* uniform settings)
{
    if (settings->fast_skip_threshold <= 0 || settings->fast_skip_threshold > max_etc1_candidates)
    {
        return;
    }

    uniform int32 count = count_blocks_4x4(src_surface);
    for (uniform int32 first_block = 0; first_block < count; first_block += programCount)
    {
        compress_block_etc1(src_surface, first_block, count - first_block, dst_blocks, settings);
    }
}

// ASTC

export void GetProfile_ASTC_Fast(
    uniform astc_enc_settings* uniform settings,
    uniform int32 block_width,
    uniform int32 block_height)
{
    settings->block_width = block_width;
    settings->block_height = block_height;
    settings->channels = 3;

    settings->fast_skip_threshold = 5;
    settings->refine_iterations = 2;
}

export void GetProfile_ASTC_Alpha_Fast(
    uniform astc_enc_settings* uniform settings,
    uniform int32 block_width,
    uniform int32 block_height)
{
    settings->block_width = block_width;
    settings->block_height = block_height;
    settings->channels = 4;

    settings->fast_skip_threshold = 5;
    settings->refine_iterations = 2;
}

export void GetProfile_ASTC_Alpha_Slow(
    uniform astc_enc_settings* uniform settings,
    uniform int32 block_width,
    uniform int32 block_height)
{
    settings->block_width = block_width;
    settings->block_height = block_height;
    settings->channels = 4;

    settings->fast_skip_threshold = 64;
    settings->refine_iterations = 2;
}

static unmasked uniform bool compress_astc(
    uniform const rgba_surface src_surface[],
    uniform uint8 dst_blocks[],
    uniform const astc_enc_settings settings[],
    uniform int32 block_count)
{
    // Allocate both buffers before writing any output so failure leaves the destination intact.
    uniform uint64* uniform block_keys = uniform new uniform uint64[block_count];
    if (block_keys == NULL)
    {
        return false;
    }
    uniform uint32* uniform mode_lists = uniform new uniform uint32[programCount * packed_modes_count];
    if (mode_lists == NULL)
    {
        delete[] block_keys;
        return false;
    }

    // Start each block at positive infinity so only finite errors can win.
    foreach (i = 0 ... block_count)
    {
        block_keys[i] = 0x7f80000000000000ULL;
    }

    uniform uint32 eligible_modes[packed_modes_count];
    uniform const int32 eligible_count = astc_filter_modes(eligible_modes, settings);
    uniform uint8 counts[packed_modes_count] = {0};
    uniform uint32 mode_buffer[programCount * max_astc_candidates];

    // Rank consecutive blocks together for input locality, then batch by mode
    // so all lanes use the same grid and endpoint format during encoding.
    for (uniform int32 first_block = 0; first_block < block_count; first_block += programCount)
    {
        astc_rank(src_surface, first_block, block_count, mode_buffer, eligible_modes, eligible_count, settings);

        uniform int32 count = min(programCount, block_count - first_block);
        for (uniform int32 i = 0; i < settings->fast_skip_threshold; i++)
        {
            for (uniform int32 k = 0; k < count; k++)
            {
                uniform uint32 block_index = first_block + k;
                uniform uint32 mode = mode_buffer[programCount * i + k];
                uniform int32 mode_bin = mode >> 20;
                uniform uint32* uniform mode_list = &mode_lists[programCount * mode_bin];
                mode_list[counts[mode_bin]++] = block_index;
                if (counts[mode_bin] == programCount)
                {
                    astc_encode(src_surface, block_keys, dst_blocks, mode_list, programCount, mode, settings);
                    counts[mode_bin] = 0;
                }
            }
        }
    }

    // Flush the last partial batch of each mode.
    for (uniform int32 i = 0; i < eligible_count; i++)
    {
        uniform int32 mode_bin = eligible_modes[i] >> 20;
        if (counts[mode_bin] == 0)
        {
            continue;
        }
        uniform uint32* uniform mode_list = &mode_lists[programCount * mode_bin];
        astc_encode(src_surface, block_keys, dst_blocks, mode_list, counts[mode_bin], eligible_modes[i], settings);
    }

    delete[] mode_lists;
    delete[] block_keys;
    return true;
}

inline uniform bool valid_astc_footprint(
    uniform int32 width,
    uniform int32 height)
{
    return (width == 4 && height == 4)
        || (width == 5 && (height == 4 || height == 5))
        || (width == 6 && (height == 5 || height == 6))
        || (width == 8 && (height == 5 || height == 6 || height == 8));
}

export uniform bool CompressBlocks_ASTC(
    uniform const rgba_surface* uniform src_surface,
    uniform uint8* uniform dst_blocks,
    uniform const astc_enc_settings* uniform settings)
{
    if (src_surface == NULL || dst_blocks == NULL || settings == NULL)
    {
        return false;
    }
    if (!valid_astc_footprint(settings->block_width, settings->block_height)
        || (settings->channels != 3 && settings->channels != 4)
        || settings->refine_iterations < 0
        || settings->fast_skip_threshold <= 0
        || settings->fast_skip_threshold > max_astc_candidates)
    {
        return false;
    }
    if (src_surface->pixels == NULL || src_surface->width <= 0 || src_surface->height <= 0)
    {
        return false;
    }

    // load_astc_block uses signed 32-bit byte offsets, including for bottom-up surfaces.
    uniform int64 row_size = (uniform int64)src_surface->width * 4;
    uniform int64 stride = src_surface->stride;
    uniform int64 last_row = stride * (src_surface->height - 1);
    if (abs(stride) < row_size || last_row < INT32_MIN || last_row + row_size - 1 > INT32_MAX)
    {
        return false;
    }

    uniform int32 blocks_x = src_surface->width / settings->block_width;
    uniform int32 blocks_y = src_surface->height / settings->block_height;
    if (blocks_x * settings->block_width != src_surface->width
        || blocks_y * settings->block_height != src_surface->height)
    {
        return false;
    }
    return compress_astc(src_surface, dst_blocks, settings, blocks_x * blocks_y);
}
