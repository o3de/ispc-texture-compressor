#include "ispc_texcomp.h"

#include <array>
#include <cfenv>
#include <cinttypes>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <vector>

// Use 64-bit FNV-1a to check the entire output without storing a copy of each fixture.
static uint64_t checksum(
    const uint8_t* data,
    std::size_t size)
{
    uint64_t hash = 14695981039346656037ULL;
    for (std::size_t i = 0; i < size; ++i)
    {
        hash ^= data[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

struct expected_output
{
    std::size_t size;
    uint64_t checksum;
};

static bool check(
    const char* name,
    const uint8_t* data,
    expected_output expected)
{
    const uint64_t actual = checksum(data, expected.size);
    if (actual == expected.checksum)
    {
        return true;
    }
    std::fprintf(stderr, "%s checksum %016" PRIx64 " (expected %016" PRIx64 ")\n", name, actual, expected.checksum);
    return false;
}

// With 17 blocks per row, SIMD groups cross row boundaries and the last group is partial.
template <typename Compressor, typename... Args>
static bool check_layouts(
    const char* name,
    const rgba_surface& source,
    int32_t pixel_size,
    expected_output expected,
    Compressor compress,
    Args... args)
{
    std::feclearexcept(FE_ALL_EXCEPT);
    std::vector<uint8_t> reference(expected.size);
    compress(&source, reference.data(), args...);
    if (!check(name, reference.data(), expected))
    {
        return false;
    }

    // Encoding just the first column must give the same blocks at the original stride.
    rgba_surface column = source;
    column.width = 4;
    const auto blocks_x = static_cast<std::size_t>(source.width / 4);
    const auto blocks_y = static_cast<std::size_t>(source.height / 4);
    const std::size_t block_size = expected.size / (blocks_x * blocks_y);
    std::vector<uint8_t> narrow(block_size * blocks_y);
    compress(&column, narrow.data(), args...);
    for (std::size_t y = 0; y < blocks_y; ++y)
    {
        if (std::memcmp(narrow.data() + y * block_size, reference.data() + y * blocks_x * block_size, block_size) != 0)
        {
            std::fprintf(stderr, "%s changed block %zu in a single-column image\n", name, y);
            return false;
        }
    }

    const int32_t row_size = source.width * pixel_size;
    for (int32_t padding = 1; padding <= 3; ++padding)
    {
        const int32_t stride = row_size + padding;
        std::vector<uint8_t> pixels(static_cast<std::size_t>(stride) * static_cast<std::size_t>(source.height) + 1);
        const rgba_surface unaligned{pixels.data() + 1, source.width, source.height, stride};
        for (std::ptrdiff_t y = 0; y < source.height; ++y)
        {
            std::memcpy(
                unaligned.pixels + y * stride, source.pixels + y * source.stride, static_cast<std::size_t>(row_size));
        }

        constexpr uint8_t guard = 0xa5;
        std::vector<uint8_t> output(expected.size + 2, guard);
        compress(&unaligned, output.data() + 1, args...);
        if (output.front() != guard
            || output.back() != guard
            || std::memcmp(reference.data(), output.data() + 1, expected.size) != 0)
        {
            std::fprintf(stderr, "%s failed with an unaligned buffer and row stride %" PRId32 "\n", name, stride);
            return false;
        }
    }
#if defined(FE_INVALID) && defined(FE_DIVBYZERO) && defined(FE_OVERFLOW)
    // Unused lanes can raise exceptions even when all stored blocks are correct.
    if (std::fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW) != 0)
    {
        std::fprintf(stderr, "%s raised a floating-point exception\n", name);
        return false;
    }
#endif
    return true;
}

static bool check_bc6h_contrast()
{
    bc6h_enc_settings bc6h;
    GetProfile_BC6H_Slow(&bc6h);
    std::array<uint8_t, 16> output{};
    // At the largest finite half, squared color error can overflow a signed 32-bit integer.
    std::array<uint16_t, 64> bright{};
    for (std::size_t y = 0; y < 4; ++y)
    {
        for (std::size_t x = 0; x < 4; ++x)
        {
            uint16_t* pixel = bright.data() + 4 * (4 * y + x);
            if ((x + y) % 2 == 0)
            {
                pixel[1] = 0x7bff;
            }
            else
            {
                pixel[0] = 0x7bff;
                pixel[2] = 0x7bff;
            }
        }
    }
    const rgba_surface bright_surface{reinterpret_cast<uint8_t*>(bright.data()), 4, 4, 32};
    CompressBlocks_BC6H(&bright_surface, output.data(), &bc6h);
    return check("BC6H high contrast", output.data(), {16, 0x86610990c9cb140cULL});
}

static bool check_bc7_profiles()
{
    // Switching from RGBA to RGB must clear the unused mode 7 settings.
    bc7_enc_settings bc7{};
    using profile_fn = void (*)(bc7_enc_settings*);
    struct profile_pair
    {
        profile_fn rgba;
        profile_fn rgb;
    };
    const profile_pair profiles[] = {
        {GetProfile_Alpha_UltraFast, GetProfile_UltraFast}, {GetProfile_Alpha_VeryFast, GetProfile_VeryFast},
        {GetProfile_Alpha_Fast, GetProfile_Fast},           {GetProfile_Alpha_Basic, GetProfile_Basic},
        {GetProfile_Alpha_Slow, GetProfile_Slow},
    };
    for (const auto& profile : profiles)
    {
        profile.rgba(&bc7);
        if (bc7.channels != 4 || bc7.fast_skip_threshold_mode7 == 0 || bc7.refine_iterations[7] == 0)
        {
            std::fprintf(stderr, "BC7 RGBA profile did not initialize mode 7 settings\n");
            return false;
        }
        profile.rgb(&bc7);
        if (bc7.channels != 3 || bc7.fast_skip_threshold_mode7 != 0 || bc7.refine_iterations[7] != 0)
        {
            std::fprintf(stderr, "BC7 RGB profile retained mode 7 settings\n");
            return false;
        }
    }
    return true;
}

static bool check_border_corner()
{
    // Pad a 64-bit subimage in place, including its bottom-right corner.
    std::array<uint64_t, 9> padded_pixels{{1, 2, 0, 3, 0x1122334455667788ULL, 0, 0, 0, 0}};
    auto* bytes = reinterpret_cast<uint8_t*>(padded_pixels.data());
    const rgba_surface source{bytes, 2, 2, 24};
    rgba_surface destination{bytes, 3, 3, 24};
    ReplicateBorders(&destination, &source, 0, 0, 64);
    constexpr uint64_t corner = 0x1122334455667788ULL;
    const std::array<uint64_t, 9> expected{{1, 2, 2, 3, corner, corner, 3, corner, corner}};
    if (padded_pixels != expected)
    {
        std::fprintf(stderr, "In-place border replication failed\n");
        return false;
    }
    return true;
}

static void compress_astc(
    const rgba_surface* source,
    uint8_t* output,
    const astc_enc_settings* settings)
{
    if (!CompressBlocks_ASTC(source, output, settings))
    {
        std::fprintf(stderr, "ASTC compression failed\n");
        std::exit(EXIT_FAILURE);
    }
}

static bool check_astc_grid()
{
    astc_enc_settings astc;
    std::array<uint8_t, 16> output{};
    // Alternating pixels force an 8x8 weight grid, including the last row and column.
    std::array<uint8_t, 256> checkerboard{};
    for (std::size_t i = 0; i < 64; ++i)
    {
        const auto color = static_cast<uint8_t>(((i / 8 + i % 8) % 2) * 255);
        checkerboard[i * 4] = color;
        checkerboard[i * 4 + 1] = color;
        checkerboard[i * 4 + 2] = color;
        checkerboard[i * 4 + 3] = 255;
    }
    const rgba_surface checker_surface{checkerboard.data(), 8, 8, 32};
    GetProfile_ASTC_Fast(&astc, 8, 8);
    compress_astc(&checker_surface, output.data(), &astc);
    return check("ASTC 8x8", output.data(), {16, 0xe271e91b3c5bd4b1ULL});
}

static bool check_astc_mask_and_height()
{
    astc_enc_settings astc;
    std::array<uint8_t, 16> output{};
    // An RGB-only candidate can match the checkerboard yet lose the mask.
    // The mode search must include the cost of replacing alpha with 255.
    std::array<uint8_t, 64> masked{};
    const uint8_t colors[2][3] = {{3, 119, 194}, {202, 94, 38}};
    for (std::size_t y = 0; y < 4; ++y)
    {
        for (std::size_t x = 0; x < 4; ++x)
        {
            uint8_t* pixel = masked.data() + 4 * (4 * y + x);
            for (std::size_t c = 0; c < 3; ++c)
            {
                pixel[c] = colors[(x + y) % 2][c];
            }
            pixel[3] = 255;
            if (x == 1 || (x == 0 && y == 0))
            {
                pixel[3] = 27;
            }
        }
    }
    const rgba_surface mask_surface{masked.data(), 4, 4, 16};
    GetProfile_ASTC_Alpha_Slow(&astc, 4, 4);
    compress_astc(&mask_surface, output.data(), &astc);
    bool passed = check("ASTC transparency mask", output.data(), {16, 0xcf3b3ea52888453aULL});

    // Block row 65536 wraps to row zero if its coordinate is truncated to 16 bits.
    constexpr std::size_t block_rows = 65537;
    std::vector<uint8_t> strip_pixels(block_rows * 64, 255);
    uint8_t* last_row = strip_pixels.data() + strip_pixels.size() - 64;
    std::memcpy(last_row, masked.data(), 64);
    const rgba_surface strip{strip_pixels.data(), 4, block_rows * 4, 16};
    std::vector<uint8_t> strip_output(block_rows * 16, 0xa5);
    GetProfile_ASTC_Fast(&astc, 4, 4);
    compress_astc(&strip, strip_output.data(), &astc);
    compress_astc(&mask_surface, output.data(), &astc);
    if (std::memcmp(strip_output.data() + strip_output.size() - 16, output.data(), 16) != 0)
    {
        std::fprintf(stderr, "ASTC last block of tall surface differs from single-block output\n");
        passed = false;
    }
    return passed;
}

static bool check_formats()
{
    // Repeat flat colors, gradients and deterministic noise across the image.
    constexpr std::size_t width = 68;
    constexpr std::size_t height = 20;
    constexpr std::size_t stride = width * 4 + 12;
    constexpr std::size_t size = width * height;
    std::array<uint8_t, stride * height> pixels{};
    uint32_t noise = 9;
    for (std::size_t y = 0; y < height; ++y)
    {
        for (std::size_t x = 0; x < width; ++x)
        {
            uint8_t* pixel = pixels.data() + y * stride + x * 4;
            const auto pattern = (x / 4 + y / 4) % 3;
            if (pattern == 0)
            {
                pixel[0] = 95;
                pixel[1] = 132;
                pixel[2] = 178;
                pixel[3] = 255;
            }
            else if (pattern == 1)
            {
                pixel[0] = static_cast<uint8_t>(x * 7 + y * 3);
                pixel[1] = static_cast<uint8_t>(x * 5 - y * 9);
                pixel[2] = static_cast<uint8_t>((x ^ y) * 13);
                pixel[3] = static_cast<uint8_t>(x * 11 + y * 23);
            }
            else
            {
                noise = noise * 1664525u + 1013904223u;
                for (std::size_t channel = 0; channel < 4; ++channel)
                {
                    pixel[channel] = static_cast<uint8_t>(noise >> (channel * 8));
                }
            }
        }
    }

    const rgba_surface surface{pixels.data(), width, height, stride};
    bool passed = check_layouts("BC1", surface, 4, {size / 2, 0x65042e91cc9ebac8ULL}, CompressBlocks_BC1);

    passed = check_layouts("BC3", surface, 4, {size, 0xfd0e4281649dd1b7ULL}, CompressBlocks_BC3) && passed;

    std::array<uint8_t, size> red;
    std::array<uint8_t, size * 2> rg;
    std::array<uint16_t, size * 4> hdr{};
    for (std::size_t y = 0; y < height; ++y)
    {
        for (std::size_t x = 0; x < width; ++x)
        {
            const std::size_t i = y * width + x;
            const uint8_t* pixel = pixels.data() + y * stride + x * 4;
            red[i] = pixel[0];
            rg[2 * i] = pixel[0];
            rg[2 * i + 1] = pixel[1];
            for (std::size_t channel = 0; channel < 3; ++channel)
            {
                hdr[4 * i + channel] = static_cast<uint16_t>(0x2800 + 31 * pixel[channel]);
            }
        }
    }

    const rgba_surface red_surface{red.data(), width, height, width};
    passed = check_layouts("BC4", red_surface, 1, {size / 2, 0x8f4074e137aa3e8eULL}, CompressBlocks_BC4) && passed;

    const rgba_surface rg_surface{rg.data(), width, height, width * 2};
    passed = check_layouts("BC5", rg_surface, 2, {size, 0xa6fcab1477b87543ULL}, CompressBlocks_BC5) && passed;

    const rgba_surface hdr_surface{reinterpret_cast<uint8_t*>(hdr.data()), width, height, width * 8};
    bc6h_enc_settings bc6h;
    GetProfile_BC6H_Slow(&bc6h);
    passed = check_layouts("BC6H", hdr_surface, 8, {size, 0x94d1c1b038742260ULL}, CompressBlocks_BC6H, &bc6h) && passed;

    bc7_enc_settings bc7;
    GetProfile_Alpha_Basic(&bc7);
    passed = check_layouts("BC7", surface, 4, {size, 0x8d92e993edb0c988ULL}, CompressBlocks_BC7, &bc7) && passed;

    etc1_enc_settings etc1;
    GetProfile_ETC1_Slow(&etc1);
    passed = check_layouts("ETC1", surface, 4, {size / 2, 0x0eb69c09102076dcULL}, CompressBlocks_ETC1, &etc1) && passed;

    // Exercise both ends of the ETC1 search range on the gradient and noise blocks.
    const rgba_surface tile{pixels.data() + 16, 8, 4, stride};
    std::array<uint8_t, 16> encoded{};
    etc1.fast_skip_threshold = 1;
    CompressBlocks_ETC1(&tile, encoded.data(), &etc1);
    passed = check("ETC1 single candidate", encoded.data(), {encoded.size(), 0xdaa44ebea5c055b7ULL}) && passed;
    etc1.fast_skip_threshold = 165;
    CompressBlocks_ETC1(&tile, encoded.data(), &etc1);
    passed = check("ETC1 full search", encoded.data(), {encoded.size(), 0xf08bfe9ab91543bdULL}) && passed;
    encoded.fill(0xa5);
    const auto untouched = encoded;
    constexpr int32_t invalid_thresholds[] = {0, 166};
    for (int32_t threshold : invalid_thresholds)
    {
        etc1.fast_skip_threshold = threshold;
        CompressBlocks_ETC1(&tile, encoded.data(), &etc1);
        if (encoded != untouched)
        {
            std::fprintf(stderr, "ETC1 wrote output with an invalid candidate count\n");
            passed = false;
        }
    }

    astc_enc_settings astc;
    GetProfile_ASTC_Alpha_Fast(&astc, 4, 4);
    passed = check_layouts("ASTC", surface, 4, {size, 0x6d9f9779baf0aa58ULL}, compress_astc, &astc) && passed;

    std::array<uint8_t, size> output{};
    const rgba_surface cropped{pixels.data(), width / 6 * 6, height / 6 * 6, stride};
    GetProfile_ASTC_Alpha_Slow(&astc, 6, 6);
    compress_astc(&cropped, output.data(), &astc);
    constexpr std::size_t block_count = (width / 6) * (height / 6);
    passed = check("ASTC 6x6", output.data(), {block_count * 16, 0xc500a67494052b15ULL}) && passed;

    // Thirteen 5x4 blocks per row leave a partial final group.
    constexpr std::size_t rectangular_blocks = (65 / 5) * (height / 4);
    const rgba_surface rectangular{pixels.data(), 65, height, stride};
    GetProfile_ASTC_Fast(&astc, 5, 4);
    compress_astc(&rectangular, output.data(), &astc);
    passed = check("ASTC 5x4", output.data(), {rectangular_blocks * 16, 0x31ee517e491525e0ULL}) && passed;
    return passed;
}

int main()
#if defined(__cpp_exceptions)
try
#endif
{
    bool passed = check_formats();
    passed = check_bc6h_contrast() && passed;
    passed = check_bc7_profiles() && passed;
    passed = check_border_corner() && passed;
    passed = check_astc_grid() && passed;
    passed = check_astc_mask_and_height() && passed;
    if (passed)
    {
        return 0;
    }
    return 1;
}
#if defined(__cpp_exceptions)
catch (const std::exception& error)
{
    std::fprintf(stderr, "test_determinism failed: %s\n", error.what());
    return 1;
}
#endif
