#include "ispc_texcomp.h"

#include <stdio.h>
#include <string.h>

static bool check_borders(
    void)
{
    // Writing the wider first row too early would overwrite the second source row.
    uint8_t pixels[9] = {1, 2, 3, 4};
    const rgba_surface source = {.pixels = pixels, .width = 2, .height = 2, .stride = 2};
    rgba_surface padded = {.pixels = pixels, .width = 3, .height = 3, .stride = 3};
    const uint8_t expected[9] = {1, 2, 2, 3, 4, 4, 3, 4, 4};
    ReplicateBorders(&padded, &source, 0, 0, 8);
    if (memcmp(pixels, expected, sizeof(expected)) != 0)
    {
        return false;
    }

    // The value 99 marks row padding that the crop must leave untouched.
    uint8_t crop[6] = {0, 0, 99, 0, 0, 99};
    rgba_surface destination = {crop, 2, 2, 3};
    const uint8_t cropped[6] = {2, 2, 99, 4, 4, 99};
    ReplicateBorders(&destination, &padded, 1, 0, 8);
    if (memcmp(crop, cropped, sizeof(crop)) != 0)
    {
        return false;
    }

    const uint8_t corner[6] = {4, 4, 99, 4, 4, 99};
    ReplicateBorders(&destination, &padded, 3, 4, 8);
    return memcmp(crop, corner, sizeof(crop)) == 0;
}

static bool check_bc6h(
    void)
{
    // Compare each special half value with the finite value the encoder should substitute.
    uint16_t pixels[16][4] = {0};
    const rgba_surface source = {(uint8_t*)pixels, 4, 4, 32};
    void (*const profiles[])(bc6h_enc_settings*) = {
        GetProfile_BC6H_VeryFast, GetProfile_BC6H_Fast,     GetProfile_BC6H_Basic,
        GetProfile_BC6H_Slow,     GetProfile_BC6H_VerySlow,
    };

    for (size_t i = 0; i < sizeof(profiles) / sizeof(profiles[0]); ++i)
    {
        bc6h_enc_settings settings;
        profiles[i](&settings);
        uint8_t reference[16];
        uint8_t encoded[16];
        memset(pixels, 0, sizeof(pixels));
        CompressBlocks_BC6H(&source, reference, &settings);
        for (size_t k = 0; k < 16; ++k)
        {
            pixels[k][0] = 0x8000; // -0
            pixels[k][1] = 0xbc00; // -1
            pixels[k][2] = 0x7e00; // NaN
            pixels[k][3] = 0x3c00; // Ignored alpha
        }
        CompressBlocks_BC6H(&source, encoded, &settings);
        if (memcmp(reference, encoded, sizeof(reference)) != 0)
        {
            return false;
        }

        for (size_t k = 0; k < 16; ++k)
        {
            pixels[k][0] = 0x7bff; // Largest finite half
        }
        CompressBlocks_BC6H(&source, reference, &settings);
        for (size_t k = 0; k < 16; ++k)
        {
            pixels[k][0] = 0x7c00; // Positive infinity
        }
        CompressBlocks_BC6H(&source, encoded, &settings);
        if (memcmp(reference, encoded, sizeof(reference)) != 0)
        {
            return false;
        }
    }
    return true;
}

static bool check_color_axis(
    void)
{
    // Red and green project to the same point on the initial (1, 1, 1) axis.
    // The encoder must choose another axis to preserve their contrast.
    uint8_t pixels[16][4] = {0};
    for (size_t i = 0; i < 16; ++i)
    {
        pixels[i][i % 2] = 255;
        pixels[i][3] = 255;
    }
    const rgba_surface source = {pixels[0], 4, 4, 16};
    uint8_t encoded[16];
    CompressBlocks_BC1(&source, encoded);
    const uint8_t red_green[8] = {0x00, 0xf8, 0xe0, 0x07, 0x44, 0x44, 0x44, 0x44};
    if (memcmp(encoded, red_green, sizeof(red_green)) != 0)
    {
        return false;
    }

    bc7_enc_settings settings;
    GetProfile_UltraFast(&settings);
    // Dim colors exercise the diagonal offset in the covariance matrix.
    const uint8_t levels[] = {255, 32, 4};
    for (size_t i = 0; i < sizeof(levels) / sizeof(levels[0]); ++i)
    {
        for (size_t k = 0; k < 16; ++k)
        {
            pixels[k][k % 2] = levels[i];
        }
        CompressBlocks_BC7(&source, encoded, &settings);

        // Mode 6 stores the two seven-bit red endpoints starting at bit 7.
        const uint32_t bits = (uint32_t)encoded[0] | ((uint32_t)encoded[1] << 8u) | ((uint32_t)encoded[2] << 16u);
        const uint32_t red0 = (bits >> 7u) & 127u;
        const uint32_t red1 = (bits >> 14u) & 127u;
        const uint32_t peak = levels[i] / 2u;
        if ((bits & 0x7fu) != 0x40 || !((red0 == peak && red1 == 0) || (red0 == 0 && red1 == peak)))
        {
            return false;
        }
    }
    return true;
}

static bool check_bc7_mode7(
    void)
{
    // A value of 130 requires a zero P-bit. Setting it changes the endpoint from 32 to 33,
    // which expands to 134.
    uint8_t pixels[64];
    memset(pixels, 130, sizeof(pixels));
    const rgba_surface source = {pixels, 4, 4, 16};
    uint8_t encoded[16];
    bc7_enc_settings settings;
    GetProfile_Alpha_Basic(&settings);
    settings.mode_selection[0] = false;
    settings.mode_selection[2] = false;
    settings.mode_selection[3] = false;
    settings.fast_skip_threshold_mode1 = 0;
    settings.fast_skip_threshold_mode3 = 0;
    settings.fast_skip_threshold_mode7 = 1;
    CompressBlocks_BC7(&source, encoded, &settings);

    // Mode 7 stores one P-bit per endpoint at bits 94 through 97.
    return encoded[0] == 0x80 && (encoded[11] & 0xc0u) == 0 && (encoded[12] & 3u) == 0;
}

static bool check_astc_footprints(
    void)
{
    const int32_t footprints[][2] = {{4, 4}, {5, 4}, {5, 5}, {6, 5}, {6, 6}, {8, 5}, {8, 6}, {8, 8}};
    void (*const profiles[])(astc_enc_settings*, int32_t, int32_t) = {
        GetProfile_ASTC_Fast,
        GetProfile_ASTC_Alpha_Fast,
        GetProfile_ASTC_Alpha_Slow,
    };
    uint8_t pixels[8 * 8 * 4] = {0};
    for (size_t i = 0; i < sizeof(footprints) / sizeof(footprints[0]); ++i)
    {
        const rgba_surface source = {pixels, footprints[i][0], footprints[i][1], 32};
        for (size_t j = 0; j < sizeof(profiles) / sizeof(profiles[0]); ++j)
        {
            astc_enc_settings settings;
            profiles[j](&settings, source.width, source.height);
            uint8_t encoded[16];
            if (!CompressBlocks_ASTC(&source, encoded, &settings))
            {
                return false;
            }
        }
    }
    return true;
}

static bool check_astc_arguments(
    void)
{
    uint8_t pixels[8 * 8 * 4] = {0};
    const rgba_surface source = {pixels, 8, 8, 32};
    astc_enc_settings settings;
    GetProfile_ASTC_Fast(&settings, 4, 4);
    uint8_t encoded[64];
    uint8_t untouched[64];
    memset(untouched, 0xa5, sizeof(untouched));
    memcpy(encoded, untouched, sizeof(encoded));
    if (CompressBlocks_ASTC(NULL, encoded, &settings)
        || CompressBlocks_ASTC(&source, NULL, &settings)
        || CompressBlocks_ASTC(&source, encoded, NULL))
    {
        return false;
    }

    const rgba_surface invalid_surfaces[] = {
        {NULL, 8, 8, 32},    {pixels, 0, 8, 32},        {pixels, 8, -4, 32},
        {pixels, 7, 8, 32},  {pixels, 8, 7, 32},        {pixels, 8, 8, 31},
        {pixels, 8, 8, -31}, {pixels, 8, 8, INT32_MAX}, {pixels, 8, 8, INT32_MIN},
    };
    for (size_t i = 0; i < sizeof(invalid_surfaces) / sizeof(invalid_surfaces[0]); ++i)
    {
        if (CompressBlocks_ASTC(&invalid_surfaces[i], encoded, &settings))
        {
            return false;
        }
    }

    // Both 4x8 and 8x4 divide the source evenly, but neither is a supported footprint.
    const astc_enc_settings invalid_settings[] = {
        {4, 8, 3, 5, 2}, {8, 4, 3, 5, 2}, {0, 4, 3, 5, 2},  {4, 0, 3, 5, 2},  {4, 4, 2, 5, 2},
        {4, 4, 5, 5, 2}, {4, 4, 3, 0, 2}, {4, 4, 3, 65, 2}, {4, 4, 3, 5, -1},
    };
    for (size_t i = 0; i < sizeof(invalid_settings) / sizeof(invalid_settings[0]); ++i)
    {
        if (CompressBlocks_ASTC(&source, encoded, &invalid_settings[i]))
        {
            return false;
        }
    }
    if (memcmp(encoded, untouched, sizeof(encoded)) != 0)
    {
        return false;
    }

    // Reversing two solid bands must exchange the corresponding rows of blocks.
    memset(pixels, 255, sizeof(pixels) / 2);
    const rgba_surface bottom_up = {pixels + 7 * 32, 8, 8, -32};
    uint8_t reversed[64];
    settings.fast_skip_threshold = 1;
    settings.refine_iterations = 0;
    return CompressBlocks_ASTC(&source, encoded, &settings)
        && CompressBlocks_ASTC(&bottom_up, reversed, &settings)
        && memcmp(encoded, reversed + 32, 32) == 0
        && memcmp(encoded + 32, reversed, 32) == 0;
}

int main(
    void)
{
    bool passed = true;
    if (!check_borders())
    {
        fprintf(stderr, "Border replication changed pixels or stride padding\n");
        passed = false;
    }
    if (!check_bc6h())
    {
        fprintf(stderr, "Unsigned BC6H mishandled negative or nonfinite channels\n");
        passed = false;
    }
    if (!check_color_axis())
    {
        fprintf(stderr, "The encoder lost red/green contrast\n");
        passed = false;
    }
    if (!check_bc7_mode7())
    {
        fprintf(stderr, "BC7 mode 7 selected the wrong endpoint P-bit\n");
        passed = false;
    }
    if (!check_astc_footprints())
    {
        fprintf(stderr, "ASTC rejected a supported profile or footprint\n");
        passed = false;
    }
    if (!check_astc_arguments())
    {
        fprintf(stderr, "ASTC returned an unexpected result or wrote output on failure\n");
        passed = false;
    }
    if (!passed)
    {
        return 1;
    }
    return 0;
}
