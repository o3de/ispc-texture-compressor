#include "ispc_texcomp.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

// Opaque red on the left and transparent green on the right.
static void fill_rgba(
    const rgba_surface* surface)
{
    const uint8_t colors[2][4] = {{255, 0, 0, 255}, {0, 255, 0, 0}};
    for (int32_t y = 0; y < surface->height; ++y)
    {
        for (int32_t x = 0; x < surface->width; ++x)
        {
            memcpy(surface->pixels + y * surface->stride + x * 4, colors[x >= surface->width / 2], 4);
        }
    }
}

static void emit_block(
    const char* format,
    const rgba_surface* surface,
    const uint8_t* data,
    size_t size)
{
    printf("%s %" PRId32 " %" PRId32 " ", format, surface->width, surface->height);
    for (size_t i = 0; i < size; ++i)
    {
        printf("%02x", data[i]);
    }
    putchar('\n');
}

int main(
    void)
{
    uint8_t pixels[8 * 8 * 4];
    uint8_t block[16];
    const rgba_surface rgba = {pixels, 4, 4, 16};
    fill_rgba(&rgba);
    CompressBlocks_BC1(&rgba, block);
    emit_block("bc1", &rgba, block, 8);
    CompressBlocks_BC3(&rgba, block);
    emit_block("bc3", &rgba, block, 16);

    uint8_t red[16];
    uint8_t rg[16 * 2];
    for (size_t i = 0; i < 16; ++i)
    {
        red[i] = pixels[i * 4];
        memcpy(&rg[i * 2], &pixels[i * 4], 2);
    }
    const rgba_surface r8 = {red, 4, 4, 4};
    const rgba_surface rg8 = {rg, 4, 4, 8};
    CompressBlocks_BC4(&r8, block);
    emit_block("bc4", &r8, block, 8);
    CompressBlocks_BC5(&rg8, block);
    emit_block("bc5", &rg8, block, 16);

    uint16_t hdr[16 * 4] = {0};
    for (size_t i = 0; i < 16 * 4; ++i)
    {
        if (pixels[i] != 0)
        {
            hdr[i] = 0x3c00; // 1.0 in binary16.
        }
    }
    const rgba_surface rgba16f = {(uint8_t*)hdr, 4, 4, 32};
    bc6h_enc_settings bc6h;
    GetProfile_BC6H_Basic(&bc6h);
    CompressBlocks_BC6H(&rgba16f, block, &bc6h);
    emit_block("bc6", &rgba16f, block, 16);

    bc7_enc_settings bc7;
    GetProfile_Alpha_Basic(&bc7);
    CompressBlocks_BC7(&rgba, block, &bc7);
    emit_block("bc7", &rgba, block, 16);

    etc1_enc_settings etc1;
    GetProfile_ETC1_Slow(&etc1);
    CompressBlocks_ETC1(&rgba, block, &etc1);
    emit_block("etc1", &rgba, block, 8);

    const int32_t footprints[][2] = {{4, 4}, {5, 4}, {5, 5}, {6, 5}, {6, 6}, {8, 5}, {8, 6}, {8, 8}};
    for (size_t i = 0; i < sizeof(footprints) / sizeof(footprints[0]); ++i)
    {
        const rgba_surface source = {pixels, footprints[i][0], footprints[i][1], 32};
        fill_rgba(&source);
        astc_enc_settings astc;
        GetProfile_ASTC_Alpha_Fast(&astc, source.width, source.height);
        if (!CompressBlocks_ASTC(&source, block, &astc))
        {
            return 1;
        }
        emit_block("astc", &source, block, 16);
    }
    return 0;
}
