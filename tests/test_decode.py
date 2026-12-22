"""Decode single-block samples with an independent implementation."""

import subprocess
import sys

import texture2ddecoder


def check_block(name, width, height, block):
    if name == "astc":
        pixels = texture2ddecoder.decode_astc(block, width, height, width, height)
    else:
        decode = getattr(texture2ddecoder, "decode_" + name)
        pixels = decode(block, width, height)

    # The decoder returns BGRA. Missing green decodes to zero and missing alpha to 255.
    left = bytes((0, 0, 255, 255))
    green = 0 if name == "bc4" else 255
    alpha = 0 if name in ("bc3", "bc7", "astc") else 255
    right = bytes((0, green, 0, alpha))
    expected = (left * (width // 2) + right * (width - width // 2)) * height
    if len(pixels) != len(expected):
        raise ValueError(f"{name} {width}x{height} decoded to {len(pixels)} bytes")

    # Quantizing the two endpoint colors can shift a channel by a few levels.
    for i, (actual, target) in enumerate(zip(pixels, expected)):
        if abs(actual - target) > 3:
            channel = "BGRA"[i % 4]
            raise ValueError(f"{name} {width}x{height} pixel {i // 4} {channel} was {actual}, expected {target}")


if __name__ == "__main__":
    samples = subprocess.check_output(sys.argv[1:], text=True)
    if not samples:
        raise ValueError("No compressed blocks to decode")
    for line in samples.splitlines():
        name, width, height, block = line.split()
        check_block(name, int(width), int(height), bytes.fromhex(block))
