# ISPC Texture Compressor

Requires CMake 3.31+, a C toolchain, and [ISPC 1.32+](https://ispc.github.io/downloads.html) on `PATH`. Use a generator with native ISPC support, such as Ninja.

```sh
cmake -S . -B build -G Ninja
cmake --build build
```

For tests, configure with `-DBUILD_TESTING=ON` and run `ctest --test-dir build` after building. Tests require C17 and C++11.

For cross-compilation, run `ispc --support-matrix` to check that your host compiler supports the target OS and architecture.
