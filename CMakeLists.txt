cmake_minimum_required(VERSION 3.31)

project(ispc-texture-compressor
    VERSION 2.0.0
    LANGUAGES C
)

include(GNUInstallDirs)

option(BUILD_SHARED_LIBS "Build as a shared library")
option(BUILD_TESTING "Build tests")

get_property(is_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)

if(PROJECT_IS_TOP_LEVEL AND NOT is_multi_config AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build configuration" FORCE)
endif()

if(ANDROID AND CMAKE_ANDROID_ARCH_ABI)
    set(ispc_texcomp_arch "${CMAKE_ANDROID_ARCH_ABI}")
elseif(APPLE AND CMAKE_OSX_ARCHITECTURES)
    list(LENGTH CMAKE_OSX_ARCHITECTURES ispc_texcomp_arch_count)

    if(NOT ispc_texcomp_arch_count EQUAL 1)
        message(FATAL_ERROR "Configure one Apple architecture per build tree with CMAKE_OSX_ARCHITECTURES.")
    endif()

    set(ispc_texcomp_arch "${CMAKE_OSX_ARCHITECTURES}")
elseif(WIN32 AND CMAKE_C_COMPILER_ARCHITECTURE_ID)
    set(ispc_texcomp_arch "${CMAKE_C_COMPILER_ARCHITECTURE_ID}")
elseif(CMAKE_C_COMPILER_TARGET)
    string(REGEX REPLACE "-.*" "" ispc_texcomp_arch "${CMAKE_C_COMPILER_TARGET}")
else()
    set(ispc_texcomp_arch "${CMAKE_SYSTEM_PROCESSOR}")
endif()

string(TOLOWER "${ispc_texcomp_arch}" ispc_texcomp_arch)
string(TOLOWER "${CMAKE_SYSTEM_NAME}" ispc_texcomp_target_os)

if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    set(ispc_texcomp_target_os macos)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
    if(BUILD_SHARED_LIBS)
        message(FATAL_ERROR "WebAssembly builds require BUILD_SHARED_LIBS=OFF.")
    endif()

    set(ispc_texcomp_target_os web)

    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(ispc_texcomp_arch wasm64)
    else()
        set(ispc_texcomp_arch wasm32)
    endif()

    set(ispc_texcomp_instruction_sets wasm-i32x4)

    # CMake's compiler probe also needs the WebAssembly target flags.
    string(APPEND CMAKE_ISPC_FLAGS_INIT
        " --arch=${ispc_texcomp_arch}"
        " --target-os=${ispc_texcomp_target_os}"
        " --target=${ispc_texcomp_instruction_sets}"
    )
elseif(ispc_texcomp_arch MATCHES "^(x64|x86_64|amd64)$")
    set(ispc_texcomp_arch x86-64)

    set(ispc_texcomp_instruction_sets
        sse2-i32x4
        avx1-i32x8
        avx2-i32x8
        avx512skx-x16
    )
elseif(ispc_texcomp_arch MATCHES "^(arm64|aarch64|arm64-v8a)$")
    set(ispc_texcomp_arch aarch64)
    set(ispc_texcomp_instruction_sets neon-i32x8)
else()
    message(FATAL_ERROR "Unsupported target architecture '${ispc_texcomp_arch}'. Use x64, ARM64, or Emscripten.")
endif()

if(NOT ispc_texcomp_target_os MATCHES "^(windows|linux|macos|android|ios|web)$")
    message(FATAL_ERROR "Unsupported target system '${CMAKE_SYSTEM_NAME}'.")
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "iOS" AND NOT ispc_texcomp_arch STREQUAL "aarch64")
    message(FATAL_ERROR "iOS builds require CMAKE_OSX_ARCHITECTURES=arm64.")
endif()

if(CMAKE_ISPC_INSTRUCTION_SETS AND NOT ispc_texcomp_target_os STREQUAL "web")
    set(ispc_texcomp_instruction_sets "${CMAKE_ISPC_INSTRUCTION_SETS}")
endif()

# Keep the library's SIMD targets out of CMake's host compiler check.
set(CMAKE_ISPC_INSTRUCTION_SETS "")
enable_language(ISPC)
set(CMAKE_ISPC_INSTRUCTION_SETS "${ispc_texcomp_instruction_sets}")

if(CMAKE_GENERATOR MATCHES "^NMake Makefiles")
    # ISPC treats the UTF-8 BOM in NMake response files as part of the first argument.
    set(CMAKE_ISPC_USE_RESPONSE_FILE_FOR_INCLUDES OFF)
endif()

if(NOT CMAKE_ISPC_COMPILER_ID STREQUAL "Intel" OR CMAKE_ISPC_COMPILER_VERSION VERSION_LESS 1.32)
    message(FATAL_ERROR
        "ISPC Texture Compressor requires ISPC 1.32 or newer. "
        "Set CMAKE_ISPC_COMPILER to the host compiler."
    )
endif()

add_library(ispc_texcomp)
add_library(ispc-texcomp ALIAS ispc_texcomp)
add_library(${PROJECT_NAME}::${PROJECT_NAME} ALIAS ispc_texcomp)

target_sources(ispc_texcomp
    PUBLIC
        FILE_SET HEADERS
        BASE_DIRS
            include
        FILES
            include/ispc_texcomp.h
)

set(ispc_texcomp_compiler_options
    "--arch=${ispc_texcomp_arch}"
    "--target-os=${ispc_texcomp_target_os}"
    # Round the multiply and add separately on every SIMD target.
    --opt=disable-fma
    --no-internal-export-functions
)

if(BUILD_SHARED_LIBS)
    target_compile_definitions(ispc_texcomp
        INTERFACE
            ISPC_TEXCOMP_SHARED
    )

    if(WIN32)
        # Export just the dispatch functions. --dllexport also exposes each ISA-specific implementation.
        set_property(
            DIRECTORY APPEND
            PROPERTY CMAKE_CONFIGURE_DEPENDS include/ispc_texcomp.h
        )
        file(STRINGS include/ispc_texcomp.h exports REGEX "^ISPC_TEXCOMP_API ")
        list(TRANSFORM exports REPLACE "^ISPC_TEXCOMP_API .* ([A-Za-z0-9_]+)\\(.*" "\\1")
        list(JOIN exports "\n" exports)

        set(export_file "${CMAKE_CURRENT_BINARY_DIR}/ispc_texcomp.def")
        file(CONFIGURE
            OUTPUT "${export_file}"
            CONTENT "EXPORTS\n@exports@\n"
            @ONLY
        )

        set(version_resource "${CMAKE_CURRENT_BINARY_DIR}/ispc_texcomp.rc")
        string(REPLACE "." ", " dll_version "${PROJECT_VERSION}.0")

        file(CONFIGURE
            OUTPUT "${version_resource}"
            CONTENT [[
                #include <winver.h>

                VS_VERSION_INFO VERSIONINFO
                    FILEVERSION @dll_version@
                    PRODUCTVERSION @dll_version@
                    FILEOS VOS_NT_WINDOWS32
                    FILETYPE VFT_DLL
                {
                    BLOCK "StringFileInfo"
                    {
                        BLOCK "040904b0"
                        {
                            VALUE "FileDescription", "ISPC Texture Compressor"
                            VALUE "FileVersion", "@PROJECT_VERSION@"
                            VALUE "ProductName", "ISPC Texture Compressor"
                            VALUE "ProductVersion", "@PROJECT_VERSION@"
                        }
                    }
                    BLOCK "VarFileInfo"
                    {
                        VALUE "Translation", 0x0409, 1200
                    }
                }
            ]]
            @ONLY
        )

        target_sources(ispc_texcomp
            PRIVATE
                "${version_resource}"
                "${export_file}"
        )

        set_property(
            TARGET ispc_texcomp
            PROPERTY POSITION_INDEPENDENT_CODE OFF
        )
    endif()

    if(MSVC)
        # A C object supplies the MSVC runtime selection directives missing from ISPC objects.
        set(runtime_source "${CMAKE_CURRENT_BINARY_DIR}/ispc_texcomp_runtime.c")
        file(GENERATE
            OUTPUT "${runtime_source}"
            CONTENT "#include \"ispc_texcomp.h\"\n"
        )
        target_sources(ispc_texcomp
            PRIVATE
                "${runtime_source}"
        )
    endif()
endif()

# Use the C linker for targets built entirely from ISPC objects.
set_target_properties(ispc_texcomp PROPERTIES
    EXPORT_NAME "${PROJECT_NAME}"
    LINKER_LANGUAGE C
    VERSION "${PROJECT_VERSION}"
    SOVERSION "${PROJECT_VERSION_MAJOR}"
)

if(UNIX AND NOT ispc_texcomp_target_os STREQUAL "web")
    set_property(
        TARGET ispc_texcomp
        PROPERTY POSITION_INDEPENDENT_CODE ON
    )
endif()

string(TOLOWER "${CMAKE_OSX_SYSROOT}" ispc_texcomp_apple_sdk)

if(CMAKE_SYSTEM_NAME STREQUAL "iOS" AND ispc_texcomp_apple_sdk MATCHES "iphonesimulator")
    list(LENGTH CMAKE_ISPC_INSTRUCTION_SETS ispc_texcomp_instruction_set_count)

    if(NOT ispc_texcomp_instruction_set_count EQUAL 1)
        message(FATAL_ERROR "Set a single ISPC target in CMAKE_ISPC_INSTRUCTION_SETS for iOS simulator builds.")
    endif()

    # Assemble locally so the object targets the iOS simulator. ISPC emits device objects directly.
    enable_language(ASM)

    set(input "${CMAKE_CURRENT_SOURCE_DIR}/src/kernel.ispc")
    set(output_dir "${CMAKE_CURRENT_BINARY_DIR}/ispc/$<CONFIG>")
    set(assembly "${output_dir}/kernel.s")

    add_custom_command(
        OUTPUT "${assembly}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${output_dir}"
        COMMAND "${CMAKE_ISPC_COMPILER}"
            ${ispc_texcomp_compiler_options}
            "--target=${CMAKE_ISPC_INSTRUCTION_SETS}"
            --darwin-version-min=
            --emit-asm
            --pic
            "$<IF:$<CONFIG:Debug>,-O0,-O2>"
            "$<$<CONFIG:Debug,RelWithDebInfo>:-g>"
            -o "${assembly}"
            "${input}"
        DEPENDS
            "${input}"
            "${CMAKE_ISPC_COMPILER}"
        COMMAND_EXPAND_LISTS
        VERBATIM
    )

    target_sources(ispc_texcomp
        PRIVATE
            "${assembly}"
    )
else()
    if(APPLE AND CMAKE_OSX_DEPLOYMENT_TARGET)
        list(APPEND ispc_texcomp_compiler_options "--darwin-version-min=${CMAKE_OSX_DEPLOYMENT_TARGET}")
    endif()

    target_sources(ispc_texcomp
        PRIVATE
            src/kernel.ispc
    )

    target_compile_options(ispc_texcomp
        PRIVATE
            "$<$<COMPILE_LANGUAGE:ISPC>:${ispc_texcomp_compiler_options}>"
    )
endif()

if(ispc_texcomp_target_os STREQUAL "web")
    target_link_options(ispc_texcomp
        INTERFACE
            -msimd128
    )
endif()

if(BUILD_TESTING)
    enable_language(CXX)
    enable_testing()
    add_subdirectory(tests)
endif()

include(CMakePackageConfigHelpers)

set(ispc_texcomp_package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}")

configure_package_config_file(
    "cmake/${PROJECT_NAME}-config.cmake.in"
    "${PROJECT_NAME}-config.cmake"
    INSTALL_DESTINATION "${ispc_texcomp_package_dir}"
)

write_basic_package_version_file(
    "${PROJECT_NAME}-config-version.cmake"
    COMPATIBILITY SameMajorVersion
)

install(
    TARGETS ispc_texcomp
    EXPORT ispc_texcomp_targets
    FILE_SET HEADERS
)
install(
    EXPORT ispc_texcomp_targets
    NAMESPACE ${PROJECT_NAME}::
    DESTINATION "${ispc_texcomp_package_dir}"
)
install(
    FILES
        "${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}-config.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}-config-version.cmake"
    DESTINATION "${ispc_texcomp_package_dir}"
)
install(
    FILES LICENSE.txt
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/${PROJECT_NAME}"
)
