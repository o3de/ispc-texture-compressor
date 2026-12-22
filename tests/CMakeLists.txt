option(ISPC_TEXCOMP_TEST_DECODERS "Check compressed blocks with Python's texture2ddecoder")

function(add_texcomp_test source)
    cmake_path(GET source STEM target)
    add_executable(${target} ${source})

    target_compile_features(${target}
        PRIVATE
            c_std_17
            cxx_std_11
    )

    target_link_libraries(${target}
        PRIVATE
            ispc_texcomp
    )
endfunction()

add_texcomp_test(test_api.c)
add_texcomp_test(test_astc.cpp)
add_texcomp_test(test_determinism.cpp)

if(CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
    target_link_options(test_astc
        PRIVATE
            -sENVIRONMENT=node
            -sNODERAWFS=1
    )
endif()

if(CMAKE_CROSSCOMPILING AND NOT CMAKE_CROSSCOMPILING_EMULATOR)
    return()
endif()

add_test(
    NAME ispc_texcomp.api
    COMMAND test_api
)
add_test(
    NAME ispc_texcomp.determinism
    COMMAND test_determinism
)
add_test(
    NAME ispc_texcomp.astc
    COMMAND "${CMAKE_COMMAND}"
        "-DTEST_EXECUTABLE=$<TARGET_FILE:test_astc>"
        "-DTEST_EMULATOR=$<TARGET_PROPERTY:test_astc,CROSSCOMPILING_EMULATOR>"
        "-DTEST_FIXTURE=${CMAKE_CURRENT_SOURCE_DIR}/astc.bmp"
        "-DTEST_OUTPUT=$<TARGET_FILE_DIR:test_astc>/astc-test.astc"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/check_astc.cmake"
)

if(ISPC_TEXCOMP_TEST_DECODERS)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_texcomp_test(encode_samples.c)

    add_test(
        NAME ispc_texcomp.decode
        COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/test_decode.py"
            ${CMAKE_CROSSCOMPILING_EMULATOR}
            "$<TARGET_FILE:encode_samples>"
    )
endif()

if(WIN32 AND BUILD_SHARED_LIBS)
    get_property(texcomp_tests DIRECTORY PROPERTY TESTS)

    set_tests_properties(${texcomp_tests} PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:ispc_texcomp>"
    )
endif()
