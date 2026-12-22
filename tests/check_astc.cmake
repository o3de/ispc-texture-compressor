execute_process(
    COMMAND ${TEST_EMULATOR} "${TEST_EXECUTABLE}"
        "${TEST_FIXTURE}"
        "${TEST_OUTPUT}"
    COMMAND_ERROR_IS_FATAL ANY
)

# The header keeps the 5x7 dimensions. Padding to 6x12 produces two 6x6 blocks.
string(CONCAT expected
    "13aba15c060601050000070000010000"
    "8206a1810593ffff797ab08f8f090a00"
    "93029d04e1e1018e01c0ff5981ffb302"
)

file(READ "${TEST_OUTPUT}" actual HEX)

if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "Unexpected ASTC output: ${actual}, expected ${expected}")
endif()
