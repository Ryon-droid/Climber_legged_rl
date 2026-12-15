cmake_minimum_required(VERSION 3.16)
project(climber_deploy LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(CLIMBER_USE_CUBEAI "Compile STM32 CubeAI backend into climber_deploy" OFF)
option(CLIMBER_BUILD_TESTS "Build host unit & MuJoCo parity tests with mock CubeAI" ON)

set(CLIMBER_DEPLOY_SOURCES
    src/climber_math_core.cpp
    src/climber_hooks.cpp
    src/climber_controller.cpp
)
if(CLIMBER_USE_CUBEAI)
    list(APPEND CLIMBER_DEPLOY_SOURCES src/climber_rl_policy_cubeai.cpp)
endif()

add_library(climber_deploy STATIC ${CLIMBER_DEPLOY_SOURCES})

target_include_directories(climber_deploy PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(climber_deploy PRIVATE
    -Wall -Wextra -Werror -pedantic -fno-exceptions -fno-rtti
)

if(CLIMBER_USE_CUBEAI)
    target_compile_definitions(climber_deploy PUBLIC CLIMBER_USE_CUBEAI=1)
endif()

if(CLIMBER_BUILD_TESTS)
    enable_testing()
    set(TEST_CUBEAI_SOURCES tests/test_climber_deploy.cpp)
    if(NOT CLIMBER_USE_CUBEAI)
        list(APPEND TEST_CUBEAI_SOURCES src/climber_rl_policy_cubeai.cpp)
    endif()

    add_executable(test_climber_deploy_single ${TEST_CUBEAI_SOURCES})
    target_link_libraries(test_climber_deploy_single PRIVATE climber_deploy)
    target_include_directories(test_climber_deploy_single PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/mock_cubeai
    )
    target_compile_options(test_climber_deploy_single PRIVATE
        -Wall -Wextra -Werror -pedantic -fno-exceptions -fno-rtti
    )
    target_compile_definitions(test_climber_deploy_single PRIVATE
        CLIMBER_USE_CUBEAI=1
        CLIMBER_CUBEAI_ENABLE_STABLE=1
    )
    add_test(NAME deploy_single COMMAND test_climber_deploy_single)
endif()
