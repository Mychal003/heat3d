cmake_minimum_required(VERSION 3.20)
project(heat3d LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Domyślnie budujemy w trybie Release (z optymalizacjami) – pomiary w Debug nie mają sensu.
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Wszystkie pliki wykonywalne lądują w build/bin (w VS: build/bin/Release).
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# ---------------------------------------------------------------------------
# Kod wspólny dla wszystkich wersji
# ---------------------------------------------------------------------------
add_library(heat_common STATIC
    src/common/params.cpp
    src/common/problem.cpp
    src/common/driver.cpp
)
target_include_directories(heat_common PUBLIC src/common)

if(MSVC)
    # /O2 jest domyślne w Release. Ostrzeżenia na sensownym poziomie.
    target_compile_options(heat_common PUBLIC /W3)
else()
    target_compile_options(heat_common PUBLIC -Wall -Wextra)
endif()

# ---------------------------------------------------------------------------
# Wersje programu
# ---------------------------------------------------------------------------

# v0 – sekwencyjna
add_executable(heat_v0 src/v0_seq/v0_seq.cpp)
target_link_libraries(heat_v0 PRIVATE heat_common)
