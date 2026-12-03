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
    src/common/reference.cpp
    src/common/driver.cpp
)
target_include_directories(heat_common PUBLIC src/common)

if(MSVC)
    # /O2 jest domyślne w Release. Ostrzeżenia na sensownym poziomie.
    target_compile_options(heat_common PUBLIC $<$<COMPILE_LANGUAGE:CXX>:/W3>)
    # MSVC uznaje m.in. getenv za "niebezpieczne" – w naszym kodzie to fałszywy alarm.
    target_compile_definitions(heat_common PUBLIC _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(heat_common PUBLIC $<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>)
endif()

# ---------------------------------------------------------------------------
# Wersje programu
# ---------------------------------------------------------------------------

# v0 – sekwencyjna
add_executable(heat_v0 src/v0_seq/v0_seq.cpp)
target_link_libraries(heat_v0 PRIVATE heat_common)

# v1 – CPU, OpenMP
find_package(OpenMP REQUIRED)
add_executable(heat_v1 src/v1_omp/v1_omp.cpp)
target_link_libraries(heat_v1 PRIVATE heat_common OpenMP::OpenMP_CXX)

# v1b – CPU, OpenMP + lokalne kopie parametrów pętli (naprawa kodu generowanego przez MSVC)
add_executable(heat_v1b src/v1b_omp_locals/v1b_omp_locals.cpp)
target_link_libraries(heat_v1b PRIVATE heat_common OpenMP::OpenMP_CXX)

# v2a – CPU, OpenMP + wektoryzacja. Dwa warianty tego samego kodu:
#   heat_v2a      – domyślne instrukcje wektorowe kompilatora (MSVC: SSE2, 4 floaty naraz)
#   heat_v2a_avx2 – instrukcje AVX2 (8 floatów naraz); oba nasze procesory je obsługują
add_executable(heat_v2a src/v2a_simd/v2a_simd.cpp)
target_link_libraries(heat_v2a PRIVATE heat_common OpenMP::OpenMP_CXX)

add_executable(heat_v2a_avx2 src/v2a_simd/v2a_simd.cpp)
target_link_libraries(heat_v2a_avx2 PRIVATE heat_common OpenMP::OpenMP_CXX)
target_compile_definitions(heat_v2a_avx2 PRIVATE HEAT_AVX2)
if(MSVC)
    target_compile_options(heat_v2a_avx2 PRIVATE /arch:AVX2)
else()
    target_compile_options(heat_v2a_avx2 PRIVATE -mavx2)
endif()

# v2b – v2a (AVX2) + blokowanie pod cache w osi y (parametr --block)
add_executable(heat_v2b src/v2b_blocking/v2b_blocking.cpp)
target_link_libraries(heat_v2b PRIVATE heat_common OpenMP::OpenMP_CXX)
if(MSVC)
    target_compile_options(heat_v2b PRIVATE /arch:AVX2)
else()
    target_compile_options(heat_v2b PRIVATE -mavx2)
endif()

# ---------------------------------------------------------------------------
# Wersje GPU (v3+) – budowane tylko wtedy, gdy na komputerze jest CUDA (nvcc).
# Bez CUDA projekt buduje się normalnie, wersje GPU są po prostu pomijane.
# ---------------------------------------------------------------------------
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    # Architektury kart: 75 = Turing (T4 w Google Colab), 86 = Ampere (RTX 30xx).
    # Można nadpisać: -DCMAKE_CUDA_ARCHITECTURES=...
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 75 86)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    message(STATUS "CUDA znaleziona (${CMAKE_CUDA_COMPILER}) – buduje wersje GPU")

    # v3 – GPU, wersja podstawowa (każdy wątek liczy jeden punkt)
    add_executable(heat_v3 src/v3_gpu_naive/v3_gpu_naive.cu)
    target_include_directories(heat_v3 PRIVATE src/common_gpu src/v3_gpu_naive)
    target_link_libraries(heat_v3 PRIVATE heat_common)

    # v4 – GPU, blokowanie 2.5D (kafelek 2D przesuwany wzdłuż z; parametr --zchunk)
    add_executable(heat_v4 src/v4_gpu_25d/v4_gpu_25d.cu)
    target_include_directories(heat_v4 PRIVATE src/common_gpu src/v4_gpu_25d)
    target_link_libraries(heat_v4 PRIVATE heat_common)

    # v5 – hybryda CPU + GPU: kernel v4 na części warstw z, kod v2b na reszcie, wymiana warstw po każdym kroku.
    #      Część CPU w osobnym pliku .cpp – kompilowana jako C++ z OpenMP i AVX2.
    add_executable(heat_v5 src/v5_hybrid/v5_hybrid.cu src/v5_hybrid/cpu_slab_v5.cpp)
    target_include_directories(heat_v5 PRIVATE src/common_gpu src/v4_gpu_25d src/v5_hybrid)
    target_link_libraries(heat_v5 PRIVATE heat_common OpenMP::OpenMP_CXX)
    if(MSVC)
        target_compile_options(heat_v5 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
    else()
        target_compile_options(heat_v5 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-mavx2>)
    endif()

    # v6 – hybryda z wymianą w tle: protokół src/v6_overlap/overlap_v6.hpp (3 strumienie CUDA, zdarzenia),
    #      kod CPU z v5 (cpu_slab_v5.cpp) + liczenie pojedynczej warstwy (cpu_layer_v6.cpp).
    add_executable(heat_v6 src/v6_overlap/v6_overlap.cu src/v5_hybrid/cpu_slab_v5.cpp src/v6_overlap/cpu_layer_v6.cpp)
    target_include_directories(heat_v6 PRIVATE src/common_gpu src/v4_gpu_25d src/v5_hybrid src/v6_overlap)
    target_link_libraries(heat_v6 PRIVATE heat_common OpenMP::OpenMP_CXX)
    if(MSVC)
        target_compile_options(heat_v6 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
    else()
        target_compile_options(heat_v6 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-mavx2>)
    endif()

    # v7 – hybryda z automatycznym doborem podziału: segmenty protokołu v6 + przenoszenie warstw (balance_v7.hpp).
    add_executable(heat_v7 src/v7_balance/v7_balance.cu src/v5_hybrid/cpu_slab_v5.cpp src/v6_overlap/cpu_layer_v6.cpp)
    target_include_directories(heat_v7 PRIVATE src/common_gpu src/v4_gpu_25d src/v5_hybrid src/v6_overlap src/v7_balance)
    target_link_libraries(heat_v7 PRIVATE heat_common OpenMP::OpenMP_CXX)
    if(MSVC)
        target_compile_options(heat_v7 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
    else()
        target_compile_options(heat_v7 PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-mavx2>)
    endif()

    # Benchmark przepustowości pamięci karty (STREAM dla GPU) – „sufit” dla wersji GPU
    add_executable(bench_stream_gpu src/bench/stream_gpu.cu)
    target_include_directories(bench_stream_gpu PRIVATE src/common_gpu)
    if(MSVC)
        target_compile_definitions(bench_stream_gpu PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()

    # Eksperyment z notatki v3: bez łączenia mnożenia i dodawania w FMA wynik GPU jest identyczny
    # bit w bit z v0. Tylko do testu poprawności – domyślnie WYŁĄCZONE (FMA jest dokładniejsze).
    #   cmake -S . -B build_nofma -G "Visual Studio 17 2022" -A x64 -DHEAT_CUDA_NO_FMA=ON
    option(HEAT_CUDA_NO_FMA "Wersje GPU bez instrukcji FMA (--fmad=false)" OFF)
    if(HEAT_CUDA_NO_FMA)
        foreach(t heat_v3 heat_v4 heat_v5 heat_v6 heat_v7)
            target_compile_options(${t} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
        endforeach()
        message(STATUS "Wersje GPU budowane z --fmad=false (bez FMA)")
    endif()
else()
    message(STATUS "Brak CUDA – wersje GPU (v3+) pominiete")
endif()

# ---------------------------------------------------------------------------
# Testy (bez karty graficznej – budują się zawsze)
# ---------------------------------------------------------------------------

# Test protokołu v6 (wymiana w tle): ten sam kod sterujący co heat_v6, z emulatorem strumieni CUDA.
add_executable(test_v6_protocol tests/test_v6_protocol.cpp src/v5_hybrid/cpu_slab_v5.cpp src/v6_overlap/cpu_layer_v6.cpp)
target_include_directories(test_v6_protocol PRIVATE src/common src/v5_hybrid src/v6_overlap tests)
target_link_libraries(test_v6_protocol PRIVATE OpenMP::OpenMP_CXX)
set_target_properties(test_v6_protocol PROPERTIES CXX_STANDARD 20)
find_package(Threads REQUIRED)
target_link_libraries(test_v6_protocol PRIVATE Threads::Threads)

# Test v7: mechanizm doboru podziału (przenoszenie warstw, losowa polityka) + zbieżność polityki.
add_executable(test_v7_balance tests/test_v7_balance.cpp src/v5_hybrid/cpu_slab_v5.cpp src/v6_overlap/cpu_layer_v6.cpp)
target_include_directories(test_v7_balance PRIVATE src/common src/v5_hybrid src/v6_overlap src/v7_balance tests)
target_link_libraries(test_v7_balance PRIVATE OpenMP::OpenMP_CXX Threads::Threads)
set_target_properties(test_v7_balance PROPERTIES CXX_STANDARD 20)

# ---------------------------------------------------------------------------
# Narzędzia pomocnicze
# ---------------------------------------------------------------------------

# Benchmark przepustowości pamięci (STREAM) – „sufit” dla wersji CPU
add_executable(bench_stream src/bench/stream.cpp)
target_include_directories(bench_stream PRIVATE src/common)
target_link_libraries(bench_stream PRIVATE OpenMP::OpenMP_CXX)
if(MSVC)
    target_compile_definitions(bench_stream PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

# Raport wektoryzacji (tylko MSVC): pokazuje, które pętle kompilator zamienił na instrukcje
# wektorowe (SIMD), a które nie i dlaczego. Włączenie:
#   cmake -S . -B build_vec -DHEAT_VEC_REPORT=ON
#   cmake --build build_vec --config Release --target heat_v0 heat_v1 heat_v1b heat_v2a heat_v2a_avx2 heat_v2b
option(HEAT_VEC_REPORT "Raport wektoryzacji kompilatora MSVC" OFF)
if(MSVC AND HEAT_VEC_REPORT)
    target_compile_options(heat_v0 PRIVATE /Qvec-report:2)
    target_compile_options(heat_v1 PRIVATE /Qvec-report:2)
    target_compile_options(heat_v1b PRIVATE /Qvec-report:2)
    target_compile_options(heat_v2a PRIVATE /Qvec-report:2)
    target_compile_options(heat_v2a_avx2 PRIVATE /Qvec-report:2)
    target_compile_options(heat_v2b PRIVATE /Qvec-report:2)
endif()
