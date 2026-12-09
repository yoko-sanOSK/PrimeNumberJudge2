cmake_minimum_required(VERSION 3.20)
project(prime_research
  VERSION 0.1.0
  DESCRIPTION "Hybrid primality-testing pipeline with decomposed nibble encoding and cross-layer state"
  LANGUAGES CXX)

# ---------------------------------------------------------------------------
# 言語規格：C++20、コンパイラ拡張は使わない（-std=c++20。-std=gnu++20 にはしない）
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# 単一構成のジェネレータ（Ninja / Makefile）で指定が無ければ Release
get_property(_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT _multi_config AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (Release / Debug)" FORCE)
endif()

# ---------------------------------------------------------------------------
# ビルド構成ごとのフラグ
#   Release : -O3 -march=native -DNDEBUG
#   Debug   : -O0 -g -fsanitize=address,undefined（リンク時にも付ける）
# -march=native を受け付けないコンパイラ（古い Apple Clang の arm64 など）では -mcpu=native を使う。
# ---------------------------------------------------------------------------
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  message(FATAL_ERROR "GCC or Clang is required (found ${CMAKE_CXX_COMPILER_ID})")
endif()

include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-march=native" PR_HAS_MARCH_NATIVE)
if(PR_HAS_MARCH_NATIVE)
  set(PR_NATIVE_FLAG "-march=native")
else()
  check_cxx_compiler_flag("-mcpu=native" PR_HAS_MCPU_NATIVE)
  if(PR_HAS_MCPU_NATIVE)
    set(PR_NATIVE_FLAG "-mcpu=native")
    message(WARNING "-march=native is not supported by this compiler; using -mcpu=native instead")
  else()
    set(PR_NATIVE_FLAG "")
    message(WARNING "neither -march=native nor -mcpu=native is supported; building without CPU tuning")
  endif()
endif()

# 既定値（Release: "-O3 -DNDEBUG"、Debug: "-g"）を置き換える
set(CMAKE_CXX_FLAGS_RELEASE "-O3 ${PR_NATIVE_FLAG} -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g -fsanitize=address,undefined")
foreach(_kind EXE SHARED MODULE)
  set(CMAKE_${_kind}_LINKER_FLAGS_DEBUG "-fsanitize=address,undefined")
endforeach()

# ---------------------------------------------------------------------------
# GMP / gmpxx の検出
#   1. pkg-config（gmp.pc / gmpxx.pc。Linux の libgmp-dev、Homebrew の gmp が提供）
#   2. 見つからなければ find_path / find_library（Homebrew の /opt/homebrew・/usr/local、Linux の /usr）
#   どちらの場合も GMP::gmp と GMP::gmpxx の 2 つのターゲットを作る（GMP::gmpxx は GMP::gmp に依存）。
# ---------------------------------------------------------------------------
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(PC_GMP QUIET IMPORTED_TARGET GLOBAL gmp)
  pkg_check_modules(PC_GMPXX QUIET IMPORTED_TARGET GLOBAL gmpxx)
endif()

if(PC_GMP_FOUND AND PC_GMPXX_FOUND)
  add_library(GMP::gmp ALIAS PkgConfig::PC_GMP)
  add_library(GMP::gmpxx INTERFACE IMPORTED GLOBAL)
  target_link_libraries(GMP::gmpxx INTERFACE PkgConfig::PC_GMPXX GMP::gmp)
  set(PR_GMP_VERSION "${PC_GMP_VERSION}")
  set(PR_GMP_SOURCE "pkg-config")
else()
  set(_gmp_hints)
  if(DEFINED ENV{HOMEBREW_PREFIX})
    list(APPEND _gmp_hints "$ENV{HOMEBREW_PREFIX}" "$ENV{HOMEBREW_PREFIX}/opt/gmp")
  endif()
  list(APPEND _gmp_hints /opt/homebrew /opt/homebrew/opt/gmp /usr/local /usr/local/opt/gmp /usr)

  # Linux では gmp.h が /usr/include/<multiarch>/ にあるが、find_path は CMAKE_LIBRARY_ARCHITECTURE で探す
  find_path(GMP_INCLUDE_DIR NAMES gmp.h HINTS ${_gmp_hints} PATH_SUFFIXES include)
  find_path(GMPXX_INCLUDE_DIR NAMES gmpxx.h HINTS ${_gmp_hints} PATH_SUFFIXES include)
  find_library(GMP_LIBRARY NAMES gmp libgmp HINTS ${_gmp_hints} PATH_SUFFIXES lib lib64)
  find_library(GMPXX_LIBRARY NAMES gmpxx libgmpxx HINTS ${_gmp_hints} PATH_SUFFIXES lib lib64)

  if(NOT GMP_INCLUDE_DIR OR NOT GMPXX_INCLUDE_DIR OR NOT GMP_LIBRARY OR NOT GMPXX_LIBRARY)
    message(FATAL_ERROR
      "GMP (gmp + gmpxx) not found.\n"
      "  Debian/Ubuntu : sudo apt install libgmp-dev\n"
      "  macOS Homebrew: brew install gmp\n"
      "  or pass -DGMP_INCLUDE_DIR=... -DGMPXX_INCLUDE_DIR=... -DGMP_LIBRARY=... -DGMPXX_LIBRARY=...\n"
      "  found: GMP_INCLUDE_DIR=${GMP_INCLUDE_DIR} GMPXX_INCLUDE_DIR=${GMPXX_INCLUDE_DIR} "
      "GMP_LIBRARY=${GMP_LIBRARY} GMPXX_LIBRARY=${GMPXX_LIBRARY}")
  endif()

  add_library(GMP::gmp UNKNOWN IMPORTED GLOBAL)
  set_target_properties(GMP::gmp PROPERTIES
    IMPORTED_LOCATION "${GMP_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${GMP_INCLUDE_DIR}")
  add_library(GMP::gmpxx UNKNOWN IMPORTED GLOBAL)
  set_target_properties(GMP::gmpxx PROPERTIES
    IMPORTED_LOCATION "${GMPXX_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${GMPXX_INCLUDE_DIR}"
    INTERFACE_LINK_LIBRARIES GMP::gmp)

  # gmp.h のマクロから版数を読む
  file(STRINGS "${GMP_INCLUDE_DIR}/gmp.h" _gmp_ver REGEX "^#define __GNU_MP_VERSION(_MINOR|_PATCHLEVEL)? +[0-9]+")
  string(REGEX REPLACE ".*__GNU_MP_VERSION +([0-9]+).*" "\\1" _maj "${_gmp_ver}")
  string(REGEX REPLACE ".*__GNU_MP_VERSION_MINOR +([0-9]+).*" "\\1" _min "${_gmp_ver}")
  string(REGEX REPLACE ".*__GNU_MP_VERSION_PATCHLEVEL +([0-9]+).*" "\\1" _pat "${_gmp_ver}")
  set(PR_GMP_VERSION "${_maj}.${_min}.${_pat}")
  set(PR_GMP_SOURCE "find_library (${GMP_LIBRARY})")
endif()

# ---------------------------------------------------------------------------
# ターゲット
#   prime_research::common : include/ の共通ヘッダ（ヘッダのみ）
#   prime_research::gmp    : 上に GMP / gmpxx を加えたもの
# ---------------------------------------------------------------------------
add_library(prime_research_common INTERFACE)
add_library(prime_research::common ALIAS prime_research_common)
target_include_directories(prime_research_common INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(prime_research_common INTERFACE cxx_std_20)
target_compile_options(prime_research_common INTERFACE -Wall -Wextra -Wpedantic)
# 実験結果に記録するためのビルド情報（構成ごとに実際のフラグを埋め込む）
target_compile_definitions(prime_research_common INTERFACE
  PR_BUILD_TYPE="$<CONFIG>"
  PR_BUILD_FLAGS="$<$<CONFIG:Release>:${CMAKE_CXX_FLAGS_RELEASE}>$<$<CONFIG:Debug>:${CMAKE_CXX_FLAGS_DEBUG}>"
  PR_COMPILER_ID="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
  PR_GMP_VERSION="${PR_GMP_VERSION}")

add_library(prime_research_gmp INTERFACE)
add_library(prime_research::gmp ALIAS prime_research_gmp)
# verify_khashin は std::thread を使う
find_package(Threads REQUIRED)
target_link_libraries(prime_research_gmp INTERFACE prime_research::common GMP::gmpxx GMP::gmp Threads::Threads)

# 後のフェーズで src/*.cpp（ベンチマーク）と tests/*.cpp（テスト）を置けば、自動で実行ファイルになる
enable_testing()
file(GLOB PR_BENCH_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
file(GLOB PR_TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp")
foreach(_src IN LISTS PR_BENCH_SOURCES PR_TEST_SOURCES)
  get_filename_component(_name "${_src}" NAME_WE)
  add_executable(${_name} "${_src}")
  target_link_libraries(${_name} PRIVATE prime_research::gmp)
endforeach()
foreach(_src IN LISTS PR_TEST_SOURCES)
  get_filename_component(_name "${_src}" NAME_WE)
  add_test(NAME ${_name} COMMAND ${_name} --quick)
endforeach()

# ---------------------------------------------------------------------------
message(STATUS "prime_research: build type = ${CMAKE_BUILD_TYPE}")
message(STATUS "prime_research: release flags = ${CMAKE_CXX_FLAGS_RELEASE}")
message(STATUS "prime_research: debug flags   = ${CMAKE_CXX_FLAGS_DEBUG}")
message(STATUS "prime_research: GMP ${PR_GMP_VERSION} via ${PR_GMP_SOURCE}")
