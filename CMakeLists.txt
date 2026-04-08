cmake_minimum_required(VERSION 3.20)
project(ckks_gbdt_repro LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(CKKS_GBDT_ENABLE_HEAAN "Enable the vendored HEAAN backend" ON)
option(CKKS_GBDT_ENABLE_SEAL "Enable the Microsoft SEAL backend" ON)

if(NOT CKKS_GBDT_ENABLE_HEAAN AND NOT CKKS_GBDT_ENABLE_SEAL)
  message(FATAL_ERROR "At least one backend must be enabled")
endif()

if(CKKS_GBDT_ENABLE_HEAAN)
  find_path(NTL_INCLUDE_DIR NAMES NTL/ZZ.h PATHS /opt/homebrew/include /usr/local/include)
  find_library(NTL_LIBRARY NAMES ntl PATHS /opt/homebrew/lib /usr/local/lib)
  find_library(GMP_LIBRARY NAMES gmp PATHS /opt/homebrew/lib /usr/local/lib)

  if(NOT NTL_INCLUDE_DIR OR NOT NTL_LIBRARY OR NOT GMP_LIBRARY)
    message(FATAL_ERROR "HEAAN backend requires NTL and GMP. Reconfigure with -DCKKS_GBDT_ENABLE_HEAAN=OFF to build without it.")
  endif()

  file(GLOB HEAAN_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/HEAAN/HEAAN/src/*.cpp"
  )

  add_library(heaan STATIC ${HEAAN_SOURCES})
  target_include_directories(heaan PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/HEAAN/HEAAN/src"
    "${NTL_INCLUDE_DIR}"
  )
  target_link_libraries(heaan PUBLIC "${NTL_LIBRARY}" "${GMP_LIBRARY}")
endif()

add_executable(xiao2019_repro
  "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/model.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/inference.cpp"
)

target_include_directories(xiao2019_repro PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")

if(CKKS_GBDT_ENABLE_HEAAN)
  target_compile_definitions(xiao2019_repro PRIVATE CKKS_GBDT_ENABLE_HEAAN=1)
  target_include_directories(xiao2019_repro PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/HEAAN/HEAAN/src"
    "${NTL_INCLUDE_DIR}"
  )
  target_link_libraries(xiao2019_repro PRIVATE heaan "${NTL_LIBRARY}" "${GMP_LIBRARY}")
endif()

if(CKKS_GBDT_ENABLE_SEAL)
  find_package(SEAL 4.1 REQUIRED)
  target_compile_definitions(xiao2019_repro PRIVATE CKKS_GBDT_ENABLE_SEAL=1)
  target_link_libraries(xiao2019_repro PRIVATE SEAL::seal)
endif()
