# SPDX-FileCopyrightText: Copyright (c) Ingo Wald
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)

option(DPRT_OMP "Use OpenMP" OFF)

set(CMAKE_BUILD_TYPE_INIT "Release")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)

project(dpBench LANGUAGES C CXX)

if (NOT DPRT_OMP)
  set(CMAKE_CUDA_ARCHITECTURES native)
  enable_language(CUDA)
endif()

add_subdirectory(submodules/miniDP)
find_package(dprt REQUIRED)


add_executable(dpBench
  apps/bench.cu
)
target_link_libraries(dpBench
  PUBLIC
  dprt::dprt
  miniSceneDP
)

option(DPB_FORCE_BUG "Force Bug" OFF)
add_executable(dpMakePrimaryRays
  apps/makePrimaryRays.cu
  )
  target_link_libraries(dpMakePrimaryRays
  PUBLIC
  dprt::dprt
  miniSceneDP
)
target_include_directories(dpMakePrimaryRays PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
if (DPB_FORCE_BUG)
  target_compile_definitions(dpMakePrimaryRays PUBLIC -DFORCE_BUG=1)
endif()    

# completes a sector model (e.g. half tokamak) by adding rotated copies
add_executable(dpmAddRotatedCopy
  apps/addRotatedCopy.cpp
  )
target_link_libraries(dpmAddRotatedCopy
  PUBLIC
  miniSceneDP
)

# upgrades .dpmini files to the current format, and sets/dumps the
# meshes' userGeomData
add_executable(dpmUserGeomData
  apps/userGeomData.cpp
  )
target_link_libraries(dpmUserGeomData
  PUBLIC
  miniSceneDP
)
