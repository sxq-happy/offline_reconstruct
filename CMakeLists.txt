cmake_minimum_required(VERSION 3.24)
project(OfflineReconstruct LANGUAGES CXX)

if(POLICY CMP0144)
    cmake_policy(SET CMP0144 NEW)
endif()
if(POLICY CMP0167)
    # PCL 1.13 still uses CMake's FindBoost module.
    cmake_policy(SET CMP0167 OLD)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/utf-8 /W4 /EHsc /permissive- /bigobj)
endif()

# This is the same dependency bundle used by D:\desk_file\point\cpp_app.
set(CPP_DEPS_ROOT "D:/desk_file/point/tools/cpp_env/Library" CACHE PATH "C++ dependency root")
list(APPEND CMAKE_PREFIX_PATH "${CPP_DEPS_ROOT}")
set(PCL_DIR "${CPP_DEPS_ROOT}/cmake" CACHE PATH "PCLConfig.cmake directory")

# Ceres is kept as a private, CPU-only dependency for the production pose
# graph.  The source archive and the generated install tree live below
# _deps/, so the executable is reproducible on machines which do not have
# Ceres/GTSAM/SuiteSparse installed globally.  If the private package is not
# available we still build the Eigen fallback (useful for development).
option(USE_CERES "Use the bundled CPU-only Ceres pose-graph backend" ON)
set(CERES_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/_deps/ceres-install" CACHE PATH
    "Private Ceres installation prefix")
if(USE_CERES)
    find_package(Ceres CONFIG QUIET
        PATHS "${CERES_ROOT}/lib/cmake/Ceres"
        NO_DEFAULT_PATH)
    if(Ceres_FOUND)
        message(STATUS "Using private Ceres pose-graph backend: ${CERES_ROOT}")
    else()
        message(WARNING "Private Ceres was not found at ${CERES_ROOT}; using the Eigen pose-graph fallback")
    endif()
endif()

find_package(Qt5 5.15 REQUIRED COMPONENTS Core Gui)
find_package(PCL 1.13 REQUIRED COMPONENTS common filters kdtree registration features)
find_path(SQLITE3_INCLUDE_DIR sqlite3.h PATHS "${CPP_DEPS_ROOT}/include" REQUIRED)
find_library(SQLITE3_LIBRARY NAMES sqlite3 PATHS "${CPP_DEPS_ROOT}/lib" REQUIRED)

add_executable(offline_reconstruct_cpp
    src/offline_reconstruct.cpp
    src/fast_lio_offline.cpp
    src/multi_scan_refinement.cpp
    src/spatial_bundle.cpp
    src/rgb_refinement.cpp
    src/rgb_geometry.cpp
    src/surface_fusion.cpp
    src/segment_color.cpp
    # Upstream BTC descriptor, compiled through the local no-ROS compatibility
    # include path below.  The upstream checkout remains under
    # _deps/btc_descriptor for attribution and auditability; only minimal
    # standalone-build include/diagnostic fixes are applied there.
    _deps/btc_descriptor/src/btc.cpp)
target_include_directories(offline_reconstruct_cpp PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/_deps/btc_standalone/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/_deps/btc_descriptor"
    "${CMAKE_CURRENT_SOURCE_DIR}/_deps/btc_descriptor/include"
    ${PCL_INCLUDE_DIRS} ${SQLITE3_INCLUDE_DIR})
target_compile_definitions(offline_reconstruct_cpp PRIVATE ${PCL_DEFINITIONS})
target_link_directories(offline_reconstruct_cpp PRIVATE ${PCL_LIBRARY_DIRS})
target_link_libraries(offline_reconstruct_cpp PRIVATE Qt5::Core Qt5::Gui ${PCL_LIBRARIES} ${SQLITE3_LIBRARY})
if(Ceres_FOUND)
    target_compile_definitions(offline_reconstruct_cpp PRIVATE OFFLINE_HAVE_CERES=1)
    target_link_libraries(offline_reconstruct_cpp PRIVATE Ceres::ceres)
endif()

# Qt loads JPEG through a platform plugin.  Copy qjpeg beside the executable
# so running the binary does not depend on a global Qt installation.
set(QT_IMAGEFORMATS "${CPP_DEPS_ROOT}/plugins/imageformats")
add_custom_command(TARGET offline_reconstruct_cpp POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:offline_reconstruct_cpp>/imageformats"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${QT_IMAGEFORMATS}/qjpeg.dll"
            "$<TARGET_FILE_DIR:offline_reconstruct_cpp>/imageformats/qjpeg.dll")

add_custom_command(TARGET offline_reconstruct_cpp POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_CURRENT_SOURCE_DIR}/calibration/current"
            "$<TARGET_FILE_DIR:offline_reconstruct_cpp>/calibration/current")

# Focused checks use production functions, including non-zero IMU lever arms.
add_executable(rgb_projection_test EXCLUDE_FROM_ALL
    tests/rgb_projection_test.cpp src/fast_lio_offline.cpp src/multi_scan_refinement.cpp src/spatial_bundle.cpp src/rgb_refinement.cpp src/rgb_geometry.cpp src/surface_fusion.cpp src/segment_color.cpp
    _deps/btc_descriptor/src/btc.cpp)
foreach(prop INCLUDE_DIRECTORIES COMPILE_DEFINITIONS LINK_DIRECTORIES LINK_LIBRARIES)
    get_target_property(value offline_reconstruct_cpp ${prop})
    if(value)
        set_target_properties(rgb_projection_test PROPERTIES ${prop} "${value}")
    endif()
endforeach()

add_executable(spatial_bundle_test EXCLUDE_FROM_ALL tests/spatial_bundle_test.cpp src/spatial_bundle.cpp)
foreach(prop INCLUDE_DIRECTORIES COMPILE_DEFINITIONS LINK_DIRECTORIES LINK_LIBRARIES)
    get_target_property(value offline_reconstruct_cpp ${prop})
    if(value)
        set_target_properties(spatial_bundle_test PROPERTIES ${prop} "${value}")
    endif()
endforeach()

add_executable(lidar_audit EXCLUDE_FROM_ALL scripts/lidar_audit.cpp
    src/fast_lio_offline.cpp src/multi_scan_refinement.cpp src/spatial_bundle.cpp src/rgb_refinement.cpp
    src/rgb_geometry.cpp src/surface_fusion.cpp src/segment_color.cpp _deps/btc_descriptor/src/btc.cpp)
foreach(prop INCLUDE_DIRECTORIES COMPILE_DEFINITIONS LINK_DIRECTORIES LINK_LIBRARIES)
    get_target_property(value offline_reconstruct_cpp ${prop})
    if(value)
        set_target_properties(lidar_audit PROPERTIES ${prop} "${value}")
    endif()
endforeach()

add_executable(rgb_refinement_test EXCLUDE_FROM_ALL tests/rgb_refinement_test.cpp src/rgb_refinement.cpp src/rgb_geometry.cpp)
foreach(prop INCLUDE_DIRECTORIES COMPILE_DEFINITIONS LINK_DIRECTORIES LINK_LIBRARIES)
    get_target_property(value offline_reconstruct_cpp ${prop})
    if(value)
        set_target_properties(rgb_refinement_test PROPERTIES ${prop} "${value}")
    endif()
endforeach()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/_rgb_geometry_20261114/audit.cpp")
    add_executable(rgb_geometry_audit EXCLUDE_FROM_ALL _rgb_geometry_20261114/audit.cpp src/rgb_refinement.cpp src/rgb_geometry.cpp)
    foreach(prop INCLUDE_DIRECTORIES COMPILE_DEFINITIONS LINK_DIRECTORIES LINK_LIBRARIES)
        get_target_property(value offline_reconstruct_cpp ${prop})
        if(value)
            set_target_properties(rgb_geometry_audit PROPERTIES ${prop} "${value}")
        endif()
    endforeach()
endif()

add_executable(multi_scan_test EXCLUDE_FROM_ALL tests/multi_scan_test.cpp src/multi_scan_refinement.cpp)
foreach(prop INCLUDE_DIRECTORIES COMPILE_DEFINITIONS LINK_DIRECTORIES LINK_LIBRARIES)
    get_target_property(value offline_reconstruct_cpp ${prop})
    if(value)
        set_target_properties(multi_scan_test PROPERTIES ${prop} "${value}")
    endif()
endforeach()

# Read-only replay of the saved unfiltered first-250-scan audit.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/_trajectory_refine_20261114/replay_joint.cpp")
    add_executable(replay_joint EXCLUDE_FROM_ALL _trajectory_refine_20261114/replay_joint.cpp src/multi_scan_refinement.cpp)
    target_include_directories(replay_joint PRIVATE "${EIGEN_INCLUDE_DIR}")
endif()

add_executable(geometry_quality_test EXCLUDE_FROM_ALL tests/geometry_quality_test.cpp src/surface_fusion.cpp)
foreach(prop INCLUDE_DIRECTORIES COMPILE_DEFINITIONS LINK_DIRECTORIES LINK_LIBRARIES)
    get_target_property(value offline_reconstruct_cpp ${prop})
    if(value)
        set_target_properties(geometry_quality_test PROPERTIES ${prop} "${value}")
    endif()
endforeach()

add_executable(surface_tile_test EXCLUDE_FROM_ALL tests/surface_tile_test.cpp src/surface_fusion.cpp)
foreach(prop INCLUDE_DIRECTORIES COMPILE_DEFINITIONS LINK_DIRECTORIES LINK_LIBRARIES)
    get_target_property(value offline_reconstruct_cpp ${prop})
    if(value)
        set_target_properties(surface_tile_test PROPERTIES ${prop} "${value}")
    endif()
endforeach()

add_executable(segment_color_test EXCLUDE_FROM_ALL tests/segment_color_test.cpp src/segment_color.cpp)
foreach(prop INCLUDE_DIRECTORIES COMPILE_DEFINITIONS LINK_DIRECTORIES LINK_LIBRARIES)
    get_target_property(value offline_reconstruct_cpp ${prop})
    if(value)
        set_target_properties(segment_color_test PROPERTIES ${prop} "${value}")
    endif()
endforeach()

# Recolour an existing export through the same production colour model.
# Registration and RGB fusion do not need to run again for display changes.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/_edge_region_color_20261113/recolor.cpp")
    add_executable(lidar_recolor EXCLUDE_FROM_ALL _edge_region_color_20261113/recolor.cpp src/segment_color.cpp)
    foreach(prop INCLUDE_DIRECTORIES COMPILE_DEFINITIONS LINK_DIRECTORIES LINK_LIBRARIES)
        get_target_property(value offline_reconstruct_cpp ${prop})
        if(value)
            set_target_properties(lidar_recolor PROPERTIES ${prop} "${value}")
        endif()
    endforeach()
endif()

add_executable(bundle_replay EXCLUDE_FROM_ALL scripts/bundle_replay.cpp src/spatial_bundle.cpp)
foreach(prop INCLUDE_DIRECTORIES COMPILE_DEFINITIONS LINK_DIRECTORIES LINK_LIBRARIES)
    get_target_property(value offline_reconstruct_cpp ${prop})
    if(value)
        set_target_properties(bundle_replay PROPERTIES ${prop} "${value}")
    endif()
endforeach()

# Lightweight replay isolates the production front end from RGB/PCL I/O.
add_executable(frontend_fixture EXCLUDE_FROM_ALL scripts/frontend_fixture.cpp src/fast_lio_offline.cpp)
target_include_directories(frontend_fixture PRIVATE "${CPP_DEPS_ROOT}/include/eigen3")

# Isolated upstream BALM replay. Never linked into the production mapper.
add_executable(balm_replay EXCLUDE_FROM_ALL scripts/balm_replay.cpp)
target_include_directories(balm_replay PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/_deps/BALM-official/include" ${PCL_INCLUDE_DIRS})
target_compile_definitions(balm_replay PRIVATE ${PCL_DEFINITIONS})
target_link_directories(balm_replay PRIVATE ${PCL_LIBRARY_DIRS})
target_link_libraries(balm_replay PRIVATE ${PCL_COMMON_LIBRARIES})

add_executable(surface_reconstruct EXCLUDE_FROM_ALL scripts/surface_reconstruct.cpp src/surface_fusion.cpp)
foreach(prop INCLUDE_DIRECTORIES COMPILE_DEFINITIONS LINK_DIRECTORIES LINK_LIBRARIES)
    get_target_property(value offline_reconstruct_cpp ${prop})
    if(value)
        set_target_properties(surface_reconstruct PROPERTIES ${prop} "${value}")
    endif()
endforeach()

add_executable(intensity_recolor EXCLUDE_FROM_ALL scripts/intensity_recolor.cpp)
add_executable(intensity_display_test EXCLUDE_FROM_ALL tests/intensity_display_test.cpp)

add_executable(surface_reconstruction_test EXCLUDE_FROM_ALL tests/surface_reconstruction_test.cpp src/surface_fusion.cpp)
foreach(prop INCLUDE_DIRECTORIES COMPILE_DEFINITIONS LINK_DIRECTORIES LINK_LIBRARIES)
    get_target_property(value offline_reconstruct_cpp ${prop})
    if(value)
        set_target_properties(surface_reconstruction_test PROPERTIES ${prop} "${value}")
    endif()
endforeach()
