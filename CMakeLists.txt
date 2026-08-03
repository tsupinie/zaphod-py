cmake_minimum_required(VERSION 3.15...3.26)

project(zaphodpy LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if (NOT SKBUILD)
  message(WARNING "\
  This CMake file is meant to be executed using 'scikit-build'. Running
  it directly will almost certainly not produce the desired result. If
  you are a user trying to install this package, please use the command
  below, which will install all necessary build dependencies, compile
  the package in an isolated environment, and then install it.
  =====================================================================
   $ pip install .
  =====================================================================
  If you are a software developer, and this is your own package, then
  it is usually much more efficient to install the build dependencies
  in your environment once and use the following command that avoids
  a costly creation of a new virtual environment at every compilation:
  =====================================================================
   $ pip install nanobind scikit-build-core[pyproject]
   $ pip install --no-build-isolation -ve .
  =====================================================================
  You may optionally add -Ceditable.rebuild=true to auto-rebuild when
  the package is imported. Otherwise, you need to re-run the above
  after editing C++ files.")
endif()

# Try to import all Python components potentially needed by nanobind
find_package(Python 3.8
  REQUIRED COMPONENTS Interpreter Development.Module
  OPTIONAL_COMPONENTS Development.SABIModule)

# Import nanobind through CMake's find_package mechanism
find_package(nanobind CONFIG REQUIRED)

find_package(g2c)
get_target_property(G2C_INCLUDE g2c::g2c INTERFACE_INCLUDE_DIRECTORIES)

add_subdirectory(external/zaphod)
include_directories(external/zaphod/include)

# We are now ready to compile the actual extension module
nanobind_add_module(_zaphod STABLE_ABI NB_STATIC src/_zaphod.cpp)

target_include_directories(_zaphod PRIVATE ${G2C_INCLUDE})
target_link_libraries(_zaphod PRIVATE zaphod)

# Install directive for scikit-build-core
install(TARGETS _zaphod LIBRARY DESTINATION zaphod)

nanobind_add_stub(
  _zaphod_stub
  MODULE _zaphod
  OUTPUT _zaphod.pyi
  PYTHON_PATH $<TARGET_FILE_DIR:zaphod>
  DEPENDS _zaphod
  MARKER_FILE py.typed
)

install(FILES ${CMAKE_BINARY_DIR}/py.typed ${CMAKE_BINARY_DIR}/_zaphod.pyi DESTINATION zaphod)