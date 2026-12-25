find_package(Python 3.13 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND ${Python_EXECUTABLE} -m nanobind --cmake_dir OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(nanobind CONFIG REQUIRED)

file(GLOB TURBOLBM_PY_EXT_SRC CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/_ext/*.cpp)

nanobind_add_module(_turbolbm NB_STATIC ${TURBOLBM_PY_EXT_SRC})
target_link_libraries(_turbolbm PRIVATE turbolbm_sim)
target_compile_definitions(_turbolbm PRIVATE TURBOLBM_VERSION_STRING="${PROJECT_VERSION}")
if(MSVC AND CMAKE_MSVC_RUNTIME_LIBRARY STREQUAL "MultiThreaded")
  # Use the same C runtime (ucrtbase.dll) as Python. With a copy of its own, the module does not see a Ctrl+C that Python handles.
  target_link_options(_turbolbm PRIVATE /NODEFAULTLIB:libucrt.lib /DEFAULTLIB:ucrt.lib)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # Keep the linked OpenCL loader and HDF5 private, so that they don't mix with the copies of other Python packages (pyopencl, h5py).
  target_link_options(_turbolbm PRIVATE -Wl,--exclude-libs,ALL)
endif()

if(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  foreach(tgt _turbolbm nanobind-static)
    if(TARGET ${tgt})
      target_compile_options(${tgt} PRIVATE -Qunused-arguments)
    endif()
  endforeach()
endif()

set(TURBOLBM_PY_PKG_DIR ${CMAKE_BINARY_DIR}/python/turbolbm)
set_target_properties(_turbolbm PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${TURBOLBM_PY_PKG_DIR}
  RUNTIME_OUTPUT_DIRECTORY ${TURBOLBM_PY_PKG_DIR})
foreach(cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
  set_target_properties(_turbolbm PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY_${cfg} ${TURBOLBM_PY_PKG_DIR}
    RUNTIME_OUTPUT_DIRECTORY_${cfg} ${TURBOLBM_PY_PKG_DIR})
endforeach()

file(GLOB TURBOLBM_PY_PKG_SRC CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/turbolbm/*.py ${CMAKE_CURRENT_SOURCE_DIR}/turbolbm/py.typed)
if(TURBOLBM_PY_PKG_SRC)
  add_custom_target(_turbolbm_pkg
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${TURBOLBM_PY_PKG_SRC} ${TURBOLBM_PY_PKG_DIR}
    COMMENT "Copying the Python files of the package")
  add_dependencies(_turbolbm _turbolbm_pkg)
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/openlbx_compat/__init__.py)
  add_custom_target(_turbolbm_compat
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/python/openlbx
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_CURRENT_SOURCE_DIR}/openlbx_compat/__init__.py ${CMAKE_BINARY_DIR}/python/openlbx/__init__.py
    COMMENT "Copying the private openlbx alias package")
  add_dependencies(_turbolbm _turbolbm_compat)
endif()

set(TURBOLBM_PY_DLL_DIRS "")
if(WIN32)
  set(TURBOLBM_PY_DLL_DIRS "r\"$<JOIN:$<TARGET_RUNTIME_DLL_DIRS:_turbolbm>,\"$<COMMA> r\">\"")
endif()
file(GENERATE OUTPUT ${TURBOLBM_PY_PKG_DIR}/_paths.py CONTENT
"modules_dir = r\"${CMAKE_SOURCE_DIR}/modules\"
# Directories of the DLLs the module needs (HDF5, zlib, OpenCL, ...; the vcpkg bin folder of the configured tree), for os.add_dll_directory.
dll_dirs = [${TURBOLBM_PY_DLL_DIRS}]
")

if(WIN32 AND NOT VCPKG_TARGET_TRIPLET MATCHES "static")
  add_custom_command(TARGET _turbolbm POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_RUNTIME_DLLS:_turbolbm> $<TARGET_FILE_DIR:_turbolbm>
    COMMAND_EXPAND_LISTS)
endif()
