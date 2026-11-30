cmake_minimum_required(VERSION 3.20)
project(engine CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra)

# Built on the machine that runs it, so target its CPU (AVX2/FMA/F16C on Zen 3, AVX-512 on Zen 4+).
option(ENGINE_NATIVE "compile with -march=native" ON)
if(ENGINE_NATIVE AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  add_compile_options(-march=native)
endif()

find_package(Threads REQUIRED)
add_library(core STATIC src/gguf.cpp src/tokenizer.cpp src/cpu.cpp src/model.cpp)
target_include_directories(core PUBLIC src)
target_link_libraries(core PUBLIC Threads::Threads)

# Vulkan backend: built when the Vulkan loader/headers and glslc are found
find_package(Vulkan)
find_program(GLSLC glslc)
if(Vulkan_FOUND AND GLSLC)
  set(SPV_DIR ${CMAKE_BINARY_DIR}/spv)
  file(MAKE_DIRECTORY ${SPV_DIR})
  set(SPV_HEADERS)
  # name|source|defines
  foreach(spec
      "matvec_f32|matvec|-DTYPE_F32" "matvec_f16|matvec|-DTYPE_F16" "matvec_q8_0|matvec|-DTYPE_Q8_0"
      "matvec_q4_0|matvec|-DTYPE_Q4_0" "matvec_q4_k|matvec|-DTYPE_Q4_K" "matvec_q6_k|matvec|-DTYPE_Q6_K"
      "rmsnorm|rmsnorm|" "rope|rope|" "attention|attention|" "silu_mul|silu_mul|")
    string(REPLACE "|" ";" parts "${spec}")
    list(GET parts 0 name)
    list(GET parts 1 src)
    list(GET parts 2 defs)
    set(out ${SPV_DIR}/${name}.h)
    add_custom_command(OUTPUT ${out}
      COMMAND ${GLSLC} -O --target-env=vulkan1.1 ${defs} -mfmt=c -o ${out} ${CMAKE_SOURCE_DIR}/shaders/${src}.comp
      DEPENDS ${CMAKE_SOURCE_DIR}/shaders/${src}.comp
      COMMENT "glslc ${name}")
    list(APPEND SPV_HEADERS ${out})
  endforeach()
  target_sources(core PRIVATE src/vk.cpp ${SPV_HEADERS})
  # VkFoo x{VK_STRUCTURE_TYPE_FOO} is the idiomatic way to zero the rest of a Vulkan struct
  set_source_files_properties(src/vk.cpp PROPERTIES COMPILE_OPTIONS -Wno-missing-field-initializers)
  target_include_directories(core PRIVATE ${SPV_DIR})
  target_link_libraries(core PUBLIC Vulkan::Vulkan)
  target_compile_definitions(core PUBLIC ENGINE_VULKAN)
  message(STATUS "Vulkan backend: ON (${GLSLC})")
else()
  message(STATUS "Vulkan backend: OFF (need Vulkan headers/loader and glslc)")
endif()

add_executable(engine src/main.cpp)
target_link_libraries(engine core)
add_executable(check tests/check.cpp)
target_link_libraries(check core)
