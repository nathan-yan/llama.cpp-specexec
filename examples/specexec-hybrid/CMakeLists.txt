set(TARGET llama-specexec-hybrid)
add_executable(${TARGET} specexec-hybrid.cpp)
install(TARGETS ${TARGET} RUNTIME)
# builds its own graphs over llama_model's tensors, so it reads the internal headers
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(${TARGET} PRIVATE llama ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

set(TARGET llama-residual)
add_executable(${TARGET} residual.cpp)
install(TARGETS ${TARGET} RUNTIME)
target_link_libraries(${TARGET} PRIVATE llama-common ggml ${CMAKE_THREAD_LIBS_INIT})
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR}/common)
target_compile_features(${TARGET} PRIVATE cxx_std_17)
