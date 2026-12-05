# Built inside a llama.cpp checkout: see build.sh
set(TARGET furoshiki-route-dump)
add_executable(${TARGET} route-dump.cpp)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
install(TARGETS ${TARGET} RUNTIME)
