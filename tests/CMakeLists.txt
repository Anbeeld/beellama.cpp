find_package(Threads REQUIRED)

llama_add_compile_flags()

find_package(Python3 COMPONENTS Interpreter QUIET)

if (Python3_Interpreter_FOUND)
    add_test(
        NAME test-save-load-state-result-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-save-load-state-result-static.py)
    set_property(TEST test-save-load-state-result-static PROPERTY LABELS main)

    add_test(
        NAME test-release-workflow-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-release-workflow-static.py)
    set_property(TEST test-release-workflow-static PROPERTY LABELS main)

    add_test(
        NAME test-release-ui-output
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-release-ui-output.py)
    set_property(TEST test-release-ui-output PROPERTY LABELS main)

    add_test(
        NAME test-ui-assets
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-ui-assets.py)
    set_property(TEST test-ui-assets PROPERTY LABELS main)

    add_test(
        NAME test-cache-build-deadline
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-cache-build-deadline.py)
    set_property(TEST test-cache-build-deadline PROPERTY LABELS main)

    add_test(
        NAME test-verify-windows-package
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-verify-windows-package.py)
    set_property(TEST test-verify-windows-package PROPERTY LABELS main)

    add_test(
        NAME test-backend-ops-seed-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-backend-ops-seed-static.py)
    set_property(TEST test-backend-ops-seed-static PROPERTY LABELS main)

    add_test(
        NAME test-metal-low-bit-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-metal-low-bit-static.py)
    set_property(TEST test-metal-low-bit-static PROPERTY LABELS main)

    add_test(
        NAME test-arm-cpu-feats-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-arm-cpu-feats-static.py)
    set_property(TEST test-arm-cpu-feats-static PROPERTY LABELS main)

    add_test(
        NAME test-cuda-graph-source-properties-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-cuda-graph-source-properties-static.py)
    set_property(TEST test-cuda-graph-source-properties-static PROPERTY LABELS cuda)

    add_test(
        NAME test-std-kv-tail-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-std-kv-tail-static.py)
    set_property(TEST test-std-kv-tail-static PROPERTY LABELS main)

    add_test(
        NAME test-removed-cache-types-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-removed-cache-types-static.py)
    set_property(TEST test-removed-cache-types-static PROPERTY LABELS main)

    add_test(
        NAME test-cache-type-redirects-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-cache-type-redirects-static.py)
    set_property(TEST test-cache-type-redirects-static PROPERTY LABELS main)

    add_test(
        NAME test-issue41-regressions-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-issue41-regressions-static.py)
    set_property(TEST test-issue41-regressions-static PROPERTY LABELS cuda)

    add_test(
        NAME test-cuda-mmq-low-bit-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-cuda-mmq-low-bit-static.py)
    set_property(TEST test-cuda-mmq-low-bit-static PROPERTY LABELS cuda)

    add_test(
        NAME test-hip-shuffle-compat-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-hip-shuffle-compat-static.py)
    set_property(TEST test-hip-shuffle-compat-static PROPERTY LABELS hip)

    add_test(
        NAME test-upstream-dflash-only-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-upstream-dflash-only-static.py)
    set_property(TEST test-upstream-dflash-only-static PROPERTY LABELS main)

    add_test(
        NAME test-server-loop-guard-checkpoint-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-server-loop-guard-checkpoint-static.py)
    set_property(TEST test-server-loop-guard-checkpoint-static PROPERTY LABELS main)

    add_test(
        NAME test-spec-cession-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-spec-cession-static.py)
    set_property(TEST test-spec-cession-static PROPERTY LABELS main)

    add_test(
        NAME test-upstream-merge-keepers-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-upstream-merge-keepers-static.py)
    set_property(TEST test-upstream-merge-keepers-static PROPERTY LABELS main)

    foreach(meta_static_test IN ITEMS
            meta-context-headroom
            meta-gqa-split
            meta-softmax-split
            meta-host-boundary
            dflash2-selector-placement
            windows-meta-stack)
        add_test(
            NAME test-${meta_static_test}-static
            WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-${meta_static_test}-static.py)
        set_property(TEST test-${meta_static_test}-static PROPERTY LABELS main)
    endforeach()

    add_test(
        NAME test-kvarn-eager-workspace-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-eager-workspace-static.py)
    set_property(TEST test-kvarn-eager-workspace-static PROPERTY LABELS cuda)

    add_test(
        NAME test-kvarn-d64-parallel-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-d64-parallel-static.py)
    set_property(TEST test-kvarn-d64-parallel-static PROPERTY LABELS cuda)

    add_test(
        NAME test-kvarn-rollback-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-rollback-static.py)
    set_property(TEST test-kvarn-rollback-static PROPERTY LABELS main)

    add_test(
        NAME test-kvarn-mtp-sharing-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-mtp-sharing-static.py)
    set_property(TEST test-kvarn-mtp-sharing-static PROPERTY LABELS main)

    add_test(
        NAME test-kvarn-fit-fail-closed-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-fit-fail-closed-static.py)
    set_property(TEST test-kvarn-fit-fail-closed-static PROPERTY LABELS main)

    add_test(
        NAME test-kvarn-port-safety-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-port-safety-static.py)
    set_property(TEST test-kvarn-port-safety-static PROPERTY LABELS cuda)

    add_test(
        NAME test-qwen4exp-qsa-kvarn-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-qwen4exp-qsa-kvarn-static.py)
    set_property(TEST test-qwen4exp-qsa-kvarn-static PROPERTY LABELS main)

    add_test(
        NAME test-kvarn-hip-tail-capability-static
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-hip-tail-capability-static.py)
    set_property(TEST test-kvarn-hip-tail-capability-static PROPERTY LABELS hip)

    add_test(
        NAME test-cuda-binary-equivalence
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-cuda-binary-equivalence.py)
    set_property(TEST test-cuda-binary-equivalence PROPERTY LABELS cuda)

    add_test(
        NAME test-kvarn-hip-runtime-validation
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-kvarn-hip-runtime-validation.py ${PROJECT_SOURCE_DIR})
    set_property(TEST test-kvarn-hip-runtime-validation PROPERTY LABELS main)
endif()

# Optional args:
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

llama_build_and_test(test-io-write-host.cpp LINK ggml)

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm    LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4         LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf --check-decode)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt             LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        LABEL behavior
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org-dev/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp  LABEL "main behavior"  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

# llama_context state tests: KV and recurrent state save, load, copy, rollback
set(LLAMA_CONTEXT_TEST_SRC
    test-llama-context.cpp
    llama-context/cases-kv.cpp
    llama-context/cases-rs.cpp
    llama-context/test-case.cpp
    llama-context/test-log.cpp
    llama-context/test-runner.cpp
    llama-context/test-util.cpp
)
llama_build(${LLAMA_CONTEXT_TEST_SRC})

# Keep the legacy suites for Bee API, result, tail, and recurrent regressions.
llama_build(test-save-load-state.cpp)
llama_build(test-kvarn-unified-swa.cpp)
llama_build(test-recurrent-state-rollback.cpp)

llama_build(test-llama-archs.cpp)
set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
file(MAKE_DIRECTORY "${MODEL_DIR}")

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    target_compile_definitions(test-llama-archs PRIVATE TEST_LLAMA_ARCHS_INTERNAL)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-kv-tail-input.cpp)
    target_include_directories(test-kv-tail-input PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-nextn-flags.cpp)
    target_include_directories(test-nextn-flags PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama  ARGS ${PROJECT_SOURCE_DIR}/tests/pre-tokenizer)
    llama_build_and_test(test-sampling.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-reasoning-budget.cpp  LABEL behavior)
    llama_build_and_test(test-grammar-parser.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-integration.cpp  LABEL behavior)
    llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-kv-cache.cpp LABEL behavior)
    target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-chat PRIVATE server-context)
    llama_build_and_test(test-server-component.cpp  LABEL behavior)
    target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-server-component PRIVATE server-context)
    llama_build_and_test(test-json-schema-to-grammar.cpp  LABEL behavior)

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp LINK llama)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2      LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox   LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

    llama_test(test-llama-archs NAME test-lilicorr-state ARGS --test-lilicorr-state)
    llama_test(
        test-llama-archs
        NAME test-mtp-ubatch-sync
        LABEL main
        ARGS --test-mtp-ubatch-sync
    )
    llama_test(
        test-llama-archs
        NAME test-mtp-request-reset
        LABEL main
        ARGS --test-mtp-request-reset
    )
    llama_test(
        test-llama-archs
        NAME test-mtp-kvarn-routing
        LABEL main
        ARGS --test-mtp-kvarn-routing
    )
    llama_test(
        test-llama-archs
        NAME test-kvarn-state-restore
        LABEL main
        ARGS --test-kvarn-state-restore
    )
    llama_test(
        test-llama-archs
        NAME test-hybrid-iswa-kvarn
        LABEL main
        ARGS --test-hybrid-iswa-kvarn -s 12345
    )
    llama_test(
        test-llama-archs
        NAME test-qsa-exact-tail
        LABEL main
        ARGS --test-qsa-exact-tail -s 12345
    )

    # Retain the full legacy recurrent architecture sweep alongside the consolidated suite.
    llama_test(
        test-recurrent-state-rollback
        LABEL main
        ARGS --models "${MODEL_DIR}"
    )
    set_tests_properties(test-recurrent-state-rollback PROPERTIES
        FIXTURES_REQUIRED generate-models
        ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
    )

    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-lfm2
        LABEL main
        ARGS -m "${MODEL_DIR}/lfm2-dense.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-lfm2 PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-nemotron-h
        LABEL main
        ARGS -m "${MODEL_DIR}/nemotron_h-dense.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-nemotron-h PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-dsv4
        LABEL main
        ARGS -m "${MODEL_DIR}/deepseek4-moe.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-dsv4 PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-kimi-k3
        LABEL main
        ARGS -m "${MODEL_DIR}/kimi-k3-moe.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-kimi-k3 PROPERTIES
        FIXTURES_REQUIRED generate-models
        ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
    )

    # Test state save/load functionality across all architectures, using the generated dummy models
    llama_test(
        test-save-load-state
        NAME test-save-load-state-archs
        LABEL main
        ARGS --models "${MODEL_DIR}"
    )
    set_tests_properties(test-save-load-state-archs PROPERTIES FIXTURES_REQUIRED generate-models)

endif()

if (GGML_CPU AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    llama_build(test-fp8.cpp)
    set(FP8_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8")
    file(MAKE_DIRECTORY "${FP8_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-models LABEL "main behavior backend"
        ARGS -a llama -s 1 -o "${FP8_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-models PROPERTIES FIXTURES_SETUP fp8-models)
    llama_test(test-fp8 NAME test-fp8-requantize LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}")
    set(FP8_KV_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8-kv")
    file(MAKE_DIRECTORY "${FP8_KV_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-kv-models LABEL "main behavior backend"
        ARGS -a "^(llama|gemma3)$" -s 1 -o "${FP8_KV_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-kv-models PROPERTIES FIXTURES_SETUP fp8-kv-models)
    llama_test(test-fp8 NAME test-fp8-kv LABEL "main behavior backend"
        ARGS --models "${FP8_KV_MODEL_DIR}" --kv)
    set_tests_properties(test-fp8-requantize PROPERTIES FIXTURES_REQUIRED fp8-models)
    set_tests_properties(test-fp8-kv PROPERTIES FIXTURES_REQUIRED fp8-kv-models)
endif()

llama_test(
    test-llama-archs
    NAME test-generate-models
    LABEL "main behavior backend"
    ARGS -o "${MODEL_DIR}"
)
set_tests_properties(test-generate-models PROPERTIES
    FIXTURES_SETUP generate-models
)

# Target model for test-speculative-rejection-sampling
set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-speculative-target
    LABEL main
    ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
)
set_tests_properties(
    test-generate-speculative-target
    PROPERTIES FIXTURES_SETUP speculative-model
)

# To avoid recreating the model use the fixture exclude any option:
# -FA "^speculative-model$"
llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

# Test context state handling across all architectures, using the generated dummy models
llama_test(
    test-llama-context
    LABEL "main behavior backend"
    ARGS --models "${MODEL_DIR}"
)
# abort on graph reallocations that the initial reserve should have covered
set_tests_properties(test-llama-context PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
)

llama_build(test-fusion.cpp)

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp  LABEL behavior)
llama_build_and_test(test-jinja.cpp  LABEL behavior)
llama_test(test-jinja  NAME test-jinja-py  ARGS -py  LABEL "python behavior")
llama_test_cmd(python3
    NAME test-conversion-fp8
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_fp8.py -v
)
llama_test_cmd(python3
    NAME test-kv-cache-scales
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_kv_cache_scales.py -v
)
llama_build_and_test(test-json-schema.cpp  LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp  LABEL behavior)
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-log.cpp  LABEL behavior)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DREPO=ggml-org-dev/stories15M
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${PROJECT_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

# the context state cases against a real model, the sweep above uses the generated dummy ones
llama_test(test-llama-context  NAME test-llama-context-model  LABEL "model behavior backend"  ARGS -m "${MODEL_DEST}")
set_tests_properties(test-llama-context-model PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-thread-safety.cpp  LABEL "main backend"  ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-arg-parser.cpp  LABEL behavior)
llama_build_and_test(test-quantize-target.cpp  LABEL "main behavior backend"  LINK llama)

llama_build_and_test(test-kv-history.cpp)
target_include_directories(test-kv-history PRIVATE ${PROJECT_SOURCE_DIR}/src)

llama_build_and_test(test-kv-cache-tail.cpp ../src/llama-kv-cache-tail.cpp)
target_include_directories(test-kv-cache-tail PRIVATE ${PROJECT_SOURCE_DIR}/src)
llama_build_and_test(test-kv-tail-request.cpp ../src/llama-kv-tail-request.cpp ../src/llama-kvarn.cpp)
target_include_directories(test-kv-tail-request PRIVATE ${PROJECT_SOURCE_DIR}/src)

llama_build_and_test(test-fit-kvarn-tail.cpp ../common/fit-kvarn-tail.cpp)
target_include_directories(test-fit-kvarn-tail PRIVATE ${PROJECT_SOURCE_DIR}/common)
add_executable(test-meta-graph-reuse test-meta-graph-reuse.cpp)
target_link_libraries(test-meta-graph-reuse PRIVATE ggml)
llama_test(test-meta-graph-reuse)
llama_test(test-meta-graph-reuse NAME test-meta-kvarn-graph-reuse ARGS kvarn)
llama_test(test-meta-graph-reuse NAME test-meta-adjacent-arena-limit ARGS arena-cap)
llama_test(test-meta-graph-reuse NAME test-meta-cuda-graph-reuse LABEL cuda ARGS cuda)
llama_test(test-meta-graph-reuse NAME test-meta-kvarn-cuda-graph-reuse LABEL cuda ARGS kvarn-cuda)
llama_build_and_test(test-kv-cache-placement.cpp ../src/llama-kv-cache-placement.cpp)
target_include_directories(test-kv-cache-placement PRIVATE ${PROJECT_SOURCE_DIR}/src)
llama_build_and_test(test-std-kv-tail-graph.cpp ../src/llama-kv-cache-tail.cpp)
target_include_directories(test-std-kv-tail-graph PRIVATE ${PROJECT_SOURCE_DIR}/src)

add_executable(test-kvarn test-kvarn.cpp ../src/llama-kvarn.cpp)
target_include_directories(test-kvarn PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_compile_features(test-kvarn PRIVATE cxx_std_17)
target_link_libraries(test-kvarn PRIVATE ggml)
if (LLAMA_TESTS_INSTALL)
    install(TARGETS test-kvarn RUNTIME)
endif()
add_test(NAME test-kvarn WORKING_DIRECTORY . COMMAND $<TARGET_FILE:test-kvarn>)
set_property(TEST test-kvarn PROPERTY LABELS main)

llama_build_and_test(test-adaptive-dm.cpp)
llama_build_and_test(test-perplexity-plumbing.cpp ARGS ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-kvarn-geometry-policy.cpp)
llama_build_and_test(test-vulkan-kvarn-policy.cpp)
llama_build_and_test(test-cuda-fattn-route-policy.cpp ARGS ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-cuda-fattn-vec-policy.cpp ARGS ${PROJECT_SOURCE_DIR})
if (TARGET ggml-cuda AND NOT BUILD_SHARED_LIBS)
    target_link_libraries(test-cuda-fattn-vec-policy PRIVATE ggml-cuda)
    target_compile_definitions(test-cuda-fattn-vec-policy PRIVATE TEST_CUDA_COMPILED_PAIRS)
    if (GGML_CUDA_FA_ALL_QUANTS)
        target_compile_definitions(test-cuda-fattn-vec-policy PRIVATE TEST_CUDA_ALL_PAIRS)
    endif()
endif()
llama_build_and_test(test-cuda-zero-dim-gemm.cpp ARGS ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda/mm.cu)
llama_build_and_test(test-cpu-out-prod.cpp)
llama_build_and_test(test-cpu-fattn-support.cpp)

# The tests subdirectory is configured before tools/server, so server-context
# is not a CMake target yet at this point.  Match test-chat above and gate on
# the build option instead; the target is resolved when the full project is
# generated.
if (LLAMA_BUILD_SERVER)
    llama_build_and_test(test-server-loop-guard.cpp)
    target_include_directories(test-server-loop-guard PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-loop-guard PRIVATE server-context)

    llama_build_and_test(test-server-loop-guard-response.cpp)
    target_include_directories(test-server-loop-guard-response PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-server-loop-guard-response PRIVATE server-context)

    llama_build_and_test(test-server-prompt-checkpoint.cpp)
    target_include_directories(test-server-prompt-checkpoint PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-server-prompt-checkpoint PRIVATE server-context cpp-httplib)

    # input-marking-aware prompt tokenization (prompt_parts) regression tests;
    # needs a vocab-only GGUF (the qwen2 vocab provides the control special
    # tokens the tests rely on) and the GPT-OSS chat template
    llama_build_and_test(
        test-prompt-parts.cpp
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ARGS
            ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf
            ${PROJECT_SOURCE_DIR}/models/templates/openai-gpt-oss-120b.jinja
    )
    target_include_directories(test-prompt-parts PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-prompt-parts PRIVATE server-context)
endif()
# Upstream model-resolution coverage serves repositories through cpp-httplib.
llama_build_and_test(test-model-resolution.cpp  LABEL behavior)
# the test serves its repos from an httplib server, and the library links it privately
target_link_libraries(test-model-resolution PRIVATE cpp-httplib)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp  LABEL "main behavior backend"  LINK ggml)
endif()
llama_build_and_test(test-kv-tail-copy-transaction.cpp)
target_include_directories(test-kv-tail-copy-transaction PRIVATE ${PROJECT_SOURCE_DIR}/src)
if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # calls the Metal backend's graph optimizer and fusion table directly
    llama_build_and_test(test-metal-graph-optimize.cpp  LABEL "main behavior backend"  LINK ggml ggml-metal)
    target_include_directories(test-metal-graph-optimize PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
endif()

set(LLAMA_TEST_NAME test-backend-ops)
llama_build(test-backend-ops/main.cpp
            test-backend-ops/common.cpp
            test-backend-ops/gemm.cpp
            test-backend-ops/conv.cpp
            test-backend-ops/attention.cpp
            test-backend-ops/recurrent.cpp
            test-backend-ops/fusion.cpp
            test-backend-ops/other.cpp
            test-backend-ops/example.cpp
            LINK llama-common Threads::Threads)
# every test case must be registered from the file of its group
llama_test(test-backend-ops NAME test-backend-ops-groups ARGS --check-groups)
unset(LLAMA_TEST_NAME)
llama_build(test-backend-allreduce.cpp LINK ggml)

# MoE cache internal ops and compute buffer borrowing
llama_build_and_test(test-moe-cache-ops.cpp)


if (GGML_CUDA)
    llama_build_and_test(test-dflash-compact-greedy.cpp LINK ggml)
    set_tests_properties(test-dflash-compact-greedy PROPERTIES SKIP_RETURN_CODE 77)
endif()
llama_build_and_test(test-sleep.cpp LINK ggml)
llama_build_and_test(test-backend-sched.cpp LINK ggml)

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")

# Test for state restore with fragmented KV cache
# Requires a model, uses same args pattern as test-thread-safety
# TODO: run on all dummy models
llama_build_and_test(test-state-restore-fragmented.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
set_tests_properties(test-state-restore-fragmented PROPERTIES FIXTURES_REQUIRED test-download-model)

# Bee regression test against the downloaded model; the upstream architecture
# matrix is registered above against the same executable.
llama_test(test-save-load-state LABEL "model" ARGS -m "${MODEL_DEST}")
set_tests_properties(test-save-load-state PROPERTIES FIXTURES_REQUIRED test-download-model)

# QuantFactory packages the Apache-2.0 SmolLM2 base model at a pinned revision.
# Its 64-element attention heads are compatible with standard q4_0 KV tails.
set(TAIL_MODEL_NAME "SmolLM2-135M.Q4_0.gguf")
set(TAIL_MODEL_DEST "${CMAKE_BINARY_DIR}/kv-tail-fixtures/${TAIL_MODEL_NAME}")
set(TAIL_MODEL_URL "https://huggingface.co/QuantFactory/SmolLM2-135M-GGUF/resolve/cccdc4886cdd3ff1c4caedb20148dcbf6b547904/SmolLM2-135M.Q4_0.gguf?download=true")
set(TAIL_MODEL_HASH "SHA256=6f96e054a48f8fcdb5814abc1203ca12c0f9cce2791ca9a5153caad8c3b5479b")
add_test(NAME test-download-tail-model COMMAND ${CMAKE_COMMAND}
    -DDEST=${TAIL_MODEL_DEST}
    -DNAME=${TAIL_MODEL_NAME}
    -DHASH=${TAIL_MODEL_HASH}
    -DURL=${TAIL_MODEL_URL}
    -P ${CMAKE_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-tail-model PROPERTIES FIXTURES_SETUP test-download-tail-model)
add_test(NAME test-save-load-state-tail COMMAND test-save-load-state
    -m "${TAIL_MODEL_DEST}"
    --kv-tail-tokens 128
    --cache-type-k q4_0
    --cache-type-v q4_0
)
set_tests_properties(test-save-load-state-tail PROPERTIES
    LABELS "model"
    FIXTURES_REQUIRED test-download-tail-model
)
if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
endif()

# libmtmd
llama_build_and_test(test-mtmd-c-api.c  LABEL behavior  LINK mtmd)

llama_build_and_test(test-mtmd-impl.cpp  LABEL behavior  LINK mtmd llama-common)

llama_build_and_test(test-mtmd-model.cpp  LABEL "behavior backend"  LINK mtmd)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data  LABEL "model behavior")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp  LABEL "model behavior"  LINK llama)
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Check the internal quantization ABI with the C compiler, not only C++/CUDA.
    add_executable(test-prism-quants test-prism-quants.c)
    target_include_directories(test-prism-quants PRIVATE ../ggml/src)
    target_link_libraries(test-prism-quants PRIVATE ggml)
    llama_test(test-prism-quants)

    # Needs non-public ggml-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)
    llama_build_and_test(test-backend-tensor.cpp LINK ggml)
endif()

llama_build(test-export-graph-ops.cpp)
if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()

add_executable(test-ggml-op-coverage test-ggml-op-coverage.cpp)
target_include_directories(test-ggml-op-coverage PRIVATE ${PROJECT_SOURCE_DIR}/ggml/include)
target_link_libraries(test-ggml-op-coverage PRIVATE ggml)
add_test(NAME test-ggml-op-coverage COMMAND $<TARGET_FILE:test-ggml-op-coverage>)
set_property(TEST test-ggml-op-coverage PROPERTY LABELS main)

if (LLAMA_BUILD_TOOLS)
    add_executable(test-perplexity-full test-perplexity-full.cpp)
    target_compile_features(test-perplexity-full PRIVATE cxx_std_17)
    target_link_libraries(test-perplexity-full PRIVATE llama-perplexity-impl)
    add_test(NAME test-perplexity-full COMMAND test-perplexity-full)
endif()

add_executable(test-qk-sinq-numeric test-qk-sinq-numeric.cpp)
target_include_directories(test-qk-sinq-numeric PRIVATE ../src)
target_compile_features(test-qk-sinq-numeric PRIVATE cxx_std_17)
target_link_libraries(test-qk-sinq-numeric PRIVATE llama-sinq-optimizer)
file(GLOB QK_SINQ_FIXTURES "${CMAKE_CURRENT_SOURCE_DIR}/sinq-reference/fixtures/*.pre.bin")
list(LENGTH QK_SINQ_FIXTURES QK_SINQ_FIXTURE_COUNT)
if (NOT QK_SINQ_FIXTURE_COUNT EQUAL 36)
    message(FATAL_ERROR "Expected all 36 locked Q_K SINQ normalization fixtures, found ${QK_SINQ_FIXTURE_COUNT}")
endif()
add_test(NAME test-qk-sinq-numeric COMMAND test-qk-sinq-numeric ${QK_SINQ_FIXTURES})

add_executable(test-sinq-activation test-sinq-activation.cpp)
target_compile_features(test-sinq-activation PRIVATE cxx_std_17)
target_link_libraries(test-sinq-activation PRIVATE llama-sinq-optimizer)
add_test(NAME test-sinq-activation COMMAND test-sinq-activation)

# Offline HF/native parity uses a tiny locally initialized Qwen3.5, never a downloaded model.
if (GGML_CPU)
    llama_build(test-sinq-activation-parity.cpp LINK llama ggml)
    if (Python3_Interpreter_FOUND)
        add_test(NAME test-sinq-activation-parity COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tests/test-sinq-activation-parity.py
            --runner $<TARGET_FILE:test-sinq-activation-parity>
            --output ${CMAKE_CURRENT_BINARY_DIR}/sinq-activation-parity
            --storage-smoke)
        set_tests_properties(test-sinq-activation-parity PROPERTIES
            SKIP_RETURN_CODE 77 LABELS "python behavior cpu"
            ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1;HF_HUB_OFFLINE=1;TRANSFORMERS_OFFLINE=1")
    endif()
endif()

add_executable(test-sinq-parameters test-sinq-parameters.cpp)
target_include_directories(test-sinq-parameters PRIVATE ../src ../vendor/nlohmann)
target_compile_features(test-sinq-parameters PRIVATE cxx_std_17)
target_link_libraries(test-sinq-parameters PRIVATE llama-sinq-optimizer)
add_test(NAME test-sinq-parameters COMMAND test-sinq-parameters)

add_executable(test-sinq-encoding test-sinq-encoding.cpp)
target_include_directories(test-sinq-encoding PRIVATE ../src)
target_compile_features(test-sinq-encoding PRIVATE cxx_std_17)
target_link_libraries(test-sinq-encoding PRIVATE llama-sinq-optimizer)
add_test(NAME test-sinq-encoding COMMAND test-sinq-encoding)

add_executable(test-qk-sinq-model test-qk-sinq-model.cpp)
target_compile_features(test-qk-sinq-model PRIVATE cxx_std_17)
target_include_directories(test-qk-sinq-model PRIVATE ../src ../vendor/nlohmann)
target_link_libraries(test-qk-sinq-model PRIVATE llama ggml llama-sinq-optimizer)
add_test(NAME test-qk-sinq-model COMMAND test-qk-sinq-model ${CMAKE_CURRENT_BINARY_DIR}/qk-sinq-model-fixtures)

# Uses the real model split callback, which is not exported by Windows DLLs.
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    add_executable(test-qk-sinq-tensor-split test-qk-sinq-tensor-split.cpp)
    target_include_directories(test-qk-sinq-tensor-split PRIVATE ../src ../ggml/src)
    target_compile_features(test-qk-sinq-tensor-split PRIVATE cxx_std_17)
    target_link_libraries(test-qk-sinq-tensor-split PRIVATE llama ggml)
    add_test(NAME test-qk-sinq-tensor-split COMMAND test-qk-sinq-tensor-split)
    if (GGML_CUDA)
        add_test(NAME test-qk-sinq-tensor-split-cuda COMMAND test-qk-sinq-tensor-split cuda)
        # Compare sharding math with an unsplit F32 oracle, without the optional
        # lossy BF16 communication round-trip used by default CUDA AllReduce.
        set_tests_properties(test-qk-sinq-tensor-split-cuda PROPERTIES SKIP_RETURN_CODE 77 LABELS cuda
            ENVIRONMENT "GGML_CUDA_AR_BF16_THRESHOLD=0")
    endif()
endif()

add_executable(test-qk-sinq-graph test-qk-sinq-graph.cpp)
target_include_directories(test-qk-sinq-graph PRIVATE ../src)
target_compile_features(test-qk-sinq-graph PRIVATE cxx_std_17)
target_link_libraries(test-qk-sinq-graph PRIVATE llama)
add_test(NAME test-qk-sinq-graph COMMAND test-qk-sinq-graph)
add_executable(test-qk-sinq-backend test-qk-sinq-backend.cpp)
target_include_directories(test-qk-sinq-backend PRIVATE ../src ../ggml/src)
target_compile_features(test-qk-sinq-backend PRIVATE cxx_std_17)
target_link_libraries(test-qk-sinq-backend PRIVATE llama-sinq-optimizer)
add_test(NAME test-qk-sinq-cpu COMMAND test-qk-sinq-backend CPU)
if (GGML_CUDA)
    add_test(NAME test-qk-sinq-cuda COMMAND test-qk-sinq-backend CUDA0)
    # CUDA0 is logical: inherit the caller's physical-device visibility mask.
endif()

function(add_qk_sinq_gpu_tests backend registry)
    add_test(NAME test-qk-sinq-${backend} COMMAND test-qk-sinq-backend ${registry})
    add_test(NAME test-qk-sinq-model-${backend} COMMAND test-qk-sinq-model --offload
        ${CMAKE_CURRENT_BINARY_DIR}/qk-sinq-model-${backend}-fixtures ${registry})
    set_tests_properties(test-qk-sinq-${backend} test-qk-sinq-model-${backend}
        PROPERTIES SKIP_RETURN_CODE 77 LABELS ${backend})
endfunction()
if (GGML_HIP)
    add_qk_sinq_gpu_tests(hip ROCm)
endif()
if (GGML_VULKAN)
    add_qk_sinq_gpu_tests(vulkan Vulkan)
endif()
if (GGML_METAL)
    add_qk_sinq_gpu_tests(metal MTL)
endif()

if (Python3_Interpreter_FOUND)
    add_test(NAME test-sinq-reference-identity COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/test-sinq-reference-identity.py)
    set_tests_properties(test-sinq-reference-identity PROPERTIES SKIP_RETURN_CODE 77
        LABELS "python behavior cpu" ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1;HF_HUB_OFFLINE=1;TRANSFORMERS_OFFLINE=1")
    if (LLAMA_BUILD_COMMON AND LLAMA_BUILD_TOOLS)
        set_tests_properties(test-qk-sinq-model PROPERTIES FIXTURES_SETUP sinq-synthetic-source)
        add_test(NAME test-sinq-direct-config-e2e COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tests/test-sinq-direct-config-e2e.py
            --source ${CMAKE_CURRENT_BINARY_DIR}/qk-sinq-model-fixtures/source.gguf
            --quantize $<TARGET_FILE:llama-quantize>)
        set_tests_properties(test-sinq-direct-config-e2e PROPERTIES FIXTURES_REQUIRED sinq-synthetic-source SKIP_RETURN_CODE 77)
    endif()
    add_test(NAME test-sinq-exporter COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test-sinq-exporter.py)
    set_tests_properties(test-sinq-exporter PROPERTIES WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    add_test(NAME test-qk-sinq-python-storage
        COMMAND ${Python3_EXECUTABLE} -m unittest discover -s ${PROJECT_SOURCE_DIR}/gguf-py/tests -p test_qk_sinq.py)
    set_tests_properties(test-qk-sinq-python-storage PROPERTIES WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
endif()

add_executable(test-sinq-awq-methods test-sinq-awq-methods.cpp)
target_include_directories(test-sinq-awq-methods PRIVATE ../src)
target_compile_features(test-sinq-awq-methods PRIVATE cxx_std_17)
target_link_libraries(test-sinq-awq-methods PRIVATE llama-sinq-optimizer)
add_test(NAME test-sinq-awq-methods COMMAND test-sinq-awq-methods)
add_executable(test-sinq-candidates test-sinq-candidates.cpp)
target_include_directories(test-sinq-candidates PRIVATE ../src)
target_compile_features(test-sinq-candidates PRIVATE cxx_std_17)
target_link_libraries(test-sinq-candidates PRIVATE llama-sinq-optimizer)
add_test(NAME test-sinq-candidates COMMAND test-sinq-candidates)
add_executable(test-sinq-threading test-sinq-threading.cpp)
target_include_directories(test-sinq-threading PRIVATE ../src)
target_compile_features(test-sinq-threading PRIVATE cxx_std_17)
target_include_directories(test-sinq-threading PRIVATE ../vendor/nlohmann)
target_link_libraries(test-sinq-threading PRIVATE llama-sinq-optimizer)
add_test(NAME test-sinq-threading COMMAND test-sinq-threading)
# Standalone measurement tool: performance is evidence, not a timing-based CTest gate.
add_executable(bench-sinq bench-sinq.cpp)
target_include_directories(bench-sinq PRIVATE ../src ../vendor/nlohmann ../ggml/src)
target_compile_features(bench-sinq PRIVATE cxx_std_17)
target_link_libraries(bench-sinq PRIVATE llama-sinq-optimizer)
add_executable(test-sinq-bridge-config test-sinq-bridge-config.cpp ../src/sinq/sinq-bridge-config.cpp)
target_include_directories(test-sinq-bridge-config PRIVATE ../src ../vendor/nlohmann)
target_compile_features(test-sinq-bridge-config PRIVATE cxx_std_17)
target_link_libraries(test-sinq-bridge-config PRIVATE llama-sinq-optimizer)
add_test(NAME test-sinq-bridge-config COMMAND test-sinq-bridge-config)
if (Python3_Interpreter_FOUND)
    foreach(optimizer_test blockwise fisher optimizer-config optimizer-contract optimizer-selection candidate-cache assembly groupwise-kl kl-execution kl-provenance stock-baseline optimizer-integrity score-context observation implementation corpora generation-resume threading backend-scoring reference-loader execution-policy final-stock-control trusted-reference prepared-assembly prepared-kl groupwise-progress summary-inventory generation-input-session)
        add_test(NAME test-sinq-optimizer-${optimizer_test} COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tests/test-sinq-${optimizer_test}.py)
        set_tests_properties(test-sinq-optimizer-${optimizer_test} PROPERTIES
            SKIP_RETURN_CODE 77
            WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
            ENVIRONMENT "OMP_NUM_THREADS=32;MKL_NUM_THREADS=32;HF_HUB_OFFLINE=1;TRANSFORMERS_OFFLINE=1")
    endforeach()
endif()

if (Python3_Interpreter_FOUND AND LLAMA_BUILD_TOOLS AND LLAMA_BUILD_SINQ_OPTIMIZER)
    set_tests_properties(test-sinq-optimizer-assembly test-sinq-optimizer-groupwise-kl test-sinq-optimizer-stock-baseline test-sinq-optimizer-generation-resume test-sinq-optimizer-generation-input-session PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=32;MKL_NUM_THREADS=32;HF_HUB_OFFLINE=1;TRANSFORMERS_OFFLINE=1;SINQ_NATIVE_BIN=$<TARGET_FILE_DIR:llama-quantize>")
endif()
