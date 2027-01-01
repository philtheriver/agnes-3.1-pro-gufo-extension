# Agnes 3.1 Pro model extension. This repository owns the model-specific
# identity, probe, provider registration and tests. The shared qwen4exp
# geometry (56-layer Agnes profile), IQ4_NL routed-expert load path and a
# public qwen4exp runner surface belong in a gufo core change; until that lands
# the provider registers only metadata and reports an explicit error when
# asked to create a runner.

gufo_extension_target(
  NAME gufo_agnes_3_1_pro
  SOURCES
    src/extension.cpp
    src/probe.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_core
)

if(TARGET gufo_agnes_3_1_pro)
  target_include_directories(gufo_agnes_3_1_pro PUBLIC
    "${CMAKE_CURRENT_LIST_DIR}/src"
  )
endif()
gufo_extension_export(TARGET gufo_agnes_3_1_pro NAME agnes_3_1_pro)

# Enabled only on HIP builds (see extension.json). The runner factory stays
# fail-closed until the core API and kernels are available.
gufo_extension_target(
  NAME gufo_agnes_3_1_pro_hip
  SOURCES
    src/provider.cpp
  LINK_LIBRARIES
    gufo_agnes_3_1_pro
    gufo_ext_runtime
)
if(TARGET gufo_agnes_3_1_pro_hip)
  target_include_directories(gufo_agnes_3_1_pro_hip PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
  )
endif()
gufo_extension_export(TARGET gufo_agnes_3_1_pro_hip NAME agnes_3_1_pro_hip)

gufo_extension_target(
  NAME agnes_3_1_pro_probe_test
  SOURCES tests/probe_test.cpp
  LINK_LIBRARIES gufo_agnes_3_1_pro
)
if(TARGET agnes_3_1_pro_probe_test)
  add_test(NAME agnes_3_1_pro.probe COMMAND agnes_3_1_pro_probe_test)
  set_tests_properties(agnes_3_1_pro.probe PROPERTIES
    LABELS "cpu;agnes-3-1-pro")
endif()

# Source extensions own installation of their additional data and notices.
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/gufo/extensions/agnes_3_1_pro)
