# The runner exercises the stock plugin backend and the native teacher-forced network.
add_hip_tu(ip575_capture ip575/rollout.cc IP575_CAPTURE -x hip)
set(IP575_DUMP "${CMAKE_BINARY_DIR}/bin/crucible_nemochonk_rollout")
add_custom_command(OUTPUT "${IP575_DUMP}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${IP575_CAPTURE}" $<TARGET_OBJECTS:crucible_c_api> $<TARGET_OBJECTS:nemochonk_entry>
          -Wl,--start-group "$<TARGET_FILE:crucible_host>" "$<TARGET_FILE:crucible_constraint>"
          "$<TARGET_FILE:crucible_xgr_core>" -Wl,--end-group ${CRUCIBLE_LINK_RPATH} -pthread -ldl -o "${IP575_DUMP}"
  DEPENDS crucible_c_api nemochonk_entry crucible_host crucible_constraint crucible_xgr_core "${IP575_CAPTURE}"
          $<TARGET_OBJECTS:crucible_c_api> $<TARGET_OBJECTS:nemochonk_entry>
  COMMAND_EXPAND_LISTS VERBATIM)
add_custom_target(ip575_rollout DEPENDS "${IP575_DUMP}")
