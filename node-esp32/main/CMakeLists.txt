# 2027-01-02 (issue #697): the C files of an application's folders, if the build names some (DYNE_APP_DIR, dyne_app.h)
set(app_srcs)
set(app_dirs)
foreach(dir IN LISTS DYNE_APP_DIR)
    get_filename_component(dir "${dir}" ABSOLUTE BASE_DIR "${CMAKE_SOURCE_DIR}")
    file(GLOB found "${dir}/*.c")
    if(NOT found)
        message(FATAL_ERROR "DYNE_APP_DIR: no C files in ${dir}")
    endif()
    list(APPEND app_srcs ${found})
    list(APPEND app_dirs "${dir}")
endforeach()

idf_component_register(
    SRCS "main.c" "dyne_mqtt.c" "sensors.c" "rssi.c" "dyne_wire2.c" "node_v2.c"
         "dyne_timesync_core.c" "dyne_timesync.c" "dyne_actor_slot.c" "dyne_ops.c"
         "dyne_sense_core.c" "dyne_range.c" "dyne_imu.c" "dyne_shape_msg.c" "dyne_energy.c" "dyne_energy_core.c"
         "dyne_node_id_core.c" "dyne_node_id.c" "dyne_sync_core.c" "dyne_perf_core.c"
         "dyne_member_core.c" "dyne_part_core.c" "dyne_input_core.c" ${app_srcs}
    INCLUDE_DIRS "." ${app_dirs}
    EMBED_FILES "heat1d_actor_small.wasm"
    PRIV_REQUIRES esp_wifi esp_netif esp_event esp_timer nvs_flash mqtt json esp_driver_i2c
                 esp_driver_gpio app_update esp_https_ota esp_http_client esp_partition
                 esp_app_format mbedtls lwip esp_driver_ledc
)

if(DYNE_APP_DIR)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE DYNE_APP=1)
endif()
