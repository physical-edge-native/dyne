idf_component_register(
    SRCS "main.c" "pps_core.c"
    INCLUDE_DIRS "."
    PRIV_REQUIRES esp_driver_mcpwm esp_driver_gpio esp_timer
)
