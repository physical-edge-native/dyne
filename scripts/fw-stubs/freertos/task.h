#pragma once
void vTaskDelay(TickType_t ticks);
typedef void *TaskHandle_t;
BaseType_t xTaskCreate(void (*code)(void *), const char *name, uint32_t stack, void *arg, unsigned priority, TaskHandle_t *handle);
