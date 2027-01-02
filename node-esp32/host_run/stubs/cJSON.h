/* The part of cJSON's interface that node_v2.c and applications (issue #697) use (ESP-IDF has the whole library); code in csrc/host_cjson.c */
#pragma once
#include <stdbool.h>
#include <stddef.h>
typedef struct cJSON {
    struct cJSON *next, *child;
    int type;
    char *valuestring;
    int valueint;
    double valuedouble;
    char *string;
} cJSON;
cJSON *cJSON_ParseWithLength(const char *value, size_t len);
void cJSON_Delete(cJSON *item);
cJSON *cJSON_GetObjectItem(const cJSON *object, const char *key);
int cJSON_GetArraySize(const cJSON *array);
cJSON *cJSON_GetArrayItem(const cJSON *array, int index);
int cJSON_IsNumber(const cJSON *item);
int cJSON_IsString(const cJSON *item);
int cJSON_IsArray(const cJSON *item);
int cJSON_IsTrue(const cJSON *item);
int cJSON_IsFalse(const cJSON *item);
int cJSON_IsBool(const cJSON *item);
int cJSON_IsNull(const cJSON *item);
int cJSON_IsObject(const cJSON *item);
#define cJSON_ArrayForEach(e, array) for (e = (array) ? (array)->child : NULL; e; e = e->next)
