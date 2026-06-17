/**
 * @file hal/src/ln_hal_npu_framework.c
 * @brief NPU HAL 框架层 —— 注册表 + dispatch（仿 Zephyr driver subsystem）
 *
 * 职责（对应 Zephyr 的 drivers/gpio/gpio.c 角色）：
 *   1. 维护已注册的厂家驱动表（静态数组，零动态分配）
 *   2. 按 compatible 字符串查找匹配的驱动
 *   3. 实现上层 API 的 dispatch：
 *      ln_hal_npu_init_all()  → 遍历设备表 → driver->api->init()
 *      ln_hal_npu_find_by_blob() → 查找驱动 → 返回 (driver, blob_data)
 *   4. 卸载所有驱动
 *
 * 内存模型：
 *   - 驱动注册表（s_drivers[]）是静态数组，编译期确定大小
 *   - 驱动上下文（ctx）由厂家驱动定义，框架不透明传递
 *   - blob 数据在 .ln 文件中（XIP from Flash），框架不拷贝
 */

#include "ln_hal_npu.h"
#include <string.h>

/* =============================================================
 * 1. 驱动注册表（静态数组，零动态内存分配）
 * =============================================================
 *
 * 仿 Zephyr 的 `device_handles[]` 数组。
 * 厂家驱动通过 ln_hal_npu_register_drivers() 注册到这个表。
 */

static ln_hal_npu_driver_t* s_drivers[LN_HAL_NPU_MAX_DRIVERS];  /* NOT const: drivers have mutable .initialized */
static int                    s_num_drivers = 0;

void ln_hal_npu_register_drivers(
    ln_hal_npu_driver_t* const* drivers,
    int                           num)
{
    if (!drivers || num <= 0) return;

    int slots = (num < LN_HAL_NPU_MAX_DRIVERS)
                ? num
                : LN_HAL_NPU_MAX_DRIVERS;
    for (int i = 0; i < slots; i++) {
        s_drivers[i] = drivers[i];
    }
    s_num_drivers = slots;
}


/* =============================================================
 * 2. Compatible 匹配查找
 * =============================================================
 *
 * 查找逻辑（仿 Zephyr 的 of_match_device()）：
 *   对 .ln 文件中 npu_blobs[blob_idx].npu_compatible 字段，
 *   遍历 s_drivers[]，用 strcmp() 匹配 driver->compatible。
 *
 * 返回匹配的驱动指针，或 NULL。
 */

ln_hal_npu_driver_t* ln_hal_npu_find_by_blob(
    const ln_npu_blob_entry_t* npu_blobs,
    uint16_t                   num_blobs,
    uint16_t                   blob_idx)
{
    if (!npu_blobs || blob_idx >= num_blobs)
        return NULL;

    const ln_npu_blob_entry_t* entry  = &npu_blobs[blob_idx];
    const char*                compat = entry->npu_compatible;

    if (!compat) return NULL;

    for (int i = 0; i < s_num_drivers; i++) {
        ln_hal_npu_driver_t* drv = s_drivers[i];
        if (!drv || !drv->compatible) continue;
        if (drv->api == NULL)        continue;

        if (strcmp(drv->compatible, compat) == 0) {
            return drv;  /* 找到匹配驱动；blob data 由调用者通过 ln_get_npu_blob_data() 获取 */
        }
    }
    return NULL;
}


/* =============================================================
 * 3. 驱动生命周期 —— init_all / shutdown_all
 * =============================================================
 *
 * ln_hal_npu_init_all():
 *   遍历 device_table，对每个 DEVICE_NPU 设备：
 *     1. 找到下一个未初始化的匹配驱动
 *     2. 调用 driver->api->init(ctx, dev_info)
 *     3. 标记 driver->initialized = true
 *
 * 匹配策略（v1，简化）：
 *   一个 NPU 设备对应一个驱动实例，
 *   按 s_drivers[] 顺序依次分配。
 *
 * 未来可扩展为：
 *   - 按设备兼容字符串（device.compatible）匹配
 *   - 一个驱动支持多个设备实例
 */

ln_status_t ln_hal_npu_init_all(const ln_device_info_t* devices,
                                   uint16_t                 num_devices)
{
    if (!devices || num_devices == 0)
        return LN_OK;  /* 无 NPU 设备，跳过 */

    int driver_idx = 0;

    for (uint16_t d = 0; d < num_devices; d++) {
        const ln_device_info_t* dev = &devices[d];

        if (dev->device_id != DEVICE_NPU || !dev->available)
            continue;

        /* 为这个 NPU 设备找到下一个未初始化的驱动 */
        while (driver_idx < s_num_drivers) {
            ln_hal_npu_driver_t* drv = s_drivers[driver_idx];
            driver_idx++;

            if (drv->initialized) continue;

            /* 调用驱动的 init() */
            if (drv->api && drv->api->init) {
                ln_status_t st = drv->api->init(drv->ctx, dev);
                if (st != LN_OK) return st;
            }
            drv->initialized = true;
            break;  /* 一个设备匹配一个驱动 */
        }
    }

    return LN_OK;
}

void ln_hal_npu_shutdown_all(void)
{
    for (int i = s_num_drivers - 1; i >= 0; i--) {
        ln_hal_npu_driver_t* drv = s_drivers[i];
        if (drv->initialized && drv->api && drv->api->unload) {
            drv->api->unload(drv->ctx);
        }
        drv->initialized = false;
    }
}
