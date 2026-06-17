/**
 * @file hal/include/ln_hal_npu.h
 * @brief LightNet NPU HAL — 上层 API 接口 + 厂家驱动 vtable
 *
 * 设计理念（仿 Zephyr driver 模式）：
 * ┌─────────────────────────────────────────────────────┐
 * │  ln_runtime.c（上层应用）                         │
 * │    ↓ 调用                                          │
 * │  ln_hal_npu_init_all() / ln_hal_npu_invoke()   │
 * │    ↓ dispatch（本文件框架层实现）                   │
 * │  hal/src/ln_hal_npu_framework.c                  │
 * │    ↓ 通过 driver_api vtable 调用                  │
 * │  hal/vendors/<vendor>/ln_hal_npu_xxx.c         │
 * └─────────────────────────────────────────────────────┘
 *
 * 厂家实现步骤：
 *   1. 实现 ln_hal_npu_driver_api_t 中的回调函数
 *   2. 定义一个 ln_hal_npu_driver_api_t 实例
 *   3. 在应用层注册（见底部注释示例）
 *
 * 与 .ln 文件的协作：
 *   .ln 文件的 npu_blobs[].npu_compatible 字段
 *   由 HAL 框架层通过 strcmp() 匹配对应的厂家驱动。
 */

#ifndef LN_HAL_NPU_H
#define LN_HAL_NPU_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#include "ln_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =============================================================
 * 1. 厂家驱动 vtable —— 厂家实现这些函数
 * =============================================================
 *
 * 仿 Zephyr 的 `struct gpio_driver_api` 模式：
 *   上层调用 ln_hal_npu_init_all()
 *     → 框架层查找匹配的驱动
 *     → 调用 driver_api->init()
 *
 * 厂家需要提供这个结构体的一个 const 实例。
 */

/** NPU 驱动上下文。
 *  每个厂家定义自己的上下文结构体，通过 void* 传递。
 *  例如 Ethos-U 定义 ethosu_ctx_t，STM32 AI 定义 stm32ai_ctx_t。 */
typedef void ln_hal_npu_ctx_t;

/** 厂家驱动 API vtable —— 厂家实现这 4 个回调 */
typedef struct ln_hal_npu_driver_api {
    /**
     * 初始化 NPU 硬件。
     * @param ctx       驱动上下文（由厂家定义，框架层不透明传递）
     * @param dev_info  设备表条目（含 MMIO 基址、IRQ、内存信息等）
     * @return LN_OK 或错误码
     */
    ln_status_t (*init)(ln_hal_npu_ctx_t* ctx,
                        const ln_device_info_t* dev_info);

    /**
     * 加载 NPU 指令流 blob。
     * blob_data 通常位于 Flash XIP 区域，不拷贝，仅做校验。
     * @param ctx        驱动上下文
     * @param blob_data  blob 二进制数据指针（来自 .ln 的 npu_blobs 段）
     * @param blob_size  blob 大小（字节）
     * @return LN_OK 或错误码
     */
    ln_status_t (*load_blob)(ln_hal_npu_ctx_t* ctx,
                             const uint8_t*     blob_data,
                             uint32_t           blob_size);

    /**
     * 执行 NPU 推理。
     * @param ctx     驱动上下文
     * @param inputs  输入张量数据指针数组（长度 ≤ LN_MAX_IO_SLOTS）
     * @param outputs 输出张量数据指针数组（长度 ≤ LN_MAX_IO_SLOTS）
     * @return LN_OK 或错误码
     */
    ln_status_t (*invoke)(ln_hal_npu_ctx_t* ctx,
                          void* const*      inputs,
                          void* const*      outputs);

    /**
     * 卸载 NPU（关时钟、释放资源）。
     * @param ctx 驱动上下文
     */
    void (*unload)(ln_hal_npu_ctx_t* ctx);

    /** 驱动名（调试用，如 "ethos-u55", "stm32ai"） */
    const char* name;
} ln_hal_npu_driver_api_t;


/* =============================================================
 * 2. 驱动注册条目
 * =============================================================
 *
 * 厂家驱动通过填写这个结构体并向框架注册，
 * 框架通过 compatible 字符串匹配 .ln 文件中的 npu_compatible 字段。
 *
 * 示例（厂家驱动源文件中）：
 *   static const ln_hal_npu_driver_api_t my_api = {
 *       .init       = my_init,
 *       .load_blob  = my_load_blob,
 *       .invoke     = my_invoke,
 *       .unload    = my_unload,
 *       .name       = "my-npu",
 *   };
 *
 *   const ln_hal_npu_driver_t my_npu_driver = {
 *       .compatible = "vendor,my-npu",
 *       .api        = &my_api,
 *       .ctx        = &s_my_ctx,
 *   };
 */

typedef struct ln_hal_npu_driver {
    /** compatible 字符串，需与 .ln 文件中 npu_blobs[].npu_compatible 匹配
     *  示例："arm,ethos-u55", "st,stm32ai", "cadence,hipu" */
    const char*                compatible;

    /** 厂家实现的驱动 API vtable（回调函数指针表） */
    const ln_hal_npu_driver_api_t* api;

    /** 驱动上下文（厂家定义的结构体，框架层不透明传递） */
    ln_hal_npu_ctx_t*        ctx;

    /** 框架层内部使用：记录该驱动是否已初始化 */
    bool                       initialized;
} ln_hal_npu_driver_t;


/* =============================================================
 * 3. 上层 API 接口 —— ln_runtime.c 调用这些函数
 * =============================================================
 *
 * 这些函数由 hal/src/ln_hal_npu_framework.c 实现，
 * 对应 Zephyr 的 "subsystem API"（如 gpio_pin_configure()）。
 *
 * 调用流程（以推理为例）：
 *   ln_engine_prepare()
 *     → ln_hal_npu_init_all()   ← 本文件声明
 *   ln_engine_run()
 *     → OP_NPU_DELEGATE
 *       → ln_hal_npu_load()    ← 本文件声明
 *       → ln_hal_npu_invoke()  ← 本文件声明
 *   ln_engine_done()
 *     → ln_hal_npu_shutdown_all()
 */

#ifndef LN_HAL_NPU_MAX_DRIVERS
#define LN_HAL_NPU_MAX_DRIVERS  4
#endif

/**
 * 注册 NPU 驱动表。
 * 在 ln_engine_init() 之后、ln_engine_prepare() 之前调用。
 *
 * @param drivers  驱动注册条目数组（厂家定义，通常放 .rodata）
 * @param num     驱动数量（≤ LN_HAL_NPU_MAX_DRIVERS）
 *
 * 示例（应用层 main.c）：
 *   extern const ln_hal_npu_driver_t ln_hal_npu_ethosu_driver;
 *   extern const ln_hal_npu_driver_t ln_hal_npu_stm32ai_driver;
 *
 *   void app_npu_init(void) {
 *       const ln_hal_npu_driver_t* drivers[] = {
 *           &ln_hal_npu_ethosu_driver,
 *           &ln_hal_npu_stm32ai_driver,
 *       };
 *       ln_hal_npu_register_drivers(
 *           drivers, sizeof(drivers)/sizeof(drivers[0]));
 *   }
 */
void ln_hal_npu_register_drivers(ln_hal_npu_driver_t* const* drivers,
                                   int                           num);

/**
 * 初始化所有已注册的 NPU 驱动。
 * 遍历 device_table，为每个匹配到的 NPU 设备调用 driver->api->init()。
 *
 * @param devices     来自 .ln 的设备表
 * @param num_devices 设备数量
 * @return LN_OK 或首个错误码
 */
ln_status_t ln_hal_npu_init_all(const ln_device_info_t* devices,
                                 uint16_t                 num_devices);

/**
 * 根据 NPU blob 索引查找对应的 HAL 驱动。
 * 这是上层（ln_runtime.c）调用的核心 API。
 *
 * 职责边界：本函数**只**做 compatible 匹配，
 * blob 数据指针由 ln_runtime.c 通过 ln_get_npu_blob_data() 获取。
 *
 * @param npu_blobs     NPU blob 条目数组（来自 .ln，由 eng->npu_blobs 传入）
 * @param num_blobs     blob 数量
 * @param blob_idx      blob 在 npu_blobs[] 中的索引
 * @return 匹配的驱动指针（已初始化），或 NULL
 */
ln_hal_npu_driver_t* ln_hal_npu_find_by_blob(
    const ln_npu_blob_entry_t* npu_blobs,
    uint16_t                   num_blobs,
    uint16_t                   blob_idx);

/**
 * 卸载所有 NPU 驱动（关时钟、释放资源）。
 */
void ln_hal_npu_shutdown_all(void);


#ifdef __cplusplus
}
#endif

#endif /* LN_HAL_NPU_H */
