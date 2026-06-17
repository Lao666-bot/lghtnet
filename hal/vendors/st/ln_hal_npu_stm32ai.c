/**
 * @file hal/vendors/st/ln_hal_npu_stm32ai.c
 * @brief STM32Cube.AI NPU HAL 厂家实现（模板）
 *
 * 对应 .ln 文件中 npu_compatible = "st,stm32ai"
 *
 * 集成方式（在应用层 main.c 中）：
 *   #include "ln_hal_npu.h"
 *
 *   extern const ln_hal_npu_driver_t ln_hal_npu_stm32ai_driver;
 *
 *   void app_npu_init(void) {
 *       const ln_hal_npu_driver_t* drivers[] = {
 *           &ln_hal_npu_ethosu_driver,    // Arm Ethos-U
 *           &ln_hal_npu_stm32ai_driver,   // STM32Cube.AI
 *       };
 *       ln_hal_npu_register_drivers(
 *           drivers, sizeof(drivers)/sizeof(drivers[0]));
 *   }
 *
 * 注意：本文件是模板框架。
 * 实际部署时替换为 STM32Cube.AI 的驱动栈
 * （X-Cube-AI 生成的推理引擎代码）。
 */

#include "ln_hal_npu.h"
#include "ln_runtime.h"
#include <string.h>
#include <stdint.h>

/* =============================================================
 * 1. STM32Cube.AI 驱动上下文（厂家自定义）
 * =============================================================
 *
 * 上下文成员根据实际 X-Cube-AI 接口定义。
 * 这里只提供框架模板。
 */

typedef struct stm32ai_ctx {
    /* X-Cube-AI 生成的模型句柄 */
    void*     ai_handle;      /* AI_handle_t */

    /* 模型输入/输出缓冲区（通常指向 Arena） */
    void*     inputs[LN_MAX_IO_SLOTS];
    void*     outputs[LN_MAX_IO_SLOTS];

    /* 当前加载的 blob 描述 */
    const uint8_t*  blob_data;
    uint32_t        blob_size;

    /* 状态标志 */
    uint8_t         blob_loaded;
    uint8_t         initialized;
} stm32ai_ctx_t;

static stm32ai_ctx_t s_stm32ai_ctx;


/* =============================================================
 * 2. 驱动 API 回调实现（厂家实现）
 * ============================================================= */

static ln_status_t stm32ai_api_init(
    ln_hal_npu_ctx_t*         ctx,
    const ln_device_info_t* dev_info)
{
    stm32ai_ctx_t* sc = (stm32ai_ctx_t*)ctx;

    /* TODO: 实际实现
     *   1. 初始化 X-Cube-AI 运行时
     *      ai_initialize(...);
     *   2. 获取设备内存信息
     *   3. 配置输入/输出缓冲区指针
     */

    (void)dev_info;
    sc->initialized  = 1;
    sc->blob_loaded = 0;
    sc->ai_handle    = NULL;
    sc->blob_data    = NULL;
    sc->blob_size    = 0;

    return LN_OK;
}

static ln_status_t stm32ai_api_load_blob(
    ln_hal_npu_ctx_t*         ctx,
    const uint8_t*     blob_data,
    uint32_t           blob_size)
{
    stm32ai_ctx_t* sc = (stm32ai_ctx_t*)ctx;

    if (!blob_data || blob_size == 0)
        return LN_ERR_BAD_PARAM;

    /* TODO: 实际实现
     *   1. 解析 STM32Cube.AI 模型 blob 格式
     *   2. 调用 ai_model_load(...)
     *   3. 获取输入/输出 tensor 描述
     *   4. 绑定 sc->inputs / sc->outputs 到 Arena 地址
     */

    sc->blob_data    = blob_data;
    sc->blob_size    = blob_size;
    sc->blob_loaded = 1;

    return LN_OK;
}

static ln_status_t stm32ai_api_invoke(
    ln_hal_npu_ctx_t*         ctx,
    void* const*      inputs,
    void* const*      outputs)
{
    stm32ai_ctx_t* sc = (stm32ai_ctx_t*)ctx;

    if (!sc->blob_loaded)
        return LN_ERR_BAD_PARAM;

    /* TODO: 实际实现
     *   1. 将 inputs[] 复制到 sc->inputs[]
     *   2. 调用 ai_run(...)
     *   3. 将 sc->outputs[] 复制到 outputs[]
     *   4. 返回状态码
     */

    (void)inputs;
    (void)outputs;

    return LN_OK;
}

static void stm32ai_api_unload(
    ln_hal_npu_ctx_t* ctx)
{
    stm32ai_ctx_t* sc = (stm32ai_ctx_t*)ctx;

    /* TODO: 实际实现
     *   1. 调用 ai_model_unload(...)
     *   2. 释放资源
     */

    sc->blob_loaded = 0;
    sc->ai_handle    = NULL;
}


/* =============================================================
 * 3. 驱动 API vtable 实例（厂家定义，const 放 .rodata）
 * ============================================================= */

static const ln_hal_npu_driver_api_t s_stm32ai_api = {
    .init       = stm32ai_api_init,
    .load_blob  = stm32ai_api_load_blob,
    .invoke     = stm32ai_api_invoke,
    .unload     = stm32ai_api_unload,
    .name       = "stm32ai",
};


/* =============================================================
 * 4. 驱动注册条目（应用层通过此外部符号注册）
 * ============================================================= */

ln_hal_npu_driver_t ln_hal_npu_stm32ai_driver = {
    .compatible   = "st,stm32ai",
    .api         = &s_stm32ai_api,
    .ctx         = (ln_hal_npu_ctx_t*)&s_stm32ai_ctx,
    .initialized = false,
};
