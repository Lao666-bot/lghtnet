/**
 * @file hal/vendors/arm/ln_hal_npu_ethosu.c
 * @brief Arm Ethos-U NPU HAL 厂家实现
 *
 * 对应 .ln 文件中 npu_compatible = "arm,ethos-u55" / "arm,ethos-u65"
 *
 * 集成方式（在应用层 main.c 中）：
 *   #include "ln_hal_npu.h"
 *
 *   extern const ln_hal_npu_driver_t ln_hal_npu_ethosu_driver;
 *
 *   void app_npu_init(void) {
 *       const ln_hal_npu_driver_t* drivers[] = {
 *           &ln_hal_npu_ethosu_driver,
 *       };
 *       ln_hal_npu_register_drivers(
 *           drivers, sizeof(drivers)/sizeof(drivers[0]));
 *   }
 *
 * 运行流程：
 *   app_npu_init()
 *   → ln_engine_init()
 *   → ln_engine_prepare()        ← 调用 ln_hal_npu_init_all()
 *   → ln_engine_run()
 *       → OP_NPU_DELEGATE
 *           → ln_hal_npu_find_driver()  （运行时调用）
 *           → ln_hal_npu_load()
 *           → ln_hal_npu_invoke()
 */

#include "ln_hal_npu.h"
#include "ln_runtime.h"
#include <string.h>
#include <stdint.h>

/* =============================================================
 * 1. Ethos-U 驱动上下文（厂家自定义）
 * ============================================================= */

typedef struct ethosu_ctx {
    uint32_t        mmio_base;       /* NPU 控制寄存器基址（来自 DTS） */
    uint32_t        sram_base;       /* NPU 本地 SRAM 基址 */
    uint32_t        sram_size;       /* NPU 本地 SRAM 大小 */
    const uint8_t*  cmd_stream;      /* 指向已加载的 command stream（XIP） */
    uint32_t        cmd_stream_size; /* command stream 大小 */
    uint8_t         blob_loaded;     /* 是否已加载 blob */
} ethosu_ctx_t;

static ethosu_ctx_t s_ethosu_ctx;


/* =============================================================
 * 2. 驱动 API 回调实现（厂家实现）
 * =============================================================
 *
 * 这些函数会被 HAL 框架层通过 driver->api->xxx() 调用，
 * 对应 Zephyr 的 dev->api->pin_configure() 模式。
 */

static ln_status_t ethosu_api_init(
    ln_hal_npu_ctx_t*         ctx,
    const ln_device_info_t* dev_info)
{
    ethosu_ctx_t* ec = (ethosu_ctx_t*)ctx;

    ec->mmio_base = ln_dev_mem_base(dev_info);
    ec->sram_base = 0;  /* 从 DTS memory-region 解析，这里 stub */
    ec->sram_size = ln_dev_mem_size(dev_info);
    ec->cmd_stream      = NULL;
    ec->cmd_stream_size = 0;
    ec->blob_loaded     = 0;

    /* TODO: 实际实现
     *   1. 使能 NPU 时钟（clk_enable）
     *   2. 复位 NPU（reset_deassert）
     *   3. 配置 AXI 总线（若需要）
     *   4. 启用 PMU（功耗管理单元）
     */
    (void)ec;
    return LN_OK;
}

static ln_status_t ethosu_api_load_blob(
    ln_hal_npu_ctx_t*         ctx,
    const uint8_t*     blob_data,
    uint32_t           blob_size)
{
    ethosu_ctx_t* ec = (ethosu_ctx_t*)ctx;

    if (!blob_data || blob_size == 0)
        return LN_ERR_BAD_PARAM;

    /* TODO: 实际实现
     *   1. 解析 ethos-u command stream header
     *   2. 配置 base pointer registers
     *   3. 若 SRAM 不可 XIP，DMA command stream 到 SRAM
     */
    ec->cmd_stream      = blob_data;
    ec->cmd_stream_size = blob_size;
    ec->blob_loaded     = 1;
    return LN_OK;
}

static ln_status_t ethosu_api_invoke(
    ln_hal_npu_ctx_t*         ctx,
    void* const*      inputs,
    void* const*      outputs)
{
    ethosu_ctx_t* ec = (ethosu_ctx_t*)ctx;

    if (!ec->blob_loaded)
        return LN_ERR_BAD_PARAM;

    /* TODO: 实际实现
     *   1. 设置 input/output base pointer寄存器
     *   2. 写 NPU_CTRL 寄存器触发推理
     *   3. 轮询 NPU_STATUS 或等待 IRQ 完成
     *   4. 检查错误状态
     */
    (void)inputs;
    (void)outputs;
    return LN_OK;
}

static void ethosu_api_unload(
    ln_hal_npu_ctx_t* ctx)
{
    ethosu_ctx_t* ec = (ethosu_ctx_t*)ctx;

    /* TODO: 实际实现
     *   1. 关 NPU 时钟
     *   2. 复位 NPU
     */
    ec->blob_loaded = 0;
}


/* =============================================================
 * 3. 驱动 API vtable 实例（厂家定义，const 放 .rodata）
 * ============================================================= */

static const ln_hal_npu_driver_api_t s_ethosu_api = {
    .init       = ethosu_api_init,
    .load_blob  = ethosu_api_load_blob,
    .invoke     = ethosu_api_invoke,
    .unload     = ethosu_api_unload,
    .name       = "ethos-u55",
};


/* =============================================================
 * 4. 驱动注册条目（应用层通过此外部符号注册）
 * ============================================================= */

ln_hal_npu_driver_t ln_hal_npu_ethosu_driver = {
    .compatible = "arm,ethos-u55",
    .api        = &s_ethosu_api,
    .ctx        = (ln_hal_npu_ctx_t*)&s_ethosu_ctx,
    .initialized = false,
};
