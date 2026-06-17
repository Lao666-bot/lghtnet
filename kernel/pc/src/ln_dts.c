/**
 * ln_dts.c — LightNet Device Tree 实现（PC 编译器侧）
 *
 * 运行时不需要此文件——所有硬件参数在编译期已固定为宏常量。
 * 此实现供 PC 编译器（onnx_to_ln.py 的 C 后端或独立工具）遍历 DTS。
 */

#include "ln_dts.h"
#include <string.h>

/* =========================================================
 * 构建
 * ========================================================= */

const ln_dts_t* ln_dts_init(ln_dts_t* dts,
                              const ln_dts_node_t* nodes,
                              uint8_t num)
{
    if (!dts || !nodes || num > LN_DTS_MAX_NODES) return NULL;

    dts->nodes    = nodes;
    dts->num_nodes = num;
    dts->num_enabled = 0;
    for (uint8_t i = 0; i < num; i++) {
        if (nodes[i].status == LN_DTS_STATUS_OKAY)
            dts->num_enabled++;
    }
    return dts;
}

/* =========================================================
 * 查询
 * ========================================================= */

const ln_dts_node_t* ln_dts_find_by_id(const ln_dts_t* dts, uint8_t device_id)
{
    if (!dts || !dts->nodes) return NULL;
    for (uint8_t i = 0; i < dts->num_nodes; i++) {
        if (dts->nodes[i].device_id == device_id &&
            dts->nodes[i].status == LN_DTS_STATUS_OKAY)
            return &dts->nodes[i];
    }
    return NULL;
}

const ln_dts_node_t* ln_dts_find_by_compat(const ln_dts_t* dts,
                                              const char* compatible)
{
    if (!dts || !dts->nodes || !compatible) return NULL;
    for (uint8_t i = 0; i < dts->num_nodes; i++) {
        if (strcmp(dts->nodes[i].compatible, compatible) == 0 &&
            dts->nodes[i].status == LN_DTS_STATUS_OKAY)
            return &dts->nodes[i];
    }
    return NULL;
}

int ln_dts_node_index(const ln_dts_t* dts, uint8_t device_id)
{
    if (!dts || !dts->nodes) return -1;
    for (uint8_t i = 0; i < dts->num_nodes; i++) {
        if (dts->nodes[i].device_id == device_id &&
            dts->nodes[i].status == LN_DTS_STATUS_OKAY)
            return (int)i;
    }
    return -1;
}

int ln_dts_validate(const ln_dts_t* dts)
{
    if (!dts || !dts->nodes || dts->num_nodes == 0) return -1;

    for (uint8_t i = 0; i < dts->num_nodes; i++) {
        const ln_dts_node_t* n = &dts->nodes[i];
        if (n->status != LN_DTS_STATUS_OKAY) continue;

        if (n->mem_size == 0) return -1;
        if (n->alignment == 0 || (n->alignment & (n->alignment - 1)) != 0)
            return -1;

        /* device_id 唯一性 */
        for (uint8_t j = i + 1; j < dts->num_nodes; j++) {
            if (dts->nodes[j].status == LN_DTS_STATUS_OKAY &&
                dts->nodes[j].device_id == n->device_id)
                return -1;
        }

        /* DMA 通道唯一性 */
        if (n->dma_channel != LN_DMA_CH_NONE) {
            for (uint8_t j = i + 1; j < dts->num_nodes; j++) {
                if (dts->nodes[j].status == LN_DTS_STATUS_OKAY &&
                    dts->nodes[j].dma_channel == n->dma_channel)
                    return -1;
            }
        }
    }
    return 0;
}
