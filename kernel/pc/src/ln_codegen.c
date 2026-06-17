/**
 * ln_codegen.c — LnIRGraph → .ln 二进制编译器
 *
 * 步骤：
 *   1. 遍历图，收集所有算子节点 → ln_op_step_t 数组
 *   2. 收集所有张量 → ln_tensor_desc_t 数组
 *   3. 序列化算子参数 → params_blob
 *   4. 收集自定义算子名称 → custom_names_blob
 *   5. 拷贝常量数据 → const_blob
 *   6. 写入文件头
 */

#include "ln_codegen.h"
#include "ln_dts.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

/* =========================================================
 * 写入辅助
 * ========================================================= */

typedef struct {
    uint8_t* buf;
    uint32_t capacity;
    uint32_t pos;
} byte_writer_t;

static void bw_init(byte_writer_t* bw, uint8_t* buf, uint32_t cap) {
    bw->buf = buf; bw->capacity = cap; bw->pos = 0;
}

static int bw_write(byte_writer_t* bw, const void* data, uint32_t size) {
    if (bw->pos + size > bw->capacity) return -1;
    memcpy(bw->buf + bw->pos, data, size);
    bw->pos += size;
    return 0;
}

static int bw_align(byte_writer_t* bw, uint32_t align) {
    uint32_t off = bw->pos;
    uint32_t aligned = (off + align - 1) & ~(align - 1);
    if (aligned > off) {
        uint32_t pad = aligned - off;
        if (bw->pos + pad > bw->capacity) return -1;
        memset(bw->buf + bw->pos, 0, pad);
        bw->pos = aligned;
    }
    return 0;
}

/* =========================================================
 * 主编译函数
 * ========================================================= */

ln_codegen_result_t* ln_codegen_compile(const LnIRGraph* graph)
{
    if (!graph || graph->num_nodes == 0) return NULL;

    /* ----- 第一步：计算各段大小和总分配空间 ----- */
    uint32_t ops_size     = (uint32_t)graph->num_nodes * sizeof(ln_op_step_t);
    uint32_t tensors_size = (uint32_t)graph->num_tensors * sizeof(ln_tensor_desc_t);

    uint32_t param_blob_size = 0;
    uint32_t custom_names_size = 0;
    for (int i = 0; i < graph->num_nodes; i++) {
        param_blob_size += (uint32_t)graph->nodes[i].params_size;
        if (graph->nodes[i].op == OP_CUSTOM && graph->nodes[i].custom_name[0]) {
            custom_names_size += (uint32_t)strlen(graph->nodes[i].custom_name) + 1;
        }
    }
    if (param_blob_size > 0)   param_blob_size   = (param_blob_size + 3) & ~3u;
    if (custom_names_size > 0) custom_names_size = (custom_names_size + 3) & ~3u;

    /* 设备表（从 DTS 宏构建，早于 total 计算） */
    uint16_t num_devices = 0;
    ln_device_info_t device_table[LN_DTS_MAX_NODES];
    memset(device_table, 0, sizeof(device_table));
//可修改：根据实际设备配置修改以下宏定义（LN_DTS_*）以匹配目标平台的设备内存布局和能力。
#ifdef LN_DTS_CPU_BASE
    device_table[0].device_id  = DEVICE_CPU;
    device_table[0].mem_space  = MEM_CPU_RAM;
    device_table[0].available  = 1;
    device_table[0].mem_base   = LN_DTS_CPU_BASE;
    device_table[0].mem_size   = LN_DTS_CPU_SIZE;
    device_table[0].alignment  = LN_DTS_CPU_ALIGN;
    device_table[0].dma_channel = LN_DMA_CH_NONE;
    device_table[0].arena_id   = 0;
    device_table[0].cap_flags  = LN_CAP_FLOAT;
    num_devices++;
#endif
#ifdef LN_DTS_NPU_V1_BASE
    device_table[num_devices].device_id  = DEVICE_NPU;
    device_table[num_devices].mem_space  = MEM_NPU_RAM;
    device_table[num_devices].available  = 1;
    device_table[num_devices].mem_base   = LN_DTS_NPU_V1_BASE;
    device_table[num_devices].mem_size   = LN_DTS_NPU_V1_SIZE;
    device_table[num_devices].alignment  = LN_DTS_NPU_V1_ALIGN;
    device_table[num_devices].dma_channel = LN_DTS_NPU_V1_DMA_CHANNEL;
    device_table[num_devices].arena_id   = 1;
    device_table[num_devices].cap_flags  = LN_CAP_DMA | LN_CAP_FLOAT;
    num_devices++;
#endif
#ifdef LN_DTS_NPU_V2_BASE
    device_table[num_devices].device_id  = DEVICE_NPU;
    device_table[num_devices].mem_space  = MEM_NPU_RAM;
    device_table[num_devices].available  = 1;
    device_table[num_devices].mem_base   = LN_DTS_NPU_V2_BASE;
    device_table[num_devices].mem_size   = LN_DTS_NPU_V2_SIZE;
    device_table[num_devices].alignment  = LN_DTS_NPU_V2_ALIGN;
    device_table[num_devices].dma_channel = LN_DTS_NPU_V2_DMA_CHANNEL;
    device_table[num_devices].arena_id   = 2;
    device_table[num_devices].cap_flags  = LN_CAP_DMA | LN_CAP_FLOAT;
    num_devices++;
#endif
#ifdef LN_DTS_DDR_BASE
    device_table[num_devices].device_id  = DEVICE_NONE;  /* DDR is memory space */
    device_table[num_devices].mem_space  = MEM_DDR;
    device_table[num_devices].available  = 1;
    device_table[num_devices].mem_base   = LN_DTS_DDR_BASE;
    device_table[num_devices].mem_size   = LN_DTS_DDR_SIZE;
    device_table[num_devices].alignment  = LN_DTS_DDR_ALIGN;
    device_table[num_devices].dma_channel = LN_DMA_CH_NONE;
    device_table[num_devices].arena_id   = 3;
    device_table[num_devices].cap_flags  = 0;
    num_devices++;
#endif

    uint32_t devices_size = num_devices * sizeof(ln_device_info_t);
    uint32_t plan_size    = graph->plan_offsets_size;  /* 0 if no reuse pass ran */

    /* NPU delegate blobs（v2.4） */
    uint32_t npu_blobs_size = 0;
    if (graph->num_npu_blobs > 0) {
        /* entries = num_npu_blobs * sizeof(ln_npu_blob_entry_t) */
        npu_blobs_size = (uint32_t)graph->num_npu_blobs * sizeof(ln_npu_blob_entry_t);
        /* + each blob's data */
        for (int i = 0; i < graph->num_npu_blobs; i++) {
            npu_blobs_size += graph->npu_blobs[i].size;
        }
    }

    /* 计算总空间（每段对齐到 LN_FILE_ALIGN） */
    uint32_t total = LN_HEADER_SIZE;
    total += ops_size;      total = (total + (LN_FILE_ALIGN - 1)) & ~(LN_FILE_ALIGN - 1);
    total += tensors_size;  total = (total + (LN_FILE_ALIGN - 1)) & ~(LN_FILE_ALIGN - 1);
    total += param_blob_size; total = (total + (LN_FILE_ALIGN - 1)) & ~(LN_FILE_ALIGN - 1);
    total += custom_names_size; total = (total + (LN_FILE_ALIGN - 1)) & ~(LN_FILE_ALIGN - 1);
    total += (uint32_t)graph->const_blob_size;
    total = (total + (LN_FILE_ALIGN - 1)) & ~(LN_FILE_ALIGN - 1);
    total += plan_size;  /* plan_blob (v2.3) */
    total = (total + (LN_FILE_ALIGN - 1)) & ~(LN_FILE_ALIGN - 1);
    total += devices_size;
    if (npu_blobs_size > 0) {
        total = (total + (LN_FILE_ALIGN - 1)) & ~(LN_FILE_ALIGN - 1);
        total += npu_blobs_size;
    }

    /* ----- 第二步：分配输出缓冲区 ----- */
    ln_codegen_result_t* result = (ln_codegen_result_t*)malloc(sizeof(ln_codegen_result_t));
    if (!result) return NULL;
    result->data = (uint8_t*)malloc(total);
    if (!result->data) { free(result); return NULL; }
    result->size = total;

    byte_writer_t bw;
    bw_init(&bw, result->data, total);

    /* ----- 第三步：计算各段偏移量（先算，后写） ----- */
    uint32_t off = LN_HEADER_SIZE;  /* 文件头固定 80 字节 */

    uint32_t steps_off = off;
    off += ops_size;
    off = (off + (LN_FILE_ALIGN - 1)) & ~(LN_FILE_ALIGN - 1);

    uint32_t tensors_off = off;
    off += tensors_size;
    off = (off + (LN_FILE_ALIGN - 1)) & ~(LN_FILE_ALIGN - 1);

    uint32_t params_off = off;
    off += param_blob_size;
    off = (off + (LN_FILE_ALIGN - 1)) & ~(LN_FILE_ALIGN - 1);

    uint32_t custom_names_off = off;
    off += custom_names_size;
    off = (off + (LN_FILE_ALIGN - 1)) & ~(LN_FILE_ALIGN - 1);

    uint32_t const_off = off;
    off += (uint32_t)graph->const_blob_size;
    off = (off + (LN_FILE_ALIGN - 1)) & ~(LN_FILE_ALIGN - 1);

    /* 内存复用计划（v2.3，plan_blob = uint32_t[num_tensors]） */
    uint32_t plan_off = 0;
    if (plan_size > 0) {
        plan_off = off;
        off += plan_size;
        off = (off + (LN_FILE_ALIGN - 1)) & ~(LN_FILE_ALIGN - 1);
    }

    /* 设备表偏移量（内容已在函数开头构建） */
    uint32_t devices_off = 0;
    if (num_devices > 0) {
        devices_off = off;
        off += devices_size;
        off = (off + (LN_FILE_ALIGN - 1)) & ~(LN_FILE_ALIGN - 1);
    }

    /* NPU delegate blobs 偏移量（v2.4） */
    uint32_t npu_blobs_off = 0;
    if (graph->num_npu_blobs > 0) {
        npu_blobs_off = off;
        off += npu_blobs_size;
        /* no need to align after npu_blobs (last segment) */
    }

    /* ----- 第四步：写入文件头（带正确偏移量） ----- */
    ln_model_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic               = LN_MAGIC;
    hdr.version             = 2;
    hdr.num_steps           = (uint16_t)graph->num_nodes;
    hdr.num_tensors         = (uint16_t)graph->num_tensors;
    hdr.params_size         = param_blob_size;
    hdr.consts_size         = (uint32_t)graph->const_blob_size;
    hdr.num_inputs          = (uint16_t)graph->num_graph_inputs;
    hdr.num_outputs         = (uint16_t)graph->num_graph_outputs;
    hdr.custom_names_size   = custom_names_size;
    hdr.steps_offset        = steps_off;
    hdr.tensors_offset      = tensors_off;
    hdr.params_offset       = params_off;
    hdr.custom_names_offset = custom_names_off;
    hdr.const_offset        = const_off;
    hdr.plan_offset          = plan_off;
    hdr.devices_offset       = devices_off;
    hdr.num_devices          = num_devices;
    hdr.npu_blobs_offset     = npu_blobs_off;
    hdr.num_npu_blobs        = (uint16_t)graph->num_npu_blobs;

    for (int i = 0; i < graph->num_graph_inputs && i < LN_MAX_SERIAL_IO_SLOTS; i++)
        hdr.input_ids[i] = (int16_t)graph->graph_in_ids[i];
    for (int i = 0; i < graph->num_graph_outputs && i < LN_MAX_SERIAL_IO_SLOTS; i++)
        hdr.output_ids[i] = (int16_t)graph->graph_out_ids[i];

    bw_write(&bw, &hdr, sizeof(hdr));

    /* ----- 第五步：写入算子步骤 ----- */
    uint16_t current_param_off = 0;
    uint16_t current_cname_off = 0;

    for (int i = 0; i < graph->num_nodes; i++) {
        const LnIRNode* node = &graph->nodes[i];
        ln_op_step_t step;
        memset(&step, 0, sizeof(step));

        step.opcode        = (uint8_t)node->op;
        step.target_device = (uint8_t)node->target_device;
        step.memcopy_flags = node->memcopy_flags;  /* 0=none, 1=CPU→NPU, 2=NPU→CPU */
        step.param_offset  = current_param_off;
        step.param_size    = (uint16_t)node->params_size;
        step.npu_blob_idx  = node->npu_blob_idx;   /* OP_NPU_DELEGATE: 0xFFFF=无 */

        /* 防御：检查节点 IO 槽位是否超出序列化格式限制 */
        if (node->num_inputs > LN_MAX_SERIAL_IO_SLOTS) {
            fprintf(stderr, "ERROR: Node '%s' has %d inputs > LN_MAX_SERIAL_IO_SLOTS(%d)\n",
                    node->name, node->num_inputs, LN_MAX_SERIAL_IO_SLOTS);
            free(result->data); free(result);
            return NULL;
        }
        if (node->num_outputs > LN_MAX_SERIAL_IO_SLOTS) {
            fprintf(stderr, "ERROR: Node '%s' has %d outputs > LN_MAX_SERIAL_IO_SLOTS(%d)\n",
                    node->name, node->num_outputs, LN_MAX_SERIAL_IO_SLOTS);
            free(result->data); free(result);
            return NULL;
        }

        step.num_inputs = (uint8_t)node->num_inputs;

        /* 初始化所有 I/O 槽位为 -1（哨兵：无输入/输出） */
        for (int s = 0; s < LN_MAX_SERIAL_IO_SLOTS; s++) {
            step.input_ids[s]  = -1;
            step.output_ids[s] = -1;
        }

        /* NOP 节点：跳过 I/O 填充（仅保留哨兵且 num_inputs=0） */
        if (node->op != OP_NOP) {
            for (int s = 0; s < node->num_inputs; s++)
                step.input_ids[s] = (int16_t)node->input_ids[s];
            for (int s = 0; s < node->num_outputs; s++)
                step.output_ids[s] = (int16_t)node->output_ids[s];
        } else {
            step.num_inputs = 0;
        }

        if (node->op == OP_CUSTOM && node->custom_name[0]) {
            step.custom_name_offset = current_cname_off;
            step.custom_name_len    = (uint16_t)strlen(node->custom_name);
            current_cname_off += (uint16_t)(strlen(node->custom_name) + 1);
        }

        bw_write(&bw, &step, sizeof(step));
        current_param_off += step.param_size;
    }

    /* 步骤段尾部对齐 */
    bw_align(&bw, LN_FILE_ALIGN);

    /* ----- 第六步：写入张量描述 ----- */
    for (int i = 0; i < graph->num_tensors; i++) {
        const LnIRTensor* irt = &graph->tensors[i];
        ln_tensor_desc_t desc;
        memset(&desc, 0, sizeof(desc));

        for (int d = 0; d < LN_MAX_TENSOR_DIM; d++)
            desc.shape[d] = irt->shape[d];
        desc.dtype          = irt->dtype;
        desc.is_constant    = irt->is_constant;
        desc.scale          = irt->scale;
        desc.zero_point     = irt->zero_point;
        desc.const_offset   = irt->const_offset;
        desc.const_size     = irt->const_size;
        desc.required_bytes = irt->required_bytes;

        bw_write(&bw, &desc, sizeof(desc));
    }
    bw_align(&bw, LN_FILE_ALIGN);

    /* ----- 第七步：写入参数 blob ----- */
    for (int i = 0; i < graph->num_nodes; i++) {
        const LnIRNode* node = &graph->nodes[i];
        if (node->params && node->params_size > 0) {
            bw_write(&bw, node->params, (uint32_t)node->params_size);
        }
    }
    bw_align(&bw, LN_FILE_ALIGN);

    /* ----- 第八步：写入自定义算子名称表 ----- */
    for (int i = 0; i < graph->num_nodes; i++) {
        const LnIRNode* node = &graph->nodes[i];
        if (node->op == OP_CUSTOM && node->custom_name[0]) {
            uint32_t len = (uint32_t)strlen(node->custom_name) + 1;
            bw_write(&bw, node->custom_name, len);
        }
    }
    bw_align(&bw, LN_FILE_ALIGN);

    /* ----- 第九步：写入常量数据 ----- */
    if (graph->const_blob && graph->const_blob_size > 0) {
        bw_write(&bw, graph->const_blob, (uint32_t)graph->const_blob_size);
    }
    bw_align(&bw, LN_FILE_ALIGN);

    /* ----- 第十步：写入内存复用计划（v2.3, plan_blob） ----- */
    if (plan_size > 0 && graph->plan_offsets) {
        bw_write(&bw, graph->plan_offsets, plan_size);
        bw_align(&bw, LN_FILE_ALIGN);
    }

    /* ----- 第十一步：写入设备表（v2.2 模型自描述） ----- */
    if (num_devices > 0) {
        bw_write(&bw, device_table, num_devices * sizeof(ln_device_info_t));
        bw_align(&bw, LN_FILE_ALIGN);
    }

    /* ----- 第十二步：写入 NPU delegate blobs（v2.4） ----- */
    if (graph->num_npu_blobs > 0) {
        /* 写入所有 entries */
        for (int i = 0; i < graph->num_npu_blobs; i++) {
            const LnIRNpuBlob* blob = &graph->npu_blobs[i];
            ln_npu_blob_entry_t entry;
            memset(&entry, 0, sizeof(entry));

            memcpy(entry.name, blob->name, 31);
            entry.name[31] = '\0';
            memcpy(entry.npu_compatible, blob->npu_compatible, 31);
            entry.npu_compatible[31] = '\0';
            entry.blob_size = blob->size;

            /* blob_offset: 所有 entries 之后的数据区偏移 */
            entry.blob_offset = (uint32_t)(graph->num_npu_blobs * sizeof(ln_npu_blob_entry_t));
            for (int j = 0; j < i; j++) {
                entry.blob_offset += graph->npu_blobs[j].size;
            }

            bw_write(&bw, &entry, sizeof(entry));
        }

        /* 写入所有 blob 数据 */
        for (int i = 0; i < graph->num_npu_blobs; i++) {
            const LnIRNpuBlob* blob = &graph->npu_blobs[i];
            bw_write(&bw, blob->data, blob->size);
        }
    }

    /* 用实际写入位置更新大小（含对齐填充） */
    result->size = bw.pos;

    return result;
}

/* =========================================================
 * 文件写入
 * ========================================================= */

ln_status_t ln_codegen_write_file(const ln_codegen_result_t* result, const char* filepath)
{
    if (!result || !filepath) return LN_ERR_NULL_PTR;

    FILE* f = fopen(filepath, "wb");
    if (!f) return LN_ERR_BAD_PARAM;

    size_t written = fwrite(result->data, 1, result->size, f);
    fclose(f);

    return (written == result->size) ? LN_OK : LN_ERR_BAD_PARAM;
}

void ln_codegen_result_free(ln_codegen_result_t* result)
{
    if (!result) return;
    free(result->data);
    free(result);
}
