/**
 * ln_types.h — LightNet 嵌入式端运行时核心类型定义（v2）
 *
 * 设计原则：
 *   - 纯 C99，零堆分配
 *   - 所有结构体为 flat 值类型，1 字节对齐（#pragma pack(1)）
 *   - 兼容 Cortex-M / RISC-V / PC 测试环境
 *   - Python 转换器按此布局直接生成二进制 .ln 文件
 *
 * 二进制布局（.ln 文件，所有段对齐到 LN_FILE_ALIGN = 64）：
 *   [ln_model_header_t]              80 字节（含 5 个段偏移量字段）
 *   [padding to 64-align]            补零到 128
 *   [ln_op_step_t  × num_steps]     48 字节/节点 (offset=128)
 *   [padding to 64-align]
 *   [ln_tensor_desc_t × num_tensors] 40 字节/张量
 *   [padding to 64-align]
 *   [params_blob   × params_size]    算子参数
 *   [padding to 64-align]
 *   [custom_names_blob × custom_names_size] 自定义算子名称（'\0' 分隔）
 *   [padding to 64-align]
 *   [const_blob    × consts_size]    权重/偏置
 *   [padding to 64-align]
 *   [plan_blob     × plan_size]      内存复用计划（v2.3）
 *   [padding to 64-align]
 *   [device_table  × num_devices]    设备表（v2.2）
 *   [padding to 64-align]
 *   [npu_blobs     × num_npu_blobs]  NPU delegate blob 段（v2.4）
 */

#ifndef LN_TYPES_H
#define LN_TYPES_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>    /* for memcpy in safe packed accessors */

#ifdef __cplusplus
extern "C" {
#endif

/*
 * 强制 1 字节对齐，确保 C 结构体布局和 Python struct.pack 完全一致。
 * MSVC: #pragma pack(1) ... #pragma pack()
 * GCC:  __attribute__((packed))
 */

#ifndef LN_FILE_ALIGN
#define LN_FILE_ALIGN  64   /* 所有段在文件中对齐到 64 字节 */
#endif

#if defined(_MSC_VER)
#pragma pack(push, 1)
#define LN_PACKED
#else
#pragma pack(1)
#define LN_PACKED __attribute__((packed))
#endif

/* =========================================================
 * 1. 常量 & 限制
 * ========================================================= */
#define LN_MAGIC            0x4C4E0002u   /* 'L','N', version 2 */
#define LN_MAX_TENSOR_DIM   4
#define LN_MAX_DIMS         4     /* 最大张量维度数（与 LN_MAX_TENSOR_DIM 对齐）*/
/*
 * 【序列化格式 IO 槽位设计说明】
 *
 *  LN_MAX_SERIAL_IO_SLOTS = 8  — ln_op_step_t 中每个节点的 input_ids[8]/output_ids[8]
 *  LN_MAX_IO_SLOTS      = 8  — 引擎运行时本地数组大小（与序列化格式一致）
 *
 *  历史：
 *    v2.0: 节点仅支持 4 个 IO 槽位（32 字节/节点）
 *    v2.1: 升级为 8 个槽位（48 字节/节点），以支持 BatchNorm、Concat 等多输入算子
 *
 *  注意：ln_model_header_t 中的 input_ids[4]/output_ids[4] 是**图级** I/O 槽位，
 *        用于记录整个模型的输入/输出 tensor ID，数量通常 ≤ 4。
 *        节点级的 I/O 槽位在 ln_op_step_t 中定义，数量为 LN_MAX_SERIAL_IO_SLOTS (=8)。
 *        运行时会安全复制（不超过 header 实际数组大小），见 ln_runtime.c 中 copy_slots 逻辑。
 *
 *  Python 工具（onnx_to_ln.py）序列化时必须使用 LN_MAX_SERIAL_IO_SLOTS = 8 写入节点，
 *  并在 header 中仅填写图级 I/O（最多 4 个）。
 */
#define LN_MAX_SERIAL_IO_SLOTS  8             /* 序列化格式 IO 槽位 */
#define LN_MAX_IO_SLOTS         8             /* 引擎运行时 IO 槽位（与序列化格式一致） */
#define LN_MAX_CUSTOM_KERNELS   32            /* 自定义 kernel 注册表上限 */
#define LN_MAX_ARENA_POOLS      4
#define LN_MAX_OPCODES          256
#define LN_MAX_CUSTOM_NAME      48

/* =========================================================
 * 2. 数据类型枚举
 * ========================================================= */
typedef enum {
    LN_DTYPE_FLOAT32 = 0,
    LN_DTYPE_FLOAT16 = 1,
    LN_DTYPE_INT32   = 2,
    LN_DTYPE_UINT8   = 3,
    LN_DTYPE_INT64   = 4,
    LN_DTYPE_INT8    = 9,
    LN_DTYPE_INT16   = 7,
} ln_dtype_t;

/* =========================================================
 * 2.1 dtype 字节宽度（嵌入式端和 PC 端共享）
 * ========================================================= */
static inline int ln_dtype_bytes(ln_dtype_t dtype) {
    switch (dtype) {
        case LN_DTYPE_FLOAT32:  return 4;
        case LN_DTYPE_FLOAT16:  return 2;
        case LN_DTYPE_INT32:    return 4;
        case LN_DTYPE_UINT8:    return 1;
        case LN_DTYPE_INT64:    return 8;
        case LN_DTYPE_INT16:    return 2;
        case LN_DTYPE_INT8:     return 1;
        default:                return 0;
    }
}

/* =========================================================
 * 3. 内存空间标识
 * ========================================================= */
typedef enum {
    MEM_UNKNOWN = 0,
    MEM_CPU_RAM = 1,
    MEM_NPU_RAM = 2,
    MEM_DDR     = 3,
    MEM_FLASH   = 4
} ln_mem_space_t;

/* =========================================================
 * 4. 设备标识
 * ========================================================= */
typedef enum {
    DEVICE_NONE = 0,
    DEVICE_CPU  = 1,
    DEVICE_NPU  = 2,
    DEVICE_DSP  = 3,
    DEVICE_GPU  = 4,
} ln_device_id_t;

/* =========================================================
 * 5. 算子操作码（与 TFLite BuiltinOperator 对齐）
 * ========================================================= */
typedef enum {
    OP_NOP            = 0,
    OP_ADD            = 1,
    OP_CONV2D         = 2,
    OP_RELU           = 3,
    OP_POOL2D         = 4,
    OP_MATMUL         = 5,
    OP_SOFTMAX        = 6,
    OP_CONCAT         = 7,
    OP_MEMCOPY        = 8,      /* 内部：跨设备数据搬运 */
    OP_MUL            = 9,
    OP_DEPTHWISE_CONV = 10,
    OP_RESHAPE        = 11,
    OP_PAD            = 12,
    OP_RELU6          = 13,
    OP_MEAN           = 14,
    OP_BATCHNORM      = 15,
    OP_CLIP           = 16,
    OP_TRANSPOSE      = 17,
    OP_SQUEEZE        = 18,
    OP_FULLY_CONNECTED = 19,
    OP_TANH           = 20,
    OP_SIGMOID        = 21,
    OP_SLICE          = 22,     /* Slice: 提取子张量 */
    OP_SPLIT          = 23,     /* Split: 沿轴分割 */
    OP_LEAKY_RELU     = 24,     /* LeakyReLU: x>0?x:alpha*x */
    OP_GEMM           = 25,     /* Gemm: alpha*A*B + beta*C */
    OP_GATHER         = 26,     /* Gather: 按索引选取 */
    OP_NPU_DELEGATE   = 27,     /* NPU delegate: 黑盒 blob 交由 NPU HAL 执行 */
    OP_CUSTOM         = 200,    /* 自定义算子：通过 custom_name 查找 kernel */
    OP_COUNT
} ln_opcode_t;

/* =========================================================
 * 6. OpStep — 执行计划中的一个算子节点（28 字节）
 * ========================================================= */
typedef struct {
    uint8_t  opcode;                         /* ln_opcode_t */
    uint8_t  target_device;                  /* ln_device_id_t — 运行时填写 */
    uint8_t  memcopy_flags;                  /* bitfield: [7:4]=src, [3:0]=dst mem_space */
    uint8_t  num_inputs;                     /* 有效输入数 */
    int16_t  input_ids[LN_MAX_SERIAL_IO_SLOTS];  /* 序列化格式 8 个槽位 (v2.1+) */
    int16_t  output_ids[LN_MAX_SERIAL_IO_SLOTS]; /* 有效输出数由 num_outputs 决定（存在扩展区）*/
    uint32_t param_offset;                   /* params_blob 内字节偏移 */
    uint16_t param_size;                     /* 参数大小 */
    uint16_t custom_name_offset;             /* custom_names_blob 内偏移；仅 OP_CUSTOM */
    uint16_t custom_name_len;                /* 自定义算子名称长度（含 '\0'）*/
    uint16_t npu_blob_idx;                   /* NPU delegate: blob 在 npu_blobs 段中的索引；0xFFFF=无 */
} LN_PACKED ln_op_step_t;   /* sizeof == 48 (v2.1+), was 32 in v2.0 */

/* memcopy_flags 编解码宏 */
#define LN_MC_MAKE(src,dst)  ((uint8_t)((((src) & 0x0F) << 4) | ((dst) & 0x0F)))
#define LN_MC_SRC(flags)     ((uint8_t)(((flags) >> 4) & 0x0F))
#define LN_MC_DST(flags)     ((uint8_t)((flags) & 0x0F))

/* =========================================================
 * 7. TensorDesc — 张量静态描述（40 字节）
 *    required_bytes：PC 端计算，嵌入式端用于 arena 分配
 * ========================================================= */
typedef struct {
    int32_t  shape[4];                       /* -1 = 该维度未使用；若实际维度>4 用扩展区 */
    uint8_t  dtype;                          /* ln_dtype_t */
    uint8_t  mem_space;                      /* ln_mem_space_t — PC 端建议，嵌入式端可覆盖 */
    uint8_t  is_constant;                    /* 1 = 常量（指向 const_blob）*/
    uint8_t  _pad;
    float    scale;                          /* 量化 scale; float32 时为 1.0 */
    int32_t  zero_point;                     /* 量化 zero point */
    uint32_t const_offset;                   /* const_blob 内偏移 */
    uint32_t const_size;                     /* 常量数据大小（字节）*/
    uint32_t required_bytes;                 /* ★ 运行时内存需求（字节）*/
} LN_PACKED ln_tensor_desc_t;  /* sizeof == 40 */

/* =========================================================
 * 8. TensorRuntime — 运行时张量位置（由 planner 填写）
 * ========================================================= */
typedef struct {
    uint8_t  arena_id;                       /* eng->arenas[] 索引，0xFF=常量（const_blob）*/
    uint8_t  _pad[3];
    uint32_t offset;                         /* arena 内字节偏移 */
} LN_PACKED ln_tensor_runtime_t;  /* sizeof == 8 */

/* =========================================================
 * 9. .ln 文件头（80 字节，所有段偏移量显式记录）
 *
 * 二进制布局（所有段对齐到 LN_FILE_ALIGN = 64）：
 *   [ln_model_header_t]            80 字节（本身对齐到 64）
 *   [ln_op_step_t  × num_steps] 对齐到 64
 *   [ln_tensor_desc_t × num_tensors] 对齐到 64
 *   [params_blob]                  对齐到 64
 *   [custom_names_blob]            对齐到 64
 *   [const_blob]                   对齐到 64
 *
 * 各段偏移量直接记录在 header 中，C 端加载时无需计算。
 * ========================================================= */
typedef struct {
    /* -- 基础信息（56 字节，与旧版兼容） -- */
    uint32_t magic;                          /* LN_MAGIC = 0x4C4E0002 */
    uint32_t version;                        /* 格式版本 = 2 */
    uint16_t num_steps;                      /* 算子数 */
    uint16_t num_tensors;                    /* 张量数 */
    uint32_t params_size;                    /* params_blob 大小 */
    uint32_t consts_size;                    /* const_blob 大小 */
    uint16_t num_inputs;                     /* 图级输入数 */
    uint16_t num_outputs;                    /* 图级输出数 */
    uint16_t custom_names_size;              /* 自定义算子名称表大小（字节）*/
    uint16_t flags;                          /* bit0: 1=有自定义算子 */
    int16_t  input_ids[4];                   /* 图级输入 tensor ID */
    int16_t  output_ids[4];                  /* 图级输出 tensor ID */
    uint32_t npu_blobs_offset;               /* npu_blobs 段起始偏移（0=无 NPU delegate） */

    /* -- v2.3: 内存复用计划（PC 端预计算 arena offset） -- */
    uint32_t plan_offset;                    /* plan_blob 起始偏移（0=无计划，sequential） */

    uint16_t num_npu_blobs;                  /* NPU blob 数量（0=无 NPU delegate） */
    uint16_t num_devices;                    /* 设备表条目数（0=旧格式，无设备信息） */

    /* -- 段偏移量（各偏移量均已对齐到 LN_FILE_ALIGN） -- */
    uint32_t steps_offset;        /* steps 段起始偏移 = sizeof(ln_model_header_t) */
    uint32_t tensors_offset;      /* tensors 段起始偏移 */
    uint32_t params_offset;       /* params_blob 段起始偏移 */
    uint32_t custom_names_offset; /* custom_names_blob 段起始偏移 */
    uint32_t const_offset;        /* const_blob 段起始偏移 */
    uint32_t devices_offset;      /* 设备表起始偏移（0=无设备表）*/
} LN_PACKED ln_model_header_t;  /* sizeof == 80 (pack(1)) */

/* 便捷的偏移量访问宏 */
#define LN_HEADER_SIZE  (sizeof(ln_model_header_t))  /* = 80 */
#define LN_STEPS_OFFSET(hdr)  ((hdr)->steps_offset)
#define LN_TENSORS_OFFSET(hdr) ((hdr)->tensors_offset)
#define LN_PARAMS_OFFSET(hdr)  ((hdr)->params_offset)
#define LN_CUSTOM_NAMES_OFFSET(hdr) ((hdr)->custom_names_offset)
#define LN_CONST_OFFSET(hdr)  ((hdr)->const_offset)
#define LN_NPU_BLOBS_OFFSET(hdr) ((hdr)->npu_blobs_offset)

/* =========================================================
 * 10. NpuBlobEntry — NPU delegate blob 描述（嵌入 .ln 文件的 npu_blobs 段）
 *
 * 每个 entry 后紧跟 blob 二进制数据。
 * npu_blobs 段布局：
 *   [ln_npu_blob_entry_t × num_npu_blobs]
 *   [blob_0 data]  (大小 = entry[0].blob_size)
 *   [blob_1 data]  ...
 * ========================================================= */

#define LN_NPU_BLOB_NAME_MAX    32
#define LN_NPU_COMPAT_MAX       32

typedef struct {
    char     name[LN_NPU_BLOB_NAME_MAX];          /* "conv1", "layer_3" ... */
    char     npu_compatible[LN_NPU_COMPAT_MAX];   /* "arm,ethos-u55", "canaan,k210-kpu" */
    uint32_t blob_size;                           /* blob 二进制大小 */
    uint32_t blob_offset;                         /* 相对于 npu_blobs 段起始的偏移 */
} LN_PACKED ln_npu_blob_entry_t;  /* sizeof == 72 */

/* NPU blob idx 哨兵值：表示该 op_step 不使用 NPU delegate */
#define LN_NPU_BLOB_NONE  0xFFFF

/* =========================================================
 * 10. DeviceInfo — 设备硬件描述（来自编译后的 DTS，写入 .ln header）
 * ========================================================= */

/* 设备能力标志位 */
#define LN_CAP_DMA    0x01   /* 支持 DMA 搬运 */
#define LN_CAP_CACHE  0x02   /* 支持 cache */
#define LN_CAP_FLOAT  0x04   /* 支持浮点 */
#define LN_CAP_SIMD   0x08   /* 支持 SIMD */

typedef struct {
    uint8_t  device_id;        /* ln_device_id_t */
    uint8_t  mem_space;        /* ln_mem_space_t */
    uint8_t  available;        /* 1=可用 */
    uint8_t  dma_channel;      /* DMA 通道号，0xFF=无 */
    uint32_t mem_base;         /* 物理基址 */
    uint32_t mem_size;         /* 容量（字节） */
    uint8_t  alignment;        /* 对齐要求 */
    uint8_t  arena_id;         /* 运行时 arena[] 索引（模型自描述闭环） */
    uint8_t  cap_flags;        /* LN_CAP_DMA | LN_CAP_CACHE | ... */
    uint8_t  _pad;
} LN_PACKED ln_device_info_t;  /* sizeof == 16 */

/* =========================================================
 * 11. Kernel 函数签名
 *
 * ctx: 指向 ln_engine_t 的只读指针，用于查询 tensor shape / dtype
 * step: 当前算子节点
 * inputs/outputs: 指向张量数据指针数组
 * params: 算子参数（从 params_blob 中读取）
 * ========================================================= */
struct ln_engine_t;  /* 前向声明 */
typedef void (*ln_kernel_func_t)(
    const struct ln_engine_t* ctx,
    const ln_op_step_t*       step,
    void* const*              inputs,
    void* const*              outputs,
    const void*               params
);

/* =========================================================
 * 安全访问 packed 结构体中的 4 字节字段（ARM 未对齐访问防御）
 *
 * 编译器在 #pragma pack(1) 下**可能**生成字节级访问代码，但这不是保证。
 * 这些包装函数强制通过 memcpy 访问，100% 安全。
 * ========================================================= */

/** 安全读取 ln_tensor_desc_t.const_offset（uint32_t @ offset 28, pack(1)） */
static inline uint32_t ln_desc_const_offset(const ln_tensor_desc_t* desc) {
    uint32_t v; memcpy(&v, (const uint8_t*)desc + offsetof(ln_tensor_desc_t, const_offset), sizeof(v)); return v;
}

/** 安全读取 ln_tensor_desc_t.required_bytes（uint32_t @ offset 36, pack(1)） */
static inline uint32_t ln_desc_required_bytes(const ln_tensor_desc_t* desc) {
    uint32_t v; memcpy(&v, (const uint8_t*)desc + offsetof(ln_tensor_desc_t, required_bytes), sizeof(v)); return v;
}

/** 安全读取 ln_tensor_desc_t.shape 到局部对齐数组 */
static inline void ln_desc_get_shape(const ln_tensor_desc_t* desc,
                                     int32_t shape[LN_MAX_TENSOR_DIM]) {
    memcpy(shape, desc->shape, sizeof(desc->shape));
}

/** 读取有效维度数（从 shape 数组，已做 memcpy 安全读取） */
static inline int ln_desc_ndim(const ln_tensor_desc_t* desc) {
    int32_t shape[LN_MAX_TENSOR_DIM];
    memcpy(shape, desc->shape, sizeof(desc->shape));
    int ndim = 0;
    for (int i = 0; i < LN_MAX_TENSOR_DIM; i++) {
        if (shape[i] <= 0) break;
        ndim++;
    }
    return ndim > 0 ? ndim : 1;
}

/** 计算张量元素总数（从 shape 数组，已做 memcpy 安全读取） */
static inline int32_t ln_desc_numel(const ln_tensor_desc_t* desc) {
    int32_t shape[LN_MAX_TENSOR_DIM];
    memcpy(shape, desc->shape, sizeof(desc->shape));
    int32_t n = 1;
    for (int i = 0; i < LN_MAX_TENSOR_DIM; i++) {
        if (shape[i] > 0) n *= shape[i];
    }
    return n;
}

/** 安全读取 ln_device_info_t.mem_base（uint32_t @ offset 4, pack(1)） */
static inline uint32_t ln_dev_mem_base(const ln_device_info_t* dev) {
    uint32_t v; memcpy(&v, (const uint8_t*)dev + offsetof(ln_device_info_t, mem_base), sizeof(v)); return v;
}

/** 安全读取 ln_device_info_t.mem_size（uint32_t @ offset 8, pack(1)） */
static inline uint32_t ln_dev_mem_size(const ln_device_info_t* dev) {
    uint32_t v; memcpy(&v, (const uint8_t*)dev + offsetof(ln_device_info_t, mem_size), sizeof(v)); return v;
}

/* =========================================================
 * 编译时对齐安全检查（ARM 未对齐访问防御）
 *
 * 验证所有 packed 结构体中 4 字节字段确实落在 4 字节边界上。
 * 如果将来有人修改字段顺序导致未对齐，编译器将报错：
 *   error: size of array 'LN_CHECK_xxx' is negative
 *
 * ARM 背景：
 *   Cortex-M0/M0+：不支持未对齐访问，ldr/str 在非 4N 地址上触发 HardFault
 *   Cortex-M3/M4/M7：普通 ldr/str 支持未对齐（性能惩罚），但 ldm/stm/vldr 不支持
 *   编译器在 #pragma pack(1) 下已知结构体被压缩，会自动生成安全的字节级访问代码，
 *   但如果字段的偏移不在自然对齐边界上，编译器必须使用 ldrb+orr 组合（慢 2-4x）。
 *   更关键的防御：这些断言确保即使 struct 被复制到自然对齐的局部变量，
 *   所有 4 字节字段仍在 4 字节边界上（因为 struct 布局本身保序）。
 * ========================================================= */
#define LN_CHECK_ALIGNED(struct_type, field) \
    typedef char LN_CHECK_##struct_type##_##field##_align[ \
        (offsetof(struct_type, field) % sizeof(((struct_type*)0)->field) == 0) ? 1 : -1 \
    ]

/* ln_tensor_desc_t: 混排 uint8_t 后紧跟 float/int32_t，是最脆弱的 struct */
LN_CHECK_ALIGNED(ln_tensor_desc_t, scale);
LN_CHECK_ALIGNED(ln_tensor_desc_t, zero_point);
LN_CHECK_ALIGNED(ln_tensor_desc_t, const_offset);
LN_CHECK_ALIGNED(ln_tensor_desc_t, const_size);
LN_CHECK_ALIGNED(ln_tensor_desc_t, required_bytes);

/* ln_tensor_runtime_t: uint8_t×4 之后 uint32_t offset */
LN_CHECK_ALIGNED(ln_tensor_runtime_t, offset);

/* ln_op_step_t: int16_t[8] ×2 之后 uint32_t 字段 */
LN_CHECK_ALIGNED(ln_op_step_t, param_offset);

/* ln_model_header_t: 段偏移量（运行时直接解引用） */
LN_CHECK_ALIGNED(ln_model_header_t, npu_blobs_offset);
LN_CHECK_ALIGNED(ln_model_header_t, plan_offset);
LN_CHECK_ALIGNED(ln_model_header_t, steps_offset);
LN_CHECK_ALIGNED(ln_model_header_t, tensors_offset);
LN_CHECK_ALIGNED(ln_model_header_t, params_offset);
LN_CHECK_ALIGNED(ln_model_header_t, custom_names_offset);
LN_CHECK_ALIGNED(ln_model_header_t, const_offset);
LN_CHECK_ALIGNED(ln_model_header_t, devices_offset);

/* ln_npu_blob_entry_t: uint32_t fields after char arrays */
LN_CHECK_ALIGNED(ln_npu_blob_entry_t, blob_size);
LN_CHECK_ALIGNED(ln_npu_blob_entry_t, blob_offset);

/* ln_device_info_t: uint8_t×4 之后 uint32_t mem_base/mem_size */
LN_CHECK_ALIGNED(ln_device_info_t, mem_base);
LN_CHECK_ALIGNED(ln_device_info_t, mem_size);

/* 恢复默认对齐 —— 后面的 struct 不需要 pack(1) */
#if defined(_MSC_VER)
#pragma pack(pop)
#else
#pragma pack()
#endif

/* =========================================================
 * 12. 自定义 Kernel 注册表（运行时数据结构，非序列化）
 *
 * 注意：此结构体不参与 .ln 文件序列化，使用平台默认对齐，
 * 确保函数指针 ln_kernel_func_t 在 ARM 上的自然对齐访问。
 * 不要在此添加 LN_PACKED。
 * ========================================================= */
typedef struct {
    char              name[LN_MAX_CUSTOM_NAME];
    ln_kernel_func_t  func;
} ln_custom_kernel_t;

/* =========================================================
 * 13. InferenceEngine — 顶级运行时上下文（默认对齐）
 *
 * 注意：此结构体不参与 .ln 文件序列化，使用平台默认对齐
 * 以确保函数指针和 void* 的访问性能/安全性。
 * ========================================================= */
typedef struct ln_engine_t {
    /* 模型数据指针（指向加载的 .ln 数据）*/
    const ln_op_step_t*     plan;
    uint16_t                num_steps;

    const ln_tensor_desc_t* tensor_descs;
    uint16_t                num_tensors;

    const uint8_t*          params_blob;
    const uint8_t*          const_blob;
    const char*             custom_names_blob;
    uint16_t                custom_names_size;

    /* 运行时张量位置（调用者提供数组，planner 填写）*/
    ln_tensor_runtime_t*    runtime;

    /* 内存 arena */
    void*                   arenas[LN_MAX_ARENA_POOLS];
    uint32_t                arena_sizes[LN_MAX_ARENA_POOLS];
    uint8_t                 arena_mem_spaces[LN_MAX_ARENA_POOLS]; /* mem_space per arena */

    /* 内存复用计划（v2.3, PC 端预计算 nullable） */
    const uint32_t*         plan_offsets;   /* plan[tensor_id] = arena_offset */

    /* Kernel 分发表 */
    ln_kernel_func_t        kernel_table[LN_MAX_OPCODES];

    /* 自定义 kernel 注册表 */
    ln_custom_kernel_t*     custom_kernels;
    uint16_t                num_custom_kernels;   /* 已注册数量 */
    uint16_t                max_custom_kernels;   /* 注册表容量（由 setter 设置）*/

    /* 设备信息（来自 DTS 编译期常量）*/
    const ln_device_info_t* devices;
    uint16_t                num_devices;     /* 从 .ln header 解析 (uint16 to match header) */
    uint8_t                 _pad_dev;

    /* NPU delegate blobs */
    const ln_npu_blob_entry_t* npu_blobs;    /* 指向 .ln 内存中的 npu_blobs 段 */
    uint16_t                   num_npu_blobs;

    /* 图级 I/O */
    uint16_t                num_inputs;
    uint16_t                num_outputs;
    int16_t                 input_ids[LN_MAX_IO_SLOTS];
    int16_t                 output_ids[LN_MAX_IO_SLOTS];

    /* v3: prepare/eval 状态 */
    uint8_t                 prepared;        /* set after ln_engine_prepare() succeeds */
    uint8_t                 _pad2[3];
} ln_engine_t;

/* =========================================================
 * 14. 状态码
 *
 * 统一错误码体系。PC 端（编译/优化/codegen）和嵌入式端（运行时）
 * 共用同一枚举，保证错误码可追踪、可传播、可日志。
 *
 * 命名约定：
 *   - LN_OK = 0（成功）
 *   - LN_ERR_*  < 0（错误），从 -1 开始编号
 *   - 新增错误码在线性序列末尾追加，永不重用已废弃的编号
 *
 * 分组：
 *   -1 ~ -9   基础错误（内存、类型、参数）
 *   -10 ~ -19 图操作错误（拓扑、形状、约束）
 *   -20 ~ -29 Pass/优化错误
 * ========================================================= */
typedef enum {
    /* --- 基础错误 (-1 ~ -9) --- */
    LN_OK              =  0,
    LN_ERR_BAD_MAGIC   = -1,   /* 模型文件魔数不匹配 */
    LN_ERR_OOM         = -2,   /* 内存不足 */
    LN_ERR_BAD_OPCODE  = -3,   /* 未知算子类型 */
    LN_ERR_NO_KERNEL   = -4,   /* 算子无对应 kernel */
    LN_ERR_BAD_TENSOR  = -5,   /* 张量不存在/损坏 */
    LN_ERR_BAD_PARAM   = -6,   /* 参数错误/不兼容 */
    LN_ERR_CUSTOM_NAME = -7,   /* 自定义算子名称错误 */
    LN_ERR_NULL_PTR    = -8,   /* 空指针 */
    LN_ERR_RANGE       = -9,   /* 索引/范围越界 */

    /* --- 图操作错误 (-10 ~ -19) --- */
    LN_ERR_TOPO_SORT   = -10,  /* 拓扑排序失败（图中存在环） */
    LN_ERR_SHAPE_INFER = -11,  /* 形状推断失败（维度不兼容） */
    LN_ERR_IO_SLOTS    = -12,  /* IO 槽位溢出（超出 LN_MAX_OP_INPUTS 等） */
    LN_ERR_CONSTRAINT  = -13,  /* 图结构约束违反（如节点被依赖时不可删除） */
    LN_ERR_DUPLICATE   = -14,  /* 重复注册（Pass/Pattern/算子名冲突） */

    /* --- Pass / 优化错误 (-20 ~ -29) --- */
    LN_ERR_PASS_FAILED = -20,  /* Pass 执行失败 */
    LN_ERR_NOT_FOUND   = -21,  /* 查找失败（Pass/Pattern 未注册） */
} ln_status_t;

#ifdef __cplusplus
}
#endif

#endif /* LN_TYPES_H */
