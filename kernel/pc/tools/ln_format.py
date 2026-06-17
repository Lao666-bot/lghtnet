#!/usr/bin/env python3
"""
ln_format.py — LightNet .ln 文件格式 Python 定义（v2.4）

二进制布局（与 C ln_types.h 完全一致，使用 #pragma pack(1)）：
  [ln_model_header_t]              80 字节（各段偏移量显式记录）
  [ln_op_step_t  × num_steps]     对齐到 64
  [ln_tensor_desc_t × num_tensors] 对齐到 64
  [params_blob]                    对齐到 64
  [custom_names_blob]              对齐到 64，'\0' 分隔
  [const_blob]                     对齐到 64
  [plan_blob     × plan_size]      内存复用计划（v2.3）
  [device_table  × num_devices]    设备表（v2.2）
  [npu_blobs    × num_npu_blobs] NPU delegate blob 段（v2.4）

用法：
  model = LnModel()
  model.add_tensor(...)
  model.add_step(...)
  model.add_npu_blob("conv1", "arm,ethos-u55", blob_bytes)
  model.write("model.ln")
"""

import sys

def ALIGN_UP(n: int, align: int = 64) -> int:
    """向上对齐到 align 的倍数。"""
    return (n + align - 1) & ~(align - 1)

import struct
from typing import List, Dict, Optional, Tuple

# ── 常量 ────────────────────────────────────────────────────────────────────

LN_MAGIC = 0x4C4E0002  # 'LN', version 2
LN_MAX_TENSOR_DIM = 4
# 序列化格式 IO 槽位（与 C 端 ln_types.h 中的 LN_MAX_SERIAL_IO_SLOTS 一致）
# v2.0: 4 槽（32 字节/节点）
# v2.1: 8 槽（48 字节/节点）——支持 BatchNorm 等多输入算子
LN_MAX_IO_SLOTS = 8        # 每个 op_step 的 I/O 槽位数
LN_HDR_IO_SLOTS  = 4       # 模型头中 input_ids/output_ids 槽位数

# 数据类型
DTYPE_FLOAT32 = 0
DTYPE_FLOAT16 = 1
DTYPE_INT32   = 2
DTYPE_UINT8   = 3
DTYPE_INT64   = 4
DTYPE_INT8    = 9
DTYPE_INT16   = 7

# 内存空间
MEM_UNKNOWN = 0
MEM_CPU_RAM = 1
MEM_NPU_RAM = 2
MEM_DDR     = 3
MEM_FLASH   = 4

# 算子操作码
OP_NOP              = 0
OP_ADD              = 1
OP_CONV2D           = 2
OP_RELU             = 3
OP_POOL2D           = 4
OP_MATMUL           = 5
OP_SOFTMAX          = 6
OP_CONCAT           = 7
OP_MEMCOPY          = 8
OP_MUL              = 9
OP_DEPTHWISE_CONV   = 10
OP_RESHAPE          = 11
OP_PAD              = 12
OP_RELU6            = 13
OP_MEAN             = 14
OP_BATCHNORM        = 15
OP_CLIP             = 16
OP_TRANSPOSE        = 17
OP_SQUEEZE          = 18
OP_FULLY_CONNECTED  = 19
OP_TANH             = 20
OP_SIGMOID          = 21
OP_SLICE            = 22
OP_SPLIT            = 23
OP_LEAKY_RELU       = 24
OP_GEMM             = 25
OP_GATHER           = 26
OP_NPU_DELEGATE   = 27     # NPU delegate: 黑盒 blob 交由 NPU HAL 执行
OP_CUSTOM           = 200

# ONNX op -> LightNet opcode 映射
ONNX_OP_MAP = {
    "Conv":              OP_CONV2D,
    "ConvTranspose":     OP_CONV2D,  # 暂用 Conv2D 代替
    "Relu":              OP_RELU,
    "Relu6":             OP_RELU6,
    "Clip":              OP_CLIP,
    "Add":               OP_ADD,
    "Mul":               OP_MUL,
    "MaxPool":           OP_POOL2D,
    "AveragePool":       OP_POOL2D,
    "GlobalAveragePool": OP_MEAN,
    "Softmax":           OP_SOFTMAX,
    "Reshape":           OP_RESHAPE,
    "Transpose":         OP_TRANSPOSE,
    "Squeeze":           OP_SQUEEZE,
    "Concat":            OP_CONCAT,
    "MatMul":            OP_MATMUL,
    "Gemm":              OP_GEMM,
    "BatchNormalization": OP_BATCHNORM,
    "Pad":               OP_PAD,
    "Tanh":              OP_TANH,
    "Sigmoid":           OP_SIGMOID,
    "LeakyRelu":         OP_LEAKY_RELU,
    "Slice":             OP_SLICE,
    "Split":             OP_SPLIT,
    "Gather":            OP_GATHER,
    "Elu":               OP_CUSTOM,
    "Selu":              OP_CUSTOM,
    "PRelu":             OP_CUSTOM,
}

# NPU blob idx 哨兵值
NPU_BLOB_NONE = 0xFFFF

# ── 结构体打包 / 解包 ────────────────────────────────────────────────────────

def pack_header(h: Dict) -> bytes:
    """
    h = {
        "magic":               0x4C4E0002,
        "version":             2,
        "num_steps":           int,
        "num_tensors":         int,
        "params_size":         int,
        "consts_size":         int,
        "num_inputs":          int,
        "num_outputs":         int,
        "custom_names_size":   int,
        "flags":               0,
        "input_ids":           [int, int, int, int],
        "output_ids":          [int, int, int, int],
        "npu_blobs_offset":   int,   # v2.4: npu_blobs 段偏移
        "plan_offset":         int,   # v2.3: 内存复用计划
        "num_npu_blobs":      int,   # v2.4: NPU blob 数量
        "num_devices":         int,   # v2.2: 设备表条目数
        "steps_offset":        int,
        "tensors_offset":      int,
        "params_offset":       int,
        "custom_names_offset": int,
        "const_offset":        int,
        "devices_offset":      int,
    }
    Format "<IIHHIIHHHH4h4hIIHHIIIIII" = 30 items, 80 bytes:
      I        magic               4
      I        version             4
      H        num_steps           2
      H        num_tensors         2
      I        params_size         4
      I        consts_size         4
      H        num_inputs          2
      H        num_outputs         2
      H        custom_names_size   2
      H        flags               2
      4h       input_ids[4]       8
      4h       output_ids[4]      8
      I        npu_blobs_offset   4
      I        plan_offset         4
      H        num_npu_blobs      2
      H        num_devices         2
      I        steps_offset        4
      I        tensors_offset      4
      I        params_offset       4
      I        custom_names_offset 4
      I        const_offset        4
      I        devices_offset      4
                                        80
    """
    return struct.pack(
        "<IIHHIIHHHH4h4hIIHHIIIIII",
        h["magic"],
        h["version"],
        h["num_steps"],
        h["num_tensors"],
        h["params_size"],
        h["consts_size"],
        h["num_inputs"],
        h["num_outputs"],
        h["custom_names_size"],
        h.get("flags", 0),
        *h["input_ids"],
        *h["output_ids"],
        h.get("npu_blobs_offset", 0),
        h.get("plan_offset", 0),
        h.get("num_npu_blobs", 0),
        h.get("num_devices", 0),
        h["steps_offset"],
        h["tensors_offset"],
        h["params_offset"],
        h["custom_names_offset"],
        h["const_offset"],
        h.get("devices_offset", 0),
    )

def pack_op_step(s: Dict) -> bytes:
    """
    s = {
        "opcode":       int,
        "target_device": int,
        "memcopy_flags": int,
        "num_inputs":   int,
        "input_ids":    [int, ...],
        "output_ids":   [int, ...],
        "param_offset": int,
        "param_size":   int,
        "custom_name_offset": int,
        "custom_name_len":    int,
        "npu_blob_idx": int,     # v2.4: NPU delegate blob 索引；0xFFFF=无
    }
    """
    return struct.pack(
        "<BBBB8h8hIHHHH",   # v2.4: 最后一个 H = npu_blob_idx（替代 _pad2）
        s["opcode"],
        s.get("target_device", 0),
        s.get("memcopy_flags", 0),
        s.get("num_inputs", 0),
        *s["input_ids"],
        *s["output_ids"],
        s.get("param_offset", 0),
        s.get("param_size", 0),
        s.get("custom_name_offset", 0),
        s.get("custom_name_len", 0),
        s.get("npu_blob_idx", NPU_BLOB_NONE),
    )

def pack_tensor_desc(t: Dict) -> bytes:
    """
    t = {
        "shape":          [int, int, int, int],
        "dtype":          int,
        "mem_space":      int,
        "is_constant":    int,
        "scale":          float,
        "zero_point":     int,
        "const_offset":   int,
        "const_size":     int,
        "required_bytes": int,
    }
    """
    return struct.pack(
        "<4iBBBbfiIII",
        *t["shape"],
        t["dtype"],
        t.get("mem_space", MEM_CPU_RAM),
        t.get("is_constant", 0),
        0,  # _pad
        t.get("scale", 1.0),
        t.get("zero_point", 0),
        t.get("const_offset", 0),
        t.get("const_size", 0),
        t.get("required_bytes", 0),
    )

def pack_npu_blob_entry(e: Dict) -> bytes:
    """
    e = {
        "name":           str,           # max 31 chars + '\0'
        "npu_compatible": str,           # max 31 chars + '\0'
        "blob_size":      int,
        "blob_offset":    int,           # 相对于 npu_blobs 段起始
    }
    sizeof(ln_npu_blob_entry_t) = 72:
        name[32] + npu_compatible[32] + blob_size(4) + blob_offset(4)
    """
    name = e["name"].encode("utf-8")[:31]
    name = name + b"\x00" * (32 - len(name))
    compat = e["npu_compatible"].encode("utf-8")[:31]
    compat = compat + b"\x00" * (32 - len(compat))
    return struct.pack(
        "<32s32sII",
        name,
        compat,
        e["blob_size"],
        e["blob_offset"],
    )

# ── 内存需求计算 ────────────────────────────────────────────────────────

def calc_required_bytes(shape: List[int], dtype: int) -> int:
    """计算张量所需内存字节数。"""
    if not shape or all(s <= 0 for s in shape):
        return 0
    nelem = 1
    for s in shape:
        if s > 0:
            nelem *= s
    dtype_size = {
        DTYPE_FLOAT32: 4,
        DTYPE_FLOAT16: 2,
        DTYPE_INT32:   4,
        DTYPE_UINT8:   1,
        DTYPE_INT8:    1,
        DTYPE_INT16:   2,
        DTYPE_INT64:   8,
    }.get(dtype, 4)
    return nelem * dtype_size


# ── LnModel：内存中的模型表示 ────────────────────────────────────────────

class LnModel:
    """
    内存中的 LightNet 模型，可序列化为 .ln 文件。

    使用方式：
        model = LnModel()
        tid = model.add_tensor("input", [1,3,32,32], DTYPE_FLOAT32)
        model.add_npu_blob("conv1", "arm,ethos-u55", vela_blob_bytes)
        ...
        model.add_step(OP_CONV2D, [tid], [tid_out], params, npu_blob_idx=0)
        model.write("model.ln")
    """

    def __init__(self):
        self.steps: List[Dict] = []
        self.tensors: List[Dict] = []
        self.tensor_name_to_id: Dict[str, int] = {}
        self.params_blob = bytearray()
        self.const_blob = bytearray()
        self.custom_names: List[str] = []
        self.custom_names_blob = b""
        self.input_ids: List[int] = []
        self.output_ids: List[int] = []
        # v2.4: NPU delegate blobs
        self.npu_blobs: List[Tuple[str, str, bytes]] = []  # (name, npu_compatible, blob_bytes)
        # v2.4: 内存复用计划 (plan_offsets)
        self.plan_blob = bytearray()

    def add_tensor(self,
                      name: str,
                      shape: List[int],
                      dtype: int,
                      is_constant: bool = False,
                      data: Optional[bytes] = None) -> int:
        """
        添加一个张量描述，返回 tensor_id。
        is_constant=True 时，data 会被追加到 const_blob。
        """
        tid = len(self.tensors)
        self.tensor_name_to_id[name] = tid

        required = calc_required_bytes(shape, dtype)

        t = {
            "name":          name,
            "shape":         (shape + [0] * (LN_MAX_TENSOR_DIM - len(shape)))[:LN_MAX_TENSOR_DIM],
            "dtype":         dtype,
            "mem_space":     MEM_CPU_RAM,
            "is_constant":   1 if is_constant else 0,
            "scale":         1.0,
            "zero_point":    0,
            "const_offset":  0,
            "const_size":    0,
            "required_bytes": required,
        }

        if is_constant and data is not None:
            t["const_offset"] = len(self.const_blob)
            t["const_size"]   = len(data)
            self.const_blob.extend(data)

        self.tensors.append(t)
        return tid

    def add_npu_blob(self,
                         name: str,
                         npu_compatible: str,
                         blob_bytes: bytes) -> int:
        """
        添加一个 NPU delegate blob，返回 blob_idx。
        name: 与 op_step 中的算子名称对应（如 "conv1"）
        npu_compatible: NPU compatible 字符串（如 "arm,ethos-u55"）
        blob_bytes: vela 生成的 NPU 指令流二进制
        """
        idx = len(self.npu_blobs)
        self.npu_blobs.append((name, npu_compatible, blob_bytes))
        return idx

    def add_step(self,
                 opcode: int,
                 input_tids: List[int],
                 output_tids: List[int],
                 params: Optional[bytes] = None,
                 custom_name: Optional[str] = None,
                 npu_blob_idx: int = NPU_BLOB_NONE) -> int:
        """
        添加一个执行步骤，返回 step_id。
        npu_blob_idx: NPU delegate blob 索引；默认 NPU_BLOB_NONE（无 blob）
        """
        sid = len(self.steps)

        param_offset = 0
        param_size = 0
        if params is not None and len(params) > 0:
            param_offset = len(self.params_blob)
            param_size = len(params)
            self.params_blob.extend(params)

        custom_name_offset = 0
        custom_name_len = 0
        if custom_name is not None:
            if custom_name in self.custom_names:
                idx = self.custom_names.index(custom_name)
            else:
                self.custom_names.append(custom_name)

        # 构建 input_ids / output_ids 数组（固定长度 LN_MAX_IO_SLOTS = 8, v2.1+）
        input_ids = (input_tids + [-1] * LN_MAX_IO_SLOTS)[:LN_MAX_IO_SLOTS]
        output_ids = (output_tids + [-1] * LN_MAX_IO_SLOTS)[:LN_MAX_IO_SLOTS]

        step = {
            "opcode":          opcode,
            "target_device":   0,
            "memcopy_flags":   0,
            "num_inputs":      len(input_tids),
            "input_ids":       input_ids,
            "output_ids":      output_ids,
            "param_offset":    param_offset,
            "param_size":      param_size,
            "custom_name_offset": custom_name_offset,
            "custom_name_len":    custom_name_len,
            "custom_name":     custom_name,  # 辅助字段，序列化时处理
            "npu_blob_idx":   npu_blob_idx,
        }
        self.steps.append(step)
        return sid

    def _build_custom_names_blob(self) -> bytes:
        """构建自定义算子名称表（'\0' 分隔，末尾加 '\0'）。"""
        blob = b""
        for name in self.custom_names:
            blob += name.encode("utf-8") + b"\x00"
        return blob

    def _update_custom_name_offsets(self, blob: bytes):
        """根据 custom_names_blob 更新每个 step 的 custom_name_offset/len。"""
        for step in self.steps:
            cn = step.get("custom_name")
            if cn is None:
                continue
            offset = 0
            for name in self.custom_names:
                if name == cn:
                    step["custom_name_offset"] = offset
                    step["custom_name_len"] = len(name) + 1  # 含 '\0'
                    break
                offset += len(name) + 1

    def set_inputs(self, tids: List[int]):
        self.input_ids = tids[:LN_HDR_IO_SLOTS]

    def set_outputs(self, tids: List[int]):
        self.output_ids = tids[:LN_HDR_IO_SLOTS]

    def set_devices(self, devices: List[dict]):
        """设置设备表。每个 dict: {device_id, mem_space, mem_base, mem_size, alignment, dma_channel}"""
        self.devices = devices

    def _build_plan(self):
        """v2.4: 生成内存复用计划 (sequential bump allocator per mem_space).
        
        每个非 constant 张量按 mem_space 分组，连续分配 arena_offset。
        输出: self.plan_blob = packed uint32_t[N] 数组。
        """
        import struct
        n = len(self.tensors)
        offsets = [0] * n
        used = {}  # mem_space → current offset

        for t in self.tensors:
            if not t.get("is_constant", 0) and t["required_bytes"] > 0:
                ms = t.get("mem_space", 0)
                cur = used.get(ms, 0)
                align = 4  # default CPU alignment
                cur = (cur + align - 1) & ~(align - 1)
                offsets[t["name"]] = cur  # store by name for later lookup
                used[ms] = cur + t["required_bytes"]

        # Pack as uint32_t array, one entry per tensor (ordered by tensor_id)
        self.plan_blob = bytearray()
        tid = 0
        for t in self.tensors:
            if t.get("is_constant", 0):
                self.plan_blob.extend(struct.pack("<I", 0))
            else:
                self.plan_blob.extend(struct.pack("<I", offsets.get(t["name"], 0)))
            tid += 1

    def write(self, path: str):
        """
        序列化为 .ln 文件。
        所有段对齐到 LN_FILE_ALIGN (64 字节）。
        """
        LN_ALIGN = 64

        # 构建自定义算子名称表
        self.custom_names_blob = self._build_custom_names_blob()
        self._update_custom_name_offsets(self.custom_names_blob)

        # 各段大小
        header_size  = 80                     # ln_model_header_t = 80
        steps_size   = len(self.steps) * 48     # v2.4: 48 bytes/step
        tensors_size = len(self.tensors) * 40
        params_size  = len(self.params_blob)
        custom_size  = len(self.custom_names_blob)
        consts_size  = len(self.const_blob)

        # 设备表（v2.2）
        devices = getattr(self, 'devices', None) or []
        devices_bytes = b""
        for dev in devices:
            devices_bytes += struct.pack(
                "<BBBBIIBBBB",  # ln_device_info_t: 16 bytes packed  (v2.4 fix)
                dev.get("device_id", 0),
                dev.get("mem_space", 0),
                dev.get("available", 1),
                dev.get("dma_channel", 0xFF),
                dev.get("mem_base", 0),
                dev.get("mem_size", 0),
                dev.get("alignment", 4),
                dev.get("arena_id", 0),
                dev.get("cap_flags", 0),
                0,  # _pad
            )
        num_devices = len(devices)
        devices_size = len(devices_bytes)

        # NPU blobs 段（v2.4）
        # 布局: [entries (72B × N)] [blob_0 data] [blob_1 data] ...
        num_npu_blobs = len(self.npu_blobs)
        entries_total = num_npu_blobs * 72  # sizeof(ln_npu_blob_entry_t)

        # 计算每个 blob 的数据偏移（数据区紧接 entries）
        npu_blobs_data = b""
        blob_offsets = []
        data_off = entries_total
        for name, compat, blob_bytes in self.npu_blobs:
            blob_offsets.append(data_off)
            npu_blobs_data += blob_bytes
            data_off += len(blob_bytes)

        # 构建 entries
        npu_blobs_entries = b""
        for i, (name, compat, blob_bytes) in enumerate(self.npu_blobs):
            entry = pack_npu_blob_entry({
                "name": name,
                "npu_compatible": compat,
                "blob_size": len(blob_bytes),
                "blob_offset": blob_offsets[i],
            })
            npu_blobs_entries += entry

        npu_blobs_size = entries_total + len(npu_blobs_data)

        # 各段对齐后的偏移量
        steps_offset        = ALIGN_UP(header_size,                 LN_ALIGN)
        tensors_offset     = ALIGN_UP(steps_offset   + steps_size,   LN_ALIGN)
        params_offset      = ALIGN_UP(tensors_offset + tensors_size, LN_ALIGN)
        custom_names_offset = ALIGN_UP(params_offset + params_size,  LN_ALIGN)
        const_offset       = ALIGN_UP(custom_names_offset + custom_size, LN_ALIGN)

        # v2.4: 生成内存复用计划
        plan_size = 0
        plan_offset = 0
        if len(self.tensors) > 0:
            self._build_plan()
            plan_size = len(self.plan_blob)
            plan_offset = ALIGN_UP(const_offset + consts_size, LN_ALIGN)

        plan_offset_cur    = ALIGN_UP(const_offset + consts_size, LN_ALIGN)
        devices_offset     = ALIGN_UP(plan_offset_cur + plan_size, LN_ALIGN) if num_devices > 0 else 0
        npu_blobs_offset   = ALIGN_UP(
            (devices_offset + devices_size) if num_devices > 0 else (plan_offset_cur + plan_size),
            LN_ALIGN
        ) if num_npu_blobs > 0 else 0

        total_size = (npu_blobs_offset + npu_blobs_size) if num_npu_blobs > 0 else \
                     ((devices_offset + devices_size) if num_devices > 0 else (plan_offset_cur + plan_size))

        # 构建 header（含偏移量）
        input_ids  = (self.input_ids  + [-1] * LN_HDR_IO_SLOTS)[:LN_HDR_IO_SLOTS]
        output_ids = (self.output_ids + [-1] * LN_HDR_IO_SLOTS)[:LN_HDR_IO_SLOTS]

        header = pack_header({
            "magic":               LN_MAGIC,
            "version":             2,
            "num_steps":           len(self.steps),
            "num_tensors":        len(self.tensors),
            "params_size":         params_size,
            "consts_size":        consts_size,
            "num_inputs":         len(self.input_ids),
            "num_outputs":        len(self.output_ids),
            "custom_names_size":  custom_size,
            "flags":              1 if self.custom_names else 0,
            "input_ids":          input_ids,
            "output_ids":         output_ids,
            "npu_blobs_offset": npu_blobs_offset,
            "plan_offset":        plan_offset,
            "num_npu_blobs":    num_npu_blobs,
            "num_devices":        num_devices,
            "steps_offset":       steps_offset,
            "tensors_offset":     tensors_offset,
            "params_offset":      params_offset,
            "custom_names_offset": custom_names_offset,
            "const_offset":       const_offset,
            "devices_offset":     devices_offset,
        })

        # 构建 steps / tensors 段
        steps_bytes = b"".join(pack_op_step(s) for s in self.steps)
        tensors_bytes = b"".join(pack_tensor_desc(t) for t in self.tensors)

        # 拼接（中间用 \x00 填充对齐）
        def pad_to(buf: bytes, size: int) -> bytes:
            return buf + b"\x00" * (size - len(buf))

        with open(path, "wb") as f:
            f.write(pad_to(header, steps_offset))               # header + pad
            f.write(pad_to(steps_bytes, tensors_offset - steps_offset))
            f.write(pad_to(tensors_bytes, params_offset - tensors_offset))
            f.write(pad_to(self.params_blob, custom_names_offset - params_offset))
            f.write(pad_to(self.custom_names_blob, const_offset - custom_names_offset))
            f.write(self.const_blob)
            if plan_size > 0:
                f.write(pad_to(bytes(self.plan_blob),
                               (devices_offset if num_devices > 0 else (npu_blobs_offset if num_npu_blobs > 0 else plan_offset + plan_size)) - plan_offset))
            if num_devices > 0:
                f.write(pad_to(devices_bytes, devices_offset - const_offset - consts_size))
            if num_npu_blobs > 0:
                # 填充 npu_blobs 段之前的空隙
                prev_end = (devices_offset + devices_size) if num_devices > 0 \
                           else (const_offset + consts_size)
                gap = npu_blobs_offset - prev_end
                f.write(b"\x00" * gap)
                f.write(npu_blobs_entries)
                f.write(npu_blobs_data)

        print(f"[LnModel] 写入 {path}  (total {total_size} B)")
        print(f"  header:      {header_size} B  (对齐后从 0 到 {steps_offset})")
        print(f"  steps:       {steps_size} B  (offset {steps_offset})")
        print(f"  tensors:     {tensors_size} B  (偏移 {tensors_offset})")
        print(f"  params:      {params_size} B  (偏移 {params_offset})")
        print(f"  custom_names:{custom_size} B  (偏移 {custom_names_offset})")
        print(f"  consts:      {consts_size} B  (偏移 {const_offset})")
        if num_devices > 0:
            print(f"  devices:     {devices_size} B  (偏移 {devices_offset})")
        if num_npu_blobs > 0:
            print(f"  npu_blobs:  {npu_blobs_size} B  (偏移 {npu_blobs_offset}, {num_npu_blobs} blobs)")

    @classmethod
    def read(cls, path: str) -> "LnModel":
        """从 .ln 文件加载（用于验证）。"""
        model = cls()
        with open(path, "rb") as f:
            data = f.read()

        # 解析 header（80 字节，含偏移量）
        # Format: "<IIHHIIHHHH4h4hIIHHIIIIII" = 28 elements
        h = struct.unpack_from("<IIHHIIHHHH4h4hIIHHIIIIII", data, 0)
        num_steps   = h[2]
        num_tensors = h[3]
        params_size = h[4]
        consts_size = h[5]
        custom_size = h[8]
        npu_blobs_off = h[18]  # npu_blobs_offset
        num_npu_blobs  = h[20]  # num_npu_blobs

        # 解析 steps（48 字节/节点, v2.4）
        offset = h[22]  # steps_offset
        for i in range(num_steps):
            s = struct.unpack_from("<BBBB8h8hIHHHH", data, offset)
            offset += 48
        # 解析 tensors
        offset = h[23]  # tensors_offset
        for i in range(num_tensors):
            t = struct.unpack_from("<4iBBBbfiIII", data, offset)
            offset += 40
        # 读取 params
        params_blob = data[h[24] : h[24] + params_size]
        # 读取 custom_names
        custom_names_blob = data[h[25] : h[25] + custom_size]
        # 读取 consts
        const_blob = data[h[26] : h[26] + consts_size]

        # v2.4: 读取 npu_blobs
        if num_npu_blobs > 0 and npu_blobs_off > 0:
            blob_data = data[npu_blobs_off:]
            for i in range(num_npu_blobs):
                entry = struct.unpack_from("<32s32sII", blob_data, i * 72)
                name = entry[0].rstrip(b"\x00").decode("utf-8", errors="replace")
                compat = entry[1].rstrip(b"\x00").decode("utf-8", errors="replace")
                blob_size = entry[2]
                blob_off  = entry[3]
                print(f"  npu_blob[{i}]: name={name}, compat={compat}, size={blob_size}")

        print(f"[LnModel.read] 加载 {path}: "
              f"{num_steps} ops, {num_tensors} tensors, "
              f"params={params_size}B, consts={consts_size}B, "
              f"npu_blobs={num_npu_blobs}")
        return model


# ── 测试 ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 构建一个简单模型：Input → Conv2D → ReLU → Output
    model = LnModel()

    # 张量（v2.4 演示：NPU delegate + CPU fallback 混合模型）
    tid_in  = model.add_tensor("input", [1, 3, 32, 32], DTYPE_FLOAT32)
    tid_w   = model.add_tensor("conv_weight", [16, 3, 3, 3], DTYPE_FLOAT32,
                               is_constant=True, data=b"\x00" * (16*3*3*3*4))
    tid_rl  = model.add_tensor("fused_conv_relu_out", [1, 16, 32, 32], DTYPE_FLOAT32)
    tid_out = model.add_tensor("output", [1, 16, 32, 32], DTYPE_FLOAT32)

    # 模拟：vela 编译生成 NPU delegate blob（64 字节假指令流）
    fake_blob = b"\xDE\xAD\xBE\xEF" + b"\x00" * 60
    blob_idx = model.add_npu_blob("fused_conv_relu", "arm,ethos-u55", fake_blob)

    # 步骤：Conv2D+ReLU 融合为 NPU delegate（opaque blob）
    # OP_NPU_DELEGATE 是一个黑盒算子，blob 内编码了完整的子图
    model.add_step(OP_NPU_DELEGATE, [tid_in, tid_w], [tid_rl], params=None,
                   npu_blob_idx=blob_idx)
    # 输出节点（CPU 端 Add，演示混合推理）
    model.add_step(OP_ADD, [tid_rl, tid_rl], [tid_out], params=None)

    model.set_inputs([tid_in])
    model.set_outputs([tid_out])

    # v2.4: 添加设备表（含 NPU 设备，供 HAL 框架匹配驱动）
    model.set_devices([
        {"device_id": 1, "mem_space": 1, "available": 1, "dma_channel": 0xFF,
         "mem_base": 0x20000000, "mem_size": 256*1024, "alignment": 4,
         "arena_id": 0, "cap_flags": 0x07},  # CPU: float+SIMD+cache
        {"device_id": 2, "mem_space": 2, "available": 1, "dma_channel": 0,
         "mem_base": 0x40000000, "mem_size": 512*1024, "alignment": 64,
         "arena_id": 1, "cap_flags": 0x00},  # NPU: ethos-u55
    ])

    model.write("test_model.ln")

    # 验证：重新读取
    model2 = LnModel.read("test_model.ln")
