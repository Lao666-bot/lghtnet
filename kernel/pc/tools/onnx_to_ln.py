#!/usr/bin/env python3
"""
onnx_to_ln.py — ONNX → LightNet .ln 转换器

功能：
  1. 解析 ONNX 模型（使用 onnx Python 库）
  2. 拓扑排序节点
  3. 张量形状推断（简化版）
  4. 算子参数映射（ONNX → LightNet）
  5. 生成 .ln 文件

依赖：
  pip install onnx numpy

用法：
  python onnx_to_ln.py input.onnx output.ln
  python onnx_to_ln.py --help
"""

import sys
import os
import struct
import numpy as np
from typing import List, Dict, Optional, Any, Tuple

# ── 导入同目录下的 ln_format ────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from ln_format import (
    LnModel,
    # 常量
    LN_MAGIC, DTYPE_FLOAT32, DTYPE_FLOAT16, DTYPE_INT32, DTYPE_UINT8, DTYPE_INT8, DTYPE_INT64, DTYPE_INT16,
    MEM_CPU_RAM, MEM_NPU_RAM, MEM_DDR, MEM_FLASH,
    # 算子码
    OP_NOP, OP_ADD, OP_CONV2D, OP_RELU, OP_POOL2D, OP_MATMUL, OP_SOFTMAX,
    OP_CONCAT, OP_MEMCOPY, OP_MUL, OP_DEPTHWISE_CONV, OP_RESHAPE, OP_PAD,
    OP_RELU6, OP_MEAN, OP_BATCHNORM, OP_CLIP, OP_TRANSPOSE, OP_SQUEEZE,
    OP_FULLY_CONNECTED, OP_TANH, OP_SIGMOID, OP_CUSTOM,
    OP_LEAKY_RELU, OP_SLICE, OP_SPLIT, OP_GEMM, OP_GATHER,
    ONNX_OP_MAP, NP_TO_DTYPE, calc_required_bytes,
)

# ── 工具函数 ────────────────────────────────────────────────────────────────

def get_attr(node_attrs, name: str, default: Any = None) -> Any:
    """从 ONNX NodeProto 的属性列表中获取属性值。

    ONNX AttrProto.type 枚举值在不同版本/不同序列化路径中
    可能不一致（如 pads 属性 type 可能为 INTS=7 而非 4）。
    此处不依赖 type 判断，直接尝试各重复字段，返回第一个非空值。
    """
    for attr in node_attrs:
        if attr.name != name:
            continue
        # 重复字段优先（INTS/FLOATS/STRINGS）— 不依赖 type 枚举
        if hasattr(attr, 'ints') and attr.ints and len(attr.ints) > 0:
            return list(attr.ints)
        if hasattr(attr, 'floats') and attr.floats and len(attr.floats) > 0:
            return list(attr.floats)
        if hasattr(attr, 'strings') and attr.strings and len(attr.strings) > 0:
            return [s.decode("utf-8") for s in attr.strings]
        # 标量字段
        if attr.type == 1:  # FLOAT
            return attr.f
        elif attr.type == 2:  # INT
            return attr.i
        elif attr.type == 3:  # STRING
            return attr.s.decode("utf-8")
    return default
def get_dtype(onnx_tensor: Any) -> int:
    """将 ONNX TensorProto 的 dtype 转为 LightNet dtype。"""
    import onnx
    ONNX_DTYPE_MAP = {
        onnx.TensorProto.FLOAT:   DTYPE_FLOAT32,
        onnx.TensorProto.FLOAT16: DTYPE_FLOAT16,
        onnx.TensorProto.INT32:   DTYPE_INT32,
        onnx.TensorProto.UINT8:   DTYPE_UINT8,
        onnx.TensorProto.INT8:    DTYPE_INT8,
        onnx.TensorProto.INT64:   DTYPE_INT64,
        onnx.TensorProto.INT16:   DTYPE_INT16,
    }
    return ONNX_DTYPE_MAP.get(onnx_tensor.data_type, DTYPE_FLOAT32)


def parse_shape(onnx_tensor: Any) -> List[int]:
    """从 ONNX ValueInfoProto 或 TensorProto 提取形状。"""
    import onnx
    if hasattr(onnx_tensor, 'type') and onnx_tensor.type.HasField('tensor_type'):
        # ValueInfoProto
        shape = []
        dim = onnx_tensor.type.tensor_type.shape.dim
        for d in dim:
            if d.HasField('dim_value'):
                shape.append(d.dim_value)
            else:
                shape.append(-1)  # 动态维度
        return shape
    elif hasattr(onnx_tensor, 'dims'):
        # TensorProto
        return list(onnx_tensor.dims)
    return []


def get_tensor_data(onnx_tensor: Any) -> Optional[bytes]:
    """从 ONNX TensorProto 提取原始字节数据。"""
    from onnx import numpy_helper
    try:
        arr = numpy_helper.to_array(onnx_tensor)
        return arr.tobytes()
    except Exception:
        return None


# ── auto_pad 计算 ─────────────────────────────────────────────────────────

def _calc_same_padding(input_size: int, kernel: int, stride: int, dilation: int,
                       upper: bool) -> tuple:
    """
    计算 SAME padding 的一维分量。
    返回 (pad_before, pad_after)。
    """
    import math
    output_size = math.ceil(input_size / stride)
    total_pad = max(0, (output_size - 1) * stride + (kernel - 1) * dilation + 1 - input_size)
    if upper:
        pad_before = total_pad // 2
        pad_after  = total_pad - pad_before
    else:
        pad_after  = total_pad // 2
        pad_before = total_pad - pad_after
    return (pad_before, pad_after)


def _resolve_pads(auto_pad: str, pads: List[int],
                  H: int, W: int, KH: int, KW: int,
                  SH: int, SW: int, DH: int, DW: int) -> List[int]:
    """
    根据 auto_pad 属性解析最终的 4 元 pads [top, left, bottom, right]。
    """
    if auto_pad == b'NOTSET' or not auto_pad:
        return pads  # 使用显式 pads
    if auto_pad == b'VALID':
        return [0, 0, 0, 0]
    if auto_pad in (b'SAME_UPPER', b'SAME_LOWER'):
        upper = (auto_pad == b'SAME_UPPER')
        pt, pb = _calc_same_padding(H, KH, SH, DH, upper)
        pl, pr = _calc_same_padding(W, KW, SW, DW, upper)
        return [pt, pl, pb, pr]
    # 未知 auto_pad，回退到显式 pads
    return pads


# ── 形状推断（简化版）──────────────────────────────────────────────────────

def infer_conv_output_shape(input_shape: List[int],
                            weight_shape: List[int],
                            strides: List[int],
                            pads: List[int],
                            dilations: Optional[List[int]] = None,
                            ceil_mode: int = 0) -> List[int]:
    """Conv2D 输出形状推断：NCHW 格式。

    ONNX pads 格式：[pad_top, pad_left, pad_bottom, pad_right]
    公式：OH = floor/ceil((H + pad_top + pad_bottom - DH*(KH-1) - 1) / SH + 1)
    """
    if len(input_shape) < 4 or len(weight_shape) < 4:
        return input_shape
    N, C, H, W = input_shape
    M, C2, KH, KW = weight_shape
    SH = strides[0] if len(strides) > 0 else 1
    SW = strides[1] if len(strides) > 1 else SH
    DH = dilations[0] if dilations and len(dilations) > 0 else 1
    DW = dilations[1] if dilations and len(dilations) > 1 else DH
    P_top  = pads[0] if len(pads) > 0 else 0
    P_left = pads[1] if len(pads) > 1 else P_top
    P_bot  = pads[2] if len(pads) > 2 else P_top
    P_right = pads[3] if len(pads) > 3 else P_left
    total_pad_h = P_top + P_bot
    total_pad_w = P_left + P_right

    import math
    if ceil_mode:
        OH = int(math.ceil((H + total_pad_h - DH * (KH - 1) - 1) / SH + 1))
        OW = int(math.ceil((W + total_pad_w - DW * (KW - 1) - 1) / SW + 1))
    else:
        OH = (H + total_pad_h - DH * (KH - 1) - 1) // SH + 1
        OW = (W + total_pad_w - DW * (KW - 1) - 1) // SW + 1
    return [N, M, max(OH, 1), max(OW, 1)]


def infer_pool_output_shape(input_shape: List[int],
                            kernel_shape: List[int],
                            strides: List[int],
                            pads: List[int],
                            dilations: Optional[List[int]] = None,
                            ceil_mode: int = 0) -> List[int]:
    """MaxPool / AveragePool 输出形状推断。

    ONNX pads 格式：[pad_top, pad_left, pad_bottom, pad_right]
    公式：OH = floor/ceil((H + pad_top + pad_bottom - DH*(KH-1) - 1) / SH + 1)
    """
    if len(input_shape) < 4:
        return input_shape
    N, C, H, W = input_shape
    KH = kernel_shape[0] if len(kernel_shape) > 0 else 2
    KW = kernel_shape[1] if len(kernel_shape) > 1 else KH
    SH = strides[0] if len(strides) > 0 else KH
    SW = strides[1] if len(strides) > 1 else SH
    DH = dilations[0] if dilations and len(dilations) > 0 else 1
    DW = dilations[1] if dilations and len(dilations) > 1 else DH
    P_top    = pads[0] if len(pads) > 0 else 0
    P_left   = pads[1] if len(pads) > 1 else P_top
    P_bot    = pads[2] if len(pads) > 2 else P_top
    P_right  = pads[3] if len(pads) > 3 else P_left
    total_pad_h = P_top + P_bot
    total_pad_w = P_left + P_right

    import math
    if ceil_mode:
        OH = int(math.ceil((H + total_pad_h - DH * (KH - 1) - 1) / SH + 1))
        OW = int(math.ceil((W + total_pad_w - DW * (KW - 1) - 1) / SW + 1))
    else:
        OH = (H + total_pad_h - DH * (KH - 1) - 1) // SH + 1
        OW = (W + total_pad_w - DW * (KW - 1) - 1) // SW + 1
    return [N, C, max(OH, 1), max(OW, 1)]


# ── ONNX 节点 → LightNet Step 转换 ─────────────────────────────────────────

def convert_conv(node: Any, graph_tensors: Dict, ln_model: LnModel,
                 input_tids: List[int], output_tids: List[int]) -> Optional[bytes]:
    """
    Conv2D / ConvTranspose 参数打包：
      struct ln_cpu_conv2d_params_t {  // 60 bytes
          uint32_t in_channels, out_channels;
          uint32_t kernel_h, kernel_w;
          uint32_t stride_h, stride_w;
          uint32_t pad_t, pad_b, pad_l, pad_r;
          uint32_t dilation_h, dilation_w;
          uint32_t groups;
          uint8_t  fused_activation;  // 0=none, 1=relu, 2=relu6
          uint8_t  auto_pad;          // 0=NOTSET, 1=VALID, 2=SAME_UPPER, 3=SAME_LOWER
          uint8_t  _pad[2];
      }
    """
    weight_tid = input_tids[1] if len(input_tids) > 1 else -1
    weight_shape = []
    if weight_tid >= 0 and weight_tid < len(ln_model.tensors):
        weight_shape = ln_model.tensors[weight_tid].get("shape", [0,0,0,0])

    kernel_shape = get_attr(node.attribute, "kernel_shape", [3, 3])
    strides = get_attr(node.attribute, "strides", [1, 1])
    pads    = get_attr(node.attribute, "pads", [0, 0, 0, 0])
    groups  = get_attr(node.attribute, "group", 1)
    dilation = get_attr(node.attribute, "dilations", [1, 1])

    # auto_pad 处理
    auto_pad_attr = get_attr(node.attribute, "auto_pad", b'NOTSET')
    if isinstance(auto_pad_attr, str):
        auto_pad_attr = auto_pad_attr.encode()
    auto_pad_map = {b'NOTSET': 0, b'VALID': 1, b'SAME_UPPER': 2, b'SAME_LOWER': 3}
    auto_pad_val = auto_pad_map.get(auto_pad_attr, 0)

    in_ch  = weight_shape[1] if len(weight_shape) > 1 else 3
    out_ch = weight_shape[0] if len(weight_shape) > 0 else 16
    kh = kernel_shape[0] if len(kernel_shape) > 0 else 3
    kw = kernel_shape[1] if len(kernel_shape) > 1 else 3
    sh = strides[0] if len(strides) > 0 else 1
    sw = strides[1] if len(strides) > 1 else sh
    dh = dilation[0] if len(dilation) > 0 else 1
    dw = dilation[1] if len(dilation) > 1 else dh

    # 完整 4 值 pad（非对称支持）
    pt = pads[0] if len(pads) > 0 else 0
    pl = pads[1] if len(pads) > 1 else pt
    pb = pads[2] if len(pads) > 2 else pt
    pr = pads[3] if len(pads) > 3 else pl

    # 如果设置 auto_pad，覆盖 pads
    if auto_pad_val != 0:
        in_shape = ln_model.tensors[input_tids[0]].get("shape", [1,3,32,32])
        H = in_shape[2] if len(in_shape) > 2 else 32
        W = in_shape[3] if len(in_shape) > 3 else 32
        resolved = _resolve_pads(auto_pad_attr, [pt, pl, pb, pr], H, W, kh, kw, sh, sw, dh, dw)
        pt, pl, pb, pr = resolved

    params = struct.pack("<IIIIIIIIIIIIIBB2B",
                         in_ch, out_ch, kh, kw,
                         sh, sw,
                         pt, pb, pl, pr,
                         dh, dw,
                         groups,
                         0,  # fused_activation
                         auto_pad_val,
                         0, 0)
    return params


def convert_pool(node: Any, graph_tensors: Dict, ln_model: LnModel,
                 input_tids: List[int], output_tids: List[int]) -> Optional[bytes]:
    """
    Pool2D 参数打包：
      struct ln_cpu_pool2d_params_t {  // 48 bytes
          uint32_t pool_type;  // 0=MAX, 1=AVG, 2=L2
          uint32_t kernel_h, kernel_w;
          uint32_t stride_h, stride_w;
          uint32_t pad_t, pad_b, pad_l, pad_r;
          uint32_t dilation_h, dilation_w;
          uint8_t  ceil_mode;  // 0=floor, 1=ceil
          uint8_t  auto_pad;   // 0=NOTSET, 1=VALID, 2=SAME_UPPER, 3=SAME_LOWER
          uint8_t  _pad[2];
      }
    """
    kernel_shape = get_attr(node.attribute, "kernel_shape", [2, 2])
    strides = get_attr(node.attribute, "strides", [2, 2])
    pads    = get_attr(node.attribute, "pads", [0, 0, 0, 0])
    dilation = get_attr(node.attribute, "dilations", [1, 1])
    ceil_mode = get_attr(node.attribute, "ceil_mode", 0)
    pool_type = 0 if node.op_type == "MaxPool" else 1

    # auto_pad
    auto_pad_attr = get_attr(node.attribute, "auto_pad", b'NOTSET')
    if isinstance(auto_pad_attr, str):
        auto_pad_attr = auto_pad_attr.encode()
    auto_pad_map = {b'NOTSET': 0, b'VALID': 1, b'SAME_UPPER': 2, b'SAME_LOWER': 3}
    auto_pad_val = auto_pad_map.get(auto_pad_attr, 0)

    kh = kernel_shape[0] if len(kernel_shape) > 0 else 2
    kw = kernel_shape[1] if len(kernel_shape) > 1 else kh
    sh = strides[0] if len(strides) > 0 else 2
    sw = strides[1] if len(strides) > 1 else sh
    dh = dilation[0] if len(dilation) > 0 else 1
    dw = dilation[1] if len(dilation) > 1 else dh

    pt = pads[0] if len(pads) > 0 else 0
    pl = pads[1] if len(pads) > 1 else pt
    pb = pads[2] if len(pads) > 2 else pt
    pr = pads[3] if len(pads) > 3 else pl

    # auto_pad 覆盖
    if auto_pad_val != 0:
        in_shape = ln_model.tensors[input_tids[0]].get("shape", [1,3,32,32])
        H = in_shape[2] if len(in_shape) > 2 else 32
        W = in_shape[3] if len(in_shape) > 3 else 32
        resolved = _resolve_pads(auto_pad_attr, [pt, pl, pb, pr], H, W, kh, kw, sh, sw, dh, dw)
        pt, pl, pb, pr = resolved

    params = struct.pack("<IIIIIIIIIIIBB2B",
                         pool_type, kh, kw,
                         sh, sw,
                         pt, pb, pl, pr,
                         dh, dw,
                         int(ceil_mode), auto_pad_val,
                         0, 0)
    return params


def convert_softmax(node: Any, graph_tensors: Dict, ln_model: LnModel,
                    input_tids: List[int], output_tids: List[int]) -> Optional[bytes]:
    """Softmax 参数：axis（默认 -1 / 最后一维）。"""
    axis = get_attr(node.attribute, "axis", -1)
    return struct.pack("<i", axis)


def convert_reshape(node: Any, graph_tensors: Dict, ln_model: LnModel,
                    input_tids: List[int], output_tids: List[int]) -> Optional[bytes]:
    """Reshape 参数：目标形状（从第二个输入获取）。"""
    # 第二个输入是形状 tensor，在 ONNX 里是 initializer
    if len(input_tids) >= 2:
        shape_tid = input_tids[1]
        t = ln_model.tensors[shape_tid]
        if t.get("is_constant") and t.get("const_size", 0) > 0:
            # 从 const_blob 读取形状数据
            offset = t["const_offset"]
            size   = t["const_size"]
            shape_data = ln_model.const_blob[offset:offset+size]
            # 解析 int64 数组
            new_shape = list(np.frombuffer(shape_data, dtype=np.int64))
            return struct.pack(f"<4i", *(new_shape + [0]*4)[:4])
    return None


def convert_batch_norm(node: Any, graph_tensors: Dict, ln_model: LnModel,
                       input_tids: List[int], output_tids: List[int]) -> Optional[bytes]:
    """
    BatchNorm 参数：
      struct BNParams {
          float epsilon;
          uint32_t num_channels;
      }
    """
    epsilon = get_attr(node.attribute, "epsilon", 1e-5)
    # num_channels 从输入 weight 推断
    num_ch = 0
    if len(input_tids) >= 2:
        bn_scale_tid = input_tids[1]  # scale
        if bn_scale_tid >= 0:
            t = ln_model.tensors[bn_scale_tid]
            num_ch = 1
            for s in t.get("shape", []):
                if s > 0:
                    num_ch *= s
    return struct.pack("<fI", epsilon, num_ch)


def convert_concat(node: Any, graph_tensors: Dict, ln_model: LnModel,
                  input_tids: List[int], output_tids: List[int]) -> Optional[bytes]:
    """Concat 参数：axis。"""
    axis = get_attr(node.attribute, "axis", 1)
    return struct.pack("<i", axis)


def convert_transpose(node: Any, graph_tensors: Dict, ln_model: LnModel,
                      input_tids: List[int], output_tids: List[int]) -> Optional[bytes]:
    """
    Transpose 参数：
      struct ln_cpu_transpose_params_t { int32_t perm[4]; }  // 16 bytes
    """
    perm = get_attr(node.attribute, "perm", None)
    if perm is None:
        # 默认：反转所有维度
        in_shape = ln_model.tensors[input_tids[0]].get("shape", [1,1,1,1])
        ndim = sum(1 for s in in_shape if s > 0)
        perm = list(range(ndim - 1, -1, -1))
    # 补齐到 4 个元素
    padded = list(perm) + [-1] * 4
    padded = padded[:4]
    return struct.pack("<4i", *padded)


def convert_squeeze(node: Any, graph_tensors: Dict, ln_model: LnModel,
                    input_tids: List[int], output_tids: List[int]) -> Optional[bytes]:
    """
    Squeeze 参数：
      struct ln_cpu_squeeze_params_t { int32_t axes[4]; }  // 16 bytes
    ONNX opset < 13: axes 是属性
    ONNX opset >= 13: axes 是第二个输入（initializer）
    """
    axes = get_attr(node.attribute, "axes", None)
    if axes is None and len(input_tids) >= 2:
        # opset 13+: 从第二个输入读取
        t = ln_model.tensors[input_tids[1]]
        if t.get("is_constant") and t.get("const_size", 0) > 0:
            offset = t["const_offset"]
            size   = t["const_size"]
            data = ln_model.const_blob[offset:offset+size]
            axes = list(np.frombuffer(data, dtype=np.int64))

    if axes is None:
        # 无指定：删除所有为 1 的维度
        in_shape = ln_model.tensors[input_tids[0]].get("shape", [1,1,1,1])
        axes = [i for i, s in enumerate(in_shape) if s == 1]
        if not axes:
            axes = [-1]  # 没有可删除的维度

    padded = list(axes) + [-1] * 4
    padded = padded[:4]
    return struct.pack("<4i", *padded)


def convert_gemm(node: Any, graph_tensors: Dict, ln_model: LnModel,
                 input_tids: List[int], output_tids: List[int]) -> Optional[bytes]:
    """
    FullyConnected 参数：
      struct ln_cpu_fc_params_t {  // 20 bytes
          uint32_t in_features;
          uint32_t out_features;
          float    alpha;           // ONNX Gemm alpha, default 1.0
          float    beta;            // ONNX Gemm beta,  default 1.0
          uint8_t  transpose_weight;
          uint8_t  transpose_input;
          uint8_t  _pad[2];
      }
    """
    transB = get_attr(node.attribute, "transB", 0)
    transA = get_attr(node.attribute, "transA", 0)
    alpha  = get_attr(node.attribute, "alpha", 1.0)
    beta   = get_attr(node.attribute, "beta", 1.0)

    # W 的形状从第二个输入获取
    in_features = 0
    out_features = 0
    if len(input_tids) >= 2:
        w_tid = input_tids[1]
        if w_tid >= 0 and w_tid < len(ln_model.tensors):
            w_shape = ln_model.tensors[w_tid].get("shape", [0, 0])
            if len(w_shape) >= 2:
                if transB:
                    out_features, in_features = w_shape[0], w_shape[1]
                else:
                    in_features, out_features = w_shape[0], w_shape[1]

    return struct.pack("<IIffBB2B",
                       in_features, out_features,
                       float(alpha), float(beta),
                       int(transB), int(transA),
                       0, 0)


# 参数转换器表
PARAM_CONVERTERS = {
    "Conv":             convert_conv,
    "ConvTranspose":    convert_conv,
    "MaxPool":          convert_pool,
    "AveragePool":      convert_pool,
    "GlobalAveragePool": lambda *a, **kw: None,  # 无参数，kernel 从 shape 推导
    "Softmax":          convert_softmax,
    "Reshape":          convert_reshape,
    "BatchNormalization": convert_batch_norm,
    "Concat":           convert_concat,
    "Gemm":             convert_gemm,
    "MatMul":           lambda *a, **kw: None,   # 无参数
    "Add":              lambda *a, **kw: None,
    "Mul":              lambda *a, **kw: None,
    "Relu":             lambda *a, **kw: None,
    "Relu6":            lambda *a, **kw: None,
    "Tanh":             lambda *a, **kw: None,
    "Sigmoid":          lambda *a, **kw: None,
    "Clip":             lambda *a, **kw: None,   # 参数在输入里
    "Pad":              lambda *a, **kw: None,
    "Transpose":        convert_transpose,
    "Squeeze":          convert_squeeze,
}

# ── 主转换函数 ───────────────────────────────────────────────────────────────

def onnx_to_ln(onnx_path: str, ln_path: str, verbose: bool = False, quantize: bool = False):
    """
    将 ONNX 模型转换为 LightNet .ln 文件。
    """
    try:
        import onnx
    except ImportError:
        print("[ERROR] 需要安装 onnx: pip install onnx")
        return False

    # 加载 ONNX 模型
    print(f"[ONNX→LN] 加载 {onnx_path}")
    model = onnx.load(onnx_path)
    graph = model.graph

    ln_model = LnModel()

    # ── 步骤 1：注册所有 initializer（权重）为常量张量 ──────────────────
    initializer_name_to_tid: Dict[str, int] = {}
    for init in graph.initializer:
        name = init.name
        shape = parse_shape(init)
        dtype = get_dtype(init)
        data = get_tensor_data(init)
        tid = ln_model.add_tensor(name, shape, dtype, is_constant=True, data=data)
        initializer_name_to_tid[name] = tid
        if verbose:
            print(f"  [W] {name}: shape={shape}, dtype={dtype}, size={len(data) if data else 0}B")

    # ── 步骤 2：注册图输入（非 initializer）为输入张量 ──────────────────
    input_name_to_tid: Dict[str, int] = {}
    for inp in graph.input:
        name = inp.name
        if name in initializer_name_to_tid:
            continue  # 已经注册为常量
        shape = parse_shape(inp)
        # 推断 dtype（默认 float32）
        dtype = DTYPE_FLOAT32
        tid = ln_model.add_tensor(name, shape, dtype, is_constant=False)
        input_name_to_tid[name] = tid
        if verbose:
            print(f"  [I] {name}: shape={shape}")

    # ── 步骤 3：注册图输出 ────────────────────────────────────────────
    output_name_to_tid: Dict[str, int] = {}
    for out in graph.output:
        name = out.name
        shape = parse_shape(out)
        tid = ln_model.add_tensor(name, shape, DTYPE_FLOAT32, is_constant=False)
        output_name_to_tid[name] = tid
        if verbose:
            print(f"  [O] {name}: shape={shape}")

    # ── 步骤 4：拓扑排序（ONNX 保证 nodes 已按拓扑序排列）────────────
    # 建立 value 名称 → tensor_id 映射
    value_name_to_tid: Dict[str, int] = {}
    value_name_to_tid.update(initializer_name_to_tid)
    value_name_to_tid.update(input_name_to_tid)
    value_name_to_tid.update(output_name_to_tid)

    # 为每个节点输出创建 tensor
    node_output_tids: Dict[str, List[int]] = {}

    # ── 步骤 5：遍历节点，生成执行步骤 ─────────────────────────────────
    for node_idx, node in enumerate(graph.node):
        op_type = node.op_type
        node_name = node.name or f"{op_type}_{node_idx}"

        if verbose:
            print(f"\n  [N] {node_name} ({op_type})")

        # 输入 tensor ID
        input_tids = []
        for inp in node.input:
            if inp in value_name_to_tid:
                input_tids.append(value_name_to_tid[inp])
            else:
                # 创建未知张量（动态生成）
                tid = ln_model.add_tensor(inp, [-1]*4, DTYPE_FLOAT32)
                value_name_to_tid[inp] = tid
                input_tids.append(tid)
                if verbose:
                    print(f"    [WARN] 未知输入 {inp}，创建动态张量")

        # 输出 tensor ID
        output_tids = []
        for out_idx, out_name in enumerate(node.output):
            if out_name in value_name_to_tid:
                # 已预注册（如 graph output），复用现有 tensor ID
                tid = value_name_to_tid[out_name]
            else:
                # 为中间结果创建新 tensor
                out_shape = infer_output_shape(node, input_tids, ln_model)
                out_dtype = DTYPE_FLOAT32  # 简化
                tid = ln_model.add_tensor(out_name, out_shape, out_dtype)
                value_name_to_tid[out_name] = tid
            output_tids.append(tid)
            node_output_tids[out_name] = [tid]

        # 映射 opcode
        if op_type in ONNX_OP_MAP:
            opcode = ONNX_OP_MAP[op_type]
            custom_name = None
            if opcode == OP_CUSTOM:
                custom_name = op_type  # 用 ONNX op_type 作为自定义算子名
        else:
            opcode = OP_CUSTOM
            custom_name = op_type
            if verbose:
                print(f"    [INFO] 未识别算子 {op_type}，映射为 OP_CUSTOM")

        # 生成参数 blob
        params = None
        if op_type in PARAM_CONVERTERS:
            converter = PARAM_CONVERTERS[op_type]
            if converter is not None:
                params = converter(node, {}, ln_model, input_tids, output_tids)

        # 添加执行步骤
        step_idx = ln_model.add_step(opcode, input_tids, output_tids,
                                     params=params, custom_name=custom_name)
        if verbose:
            print(f"    step[{step_idx}]: opcode={opcode}, in={input_tids}, out={output_tids}")

    # ── 步骤 6：设置图级输入 / 输出 ────────────────────────────────────
    model_input_tids = []
    for inp in graph.input:
        if inp.name in value_name_to_tid:
            model_input_tids.append(value_name_to_tid[inp.name])
    model_output_tids = []
    for out in graph.output:
        if out.name in value_name_to_tid:
            model_output_tids.append(value_name_to_tid[out.name])

    ln_model.set_inputs(model_input_tids)
    ln_model.set_outputs(model_output_tids)

    # ── 步骤 6.5：量化（可选）──────────────────────────────────────────
    if quantize:
        _quantize_weights(ln_model, verbose)

    # ── 步骤 7：写入 .ln 文件 ──────────────────────────────────────────
    ln_model.write(ln_path)
    print(f"\n[ONNX→LN] 完成：{onnx_path} → {ln_path}")
    print(f"  算子数：{len(ln_model.steps)}")
    print(f"  张量数：{len(ln_model.tensors)}")
    print(f"  常量大小：{len(ln_model.const_blob)} B")
    return True


def _quantize_weights(ln_model: LnModel, verbose: bool = False):
    """对称量化 Conv/FC 权重：float32→INT8→float32（roundtrip 模拟精度损失）"""
    import numpy as np
    import struct

    ops_to_quantize = {OP_CONV2D, OP_GEMM, OP_FULLY_CONNECTED}

    for step in ln_model.steps:
        opcode = step["opcode"]
        if opcode not in ops_to_quantize:
            continue

        # 权重是第二个输入 (input_ids[1])
        wt_tid = step["input_ids"][1]
        if wt_tid < 0 or wt_tid >= len(ln_model.tensors):
            continue

        t = ln_model.tensors[wt_tid]
        if not t["is_constant"] or t["const_size"] == 0:
            continue
        if t["dtype"] != DTYPE_FLOAT32:
            continue

        # 从 const_blob 读取 float32 权重
        offset = t["const_offset"]
        size = t["const_size"]
        data = ln_model.const_blob[offset:offset+size]
        n_floats = size // 4
        w = np.frombuffer(data, dtype=np.float32).copy()

        # 对称量化 scale
        max_abs = float(np.max(np.abs(w)))
        if max_abs < 1e-8:
            continue  # 全零权重，跳过
        scale = max_abs / 127.0

        # 量化 + 反量化（roundtrip = 模拟 INT8 精度损失）
        w_q = np.clip(np.round(w / scale), -128, 127).astype(np.int8)
        w_dq = (w_q.astype(np.float32) * scale).astype(np.float32)

        # 写回 const_blob
        new_bytes = w_dq.tobytes()
        ln_model.const_blob[offset:offset+size] = new_bytes

        # 记录量化信息到 tensor
        t["scale"] = scale
        t["zero_point"] = 0  # 对称量化

        if verbose:
            orig_span = float(np.max(w) - np.min(w))
            q_span = float(np.max(w_dq) - np.min(w_dq))
            err = float(np.max(np.abs(w - w_dq)))
            print(f"  [Q] {t['name']}: scale={scale:.6f}  max_err={err:.6f}  "
                  f"({len(w_q)} vals, span {orig_span:.2f}→{q_span:.2f})")


def infer_output_shape(node: Any, input_tids: List[int],
                      ln_model: LnModel) -> List[int]:
    """
    输出形状推断。对每种算子类型逐一处理。
    """
    op_type = node.op_type

    if op_type == "Conv":
        if len(input_tids) >= 2:
            x_shape = ln_model.tensors[input_tids[0]].get("shape", [-1]*4)
            w_shape = ln_model.tensors[input_tids[1]].get("shape", [-1]*4)
            strides   = get_attr(node.attribute, "strides", [1, 1])
            pads      = get_attr(node.attribute, "pads", [0, 0, 0, 0])
            dilations = get_attr(node.attribute, "dilations", [1, 1])

            # auto_pad 处理
            auto_pad_attr = get_attr(node.attribute, "auto_pad", b'NOTSET')
            if isinstance(auto_pad_attr, str):
                auto_pad_attr = auto_pad_attr.encode()
            if auto_pad_attr != b'NOTSET' and auto_pad_attr:
                H = x_shape[2] if len(x_shape) > 2 else 32
                W = x_shape[3] if len(x_shape) > 3 else 32
                kh = get_attr(node.attribute, "kernel_shape", [3, 3])[0]
                kw = get_attr(node.attribute, "kernel_shape", [3, 3])[1] if len(get_attr(node.attribute, "kernel_shape", [3, 3])) > 1 else kh
                sh = strides[0]
                sw = strides[1] if len(strides) > 1 else sh
                dh = dilations[0]
                dw = dilations[1] if len(dilations) > 1 else dh
                pads = _resolve_pads(auto_pad_attr, pads, H, W, kh, kw, sh, sw, dh, dw)

            return infer_conv_output_shape(x_shape, w_shape, strides, pads, dilations)
        return [-1, -1, -1, -1]

    if op_type == "ConvTranspose":
        # 简化：与 Conv 相同方向
        if len(input_tids) >= 2:
            x_shape = ln_model.tensors[input_tids[0]].get("shape", [-1]*4)
            w_shape = ln_model.tensors[input_tids[1]].get("shape", [-1]*4)
            return list(w_shape[:1]) + list(x_shape[1:])  # rough estimate
        return [-1]*4

    if op_type in ("MaxPool", "AveragePool"):
        if len(input_tids) >= 1:
            x_shape = ln_model.tensors[input_tids[0]].get("shape", [-1]*4)
            kernel_shape = get_attr(node.attribute, "kernel_shape", [2, 2])
            strides = get_attr(node.attribute, "strides", [2, 2])
            pads    = get_attr(node.attribute, "pads", [0, 0, 0, 0])
            dilations = get_attr(node.attribute, "dilations", [1, 1])
            ceil_mode = get_attr(node.attribute, "ceil_mode", 0)

            # auto_pad
            auto_pad_attr = get_attr(node.attribute, "auto_pad", b'NOTSET')
            if isinstance(auto_pad_attr, str):
                auto_pad_attr = auto_pad_attr.encode()
            if auto_pad_attr != b'NOTSET' and auto_pad_attr:
                H = x_shape[2] if len(x_shape) > 2 else 32
                W = x_shape[3] if len(x_shape) > 3 else 32
                kh = kernel_shape[0]
                kw = kernel_shape[1] if len(kernel_shape) > 1 else kh
                sh = strides[0]
                sw = strides[1] if len(strides) > 1 else sh
                dh = dilations[0]
                dw = dilations[1] if len(dilations) > 1 else dh
                pads = _resolve_pads(auto_pad_attr, pads, H, W, kh, kw, sh, sw, dh, dw)

            return infer_pool_output_shape(x_shape, kernel_shape, strides, pads, dilations, ceil_mode)
        return [-1, -1, -1, -1]

    if op_type == "GlobalAveragePool":
        if len(input_tids) >= 1:
            in_shape = ln_model.tensors[input_tids[0]].get("shape", [-1]*4)
            return [in_shape[0], in_shape[1], 1, 1]
        return [-1]*4

    if op_type in ("Relu", "Relu6", "Tanh", "Sigmoid", "Clip", "BatchNormalization"):
        if len(input_tids) >= 1:
            return list(ln_model.tensors[input_tids[0]].get("shape", [-1]*4))
        return [-1]*4

    if op_type in ("Add", "Mul"):
        # 广播规则（简化：取第一个输入形状）
        if len(input_tids) >= 1:
            return list(ln_model.tensors[input_tids[0]].get("shape", [-1]*4))
        return [-1]*4

    if op_type == "Reshape":
        if len(input_tids) >= 2:
            t = ln_model.tensors[input_tids[1]]
            if t.get("is_constant"):
                offset = t["const_offset"]
                size   = t["const_size"]
                data = ln_model.const_blob[offset:offset+size]
                new_shape = list(np.frombuffer(data, dtype=np.int64))
                # Reshape allowzero
                allowzero = get_attr(node.attribute, "allowzero", 0)
                if not allowzero:
                    in_shape = ln_model.tensors[input_tids[0]].get("shape", [-1]*4)
                    for i in range(len(new_shape)):
                        if new_shape[i] == 0 and i < len(in_shape):
                            new_shape[i] = in_shape[i]
                return (new_shape + [-1]*4)[:4]
        return [-1]*4

    if op_type == "Concat":
        axis = get_attr(node.attribute, "axis", 1)
        ndim = 4
        out_shape = [1]*ndim
        for i in range(ndim):
            if i == axis:
                # 沿轴求和
                total = 0
                for tid in input_tids:
                    s = ln_model.tensors[tid].get("shape", [-1]*4)[i]
                    if s > 0:
                        total += s
                out_shape[i] = total or -1
            else:
                # 取第一个非 -1 的维度
                for tid in input_tids:
                    s = ln_model.tensors[tid].get("shape", [-1]*4)[i]
                    if s > 0:
                        out_shape[i] = s
                        break
        return out_shape

    if op_type == "Squeeze":
        if len(input_tids) >= 1:
            in_shape = list(ln_model.tensors[input_tids[0]].get("shape", [-1]*4))
            axes = get_attr(node.attribute, "axes", None)
            if axes is None and len(input_tids) >= 2:
                t = ln_model.tensors[input_tids[1]]
                if t.get("is_constant") and t.get("const_size", 0) > 0:
                    offset = t["const_offset"]
                    size   = t["const_size"]
                    data = ln_model.const_blob[offset:offset+size]
                    axes = list(np.frombuffer(data, dtype=np.int64))
            if axes is None:
                axes = [i for i, s in enumerate(in_shape) if s == 1]
            # 移除指定轴（只移除值为 1 的轴）
            out_shape = []
            for i, s in enumerate(in_shape):
                if i not in axes or s != 1:
                    out_shape.append(s)
            return (out_shape + [-1]*4)[:4]
        return [-1]*4

    if op_type == "Transpose":
        if len(input_tids) >= 1:
            in_shape = ln_model.tensors[input_tids[0]].get("shape", [-1]*4)
            perm = get_attr(node.attribute, "perm", None)
            if perm is None:
                ndim = sum(1 for s in in_shape if s > 0)
                perm = list(range(ndim - 1, -1, -1))
            out_shape = [in_shape[p] if p < len(in_shape) else -1 for p in perm]
            return (out_shape + [-1]*4)[:4]
        return [-1]*4

    if op_type == "Softmax":
        if len(input_tids) >= 1:
            return list(ln_model.tensors[input_tids[0]].get("shape", [-1]*4))
        return [-1]*4

    if op_type == "Gemm":
        if len(input_tids) >= 2:
            x_shape = ln_model.tensors[input_tids[0]].get("shape", [-1]*4)
            w_shape = ln_model.tensors[input_tids[1]].get("shape", [-1]*4)
            transB = get_attr(node.attribute, "transB", 0)
            if transB:
                out_features = w_shape[0]
            else:
                out_features = w_shape[1] if len(w_shape) > 1 else w_shape[0]
            out_shape = list(x_shape)
            ndim = sum(1 for s in out_shape if s > 0)
            if ndim <= 2:
                out_shape = [out_shape[0], out_features]
            else:
                batch = 1
                for s in out_shape:
                    if s > 0: batch *= s
                batch //= out_shape[ndim - 1] if ndim > 0 and out_shape[ndim - 1] > 0 else 1
                out_shape = [batch, out_features]
            return (out_shape + [-1]*4)[:4]
        return [-1]*4

    if op_type == "MatMul":
        # 矩阵乘法形状推断
        if len(input_tids) >= 2:
            a_shape = ln_model.tensors[input_tids[0]].get("shape", [-1]*4)
            b_shape = ln_model.tensors[input_tids[1]].get("shape", [-1]*4)
            a_ndim = sum(1 for s in a_shape if s > 0)
            b_ndim = sum(1 for s in b_shape if s > 0)
            if a_ndim >= 2 and b_ndim >= 2:
                M = a_shape[a_ndim - 2]  # rows of A
                N = b_shape[b_ndim - 1]  # cols of B
                # 广播 batch dims
                out_shape = [-1] * 4
                max_ndim = max(a_ndim, b_ndim)
                if max_ndim > 2:
                    out_shape[max_ndim - 2] = M
                else:
                    out_shape[0] = M if M > 0 else -1
                out_shape[max_ndim - 1] = N if N > 0 else -1
                return out_shape
        return [-1]*4

    # 默认：复制第一个输入的形状
    if len(input_tids) >= 1:
        return list(ln_model.tensors[input_tids[0]].get("shape", [-1]*4))
    return [-1]*4


# ── CLI 入口 ────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="ONNX → LightNet .ln 转换器")
    parser.add_argument("input", help="输入 ONNX 文件路径")
    parser.add_argument("output", nargs="?", default=None, help="输出 .ln 文件路径")
    parser.add_argument("-v", "--verbose", action="store_true", help="详细日志")
    parser.add_argument("--quantize", action="store_true",
                        help="量化 Conv/FC 权重为 INT8（对称量化）")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"[ERROR] 文件不存在：{args.input}")
        return 1

    output_path = args.output or args.input.replace(".onnx", ".ln")
    if not output_path.endswith(".ln"):
        output_path += ".ln"

    ok = onnx_to_ln(args.input, output_path, verbose=args.verbose, quantize=args.quantize)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
