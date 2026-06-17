#!/usr/bin/env python3
"""
create_test_onnx.py — 生成一个简单的测试 ONNX 模型

模型结构：Input(1,3,32,32) → Conv(16,3,3) → ReLU → Conv(32,16,3) → ReLU → MaxPool → FC(10) → Softmax → Output

用法：
    python create_test_onnx.py
    python onnx_to_ln.py test_model.onnx test_model.ln
"""

import os
import sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


def create_test_model():
    try:
        import onnx
        from onnx import helper, TensorProto, numpy_helper
    except ImportError:
        print("[ERROR] 需要安装 onnx: pip install onnx")
        return False

    # ── 输入 ────────────────────────────────────────────────────────────
    input_tensor = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, [1, 3, 32, 32]
    )
    # ── 输出 ────────────────────────────────────────────────────────────
    output_tensor = helper.make_tensor_value_info(
        "softmax_out", TensorProto.FLOAT, [1, 10]
    )

    # ── 权重初始化器 ────────────────────────────────────────────────────
    # Conv1 weight: [16, 3, 3, 3]
    conv1_w = np.random.randn(16, 3, 3, 3).astype(np.float32) * 0.1
    conv1_b = np.zeros((16,), dtype=np.float32)
    # Conv2 weight: [32, 16, 3, 3]
    conv2_w = np.random.randn(32, 16, 3, 3).astype(np.float32) * 0.1
    conv2_b = np.zeros((32,), dtype=np.float32)
    # FC weight: [10, 32*8*8]  (假设池化后 8x8)
    fc_w = np.random.randn(10, 32 * 8 * 8).astype(np.float32) * 0.1
    fc_b = np.zeros((10,), dtype=np.float32)

    initializers = [
        numpy_helper.from_array(conv1_w, "conv1_weight"),
        numpy_helper.from_array(conv1_b, "conv1_bias"),
        numpy_helper.from_array(conv2_w, "conv2_weight"),
        numpy_helper.from_array(conv2_b, "conv2_bias"),
        numpy_helper.from_array(fc_w, "fc_weight"),
        numpy_helper.from_array(fc_b, "fc_bias"),
    ]

    # ── 计算节点 ────────────────────────────────────────────────────────
    nodes = [
        # Conv1 + ReLU
        helper.make_node("Conv", ["input", "conv1_weight", "conv1_bias"],
                         ["conv1_out"], name="Conv_0",
                         kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["conv1_out"], ["relu1_out"], name="Relu_0"),

        # Conv2 + ReLU
        helper.make_node("Conv", ["relu1_out", "conv2_weight", "conv2_bias"],
                         ["conv2_out"], name="Conv_1",
                         kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["conv2_out"], ["relu2_out"], name="Relu_1"),

        # MaxPool (2x2, stride 2) → 输出: [1,32,16,16] → 再池化 → [1,32,8,8]
        helper.make_node("MaxPool", ["relu2_out"], ["pool1_out"], name="MaxPool_0",
                         kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("MaxPool", ["pool1_out"], ["pool2_out"], name="MaxPool_1",
                         kernel_shape=[2, 2], strides=[2, 2]),

        # Reshape to [1, 32*8*8]
        helper.make_node("Reshape", ["pool2_out", "reshape_shape"],
                         ["reshape_out"], name="Reshape_0"),

        # Gemm (FC) — 权重 [out_features, in_features] = [10, 2048]
        # ONNX Gemm 默认 transB=0 要求 B 为 [K,N]=[in,out]，但我们存的是 [out,in]
        # 设 transB=1 让 ONNX 做 B^T → 实际矩阵乘法正确
        helper.make_node("Gemm", ["reshape_out", "fc_weight", "fc_bias"],
                         ["fc_out"], name="Gemm_0",
                         transB=1),

        # Softmax
        helper.make_node("Softmax", ["fc_out"], ["softmax_out"], name="Softmax_0",
                         axis=1),

        # 输出（ONNX 不需要 Identity，直接输出）
    ]

    # Reshape 的形状常量
    reshape_shape = numpy_helper.from_array(
        np.array([1, 32 * 8 * 8], dtype=np.int64), "reshape_shape"
    )
    initializers.append(reshape_shape)

    # ── 构建 Graph ──────────────────────────────────────────────────────
    graph = helper.make_graph(
        nodes,
        "test_net",
        [input_tensor],
        [output_tensor],
        initializer=initializers,
    )

    # ── 构建 Model ──────────────────────────────────────────────────────
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8

    # 保存
    onnx.checker.check_model(model)
    output_path = os.path.join(SCRIPT_DIR, "test_model.onnx")
    onnx.save(model, output_path)
    print(f"[create_test_onnx] 已生成：{output_path}")
    print(f"  输入：{ [d.dim_value for d in input_tensor.type.tensor_type.shape.dim] }")
    print(f"  输出：{ [d.dim_value for d in output_tensor.type.tensor_type.shape.dim] }")
    print(f"  节点数：{len(nodes)}")
    return output_path


if __name__ == "__main__":
    create_test_model()
