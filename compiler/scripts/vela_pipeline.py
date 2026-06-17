#!/usr/bin/env python3
"""
vela_pipeline.py — Ethos-U Vela 编译器集成脚本

用法：
  1) TFLite 模式（用户提供 TFLite 子图）：
     python vela_pipeline.py compile subgraph.tflite --config ethos-u55-128 --out blob.bin

  2) 导出模式（从 .ln 图描述 JSON 生成 TFLite）：
     python vela_pipeline.py export subgraph.json --out subgraph.tflite

  3) 一步到位：
     python vela_pipeline.py all subgraph.json --config ethos-u55-128 --out blob.bin

原理：
  1. 创建 TFLite 模型（从 JSON 或用户直接提供）
  2. 调用 vela 编译器 → 生成优化后的 .tflite（含 Ethos-U custom op）
  3. 提取 custom op 中的 command stream 作为 blob
"""

import sys
import os
import json
import struct
import subprocess
import tempfile
import shutil
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))


def find_vela():
    """查找 vela 可执行文件。"""
    candidates = [
        os.path.join(SCRIPT_DIR, "..", "..", ".venv", "Scripts", "vela.exe"),
        "vela", "vela.exe",
    ]
    for c in candidates:
        try:
            subprocess.run([c, "--version"], capture_output=True, check=False)
            return c
        except FileNotFoundError:
            continue
    # 尝试通过 Python 模块
    return [sys.executable, "-m", "ethos_u_vela.vela"]


def compile_with_vela(tflite_path: str, output_dir: str,
                      accelerator_config: str = "ethos-u55-128",
                      memory_mode: str = "Shared_Sram",
                      system_config: str = "Ethos_U55_High_End_Embedded",
                      debug: bool = False) -> str:
    """
    调用 vela 编译 TFLite 模型。
    
    返回：编译后的 .tflite 文件路径
    """
    vela_exe = shutil.which("vela") or shutil.which("vela.exe")
    if not vela_exe:
        # Fallback: try Scripts directory
        scripts_dir = os.path.join(os.path.dirname(sys.executable), "Scripts")
        vela_exe = os.path.join(scripts_dir, "vela.exe")
        if not os.path.exists(vela_exe):
            raise RuntimeError("vela not found in PATH or Scripts/")
    
    cmd = [vela_exe,
        "--output-dir", output_dir,
        "--accelerator-config", accelerator_config,
        "--memory-mode", memory_mode,
        "--system-config", system_config,
        "--output-format", "tflite",
    ]
    
    if debug:
        cmd.append("--verbose-all")
    
    cmd.append(tflite_path)
    
    print(f"[vela] Running: {' '.join(cmd)}")
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"[vela] STDERR:\n{result.stderr}")
        print(f"[vela] STDOUT:\n{result.stdout}")
        raise RuntimeError(f"Vela compilation failed (exit code {result.returncode})")
    
    print(f"[vela] Compilation successful!")
    if debug:
        print(result.stdout)
    
    # 查找输出文件
    base = os.path.splitext(os.path.basename(tflite_path))[0]
    output_tflite = os.path.join(output_dir, f"{base}_vela.tflite")
    
    if not os.path.exists(output_tflite):
        # 尝试其他可能的输出名称
        for f in os.listdir(output_dir):
            if f.endswith("_vela.tflite"):
                output_tflite = os.path.join(output_dir, f)
                break
    
    if not os.path.exists(output_tflite):
        raise RuntimeError(f"Vela output not found in {output_dir}")
    
    print(f"[vela] Output: {output_tflite} ({os.path.getsize(output_tflite)} bytes)")
    return output_tflite


def extract_blob_from_vela_output(vela_tflite_path: str, output_bin_path: str) -> int:
    """
    从 Vela 输出的 TFLite 文件中提取 NPU command stream blob。
    
    Vela 输出的 TFLite 包含 ethos-u custom operator，其 option data 中
    包含实际的 command stream。这里我们简单地提取整个 flatbuffer 作为 blob，
    因为 Ethos-U 驱动直接解析此格式。
    
    返回：blob 大小（字节）
    """
    with open(vela_tflite_path, "rb") as f:
        data = f.read()
    
    # 整个 Vela 输出作为 NPU blob
    # Ethos-U 驱动（ethosu_parser）知道如何解析此 flatbuffer
    with open(output_bin_path, "wb") as f:
        f.write(data)
    
    size = len(data)
    print(f"[extract] Blob extracted: {size} bytes → {output_bin_path}")
    return size


def create_simple_conv2d_tflite(output_path: str, 
                                 input_shape=(1,3,8,8),
                                 kernel_shape=(8,3,3,3),
                                 bias_shape=(8,)):
    """
    使用 Python 创建简单的 Conv2D + ReLU TFLite 模型。
    
    注意：需要 tensorflow 或 flatbuffers 库。
    优先使用 tensorflow，如果不可用则使用 flatbuffers 手动构建。
    """
    try:
        return _create_with_tensorflow(output_path, input_shape, kernel_shape, bias_shape)
    except ImportError:
        pass
    
    try:
        return _create_with_flatbuffers(output_path, input_shape, kernel_shape, bias_shape)
    except ImportError:
        pass
    
    raise RuntimeError(
        "需要 tensorflow 或 flatbuffers 来创建 TFLite 模型。\n"
        "安装: pip install tensorflow-cpu\n"
        "或手动提供 TFLite 文件"
    )


def _create_with_tensorflow(output_path, input_shape, kernel_shape, bias_shape):
    """使用 TensorFlow 创建 TFLite 模型。"""
    import tensorflow as tf
    import numpy as np
    
    # NHWC 格式（TFLite 需要）
    n, c, h, w = input_shape
    k_out, k_in, kh, kw = kernel_shape
    
    # 创建模型
    model = tf.keras.Sequential([
        tf.keras.layers.InputLayer(input_shape=(h, w, c)),
        tf.keras.layers.Conv2D(
            filters=k_out, kernel_size=(kh, kw),
            strides=1, padding='same', use_bias=True,
            kernel_initializer=tf.keras.initializers.Ones(),
            bias_initializer=tf.keras.initializers.Constant(0.1),
        ),
        tf.keras.layers.ReLU(),
    ])
    
    # 转换为 TFLite
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    
    with open(output_path, "wb") as f:
        f.write(tflite_model)
    
    print(f"[tflite] Created Conv2D+ReLU model: {len(tflite_model)} bytes → {output_path}")
    return output_path


def _create_with_flatbuffers(output_path, input_shape, kernel_shape, bias_shape):
    """使用 flatbuffers 手动构建 TFLite 模型（无 TF 依赖）。"""
    print("[tflite] Building TFLite with flatbuffers (no TensorFlow dependency)...")
    
    # 加载 TFLite schema
    schema_path = os.path.join(SCRIPT_DIR, "tflite_schema.py")
    
    # 使用 ethos_u_vela 自带的 TFLite 支持
    from ethosu_vela.tflite import (Model, SubGraph, Tensor, OperatorCode,
                                      Buffer, BuiltinOperator, TensorType,
                                      Padding, ActivationFunctionType)
    from ethosu_vela.tflite import Conv2DOptions
    import numpy as np
    
    # 实际实现会在这里...
    # 由于 ethos_u_vela.tflite API 较底层，这里提供一个简化的实现思路
    
    raise NotImplementedError(
        "Flatbuffers-based TFLite construction requires more implementation.\n"
        "For now, use TensorFlow: pip install tensorflow-cpu"
    )


# ============================================================
# SubGraph JSON 导出（从 LnIRGraph → JSON → TFLite）
# ============================================================
# TODO: 导出 SubGraph JSON 文件
def export_subgraph_json(subgraph_info: dict, output_path: str):
    """
    将 NPU 子图信息导出为 JSON 文件。
    
    subgraph_info 格式：
    {
        "nodes": [
            {"op": "CONV2D", "inputs": [0,1,2], "outputs": [3],
             "params": {"kernel_h":3, "kernel_w":3, "stride_h":1, ...}},
            {"op": "RELU", "inputs": [3], "outputs": [4], "params": {}}
        ],
        "tensors": [
            {"id": 0, "name": "input", "shape": [1,3,32,32], "dtype": "float32"},
            {"id": 1, "name": "weight", "shape": [16,3,3,3], "dtype": "float32", "is_const": true},
            ...
        ],
        "inputs": [0],
        "outputs": [4]
    }
    """
    with open(output_path, "w") as f:
        json.dump(subgraph_info, f, indent=2)
    print(f"[export] Subgraph saved: {output_path}")


# ============================================================
# CLI
# ============================================================
# TODO: 实现 CLI 接口，支持 compile、demo 等功能
def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Vela Compiler Pipeline")
    sub = parser.add_subparsers(dest="cmd")
    
    # compile 子命令
    p_compile = sub.add_parser("compile", help="Compile TFLite with Vela")
    p_compile.add_argument("input", help="Input TFLite file")
    p_compile.add_argument("--config", default="ethos-u55-128")
    p_compile.add_argument("--memory-mode", default="Shared_Sram")
    p_compile.add_argument("--system-config", default="Ethos_U55_High_End_Embedded")
    p_compile.add_argument("--out", default="blob.bin")
    p_compile.add_argument("--output-dir", default=None)
    p_compile.add_argument("--debug", action="store_true")
    
    # demo 子命令：创建简单的 Conv2D+ReLU，编译，提取 blob
    p_demo = sub.add_parser("demo", help="Demo: Create Conv2D+ReLU, compile, extract blob")
    p_demo.add_argument("--out", default="blob.bin")
    p_demo.add_argument("--config", default="ethos-u55-128")
    
    args = parser.parse_args()
    
    if args.cmd == "compile":
        output_dir = args.output_dir or tempfile.mkdtemp(prefix="vela_")
        vela_out = compile_with_vela(
            args.input, output_dir,
            accelerator_config=args.config,
            memory_mode=args.memory_mode,
            system_config=args.system_config,
            debug=args.debug,
        )
        size = extract_blob_from_vela_output(vela_out, args.out)
        print(f"\n✓ Done! Blob: {args.out} ({size} bytes)")
    
    elif args.cmd == "demo":
        output_dir = tempfile.mkdtemp(prefix="vela_demo_")
        tflite_path = os.path.join(output_dir, "subgraph.tflite")
        
        create_simple_conv2d_tflite(tflite_path)
        vela_out = compile_with_vela(tflite_path, output_dir, args.config)
        size = extract_blob_from_vela_output(vela_out, args.out)
        print(f"\n✓ Demo complete! Blob: {args.out} ({size} bytes)")
        print(f"  Temporary files in: {output_dir}")
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
