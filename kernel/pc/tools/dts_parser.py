#!/usr/bin/env python3
"""
dts_parser.py — LightNet DTS 解析器（仿 Zephyr gen_defines.py 思路）

读取 .dts 文件 → 输出 ln_dts_gen.h（C 宏常量）

用法：
  python dts_parser.py boards/my_board.dts -o ../../include/ln_dts_gen.h

v2: 支持 op_caps 节点 — 算子→设备候选映射
"""

import re
import sys
import os
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple

# =========================================================
# DTS 解析器
# =========================================================

@dataclass
class DtsProperty:
    name: str
    values: List[int]
    string_val: Optional[str] = None
    phandles: List[str] = field(default_factory=list)  # &label 引用列表

@dataclass
class DtsNode:
    name: str
    label: str = ""
    addr: int = -1
    properties: Dict[str, DtsProperty] = field(default_factory=dict)
    children: List['DtsNode'] = field(default_factory=list)
    parent: Optional['DtsNode'] = None

def _tokenize(text: str) -> List[str]:
    text = re.sub(r'//[^\n]*', '', text)
    text = re.sub(r'/\*.*?\*/', '', text, flags=re.DOTALL)
    tokens = []
    pattern = r'''(?:0x[0-9a-fA-F]+|[0-9]+|\][ \t]*;|;|/dts-v1/;|[{};=<>:]|[a-zA-Z_][a-zA-Z0-9_,\-@#.]*|&[a-zA-Z_][a-zA-Z0-9_@\-]*|"[^"]*")'''
    for m in re.finditer(pattern, text):
        t = m.group(0).strip()
        if t:
            tokens.append(t)
    return tokens

def _parse_property_value(tokens: List[str], pos: int) -> tuple:
    values = []
    string_val = None
    phandles = []
    i = pos

    if i >= len(tokens):
        return values, string_val, phandles, i

    if tokens[i] == '<':
        i += 1
        while i < len(tokens) and tokens[i] != '>':
            t = tokens[i]
            if t.startswith('&'):  # phandle 引用
                lbl = t[1:]  # strip &
                phandles.append(lbl)
                values.append(0)  # placeholder
                i += 1
                # 收集 phandle 后的 cell 值
                while i < len(tokens) and tokens[i] not in ('>', '<', ';', '}', '{'):
                    if tokens[i].startswith('&'):
                        break  # 下一个 phandle
                    if tokens[i].startswith('0x'):
                        values.append(int(tokens[i], 16))
                    elif tokens[i].lstrip('-').isdigit():
                        values.append(int(tokens[i]))
                    i += 1
                continue
            elif t.startswith('0x'):
                values.append(int(t, 16))
                i += 1
            elif t.isdigit() or (t.startswith('-') and t[1:].isdigit()):
                values.append(int(t))
                i += 1
            else:
                i += 1
        if i < len(tokens) and tokens[i] == '>':
            i += 1
    elif tokens[i].startswith('"'):
        string_val = tokens[i].strip('"')
        i += 1

    return values, string_val, phandles, i

def _parse_node(tokens: List[str], pos: int, parent: Optional[DtsNode] = None) -> tuple:
    i = pos
    if i < len(tokens) and tokens[i] == '/dts-v1/':
        i += 1
        if i < len(tokens) and tokens[i] == ';':
            i += 1

    label = ""
    if i + 1 < len(tokens) and tokens[i+1] == ':':
        label = tokens[i]
        i += 2
    elif i < len(tokens) and tokens[i].endswith(':'):
        label = tokens[i][:-1]
        i += 1

    if i >= len(tokens):
        return None, i

    name = tokens[i]
    addr = -1
    i += 1

    if i < len(tokens) and tokens[i].startswith('@'):
        addr_str = tokens[i][1:]
        try:
            addr = int(addr_str, 16) if addr_str.startswith('0x') else int(addr_str)
        except ValueError:
            pass
        i += 1

    node = DtsNode(name=name, label=label, addr=addr, parent=parent)

    if i < len(tokens) and tokens[i] == '{':
        i += 1
        while i < len(tokens) and tokens[i] != '}':
            t = tokens[i]

            if (t.endswith(':') or
                (i + 2 < len(tokens) and tokens[i+1] == ':') or
                (i + 1 < len(tokens) and tokens[i+1] == '{')):
                child, i = _parse_node(tokens, i, parent=node)
                if child:
                    node.children.append(child)
                continue

            if t.startswith('&'):
                i += 1
                if i < len(tokens) and tokens[i] == '{':
                    i += 1
                    depth = 1
                    while i < len(tokens) and depth > 0:
                        if tokens[i] == '{': depth += 1
                        elif tokens[i] == '}': depth -= 1
                        i += 1
                continue

            prop_name = t
            i += 1

            if i < len(tokens) and tokens[i] == '=':
                i += 1
                values, str_val, phandles, i = _parse_property_value(tokens, i)
                node.properties[prop_name] = DtsProperty(
                    name=prop_name, values=values, string_val=str_val, phandles=phandles
                )
                if i < len(tokens) and tokens[i] == ';':
                    i += 1
            elif i < len(tokens) and tokens[i] == ';':
                i += 1

        if i < len(tokens) and tokens[i] == '}':
            i += 1
        if i < len(tokens) and tokens[i] == ';':
            i += 1

    return node, i

def parse_dts(text: str) -> DtsNode:
    tokens = _tokenize(text)
    root, _ = _parse_node(tokens, 0)
    return root

# =========================================================
# 代码生成
# =========================================================

def _to_upper(name: str) -> str:
    name = name.split('@')[0]
    name = re.sub(r'[^a-zA-Z0-9]', '_', name)
    return name.upper()

def _macro_name(dev: DtsNode) -> str:
    """设备宏名：优先 label，否则 name（去 @addr）"""
    if dev.label:
        return _to_upper(dev.label)
    return _to_upper(dev.name)

def _get_reg(node: DtsNode) -> tuple:
    prop = node.properties.get('reg')
    if prop and len(prop.values) >= 2:
        return prop.values[0], prop.values[1]
    return 0, 0

def _get_int_prop(node: DtsNode, name: str, default: int = 0) -> int:
    prop = node.properties.get(name)
    if prop and prop.values:
        return prop.values[0]
    return default

def _get_dma(node: DtsNode) -> int:
    prop = node.properties.get('dmas')
    if prop and len(prop.values) >= 1:
        return prop.values[1] if len(prop.values) >= 2 else prop.values[0]
    return 0xFF

def _get_phandle_cell(node: DtsNode, prop_name: str, cell_idx: int = 1, default: int = 0xFF) -> int:
    """从 phandle 属性中提取 cell 值。clocks=<&sysclk 5> → cell_idx=1 → 5"""
    prop = node.properties.get(prop_name)
    if prop and len(prop.values) > cell_idx:
        return prop.values[cell_idx]
    return default

def _get_interrupts(node: DtsNode):
    """提取 interrupts 属性：[irq_num, irq_priority]"""
    prop = node.properties.get('interrupts')
    if prop and len(prop.values) >= 2:
        return prop.values[0], prop.values[1]
    elif prop and len(prop.values) >= 1:
        return prop.values[0], 0
    return 0xFF, 0

def _get_memory_region(node: DtsNode):
    """提取 memory-region phandle 标签名。memory-region=<&npu_sram> → 'npu_sram'"""
    prop = node.properties.get('memory-region')
    if prop and prop.phandles:
        return prop.phandles[0]
    return ''

def _get_npu_caps(node: DtsNode) -> dict:
    """提取 npu_caps 子节点属性。"""
    for child in node.children:
        if child.name == 'npu_caps':
            return {
                'macs_per_cycle': _get_int_prop(child, 'macs_per_cycle', 0),
                'arch_version': _get_int_prop(child, 'arch_version', 0),
            }
    return {}

# opcode name → C enum value mapping
OPCODE_MAP = {
    'conv2d':          2,   # OP_CONV2D
    'relu':            3,   # OP_RELU
    'pool2d':          4,   # OP_POOL2D
    'matmul':          5,   # OP_MATMUL
    'concat':          6,   # OP_CONCAT
    'reshape':         7,   # OP_RESHAPE
    'memcopy':         8,   # OP_MEMCOPY
    'softmax':         9,   # OP_SOFTMAX
    'add':             10,  # OP_ADD
    'relu6':           11,  # OP_RELU6
    'clip':            16,  # OP_CLIP
    'batchnorm':       15,  # OP_BATCHNORM
    'transpose':       17,  # OP_TRANSPOSE
    'squeeze':         18,  # OP_SQUEEZE
    'fully_connected': 19,  # OP_FULLY_CONNECTED
    'tanh':            20,  # OP_TANH
    'sigmoid':         21,  # OP_SIGMOID
    'global_avg_pool': 22,  # OP_MEAN
    'depthwise_conv':  23,  # OP_DEPTHWISE_CONV
    'mul':             24,  # OP_MUL
}

def generate_header(root: DtsNode) -> str:
    lines = []
    lines.append("/* Auto-generated by dts_parser.py -- DO NOT EDIT */")
    lines.append("")
    lines.append("#ifndef LN_DTS_GEN_H")
    lines.append("#define LN_DTS_GEN_H")
    lines.append("")

    # ---- 构建 label → device_type 查找表 ----
    label_to_dev = {}   # label → (name_upper, device_type_str)
    def collect_labels(node: DtsNode):
        if node.label and 'device_type' in node.properties:
            dt = node.properties['device_type']
            dt_str = dt.string_val if dt.string_val else 'unknown'
            label_to_dev[node.label] = (_to_upper(node.name), dt_str)
        for child in node.children:
            collect_labels(child)
    if root:
        collect_labels(root)

    # ---- 收集计算设备 ----
    devices = []
    def collect_devices(node: DtsNode):
        if 'device_type' in node.properties:
            s = node.properties.get('status', DtsProperty('status', []))
            if s.string_val in (None, 'okay', ''):
                devices.append(node)
        for child in node.children:
            collect_devices(child)
    if root:
        collect_devices(root)

    lines.append(f"#define LN_DTS_NUM_DEVICES  {len(devices)}")
    lines.append("")

    # ---- 构建全节点 label→node 映射（用于 memory-region 解析） ----
    label_to_node = {}
    def map_labels(node: DtsNode):
        if node.label:
            label_to_node[node.label] = node
        for child in node.children:
            map_labels(child)
    if root:
        map_labels(root)

    for dev in devices:
        name = _macro_name(dev)
        base, size = _get_reg(dev)
        align = _get_int_prop(dev, 'alignment', 4)
        dt = dev.properties.get('device_type', DtsProperty('', []))
        dt_str = dt.string_val if dt.string_val else 'unknown'
        dma = _get_dma(dev)
        compat = dev.properties.get('compatible', DtsProperty('', []))
        compat_str = compat.string_val if compat.string_val else ''

        # v2.4: 提取 RK3588 风格属性
        clock_id = _get_phandle_cell(dev, 'clocks', 1, 0xFF)
        irq_num, irq_pri = _get_interrupts(dev)
        reset_id = _get_phandle_cell(dev, 'resets', 1, 0xFF)
        mem_region_label = _get_memory_region(dev)
        npu_caps = _get_npu_caps(dev)

        lines.append(f"/* {dev.name} — {compat_str} */")
        lines.append(f"#define LN_DTS_{name}_BASE        0x{base:08X}")
        lines.append(f"#define LN_DTS_{name}_SIZE        0x{size:08X}")
        lines.append(f"#define LN_DTS_{name}_ALIGN       {align}")
        if dma != 0xFF:
            lines.append(f"#define LN_DTS_{name}_DMA_CHANNEL  {dma}")

        # v2.4: 硬件接口属性（仅非默认值时输出）
        if clock_id != 0xFF:
            lines.append(f"#define LN_DTS_{name}_CLOCK_ID   {clock_id}")
        if irq_num != 0xFF:
            lines.append(f"#define LN_DTS_{name}_IRQ_NUM    {irq_num}")
            lines.append(f"#define LN_DTS_{name}_IRQ_PRI    {irq_pri}")
        if reset_id != 0xFF:
            lines.append(f"#define LN_DTS_{name}_RESET_ID   {reset_id}")

        # v2.4: memory-region — 解析 phandle 获取数据 SRAM 基址/大小
        if mem_region_label and mem_region_label in label_to_node:
            mr_node = label_to_node[mem_region_label]
            mr_base, mr_size = _get_reg(mr_node)
            lines.append(f"#define LN_DTS_{name}_MEM_REGION_BASE  0x{mr_base:08X}")
            lines.append(f"#define LN_DTS_{name}_MEM_REGION_SIZE  0x{mr_size:08X}")

        # v2.4: NPU 能力信息
        if npu_caps.get('macs_per_cycle', 0) > 0:
            lines.append(f"#define LN_DTS_{name}_MACS_PER_CYCLE  {npu_caps['macs_per_cycle']}")
        if npu_caps.get('arch_version', 0) > 0:
            lines.append(f"#define LN_DTS_{name}_ARCH_VERSION  {npu_caps['arch_version']}")

        lines.append("")

    # ---- 向后兼容别名（第一个 CPU/NPU/DDR/FLASH 设备） ----
    cpu_done = npu_done = ddr_done = flash_done = False
    for dev in devices:
        name = _macro_name(dev)
        dt = dev.properties.get('device_type', DtsProperty('', []))
        dt_str = dt.string_val if dt.string_val else ''
        compat = dev.properties.get('compatible', DtsProperty('', []))
        compat_str = compat.string_val if compat.string_val else ''
        base, size = _get_reg(dev)
        align = _get_int_prop(dev, 'alignment', 4)
        dma = _get_dma(dev)
        mem_region_label = _get_memory_region(dev)

        # v2.4: "memory" 类型区分 SRAM 和 DDR
        if dt_str == 'memory' and compat_str == 'lightnet,sram-v1':
            dt_alias = 'sram'  # 不映射到 DDR
        elif dt_str == 'memory' and compat_str == 'lightnet,ddr-v1':
            dt_alias = 'ddr'
        else:
            dt_alias = dt_str

        alias_names = {'cpu': ('CPU', cpu_done), 'npu': ('NPU', npu_done),
                       'ddr': ('DDR', ddr_done), 'flash': ('FLASH', flash_done)}
        if dt_alias in alias_names:
            alias, done = alias_names[dt_alias]
            if not done and name.upper() != alias:
                # v2.4: 向后兼容 _BASE/_SIZE 指向数据内存（memory-region），而非 MMIO
                # 这是 codegen 和运行时 arena 分配所需的值
                if dt_alias in ('cpu', 'npu') and mem_region_label and mem_region_label in label_to_node:
                    mr_node = label_to_node[mem_region_label]
                    mr_base, mr_size = _get_reg(mr_node)
                    lines.append(f"#define LN_DTS_{alias}_BASE   0x{mr_base:08X}")
                    lines.append(f"#define LN_DTS_{alias}_SIZE   0x{mr_size:08X}")
                else:
                    lines.append(f"#define LN_DTS_{alias}_BASE   LN_DTS_{name}_BASE")
                    lines.append(f"#define LN_DTS_{alias}_SIZE   LN_DTS_{name}_SIZE")
                lines.append(f"#define LN_DTS_{alias}_ALIGN  LN_DTS_{name}_ALIGN")
                if dt_alias == 'npu' and dma != 0xFF:
                    lines.append(f"#define LN_DTS_{alias}_DMA_CHANNEL  LN_DTS_{name}_DMA_CHANNEL")
                # v2.4: memory-region 向后兼容别名（即使是 cpu/npu 已经通过 _BASE 指向也要生成显式宏）
                if dt_alias in ('cpu', 'npu') and mem_region_label and mem_region_label in label_to_node:
                    mr_node = label_to_node[mem_region_label]
                    mr_base, mr_size = _get_reg(mr_node)
                    lines.append(f"#define LN_DTS_{alias}_MEM_REGION_BASE  0x{mr_base:08X}")
                    lines.append(f"#define LN_DTS_{alias}_MEM_REGION_SIZE  0x{mr_size:08X}")
                lines.append("")
            if dt_alias == 'cpu': cpu_done = True
            elif dt_alias == 'npu': npu_done = True
            elif dt_alias == 'ddr': ddr_done = True
            elif dt_alias == 'flash': flash_done = True

    # ---- op_caps → capability lookup table ----
    op_caps_node = None
    def find_op_caps(node: DtsNode):
        nonlocal op_caps_node
        if node.name == 'op_caps':
            op_caps_node = node
        for child in node.children:
            find_op_caps(child)
    if root:
        find_op_caps(root)

    if op_caps_node:
        # 为每个 op 生成候选设备列表
        lines.append("/* ---- Operator → Device Candidate Tables ---- */")
        lines.append("/* Each entry: {opcode, num_candidates, {device_ids...}} */")
        lines.append("")

        # 构建 device label → id 和 name → id 映射
        label_to_id = {}
        name_to_id = {}
        for i, dev in enumerate(devices):
            if dev.label:
                label_to_id[dev.label] = i
            name_to_id[dev.name] = i            # "cpu@0"
            name_to_id[dev.name.split('@')[0]] = i  # "cpu"

        entries = []
        for prop_name, prop in op_caps_node.properties.items():
            opcode = OPCODE_MAP.get(prop_name)
            if opcode is None:
                continue

            dev_ids = []
            for ph in prop.phandles:
                if ph in label_to_id:
                    dev_ids.append(label_to_id[ph])
                elif ph in name_to_id:
                    dev_ids.append(name_to_id[ph])
                elif ph.split('@')[0] in name_to_id:
                    dev_ids.append(name_to_id[ph.split('@')[0]])

            if dev_ids:
                entries.append((opcode, prop_name, dev_ids))

        # 生成宏数组
        lines.append("#define LN_DTS_CAPS_COUNT  {}".format(len(entries)))
        lines.append("")

        for opcode, prop_name, dev_ids in entries:
            ids_str = ", ".join(str(d) for d in dev_ids)
            lines.append(f"/* {prop_name} (OP={opcode}): candidates={dev_ids} */")
            lines.append(f"#define LN_DTS_CAPS_{prop_name.upper()}_DEVS  {{{ids_str}}}")
            lines.append(f"#define LN_DTS_CAPS_{prop_name.upper()}_COUNT  {len(dev_ids)}")
            lines.append(f"#define LN_DTS_CAPS_{prop_name.upper()}_OPCODE  {opcode}")
            lines.append("")

        # 生成一个统一的查询表
        lines.append("/* Unified capability lookup table */")
        lines.append("typedef struct { int opcode; uint8_t count; uint8_t devs[4]; } ln_dts_cap_entry_t;")
        lines.append("")
        lines.append("#define LN_DTS_CAP_TABLE { \\")
        for opcode, prop_name, dev_ids in entries:
            ids_pad = list(dev_ids) + [0xFF] * (4 - len(dev_ids))
            ids_str = ", ".join(str(d) for d in ids_pad[:4])
            lines.append(f"    {{{opcode}, {len(dev_ids)}, {{{ids_str}}}}}, \\")
        lines.append("}")
        lines.append("")
    else:
        lines.append("/* No op_caps node — fallback: all ops → DEVICE_CPU */")
        lines.append("#define LN_DTS_CAPS_COUNT  0")
        lines.append("")

    lines.append("#endif /* LN_DTS_GEN_H */")
    lines.append("")
    return '\n'.join(lines)


# =========================================================
# CLI
# =========================================================

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='LightNet DTS Parser')
    ap.add_argument('dts_file', help='Input .dts file')
    ap.add_argument('-o', '--output', help='Output C header file (ln_dts_gen.h)')
    args = ap.parse_args()

    with open(args.dts_file, 'r', encoding='utf-8') as f:
        text = f.read()

    root = parse_dts(text)
    header = generate_header(root)

    if args.output:
        os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
        with open(args.output, 'w') as f:
            f.write(header)
        print(f"Generated: {args.output}")
    else:
        print(header)
