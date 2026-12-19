#!/usr/bin/env python3
"""Direct PyTorch -> TFLite FlatBuffer v3 int8 Exporter for OpenMV fw v4.0.1.

Serializes ``FOMOFaceNet`` directly into a valid TFLite FlatBuffer (``TFL3``)
with per-channel symmetric int8 weights, int32 biases, and int8 activations
using ONLY ops & op-versions supported by OpenMV Cam H7 Plus firmware v4.0.1
(TFLM 2021 / CMSIS-NN):
  - ``CONV_2D`` (builtin_code=3, version=3)
  - ``DEPTHWISE_CONV_2D`` (builtin_code=4, version=3)
  - ``SOFTMAX`` (builtin_code=25, version=2)

Zero TensorFlow dependency required (runs natively on Python 3.14 + PyTorch + flatbuffers).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import flatbuffers
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from training.fomo_model import FOMOFaceNet

# TFLite schema v3 enums
TENSOR_FLOAT32 = 0
TENSOR_INT32 = 2
TENSOR_UINT8 = 3
TENSOR_INT8 = 9

BUILTIN_CONV_2D = 3
BUILTIN_DEPTHWISE_CONV_2D = 4
BUILTIN_RESHAPE = 22
BUILTIN_SOFTMAX = 25

OPT_CONV_2D = 1
OPT_DEPTHWISE_CONV_2D = 2
OPT_SOFTMAX = 9
OPT_RESHAPE = 45

PAD_SAME = 0
PAD_VALID = 1

ACT_NONE = 0
ACT_RELU = 1
ACT_RELU6 = 3


def fold_conv_bn(conv: nn.Conv2d, bn: Optional[nn.BatchNorm2d]) -> Tuple[np.ndarray, np.ndarray]:
    """Fold BatchNorm2d into Conv2d weights & biases in float32 (PyTorch OIHW)."""
    w = conv.weight.detach().cpu().float().numpy()
    b = conv.bias.detach().cpu().float().numpy() if conv.bias is not None else np.zeros(w.shape[0], dtype=np.float32)
    if bn is None:
        return w, b
    gamma = bn.weight.detach().cpu().float().numpy()
    beta = bn.bias.detach().cpu().float().numpy()
    mean = bn.running_mean.detach().cpu().float().numpy()
    var = bn.running_var.detach().cpu().float().numpy()
    eps = float(bn.eps)
    inv_std = gamma / np.sqrt(var + eps)
    w_folded = w * inv_std.reshape(-1, 1, 1, 1)
    b_folded = (b - mean) * inv_std + beta
    return w_folded.astype(np.float32), b_folded.astype(np.float32)


def _calc_asymmetric_qparams_int8(min_val: float, max_val: float) -> Tuple[float, int]:
    """Compute int8 asymmetric (scale, zero_point) covering [min_val, max_val] including 0."""
    lo = min(0.0, float(min_val))
    hi = max(0.0, float(max_val))
    if hi - lo < 1e-6:
        hi = lo + 1.0
    scale = (hi - lo) / 255.0
    zp = int(round(-128.0 - lo / scale))
    zp = max(-128, min(127, zp))
    return float(scale), zp


def _quantize_weights_per_channel_int8(
    w_oihw: np.ndarray,
    is_depthwise: bool,
    input_scale: float,
    b_float: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, List[float], List[int], int]:
    """Quantize Conv2D/DepthwiseConv2D weights per-channel symmetric int8 & bias int32.

    TFLite layouts:
      - CONV_2D:           [out_ch, kh, kw, in_ch]  (quantized_dimension = 0)
      - DEPTHWISE_CONV_2D: [1, kh, kw, out_ch]      (quantized_dimension = 3)
    """
    out_ch = w_oihw.shape[0]
    w_scales: List[float] = []
    w_zps: List[int] = [0] * out_ch
    w_q_oihw = np.zeros_like(w_oihw, dtype=np.int8)
    b_q = np.zeros(out_ch, dtype=np.int32)

    for c in range(out_ch):
        max_abs = float(np.max(np.abs(w_oihw[c])))
        s = max(max_abs / 127.0, 1e-7)
        w_scales.append(s)
        q = np.clip(np.round(w_oihw[c] / s), -127, 127).astype(np.int8)
        w_q_oihw[c] = q
        b_scale = input_scale * s
        b_q[c] = int(np.clip(np.round(b_float[c] / max(b_scale, 1e-12)), -(2**31 - 1), 2**31 - 1))

    if is_depthwise:
        # PyTorch DWConv weight is [out_ch, 1, kh, kw] -> TFLite [1, kh, kw, out_ch]
        w_tflite = np.transpose(w_q_oihw, (1, 2, 3, 0)).copy()
        q_dim = 3
    else:
        # PyTorch Conv weight is [out_ch, in_ch, kh, kw] -> TFLite [out_ch, kh, kw, in_ch]
        w_tflite = np.transpose(w_q_oihw, (0, 2, 3, 1)).copy()
        q_dim = 0

    return w_tflite, b_q, w_scales, w_zps, q_dim


@dataclass
class _TensorSpec:
    name: str
    shape: List[int]
    dtype: int
    buffer_idx: int
    scales: List[float]
    zero_points: List[int]
    quantized_dimension: int = 0


@dataclass
class _OpSpec:
    opcode_idx: int
    inputs: List[int]
    outputs: List[int]
    opt_type: int
    opts: Dict[str, object]


# =============================================================================
#  Low-level FlatBuffer v3 builders (exact TFLite schema.fbs vtable slots)
# =============================================================================
def _build_int32_vec(b: flatbuffers.Builder, vals: Sequence[int]) -> int:
    b.StartVector(4, len(vals), 4)
    for v in reversed(vals):
        b.PrependInt32(int(v))
    return b.EndVector()


def _build_int64_vec(b: flatbuffers.Builder, vals: Sequence[int]) -> int:
    b.StartVector(8, len(vals), 8)
    for v in reversed(vals):
        b.PrependInt64(int(v))
    return b.EndVector()


def _build_float32_vec(b: flatbuffers.Builder, vals: Sequence[float]) -> int:
    b.StartVector(4, len(vals), 4)
    for v in reversed(vals):
        b.PrependFloat32(float(v))
    return b.EndVector()


def _build_uoffset_vec(b: flatbuffers.Builder, offsets: Sequence[int]) -> int:
    b.StartVector(4, len(offsets), 4)
    for off in reversed(offsets):
        b.PrependUOffsetTRelative(off)
    return b.EndVector()


def _build_buffer(b: flatbuffers.Builder, data: Optional[bytes]) -> int:
    data_off = 0
    if data:
        # 16-byte align raw tensor buffers for Cortex-M7 CMSIS-NN SIMD / int32 access
        n = len(data)
        b.StartVector(1, n, 16)
        b.head = b.head - n
        b.Bytes[b.head : b.head + n] = data
        data_off = b.EndVector()
    b.StartObject(1)
    if data_off:
        b.PrependUOffsetTRelativeSlot(0, data_off, 0)
    return b.EndObject()


def _build_quant_params(
    b: flatbuffers.Builder,
    scales: Sequence[float],
    zero_points: Sequence[int],
    quantized_dimension: int = 0,
) -> int:
    scale_off = _build_float32_vec(b, scales)
    zp_off = _build_int64_vec(b, zero_points)
    b.StartObject(7)
    b.PrependUOffsetTRelativeSlot(2, scale_off, 0)
    b.PrependUOffsetTRelativeSlot(3, zp_off, 0)
    if quantized_dimension != 0:
        b.PrependInt32Slot(6, int(quantized_dimension), 0)
    return b.EndObject()


def _build_tensor(b: flatbuffers.Builder, t: _TensorSpec) -> int:
    shape_off = _build_int32_vec(b, t.shape)
    name_off = b.CreateString(t.name)
    q_off = _build_quant_params(b, t.scales, t.zero_points, t.quantized_dimension)
    b.StartObject(5)
    b.PrependUOffsetTRelativeSlot(0, shape_off, 0)
    b.PrependInt8Slot(1, int(t.dtype), 0)
    b.PrependUint32Slot(2, int(t.buffer_idx), 0)
    b.PrependUOffsetTRelativeSlot(3, name_off, 0)
    b.PrependUOffsetTRelativeSlot(4, q_off, 0)
    return b.EndObject()


def _build_opcode(b: flatbuffers.Builder, builtin_code: int, version: int) -> int:
    b.StartObject(4)
    b.PrependInt8Slot(0, int(builtin_code), 0)
    b.PrependInt32Slot(2, int(version), 1)
    b.PrependInt32Slot(3, int(builtin_code), 0)
    return b.EndObject()


def _build_conv2d_opts(b: flatbuffers.Builder, padding: int, sw: int, sh: int, act: int) -> int:
    b.StartObject(6)
    b.PrependInt8Slot(0, int(padding), 0)
    b.PrependInt32Slot(1, int(sw), 0)
    b.PrependInt32Slot(2, int(sh), 0)
    b.PrependInt8Slot(3, int(act), 0)
    b.PrependInt32Slot(4, 1, 1)
    b.PrependInt32Slot(5, 1, 1)
    return b.EndObject()


def _build_dwconv2d_opts(b: flatbuffers.Builder, padding: int, sw: int, sh: int, mult: int, act: int) -> int:
    b.StartObject(7)
    b.PrependInt8Slot(0, int(padding), 0)
    b.PrependInt32Slot(1, int(sw), 0)
    b.PrependInt32Slot(2, int(sh), 0)
    b.PrependInt32Slot(3, int(mult), 0)
    b.PrependInt8Slot(4, int(act), 0)
    b.PrependInt32Slot(5, 1, 1)
    b.PrependInt32Slot(6, 1, 1)
    return b.EndObject()


def _build_softmax_opts(b: flatbuffers.Builder, beta: float = 1.0) -> int:
    b.StartObject(1)
    b.PrependFloat32Slot(0, float(beta), 0.0)
    return b.EndObject()


def _build_reshape_opts(b: flatbuffers.Builder, new_shape: Sequence[int]) -> int:
    sh_off = _build_int32_vec(b, new_shape)
    b.StartObject(1)
    b.PrependUOffsetTRelativeSlot(0, sh_off, 0)
    return b.EndObject()


def _build_operator(b: flatbuffers.Builder, op: _OpSpec) -> int:
    in_off = _build_int32_vec(b, op.inputs)
    out_off = _build_int32_vec(b, op.outputs)
    if op.opt_type == OPT_CONV_2D:
        opt_off = _build_conv2d_opts(
            b,
            int(op.opts["padding"]),
            int(op.opts["sw"]),
            int(op.opts["sh"]),
            int(op.opts["act"]),
        )
    elif op.opt_type == OPT_DEPTHWISE_CONV_2D:
        opt_off = _build_dwconv2d_opts(
            b,
            int(op.opts["padding"]),
            int(op.opts["sw"]),
            int(op.opts["sh"]),
            int(op.opts["mult"]),
            int(op.opts["act"]),
        )
    elif op.opt_type == OPT_SOFTMAX:
        opt_off = _build_softmax_opts(b, float(op.opts.get("beta", 1.0)))
    elif op.opt_type == OPT_RESHAPE:
        opt_off = _build_reshape_opts(b, op.opts["new_shape"])  # type: ignore[arg-type]
    else:
        opt_off = 0

    b.StartObject(5)
    b.PrependUint32Slot(0, int(op.opcode_idx), 0)
    b.PrependUOffsetTRelativeSlot(1, in_off, 0)
    b.PrependUOffsetTRelativeSlot(2, out_off, 0)
    b.PrependUint8Slot(3, int(op.opt_type), 0)
    if opt_off:
        b.PrependUOffsetTRelativeSlot(4, opt_off, 0)
    return b.EndObject()


def export_fomo_to_tflite_int8(
    model: FOMOFaceNet,
    calib_inputs: np.ndarray,
    output_path: Path,
) -> Path:
    """Fold BN, calibrate activations on ``calib_inputs`` (N, 1, 96, 96) in [0, 1], and write TFLite int8."""
    model.eval()
    x_cal = torch.from_numpy(np.asarray(calib_inputs, dtype=np.float32))
    if x_cal.ndim == 3:
        x_cal = x_cal.unsqueeze(1)

    # Fold BN layers and run calibration forward pass to collect exact activation ranges
    layers = model.iter_export_layers()
    folded: List[Tuple[str, np.ndarray, np.ndarray, int, bool, str]] = []
    act_ranges: List[Tuple[float, float]] = []

    with torch.no_grad():
        cur = x_cal
        for name, conv, bn, act_name in layers:
            w_f, b_f = fold_conv_bn(conv, bn)
            stride = int(conv.stride[0])
            is_dw = conv.groups == conv.in_channels and conv.in_channels > 1
            pad = w_f.shape[2] // 2
            wt = torch.from_numpy(w_f)
            bt = torch.from_numpy(b_f)
            # Match TFLite SAME padding for stride=2 on even sizes (pad right/bottom by 1, top/left by 0 when k=3,s=2)
            if stride == 2 and pad == 1:
                cur_p = F.pad(cur, (0, 1, 0, 1))
                out = F.conv2d(cur_p, wt, bt, stride=stride, padding=0, groups=conv.groups)
            else:
                out = F.conv2d(cur, wt, bt, stride=stride, padding=pad, groups=conv.groups)
            if act_name == "RELU6":
                out = F.relu6(out)
            lo = float(out.min().item())
            hi = float(out.max().item())
            if act_name == "RELU6":
                lo = 0.0
                hi = max(hi, 0.5)
            act_ranges.append((lo, hi))
            folded.append((name, w_f, b_f, stride, is_dw, act_name))
            cur = out

    # Build graph tables
    buffers: List[Optional[bytes]] = [None]  # buffer 0 MUST be empty
    tensors: List[_TensorSpec] = []
    ops: List[_OpSpec] = []

    opcodes = [
        (BUILTIN_CONV_2D, 3),           # opcode 0
        (BUILTIN_DEPTHWISE_CONV_2D, 3), # opcode 1
        (BUILTIN_SOFTMAX, 2),           # opcode 2
        (BUILTIN_RESHAPE, 1),           # opcode 3
    ]

    # Input tensor 0: [1, 96, 96, 1] int8 (pixel 0..255 -> -128..127, scale=1/255, zp=-128)
    in_scale = 1.0 / 255.0
    in_zp = -128
    h_cur, w_cur, c_cur = FOMOFaceNet.INPUT_SIZE, FOMOFaceNet.INPUT_SIZE, 1
    tensors.append(_TensorSpec(
        name="input",
        shape=[1, h_cur, w_cur, c_cur],
        dtype=TENSOR_INT8,
        buffer_idx=0,
        scales=[in_scale],
        zero_points=[in_zp],
    ))
    prev_tid = 0
    prev_scale = in_scale

    for idx, (name, w_f, b_f, stride, is_dw, act_name) in enumerate(folded):
        out_ch, _, kh, kw = w_f.shape
        w_q, b_q, w_scales, w_zps, q_dim = _quantize_weights_per_channel_int8(w_f, is_dw, prev_scale, b_f)

        # Weight buffer & tensor
        w_buf_idx = len(buffers)
        buffers.append(w_q.tobytes())
        w_tid = len(tensors)
        tensors.append(_TensorSpec(
            name=f"{name}_w",
            shape=list(w_q.shape),
            dtype=TENSOR_INT8,
            buffer_idx=w_buf_idx,
            scales=w_scales,
            zero_points=w_zps,
            quantized_dimension=q_dim,
        ))

        # Bias buffer & tensor (int32, per-channel scales = prev_scale * w_scale, zp=0)
        b_buf_idx = len(buffers)
        buffers.append(b_q.tobytes())
        b_tid = len(tensors)
        b_scales = [prev_scale * s for s in w_scales]
        tensors.append(_TensorSpec(
            name=f"{name}_b",
            shape=[out_ch],
            dtype=TENSOR_INT32,
            buffer_idx=b_buf_idx,
            scales=b_scales,
            zero_points=[0] * out_ch,
            quantized_dimension=0,
        ))

        # Output activation tensor
        h_cur = (h_cur + stride - 1) // stride
        w_cur = (w_cur + stride - 1) // stride
        c_cur = out_ch
        lo, hi = act_ranges[idx]
        out_scale, out_zp = _calc_asymmetric_qparams_int8(lo, hi)
        out_tid = len(tensors)
        tensors.append(_TensorSpec(
            name=f"{name}_out",
            shape=[1, h_cur, w_cur, c_cur],
            dtype=TENSOR_INT8,
            buffer_idx=0,
            scales=[out_scale],
            zero_points=[out_zp],
        ))

        act_code = ACT_RELU6 if act_name == "RELU6" else ACT_NONE
        if is_dw:
            ops.append(_OpSpec(
                opcode_idx=1,
                inputs=[prev_tid, w_tid, b_tid],
                outputs=[out_tid],
                opt_type=OPT_DEPTHWISE_CONV_2D,
                opts={"padding": PAD_SAME, "sw": stride, "sh": stride, "mult": 1, "act": act_code},
            ))
        else:
            ops.append(_OpSpec(
                opcode_idx=0,
                inputs=[prev_tid, w_tid, b_tid],
                outputs=[out_tid],
                opt_type=OPT_CONV_2D,
                opts={"padding": PAD_SAME, "sw": stride, "sh": stride, "act": act_code},
            ))

        prev_tid = out_tid
        prev_scale = out_scale

    # Final Softmax layer: TFLM int8 requires exact output scale = 1/256, zero_point = -128
    sm_tid = len(tensors)
    tensors.append(_TensorSpec(
        name="output_softmax",
        shape=[1, h_cur, w_cur, c_cur],
        dtype=TENSOR_INT8,
        buffer_idx=0,
        scales=[1.0 / 256.0],
        zero_points=[-128],
    ))
    ops.append(_OpSpec(
        opcode_idx=2,
        inputs=[prev_tid],
        outputs=[sm_tid],
        opt_type=OPT_SOFTMAX,
        opts={"beta": 1.0},
    ))

    # Flatten [1, 12, 12, 2] -> [1, 1, 1, 288] via RESHAPE so OpenMV fw v4.0.1 runs
    # reliably through net.classify(img) (bypassing the fw v4.0.1 tf.segment() bug).
    flat_n = h_cur * w_cur * c_cur
    new_shape_arr = np.array([1, 1, 1, flat_n], dtype=np.int32)
    sh_buf_idx = len(buffers)
    buffers.append(new_shape_arr.tobytes())
    sh_tid = len(tensors)
    tensors.append(_TensorSpec(
        name="reshape_shape",
        shape=[4],
        dtype=TENSOR_INT32,
        buffer_idx=sh_buf_idx,
        scales=[1.0],
        zero_points=[0],
    ))
    final_tid = len(tensors)
    tensors.append(_TensorSpec(
        name="output_grid_flat",
        shape=[1, 1, 1, flat_n],
        dtype=TENSOR_INT8,
        buffer_idx=0,
        scales=[1.0 / 256.0],
        zero_points=[-128],
    ))
    ops.append(_OpSpec(
        opcode_idx=3,
        inputs=[sm_tid, sh_tid],
        outputs=[final_tid],
        opt_type=OPT_RESHAPE,
        opts={"new_shape": [1, 1, 1, flat_n]},
    ))

    # Serialize FlatBuffer (TFL3)
    b = flatbuffers.Builder(65536)
    buf_offs = [_build_buffer(b, raw) for raw in buffers]
    buffers_vec = _build_uoffset_vec(b, buf_offs)

    tensor_offs = [_build_tensor(b, t) for t in tensors]
    tensors_vec = _build_uoffset_vec(b, tensor_offs)

    op_offs = [_build_operator(b, op) for op in ops]
    ops_vec = _build_uoffset_vec(b, op_offs)

    inputs_vec = _build_int32_vec(b, [0])
    outputs_vec = _build_int32_vec(b, [final_tid])
    sg_name = b.CreateString("main")

    b.StartObject(5)
    b.PrependUOffsetTRelativeSlot(0, tensors_vec, 0)
    b.PrependUOffsetTRelativeSlot(1, inputs_vec, 0)
    b.PrependUOffsetTRelativeSlot(2, outputs_vec, 0)
    b.PrependUOffsetTRelativeSlot(3, ops_vec, 0)
    b.PrependUOffsetTRelativeSlot(4, sg_name, 0)
    sg_off = b.EndObject()
    sgs_vec = _build_uoffset_vec(b, [sg_off])

    opcode_offs = [_build_opcode(b, code, ver) for code, ver in opcodes]
    opcodes_vec = _build_uoffset_vec(b, opcode_offs)
    desc_off = b.CreateString("FACE-EDGE-FORGE FOMO int8 (OpenMV fw 4.0.1)")

    b.StartObject(5)
    b.PrependUint32Slot(0, 3, 0)
    b.PrependUOffsetTRelativeSlot(1, opcodes_vec, 0)
    b.PrependUOffsetTRelativeSlot(2, sgs_vec, 0)
    b.PrependUOffsetTRelativeSlot(3, desc_off, 0)
    b.PrependUOffsetTRelativeSlot(4, buffers_vec, 0)
    model_off = b.EndObject()

    b.Finish(model_off, file_identifier=b"TFL3")
    raw_bytes = bytes(b.Output())

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(raw_bytes)
    return output_path


if __name__ == "__main__":
    net = FOMOFaceNet()
    dummy_cal = np.random.rand(8, 1, 96, 96).astype(np.float32)
    out = export_fomo_to_tflite_int8(net, dummy_cal, Path("models/fomo_face_smoke.tflite"))
    print(f"[export] Wrote {out} ({out.stat().st_size} bytes)")
