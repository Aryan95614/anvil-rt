"""8-bit weights for a TensorRT engine (weight-only, the like-for-like baseline for Anvil-1's W8): every MatMul whose
weight is a 2-D fp16 initializer gets an int8 copy with one scale per output column, through DequantizeLinear, so
TensorRT can keep the weights in int8 (half the memory) and dequantize inside its kernels, if it supports that here.

`python -m brain_ref.trt_w8 <in.onnx> <out.onnx> [--opset19]`
--opset19: fp16 scales and a DequantizeLinear that outputs fp16 directly (opset 19); default: f32 scales then a Cast.
"""

import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper


def main(src: str, dst: str, opset19: bool) -> None:
    m = onnx.load(src)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    new_nodes, n_q = [], 0
    for node in g.node:
        w = inits.get(node.input[1]) if node.op_type == "MatMul" and len(node.input) > 1 else None
        if w is None or len(w.dims) != 2 or w.data_type != onnx.TensorProto.FLOAT16:
            new_nodes.append(node)
            continue
        a = numpy_helper.to_array(w).astype(np.float32)  # (K, N)
        scale = np.maximum(np.abs(a).max(axis=0), 1e-8) / 127.0
        q = np.clip(np.round(a / scale), -127, 127).astype(np.int8)
        base = w.name
        g.initializer.remove(w)
        g.initializer.append(numpy_helper.from_array(q, base + "_q"))
        sdt = np.float16 if opset19 else np.float32
        g.initializer.append(numpy_helper.from_array(scale.astype(sdt), base + "_s"))
        dq_out = base + ("_dq" if opset19 else "_dq32")
        new_nodes.append(helper.make_node("DequantizeLinear", [base + "_q", base + "_s"], [dq_out], axis=1))
        if not opset19:
            new_nodes.append(helper.make_node("Cast", [dq_out], [base + "_dq"], to=onnx.TensorProto.FLOAT16))
        node.input[1] = base + "_dq"
        new_nodes.append(node)
        n_q += 1
    del g.node[:]
    g.node.extend(new_nodes)
    if opset19:
        for o in m.opset_import:
            if o.domain in ("", "ai.onnx"):
                o.version = max(o.version, 19)
    onnx.save(m, dst)
    print(f"quantized {n_q} matmul weights -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--opset19" in sys.argv)
