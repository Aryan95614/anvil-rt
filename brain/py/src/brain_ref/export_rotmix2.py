"""Mixed rotated W8T export with down_proj double-quantized offline (W8 -> f32 -> W.H -> W8), the exact arithmetic
`brain-rt`'s `w8a8::prepare(.., rotate = true)` performs at load on a plain down_proj, so the runtime no longer needs
f32 temporaries at load (on the 8 GB Jetson those stayed in the allocator pool and starved the LIBERO renderer).

Every other linear is rotated and quantized once, like `brain_ref.w8 --rotate`. Usage:
    python -m brain_ref.export_rotmix2 <out_file> <checkpoint_dir>
"""
import sys
from pathlib import Path

import torch

from . import w8


def main() -> None:
    out, src = Path(sys.argv[1]), Path(sys.argv[2])
    orig_quantize = w8.quantize
    orig_rotate = w8.rotate_input

    def rotate_input(t: torch.Tensor) -> torch.Tensor:
        # Called by convert() for every rotated linear; down_proj goes through W8 first.
        if getattr(rotate_input, "current", "").endswith("down_proj.weight"):
            q, s = orig_quantize(t)
            t = w8.dequantize(q, s)
        return orig_rotate(t)

    import inspect

    code = inspect.getsource(w8.convert)
    assert "if rotate:" in code
    # Tell rotate_input which tensor is being converted.
    code = code.replace("if rotate:", "rotate_input.current = name\n                if rotate:")
    ns = dict(w8.__dict__)
    ns["rotate_input"] = rotate_input
    exec(code, ns)
    ns["convert"](src, out, str(src), rotate=True)


if __name__ == "__main__":
    main()
