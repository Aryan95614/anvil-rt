Golden files: written by `brain_ref`, read by `brain-rt` tests. Tensors `input`, `output`, plus the weights the layer
uses under their PyTorch names; string metadata describes the layer. Keep each file under 1 MB. Files from the full
14.47 GB checkpoint that would be larger go in `golden/local/` (git-ignored).
`vjepa_small`, `vjepa_stuck` (and `local/vjepa_b_depth2`) come from `addons/vjepa_done/export_fixture.py`: a random-init
V-JEPA 2.1 reference model (fixed seed) on a random simulator frame, and the stuck rule's flags; tensors under `io/` are
the input and expected outputs, the rest are weights under the checkpoint's names.
