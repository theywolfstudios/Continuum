# Third-party notices

H3 Continuum Join interoperates with, but does not bundle source code from:

- ComfyUI native MiniMax H3 implementation
- ComfyUI-Spectrum-MiniMax-H3
- ComfyUI-SolAttn_triton
- SageAttention / ComfyUI-KJNodes

The package calls public ComfyUI sampling, VAE, ModelPatcher wrapper, NestedTensor, and native H3 payload/layout contracts. Optional accelerators must be installed separately and remain governed by their own licenses.

This package was independently implemented. No source files from the optional accelerator repositories are included.

## Ported code

`v3/tail_drop.py` ports code from H3 Motion Context 0.8.0
(https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context, by NikoDemon80),
which is licensed GPL-3.0: `_drop_tail`, and the sound hold and release ramp
of `MiniMaxH3MotionContext._masked` in its `nodes.py`. The method is Roycho's
(roycho87, Geiru Context Suite), from seitanism's MultiRef. That ported code
remains under GPL-3.0; this repository's MIT licence does not relicense it.
