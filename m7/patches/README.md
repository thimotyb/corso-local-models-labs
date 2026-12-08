# Loop patch for llama.cpp (Qwen4-35B-A3B)

`qwen4exp-loop-fixed.patch` is the `qwen4exp-loop.patch` of
[internet-projects/looped-qwen4](https://github.com/internet-projects/looped-qwen4)
(MIT), applied to llama.cpp `4e79b86` (8 December 2026), plus one fix in
`src/models/models.h`.

The fix: `layer_phys()` divides by the width of the loop core. Without a loop
file the width is 0. The Qwen4 GGUFs updated on 8 December 2026 carry the new
MTP block as layer 40, which reaches that division, so the unfixed patch
crashes with a floating point exception while loading, even with one pass.
With the fix, a layer maps to itself when there is no loop.

Build (CUDA, RTX 50 series):

```bash
git clone https://github.com/ggml-org/llama.cpp.git && cd llama.cpp
git checkout 4e79b86168a054ee3ad936cb805eda25bd72cb5b
git apply ../m7/patches/qwen4exp-loop-fixed.patch
cmake -S . -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server
```
