# ML Compilation and Edge Runtimes

A comparison of three ways of turning a trained model into CPU code:

- **Apache TVM** — an ML compiler that generates kernels from a graph-level IR (Relax) through a loop-level IR (TensorIR) to LLVM, with rule-based (DLight) and search-based (MetaSchedule) scheduling.
- **LiteRT** — a mobile runtime that converts models to a FlatBuffer graph and dispatches them to hand-optimized kernel libraries (built-in kernels, XNNPACK).
- **llama.cpp** — an LLM runtime built on hand-written ggml kernels and block-quantized GGUF weights.

Models: ResNet-18 (1×3×224×224) and GPT-2 small (128 tokens) for the compiler/runtime comparison; GPT-2 and Qwen2.5-1.5B/0.5B-Instruct for the LLM runtime study.

## Contents

| Notebook | Environment | Scope |
|---|---|---|
| `notebooks/pa5_tvm.ipynb` | `tvm` | Model export and graph inspection; Relax import; pass-by-pass lowering and fusion; TensorIR and generated code; MetaSchedule tuning; correctness, latency and per-kernel profiling |
| `notebooks/pa5_litert.ipynb` | `litert` | Conversion to `.tflite`; operator histograms; XNNPACK vs. built-in kernels; operator-level profiling; dynamic-range INT8 quantization |
| `notebooks/pa5_llamacpp.ipynb` | `llamacpp` | GGUF inspection; Q8_0/Q4_0 dequantization in NumPy; bits per weight and file sizes; the ggml graph; roofline analysis of prefill and decode; perplexity vs. size and speed; importance-matrix quantization; deployment under a memory and speed budget |

Each notebook begins with the environment setup and verification cells (package installation, data preparation, model export, toolchain checks) and continues with the analysis. The three toolchains have conflicting Python dependencies and must run in separate environments.

## Requirements

- Linux x86-64, CPU only; Python 3.10–3.13
- Internet access (PyPI, GitHub, Hugging Face) for packages, models and datasets
- About 20 GB of free disk space and 16 GB of RAM

Pinned versions: `apache-tvm==0.25.0`, `apache-tvm-ffi==0.1.12`, `ai-edge-litert==2.2.0`, `litert-torch==0.9.4`, `ai-edge-quantizer==0.9.0`, `jax==0.9.2`, llama.cpp tag `b12223` (commit `0c6dca2`). The notebooks install these themselves.

## Running

Open a notebook in a fresh environment and run all cells. Each notebook is self-contained and writes its outputs to `ai624_a5/` in the working directory.

- **Results** are written to `results_<session>.json` as soon as they are measured, and a Markdown summary to `report_<session>.md`.
- **Long steps** (tuning, quantization, perplexity, benchmarks) are skipped when their results already exist, so an interrupted run can be resumed by running the notebook again. To resume in a new environment, copy the previous `ai624_a5/` folder into place, or set `RESUME_FROM` in the first analysis cell.
- **Packaging**: the last cell writes `ai624_a5_<session>_outputs.zip` with all results, logs, IR and code dumps, profiles and figures (files larger than 50 MB, such as model binaries, are excluded and can be regenerated with the commands below).

Thread count: all timings use 2 threads (`TVM_NUM_THREADS=2`, `torch.set_num_threads(2)`, `Interpreter(num_threads=2)`, `benchmark_model --num_threads=2`, llama.cpp `-t 2`). Accuracy-only runs (perplexity, importance matrix) use all available cores.

Graph screenshots use [Model Explorer](https://github.com/google-ai-edge/model-explorer) locally:
```
pip install ai-edge-model-explorer==0.1.34 torch==<version recorded in env_tvm.txt>
model-explorer resnet18.pt2 gpt2.pt2
model-explorer gpt2_fp32.tflite resnet18_fp32.tflite resnet18_int8_dr.tflite
```

## Commands

**llama.cpp build**
```
git clone --depth 1 --branch b12223 https://github.com/ggml-org/llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_OPENSSL=OFF
cmake --build build --config Release -j $(nproc) --target llama-simple llama-bench llama-quantize \
      llama-perplexity llama-imatrix llama-eval-callback
pip install -e llama.cpp/gguf-py sentencepiece
```
A one-line fix is applied to `conversion/gpt2.py` so that the attention-mask buffers are skipped during conversion.

**Conversion and quantization**
```
python llama.cpp/convert_hf_to_gguf.py <openai-community/gpt2> --outtype f32 --outfile gpt2-f32.gguf
llama-quantize --pure gpt2-f32.gguf gpt2-q8_0-pure.gguf Q8_0
llama-quantize gpt2-f32.gguf gpt2-q4_k_m.gguf Q4_K_M
llama-quantize qwen2.5-1.5b-instruct-fp16.gguf qwen2.5-1.5b-q6_k.gguf Q6_K
llama-imatrix -m qwen2.5-1.5b-instruct-fp16.gguf -f calib.train.txt -o qwen1.5b-imatrix.gguf -c 512 --chunks 40
llama-quantize --imatrix qwen1.5b-imatrix.gguf qwen2.5-1.5b-instruct-fp16.gguf qwen2.5-1.5b-q3_k_m-imat.gguf Q3_K_M
```

**Measurement**
```
llama-perplexity -m <model> -f wiki.test.raw -c 512 --chunks 40 [-ctk q8_0 -ctv q8_0 -fa on]
llama-bench -m <model> -p 512 -n 128 -r 5 -t {1,2} -o json
llama-bench -m <model> -p 0 -n 64 -d 2048 -r 3 -t 2 [-ctk q8_0 -ctv q8_0 -fa on] -o json
benchmark_model --graph=<model>.tflite --num_threads=2 --enable_op_profiling=true --use_xnnpack={true,false}
```

**LiteRT**: `litert_torch.convert(model, (x,)).export(path)`; INT8 with the `ai_edge_quantizer` recipe `dynamic_wi8_afp32`.

**TVM**: `from_exported_program(..., keep_params_as_input=True)`; target `{"kind": "llvm", "mcpu": <host CPU>, "num-cores": 2}`; MetaSchedule on the convolution and matrix-multiplication tasks, 32 trials per task, then DLight for the remaining kernels.

## Model sources

- ResNet-18: torchvision `ResNet18_Weights.IMAGENET1K_V1`
- GPT-2 small: `openai-community/gpt2`
- Qwen2.5-1.5B-Instruct: `Qwen/Qwen2.5-1.5B-Instruct-GGUF` (FP16; other formats quantized from it)
- Qwen2.5-0.5B-Instruct: `Qwen/Qwen2.5-0.5B-Instruct-GGUF` (FP16, quantized to Q8_0)
- Data: Imagenette validation split (200 images), WikiText-2 raw (test split for evaluation, train split for calibration)

## Repository layout

```
notebooks/              generated notebooks (one per environment)
src/tasks_*.py          analysis cells per environment ('# %%' cell markers)
src/common_tasks.py     result checkpointing and report helpers
src/pa5_tutorial.ipynb  environment setup and verification cells
src/build_notebooks.py  regenerates notebooks/:  python src/build_notebooks.py
results.md              report
```
