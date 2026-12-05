# llama.cpp-specexec
<div align="center">

<b>A (vibe-coded) [llama.cpp](https://github.com/ggml-org/llama.cpp) fork for Speculative Execution</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)


<figure>
<img width="1946" height="604" alt="qwen-demo-side-by-side" src="https://github.com/user-attachments/assets/c762cdaf-ccce-42d8-92fd-5353888ff7ab" />
<figcaption>Speed comparison between Q4_K_M with MTP=2 against SpecExec on solving AIME II 2026 Problem #7</figcaption>
</figure>
<br/><br/>

</div>

## Quick start
### Requirements
- An NVIDIA GPU with 12 GB of VRAM (tested on an RTX 4070) and the CUDA toolkit.
  - The server uses almost all available VRAM, so if you're trying this out on Windows WSL or have other apps open, I'd recommend reducing the context (`-c` flag) to something lower to give more headroom.
- About 10 GB of free system RAM: the 9.4 GB residual is pinned host memory and streamed to the GPU on for verification. Verification is bottlenecked by the PCIe link.
- Linux (tested under WSL2 and Ubuntu Server 26.04.1 LTS).
### 1. Build the server
```bash
git clone -b verify-extras https://github.com/nathan-yan/llama.cpp-specexec
cd llama.cpp-specexec
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-specexec-server -j
```
### 2. Download the model files
```bash
hf download nathancy/Qwen3.8-27B-Q4_K_M_ish-specexec --local-dir qwen3.8-27b-specexec
```
| File | What it is | Size | Where it's resident |
| --- | --- | --- | --- |
| `qwen3.8-27b-draft-IQ2_KTP.gguf` | The draft | 8.8 GB | VRAM |
| `qwen3.8-27b-target-residual-Q2K-HQ2K.gguf` | The target residual (target = draft + residual) | 9.4 GB | RAM |
| `lora/mixdown-r64.gguf` | The draft's `down_proj` LoRA (optional; improves drafting slightly) | 98 MB | VRAM |
| `vocab-rank-mix-v1.txt` | Token ranking for the reduced draft vocabulary | 1.6 MB | read at startup only |

### 3. Start the server

```bash
M=qwen3.8-27b-specexec   # or wherever you downloaded the HF files to
H=127.0.0.1
P=8080
LLAMA_ATTN_ROT_DISABLE=1 ./llama.cpp-specexec/build/bin/llama-specexec-server \
  -m $M/qwen3.8-27b-target-residual-Q2K-HQ2K.gguf -md $M/qwen3.8-27b-draft-IQ2_KTP.gguf \
  --lora $M/lora/mixdown-r64.gguf \
  --stream --residual --residual-head --mtp --min-gain 0.5 --budget 128 --depth 33 \
  -c 57344 -ctk q8_0 -ctv q8_0 --pool-type q8_0 --pool 16 --chunk 256 \
  --resident 0 --resident-margin 768 --mtp-len 2 --width 4 --rows 8 \
  --extra 256 --extra-rows 128 --elastic --resident-extra-rows 64 --extra-ctx-full 16384 --extra-ctx-off 32768 \
  --draft-vocab $M/vocab-rank-mix-v1.txt --draft-vocab-n 98304 --draft-temp 0.5 --draft-temp-sampled 0.7 \
  --host $H --port $P --alias qwen3.8-27b-specexec
```

This is the configuration all results below were measured with. `-c 57344` is the largest context that fits in 12 GB. `--elastic` already keeps target layers in the VRAM currently unused by the KV cache, and moves them back to streaming as the cache grows. If you can get away with less context, a smaller `-c` with `--resident auto` will keep a calculated fixed set of target layers in VRAM no matter what.

### 4. Send requests

The server speaks the OpenAI API (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, streaming supported), so any OpenAI-compatible client works:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "qwen3.8-27b-specexec",
  "messages": [{"role": "user", "content": "Explain why the sky is blue."}],
  "temperature": 1.0, "top_k": 20, "top_p": 0.95
}'
```


### 5. (Optional) Use a harness

Most of our testing has been with Pi. An example `models.json` would be

```json
{
    "$schema": "https://pi.dev/schemas/models.schema.json",
    "providers": {
        "llama.cpp-local": {
            "baseUrl": "http://{HOST}:{PORT}/v1",
            "apiKey": "none",
            "api": "openai-completions",
            "models": [
                {
                    "id": "qwen3.8-27b-specexec",
                    "name": "Qwen3.8-27B (SpecExec)",
                    "reasoning": true,
                    "contextWindow": 57000,
                    "thinkingLevelMap": {
                        "off": "off",
                        "minimal": null,
                        "low": "low",
                        "medium": "medium",
                        "high": null,
                        "xhigh": "xhigh",
                    },
                    "samplingParams": {
                        "temperature": 1.0,
                        "top_p": 0.95,
                        "top_k": 20
                    },
                    "samplingParamsByThinkingLevel": {
                        "off": {
                            "temperature": 0.7,
                            "top_p": 0.8,
                            "top_k": 20
                        }
                    }
                }
            ]
        }
    }
}
```

We'd also recommend modifying your compaction settings:

```json
{
  "compaction": {
    "modelOverrides": {
      "llama.cpp-local/qwen3.8-27b-specexec": {
        "reserveTokens": 20000,
        "keepRecentTokens": 5000
      }
    }
  }
}
```

## Description
This is the repo which implements a modified OpenAI-compatible completions API on top of llama.cpp for Speculative Execution. It is a companion repository to [huggingface:nathancy/Qwen3.8-27B-Q4_K_M_ish-specexec](https://huggingface.co/nathancy/Qwen3.8-27B-Q4_K_M_ish-specexec#target-model-quality), which contains the model card and weights for a quant of Qwen3.8-27B with roughly equal quality to Q4_K_M but runs up to 2x faster than traditional speculative decoding strategies on cards with limited VRAM.

Please refer to the huggingface repo for more details.

## Supported backends
I've only tested this on CUDA (WSL + Ubuntu Server 26.04.1 LTS) with NVIDIA GPUs. While it's likely that SpecExec would work well with other backends that llama.cpp supports, there are no guarantees.

## Acknowledgements

- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) - LLM inference in C/C++. This repo is forked from llama.cpp
- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
