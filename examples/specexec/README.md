# llama.cpp/examples/specexec

Demonstration of SpecExec, speculative decoding with a large draft tree: https://arxiv.org/abs/2406.02532

The draft model grows a token tree, always adding the most likely continuations first. The target model evaluates the whole tree in one batch. The output tokens are then sampled from the target model while they follow a path in the tree. The output is always sampled from the target model, so any sampler settings can be used.

This is useful when one pass of the target model is slow, but a batch costs little more than a single token (for example a target model that is only partially offloaded to the GPU).

```bash
llama-specexec -m target.gguf -md draft.gguf -ngl 20 --spec-draft-ngl 99 -c 8192 -np 64 --spec-draft-n-max 128 -p "..."
```

Parameters:

- `--spec-draft-n-max N`: max number of drafted tokens in the tree
- `-np N`: max number of tree leaves (at most 256, `-np 1` drafts a single chain)
- `--spec-draft-p-min P`: stop growing the tree when the best candidate has a cumulative draft probability below P

Notes:

- Only for models that use the regular KV cache (no recurrent or hybrid memory). The unified KV cache is always enabled.
- The tree needs `--spec-draft-n-max` free cells in the context of both models, and must fit in one batch (`-b`).
- The target model keeps logits for every tree node: `(n_max + 1) * n_vocab` floats.
- The tree depth is limited by the number of draft passes per tree (`SPECEXEC_N_PASS`).
- With CUDA, layers that are kept in host memory run on the GPU only for batches of 32 tokens or more (see `GGML_OP_OFFLOAD_MIN_BATCH`), so smaller trees can be much slower per token.
- The logits of a token change slightly with the batch size, so with greedy sampling the output can differ from plain decoding at near ties.
