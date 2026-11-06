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
- `--spec-draft-n-beam N`: max number of tokens evaluated per draft pass, B in the paper (default: `n_max / n_pass`, rounded up)
- `--spec-draft-n-pass N`: max number of draft passes per tree, D in the paper (default: 32). The first pass evaluates the root, so this is also the max tree depth
- `--spec-draft-p-min P`: stop growing the tree when the best candidate has a cumulative draft probability below P
- `--spec-draft-temp T`: temperature applied to the draft probabilities used to grow the tree, independent of `--temp` which only applies to the target model. `T > 1` makes an overconfident draft spread the tree over more branches, `T < 1` makes the tree deeper and narrower (default: 1.0). `logp_draft` in the trace uses this temperature
- `--spec-draft-p-max P`: cap the draft probability of the most likely token at P after the temperature, the excess goes to the other tokens in proportion to their probability. This keeps an overconfident draft from putting the whole tree under one token. P must be between 0.5 and 1, `1` disables the cap (default: 0.9). `logp_draft` in the trace uses the capped probabilities
- `--spec-buffer N`: the accepted tokens arrive in bursts, one per target pass. They are buffered and printed one by one once N tokens are buffered, at the average generation rate, sped up when the buffer holds more than N tokens and slowed down when it holds less (default: 10, `0` prints the tokens as they are generated)
- `--spec-trace FNAME`: write a json array with one entry per round: `prompt` is the text so far (its last token is the root of the tree), `tree` lists the tree nodes in the order the target model evaluates them, `target` is the token sampled by the target model after the last accepted node (with the index of that node as `parent`), with its log-probs from both models and its rank in the draft probabilities (`rank_draft`, 1 = most likely, and `top_pct_draft`, the rank as a percentage of the vocab), and `generated` is the text accepted in that round. Each node has its `token` id and `piece`, the index of its `parent` (`-1` for the root), the log-probs of the token given its parent from the draft (`logp_draft`) and target (`logp_target`) models, and whether it is on the `accepted` path

Chat template: when the target model has a chat template, `-p` is sent as a single user message, the same way as `llama-server` formats it. `-sys` adds a system message, `-rea on|off` turns thinking on or off for templates that support it, `--chat-template` overrides the template, and `-no-cnv` uses `-p` as raw text.

Notes:

- Only for models that use the regular KV cache (no recurrent or hybrid memory). The unified KV cache is always enabled.
- The tree needs `--spec-draft-n-max` free cells in the context of both models, and must fit in one batch (`-b`).
- The target model keeps logits for every tree node: `(n_max + 1) * n_vocab` floats.
- The draft model can evaluate more than `n_max` tokens per tree. Only the `n_max` most likely scored tokens are added to the tree. The draft passes stop early when all of them have been evaluated.
- Tokens evaluated by the draft model that do not end up in the tree still use one of the `-np` sequences in the draft model. With a large `--spec-draft-n-beam` this can stop some branches from growing.
- Keep the draft model fully on the GPU, its passes run one after another. Leave out `-ngl` to let `--fit` (on by default) choose the number of target layers around the memory that the draft model needs.
- With CUDA, layers that are kept in host memory run on the GPU only for batches of 32 tokens or more (see `GGML_OP_OFFLOAD_MIN_BATCH`), so smaller trees can be much slower per token.
- The logits of a token change slightly with the batch size, so with greedy sampling the output can differ from plain decoding at near ties.
