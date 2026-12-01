# Llama 3 from scratch

A forward pass of **Llama 3 8B** written by hand in PyTorch, one tensor operation at a time, using Meta's original weights. No `transformers`, no model class: the notebook loads the raw checkpoint and implements every block itself, then predicts the next token.

Built to understand exactly what happens inside a modern decoder-only LLM.

## What's implemented

| Step | What the notebook does |
|---|---|
| Tokenizer | Rebuilds the Llama 3 BPE tokenizer with `tiktoken` from `tokenizer.model` (128,000 tokens + 256 special tokens) |
| Embeddings | Maps tokens to 4,096-dim vectors using `tok_embeddings.weight` |
| RMSNorm | Root-mean-square normalisation before attention and the feed-forward block |
| RoPE | Rotary position embeddings via complex-number rotation (θ = 500,000) |
| Attention | Causal masked self-attention, built per head, then 32 heads with **grouped-query attention** (8 shared key/value heads) |
| Feed-forward | SwiGLU (`w2 · (silu(w1·x) ⊙ w3·x)`) |
| Residuals | Residual connections around attention and feed-forward |
| Full model | All 32 layers in a loop, final norm, output projection to logits, argmax → next token |

Model config read from `params.json`: dim 4096, 32 layers, 32 query heads, 8 KV heads, vocab 128,256.

## Example

The notebook's default prompt is `the answer to the ultimate question of life, the universe, and everything is `; it runs the prompt through all 32 layers and decodes the most likely next token.

## Run it

1. Accept the licence for [meta-llama/Meta-Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B) on Hugging Face.
2. Download `consolidated.00.pth`, `params.json` and `tokenizer.model` from the [`original/`](https://huggingface.co/meta-llama/Meta-Llama-3-8B/tree/main/original) folder into this directory (rename `params.json` to `original_params.json`, or edit the notebook).
3. `pip install torch tiktoken sentencepiece blobfile matplotlib huggingface_hub`
4. Open `llama3.ipynb` and run all cells. Change `prompt` to try your own input.

Needs ~16 GB free RAM for the bf16 weights; runs on CPU (slowly) or a GPU.

## Credit

Follows the structure of [naklecha/llama3-from-scratch](https://github.com/naklecha/llama3-from-scratch). Weights and tokenizer © Meta, under the Llama 3 Community License.
