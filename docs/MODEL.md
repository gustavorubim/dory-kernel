# The model, as maths

Everything needed to implement Dory2.0-4B without reading anyone else's engine. Shapes come from the downloaded files; the equations were read from NVIDIA's [llama.cpp port](https://github.com/ggml-org/llama.cpp/pull/32766) and spot-checked against their [vLLM port](https://github.com/vllm-project/vllm/pull/69214). The [NumPy reference](../tools/reference.py) implements these equations. The [measurement protocol](METHODOLOGY.md) describes how the judges compare engine outputs with the recorded reference.

## Shape of the network

```
token → embedding → 14 input layers → [ 24 shared layers ] × K → 14 output layers → norm → lm_head
                                        └── same weights every loop ──┘
```

Width 3072, vocabulary 131,072. Each "layer" is a single block, one of three kinds:

| Kind | Input | Shared | Output | Runs at K=2 |
|---|---|---|---|---|
| GDP (recurrent, linear attention) | 6 | 11 | 6 | 34 |
| MLP | 6 | 10 | 7 | 33 |
| Attention | 2 | 3 | 1 | 9 |

`config.json` → `layer_types` gives the exact order.

## Every layer

```
h  = rmsnorm(x) · w_norm                         eps 1e-5
if the layer is in the shared or output block:
    h = h · (1 + γ) + β                          loop conditioning
    h = h + up( down(h) · g_adapter )            low-rank adapter, rank 256
y  = GDP(h)  or  MLP(h)  or  Attention(h)
x  = x + y · (1 + g)                             no (1 + g) factor in the input block
```

`γ, β, g, g_adapter` are each `W·c + b` from the conditioning vector `c`.

## Loop conditioning

For loop k = 0 … K−1:

```
progress = (k+1)/K      budget = min(K,4)/4
freq_i   = 100^(−i/128)              i = 0 … 127
embed(v) = [cos(100·v·freq), sin(100·v·freq)]        256 values
c_k      = W₂ · silu(W₀ · [embed(progress), embed(budget)] + b₀) + b₂
```

`c_k` depends only on k and K, **never on the text**. So every γ, β and gate is a constant that can be computed once at load, after which those matrices are not needed.

Output layers use the last loop's `c`.

## The loop

```
α = softplus(base_alpha_raw)
h_in = state = output of the input block
for k in 0 … K−1:
    u = state + h_in
    x = u
    if k > 0:
        x = entry_norm(u) · (1 + entry_γ(c_k)) + entry_β(c_k) + h_in · input_mix(c_k)
    x = 24 shared layers(x, c_k)
    new   = state + sigmoid(W_update·u + b) · α · (x − state)
    gate  = exit_gate(c_k) + (1 if k = 0 else 0)
    state = state + gate · (new − state)
```

A different K changes `progress` and `budget`, so loop 1 of a K=1 run is not loop 1 of a K=2 run. Only the input block's result is identical between them.

## MLP

`down( relu(up(h))² )`, width 12,288, no biases. Every negative value becomes an exact zero.

## Attention

24 query heads, 8 key/value heads, head size 128, causal, scale 1/√128. **No positional encoding.** Each loop has its own KV cache ("per_loop"). At 16 bits, that is 4 KB per token for each attention run.

## GDP: Gated DeltaProduct

A recurrent layer. Instead of remembering past tokens, it keeps a fixed-size state matrix `S` per head and corrects it with each token. 96 value heads of size 32, grouped 12 to each of 8 key heads of size 64. Each token applies 3 updates (m = 0, 1, 2).

```
v = V·h (9216)   k = K·h (1536)   q = Q·h (512)   z = Z·h (3072)
[v, k, q] = silu( causal_depthwise_conv([v, k, q], width 4) )       11,264 channels, in that order
k, q      = each 64-vector / sqrt(sum of squares + 1e-6)
decay     = exp( −exp(A_log) · softplus(A·h + dt_bias) )            one per value head
b_m       = sigmoid(B·h)                                            288 = 3 × 96

for each value head j, with key head j // 12, state S_j of shape [32, 64]:
    S_j = S_j · decay_j                     once per token, before the updates
    for m in 0,1,2:
        S_j = S_j + b_m · (v_m − S_j·k_m) · k_mᵀ
    o_j = S_j · q / √64

out = O · ( grouped_rmsnorm(o · silu(z)) · w_norm )      8 groups of 384, eps 1e-5
```

State per GDP run: 96×32×64 floats (786 KB at float32) plus the last 3 convolution inputs. At K=2 that is 26.7 MB in total, whatever the context length. Each loop has its own state.

## Number formats

774 weight tensors: 208 NVFP4, 192 MXFP8, 374 BF16. `quantization_allocation.json` says which is which. The same role can differ between layers, so kernels must be chosen per tensor.

**NVFP4**: 4 bits each, plus one scale for every 16 values in a row.
```
value = E2M1[nibble] × E4M3(weight_scale) × weight_scale_2
E2M1  = 0, 0.5, 1, 1.5, 2, 3, 4, 6     bit 3 is the sign
```
Two values per byte, **low nibble first**. `weight_scale` is one FP8 byte per block; `weight_scale_2` is one float for the whole tensor. 4.5 bits per weight.

**MXFP8**: 8 bits each, plus one power-of-two scale for every 32 values in a row.
```
value = E4M3(byte) × 2^(weight_scale − 127)
```
8.25 bits per weight. BF16 holds these values exactly, which is how the official GGUF stores them, at double the size.

**E4M3**: 1 sign, 4 exponent (bias 7), 3 mantissa bits. Largest value 448, no infinity, `0x7F` is NaN. An exponent of 0 means subnormal: mantissa/8 × 2⁻⁶.

**BF16**: the top half of a float32.

## Where the bytes are

| Part | Size | Read per token |
|---|---|---|
| Embedding table (BF16) | 805 MB | one 6 KB row |
| Input block | 505 MB | once |
| Shared block | 1,085 MB | K times |
| Output block | 577 MB | once |
| lm_head (MXFP8) | 415 MB | once |
| Loop update matrix | 10 MB | K times |
| Loop conditioning heads | 101 MB | never, once precomputed |
| **Total** | **3,500 MB** | **3,687 MB at K=2** |
