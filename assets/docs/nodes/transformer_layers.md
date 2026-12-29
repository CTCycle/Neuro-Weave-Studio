# Transformer Layers

Last updated: 2026-12-29

Attention manifests include multi-head, self, causal self, and cross-attention, positional encoding, encoder and decoder blocks, feed-forward blocks, masks, and complete stacks. Residual links use the [Residual merge node](merge_operations.md). Attention inputs require rank three. Concrete embedding dimensions must be divisible by the number of heads.

**Causal Self-attention** lets each position attend only to itself and to earlier positions, as GPT-style models need. Its optional padding mask is a boolean `[batch, sequence]` tensor in which true keeps a position. A position always attends to itself, so a fully padded sequence gives finite values; mask those outputs yourself where they matter. The other attention nodes apply no mask, and `Attention Mask` passes its input through unchanged.

**Transformer Decoder Block** has a **Causal self-attention** option, off by default. When it is on, each query position attends only to itself and to earlier query positions; attention to the context stays unrestricted. The option has no padding mask.

Keras and the native TensorFlow, PyTorch, and JAX exporters implement every transformer node with the same residual order and normalization epsilon, for both pre-norm and post-norm blocks. Parameters a target does not support, such as attention dropout on native targets, are reported as compatibility diagnostics.
