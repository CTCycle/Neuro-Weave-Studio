# Transformer Layers

Last updated: 2026-12-28

Attention manifests include multi-head, self, and cross-attention, positional encoding, encoder and decoder blocks, feed-forward blocks, masks, and complete stacks. Residual links use the [Residual merge node](merge_operations.md). Attention inputs require rank three. Concrete embedding dimensions must be divisible by the number of heads.

Keras and the native TensorFlow, PyTorch, and JAX exporters implement every transformer node with the same residual order and normalization epsilon, for both pre-norm and post-norm blocks. Parameters a target does not support, such as attention dropout on native targets, are reported as compatibility diagnostics.
