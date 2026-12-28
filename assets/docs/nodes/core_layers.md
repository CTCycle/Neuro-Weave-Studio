# Core Layers

Last updated: 2026-12-28

Core manifests cover Dense or Linear, Activation, Parametric ReLU, Dropout, batch, layer, group, RMS, and unit normalization, Flatten, Reshape, Permute, Repeat, and Embedding. Keras mappings expose the serializable constructor surface, including initializers, regularizers, constraints, dtype, trainability, and applicable advanced controls. Dense replaces only the final dimension and can count parameters when input features are concrete. Shape-changing rules retain unknown dimensions when static inference is not possible; parameters a target does not support are surfaced as compatibility diagnostics.

Every core layer runs through Keras and through native TensorFlow, PyTorch, and JAX source, and the results are compared in tests. A normalization axis or activation that a backend cannot run is rejected by validation.
