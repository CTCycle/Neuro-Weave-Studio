# Convolutional Layers

Last updated: 2026-12-28

The catalog includes Conv1D, Conv2D, Conv3D, transposed, depthwise, and separable convolution, max and average pooling, global pooling, upsampling, padding, and cropping. Keras mappings retain the relevant spatial, activation, kernel, regularization, and base-layer parameters. Shape inference enforces convolution rank, channel replacement, and known spatial transitions where the rule is defined; unresolved padding, dilation, stride, or backend-specific behavior remains dynamic/unknown and is never fabricated. Native exports match Keras values for strides, dilation, groups, and `same` padding; average pooling does not count padded positions. Transposed convolution uses one output-size formula for shape inference and every exporter. Keras does not combine `strides > 1` with `dilation_rate > 1`, and depthwise and separable convolution support one and two spatial dimensions; validation rejects other combinations.
