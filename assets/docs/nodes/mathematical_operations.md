# Mathematical Operations

Last updated: 2026-12-29

The catalog includes elementwise arithmetic, comparisons, exponentials, logarithms, powers, softmax, argmax, reductions, concatenate, stack, matrix multiplication, flatten, slicing, take, select, transpose, stop-gradient, and a safe expression node. Each node is tested against a NumPy definition on Keras and on every native backend.

Validation reports impossible reshapes, out-of-range indices, empty or reversed slices, and input dtypes an operation does not support on the node before anything is executed. Comparison nodes take exactly two inputs.

Select (Where) takes each element from `When true` or `When false` according to a boolean `Condition`. All three inputs must have the same shape, and both value inputs the same dtype. Values that are not selected never affect the output, so infinities are safe, unlike multiplication by a mask.

Stop Gradient is a shape-preserving gradient barrier: the forward tensor is unchanged while gradient propagation through that graph path is disabled. Keras source uses `keras.ops.stop_gradient`; direct native source uses `tf.stop_gradient`, `torch.detach`, or `jax.lax.stop_gradient` for TensorFlow, PyTorch, and JAX respectively. These mappings remain part of the canonical manifest contract and are covered by operation-source tests.

The safe expression validator parses expressions with Python's AST module but never executes them. The allowed variable is `x`. Allowed functions are `abs`, `clip`, `exp`, `log`, `maximum`, `minimum`, `pow`, `softmax`, and `sqrt`. Each function needs its exact number of arguments and must use `x`. Arithmetic, unary arithmetic, and slices of `x` are accepted; slice bounds must be integer literals and steps must be positive. Comparisons, boolean operators, attribute access, imports, comprehensions, lambdas, assignment, string literals, keyword arguments, and unknown names are rejected.
