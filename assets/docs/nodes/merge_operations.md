# Merge Operations

Last updated: 2026-12-28

The Merge category holds the operations that have no mathematical equivalent: Average, Residual, and Split. Add, subtract, multiply, divide, maximum, minimum, matrix multiplication, concatenate, and stack exist once, as [mathematical operations](mathematical_operations.md).

Average and Residual require compatible shapes. Split divides one axis into `sections` equal parts and exposes one output port per section (`output_0`, `output_1`, ...). `sections` must be a positive integer that divides the axis; other values are reported on the node and block execution.
