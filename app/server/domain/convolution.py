# Copyright © 2026 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations


###############################################################################
def transposed_padding(
    *,
    kernel: int,
    stride: int,
    dilation: int,
    padding: str,
    output_padding: int | None,
) -> tuple[int, int]:
    """Return the (left, right) padding of the equivalent stride-dilated convolution.

    A full transposed convolution uses `effective_kernel - 1` on both sides, so the
    difference is what a backend must crop (or, when negative, append) to follow the
    Keras output alignment.
    """

    effective_kernel = (kernel - 1) * dilation + 1
    if padding == "valid":
        extra = max(effective_kernel, stride) - effective_kernel
        extra = extra if output_padding is None else output_padding
        return effective_kernel - 1, effective_kernel - 1 + extra
    if output_padding is None:
        total = stride + effective_kernel - 2
    else:
        total = effective_kernel + effective_kernel % 2 - 2 + output_padding
    left = min((total + 1) // 2, effective_kernel - 1)
    return left, total - left


###############################################################################
def transposed_crop(
    *,
    kernel: int,
    stride: int,
    dilation: int,
    padding: str,
    output_padding: int | None,
) -> tuple[int, int]:
    """Return values to crop from a full transposed convolution; negative means append."""

    left, right = transposed_padding(
        kernel=kernel,
        stride=stride,
        dilation=dilation,
        padding=padding,
        output_padding=output_padding,
    )
    edge = (kernel - 1) * dilation
    return edge - left, edge - right


###############################################################################
def transposed_output_size(
    size: int,
    *,
    kernel: int,
    stride: int,
    dilation: int,
    padding: str,
    output_padding: int | None,
) -> int:
    crop_left, crop_right = transposed_crop(
        kernel=kernel,
        stride=stride,
        dilation=dilation,
        padding=padding,
        output_padding=output_padding,
    )
    full = (size - 1) * stride + (kernel - 1) * dilation + 1
    return full - crop_left - crop_right
