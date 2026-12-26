"""Pure-NumPy low-bit floating-point codecs (BF16, FP8 E4M3FN+UE8M0, MXFP4 E2M1+UE8M0)."""

from __future__ import annotations

import numpy as np

FP8_BLOCK_SIZE = 32
MXFP4_GROUP_SIZE = 32


def _build_e4m3fn_codebook() -> np.ndarray:
    vals = np.empty(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        mant = code & 0x07
        if exp == 0:
            val = np.float32(mant) * np.float32(2.0**-9)
        elif exp == 0x0F and mant == 0x07:
            val = np.float32(np.nan)
        else:
            val = np.float32(1.0 + mant / 8.0) * np.float32(2.0 ** (exp - 7))
        vals[code] = np.float32(sign) * val
    return vals


E4M3FN_CODEBOOK = _build_e4m3fn_codebook()

E2M1_CODEBOOK = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def decode_bf16_bytes(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Decode raw IEEE-754 bfloat16 bytes to float32 in pure NumPy."""
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view("<f4").reshape(shape)


def ue8m0_to_float(scales: np.ndarray) -> np.ndarray:
    """Convert raw uint8 UE8M0 power-of-two exponent scales to float32."""
    raw = np.ascontiguousarray(scales).view(np.uint8)
    return np.exp2(raw.astype(np.float32) - np.float32(127.0))


def _expanded_scales_2d(scales: np.ndarray, rows: int, cols: int, block_size: int = FP8_BLOCK_SIZE) -> np.ndarray:
    sv = ue8m0_to_float(scales)
    return np.repeat(np.repeat(sv, block_size, axis=0), block_size, axis=1)[:rows, :cols]


def _expanded_scales_1d(scales: np.ndarray, rows: int, cols: int, group_size: int = MXFP4_GROUP_SIZE) -> np.ndarray:
    sv = ue8m0_to_float(scales)
    return np.repeat(sv, group_size, axis=1)[:rows, :cols]


def decode_fp8_e4m3_ue8m0(codes: np.ndarray, scales: np.ndarray, block_size: int = FP8_BLOCK_SIZE) -> np.ndarray:
    """Decode block-FP8 E4M3FN uint8 codes + [32x32] UE8M0 scales to float32."""
    c = np.ascontiguousarray(codes).view(np.uint8)
    s = np.ascontiguousarray(scales).view(np.uint8)
    rows, cols = c.shape
    return E4M3FN_CODEBOOK[c] * _expanded_scales_2d(s, rows, cols, block_size=block_size)


def decode_mxfp4_e2m1_ue8m0(
    packed: np.ndarray,
    scales: np.ndarray,
    group_size: int = MXFP4_GROUP_SIZE,
) -> np.ndarray:
    """Decode packed MXFP4 (2 E2M1 nibbles/byte along axis=-1) + UE8M0 scales to float32."""
    raw = np.ascontiguousarray(packed).view(np.uint8)
    rows, half_cols = raw.shape
    cols = half_cols * 2
    nibbles = np.empty((rows, cols), dtype=np.uint8)
    nibbles[:, 0::2] = raw & 0x0F
    nibbles[:, 1::2] = (raw >> 4) & 0x0F
    return E2M1_CODEBOOK[nibbles] * _expanded_scales_1d(scales, rows, cols, group_size=group_size)
