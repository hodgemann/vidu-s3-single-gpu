"""CUDA activation kernels, imported only on the accelerated path."""

import triton
import triton.language as tl


@triton.jit
def swizzled_offset(row, block, padded_blocks):
    # Flat index into [row//128, block//4, row%32, row%128//32, block%4].
    tile = (row // 128) * (padded_blocks // 4) + block // 4
    return tile * 512 + (row % 32) * 16 + (row % 128 // 32) * 4 + block % 4


@triton.jit
def fp8_rows(X, Q, SCALE, K: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    offset = row.to(tl.int64) * K + col
    values = tl.load(X + offset, col < K, other=0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(values), 0) / 448.0, 1.0e-12)
    tl.store(SCALE + row, scale)
    tl.store(Q + offset, tl.div_rn(values, scale).to(tl.float8e4nv), col < K)


@triton.jit
def nvfp4_blocks(X, Q, SWIZZLED, GLOBAL, M: tl.constexpr, K: tl.constexpr,
                 PAD_BLOCKS: tl.constexpr, ROWS: tl.constexpr, BLOCKS: tl.constexpr):
    # The launch covers all padded rows and scale columns. GEMM data stays unpadded.
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    first_block = tl.program_id(1) * BLOCKS
    block = first_block + tl.arange(0, BLOCKS)
    col = first_block * 16 + tl.arange(0, BLOCKS * 16)
    values = tl.load(X + row[:, None].to(tl.int64) * K + col[None, :],
                     (row[:, None] < M) & (col[None, :] < K), other=0).to(tl.float32)
    norm = tl.div_rn(tl.reshape(values, (ROWS * BLOCKS, 16)), tl.load(GLOBAL))
    amax = tl.max(tl.abs(norm), 1)
    scale = tl.clamp(amax / 6.0, 1.0e-6, 448.0).to(tl.float8e4nv)
    decoded = scale.to(tl.float32)
    # 1e-6 rounds to E4M3 zero. A zero-scale block has canonical all-zero codes.
    divided = tl.div_rn(norm, tl.where(decoded > 0, decoded, 1.0)[:, None])
    scaled = tl.where(decoded[:, None] > 0, divided, 0.0)
    even, odd = tl.split(tl.reshape(scaled, (ROWS * BLOCKS, 8, 2)))
    # PTX puts its first source in the high nibble. The packed FP4 GEMM contract
    # puts column 2*j in the low nibble, including round-to-nearest-even ties.
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 pair; cvt.rn.satfinite.e2m1x2.f32 pair, $2, $1; cvt.u32.u8 $0, pair; }",
        constraints="=r,f,f", args=[even, odd], dtype=tl.uint32, is_pure=True, pack=1,
    ).to(tl.uint8)
    byte_col = first_block * 8 + tl.arange(0, BLOCKS * 8)
    tl.store(Q + row[:, None].to(tl.int64) * (K // 2) + byte_col[None, :],
             tl.reshape(packed, (ROWS, BLOCKS * 8)),
             (row[:, None] < M) & (byte_col[None, :] < K // 2))

    offset = swizzled_offset(row[:, None], block[None, :], PAD_BLOCKS)
    # Masked input rows/blocks had amax=0 and therefore store an FP8 zero.
    tl.store(SWIZZLED + offset, tl.reshape(scale, (ROWS, BLOCKS)),
             block[None, :] < PAD_BLOCKS)
