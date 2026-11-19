"""Fused slab intersection and shading for the two orthographic task cameras."""
import torch
import triton
import triton.language as tl


@triton.jit
def _shade(ORIGINS, POSITION, MATRIX, CENTER, RAY, HALF, COLORS, OUTPUT, BODIES: tl.constexpr, VIEWS: tl.constexpr,
           PIXELS: tl.constexpr, BACKGROUND: tl.constexpr, BODY_BLOCK: tl.constexpr, PIXEL_BLOCK: tl.constexpr, PROJECT: tl.constexpr):
    sample = tl.program_id(2)
    view = tl.program_id(1)
    pixel = tl.program_id(0) * PIXEL_BLOCK + tl.arange(0, PIXEL_BLOCK)
    body = tl.arange(0, BODY_BLOCK)
    valid = body < BODIES
    body_view = (sample * BODIES + body) * VIEWS + view
    enter = tl.full((BODY_BLOCK, PIXEL_BLOCK), -float('inf'), tl.float32)
    leave = tl.full((BODY_BLOCK, PIXEL_BLOCK), float('inf'), tl.float32)
    face = tl.full((BODY_BLOCK, PIXEL_BLOCK), 0, tl.int32)
    sample_body = sample * BODIES + body
    # Subtract pose first and accumulate in the same axis order as the FP32
    # projection. Pixel/body intermediates stay inside the GPU kernel.
    for axis in tl.static_range(3):
        if PROJECT:
            origin = tl.full((BODY_BLOCK, PIXEL_BLOCK), 0, tl.float32)
            for world_axis in tl.static_range(3):
                point = tl.load(ORIGINS + (view * PIXELS + pixel) * 3 + world_axis,
                                mask=pixel < PIXELS, other=0.)
                pos = tl.load(POSITION + sample_body * 3 + world_axis, mask=valid, other=0.)
                coeff = tl.load(MATRIX + sample_body * 9 + world_axis * 3 + axis, mask=valid, other=0.)
                origin = tl.fma(point[None, :] - pos[:, None], coeff[:, None], origin)
            center = tl.load(CENTER + body * 3 + axis, mask=valid, other=0.)
            origin -= center[:, None]
        else:
            offset = (body_view[:, None] * PIXELS + pixel[None, :]) * 3 + axis
            origin = tl.load(ORIGINS + offset, mask=valid[:, None] & (pixel[None, :] < PIXELS), other=0.)
        ray = tl.load(RAY + body_view * 3 + axis, mask=valid, other=1.)
        half = tl.load(HALF + body * 3 + axis, mask=valid, other=0.)
        near = tl.div_rn(-half[:, None] - origin, ray[:, None])
        far = tl.div_rn(half[:, None] - origin, ray[:, None])
        entry = tl.minimum(near, far)
        face = tl.where(entry > enter, 2 * axis + (ray[:, None] > 0).to(tl.int32), face)
        enter = tl.maximum(enter, entry)
        leave = tl.minimum(leave, tl.maximum(near, far))
    depth = tl.where(valid[:, None] & (leave >= enter) & (enter > 0), enter, float('inf'))
    nearest = tl.min(depth, axis=0)
    winner = tl.min(tl.where(depth == nearest[None, :], body[:, None], BODY_BLOCK), axis=0)
    object_face = tl.sum(tl.where(body[:, None] == 0, face, 0), axis=0)
    palette = tl.where(nearest == float('inf'), BACKGROUND, tl.where(winner == 0, object_face, winner + 5))
    for channel in tl.static_range(3):
        color = tl.load(COLORS + palette * 3 + channel)
        tl.store(OUTPUT + ((sample * VIEWS + view) * 3 + channel) * PIXELS + pixel, color, mask=pixel < PIXELS)


def shade_scene(origins, position, matrix, centers, ray, half, colors, size):
    n, bodies = position.shape[:2]
    views, pixels = origins.shape[:2]
    out = torch.empty((n, views * 3, size, size), device=origins.device, dtype=torch.uint8)
    grid = (triton.cdiv(pixels, 32), views, n)
    _shade[grid](origins, position.contiguous(), matrix.contiguous(), centers.contiguous(),
                 ray.contiguous(), half.contiguous(), colors, out, bodies, views, pixels,
                 len(colors) - 1, triton.next_power_of_2(bodies), 32, True, enable_fp_fusion=False)
    return out


def shade(origin, ray, half, colors, size):
    """Shade a projection already computed with PyTorch's matmul precision settings."""
    n, bodies, views, pixels, _ = origin.shape
    out = torch.empty((n, views * 3, size, size), device=origin.device, dtype=torch.uint8)
    grid = (triton.cdiv(pixels, 32), views, n)
    _shade[grid](origin.contiguous(), origin, origin, origin, ray.contiguous(), half.contiguous(),
                 colors, out, bodies, views, pixels, len(colors) - 1, triton.next_power_of_2(bodies),
                 32, False, enable_fp_fusion=False)
    return out
