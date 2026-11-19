"""Fused slab intersection and shading for the two orthographic task cameras."""
import torch
import triton
import triton.language as tl


@triton.jit
def _shade(ORIGIN, RAY, HALF, COLORS, OUTPUT, BODIES: tl.constexpr, VIEWS: tl.constexpr,
           PIXELS: tl.constexpr, BACKGROUND: tl.constexpr, BODY_BLOCK: tl.constexpr, PIXEL_BLOCK: tl.constexpr):
    sample = tl.program_id(2)
    view = tl.program_id(1)
    pixel = tl.program_id(0) * PIXEL_BLOCK + tl.arange(0, PIXEL_BLOCK)
    body = tl.arange(0, BODY_BLOCK)
    valid = body < BODIES
    body_view = (sample * BODIES + body) * VIEWS + view
    enter = tl.full((BODY_BLOCK, PIXEL_BLOCK), -float('inf'), tl.float32)
    leave = tl.full((BODY_BLOCK, PIXEL_BLOCK), float('inf'), tl.float32)
    face = tl.full((BODY_BLOCK, PIXEL_BLOCK), 0, tl.int32)
    for axis in tl.static_range(3):
        origin = tl.load(ORIGIN + (body_view[:, None] * PIXELS + pixel[None, :]) * 3 + axis,
                         mask=valid[:, None] & (pixel[None, :] < PIXELS), other=0.)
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


def shade(origin, ray, half, colors, size):
    n, bodies, views, pixels, _ = origin.shape
    out = torch.empty((n, views * 3, size, size), device=origin.device, dtype=torch.uint8)
    grid = (triton.cdiv(pixels, 32), views, n)
    _shade[grid](origin.contiguous(), ray.contiguous(), half.contiguous(), colors, out,
                 bodies, views, pixels, len(colors) - 1, triton.next_power_of_2(bodies),
                 32, enable_fp_fusion=False)
    return out
