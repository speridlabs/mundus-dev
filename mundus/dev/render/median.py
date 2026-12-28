"""The depth at which a pixel becomes half opaque."""

import math

import torch

TILE = 16
EPS2D = 0.3
NEAR = 0.01
FAR = 1e10


def median_depths(
    means: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    opacities: torch.Tensor,
    viewmats: torch.Tensor,
    intrinsics: torch.Tensor,
    width: int,
    height: int,
) -> torch.Tensor:
    """Return that depth for every pixel of some cameras."""
    from fornax import fully_fused_projection, isect_offset_encode, isect_tiles
    from fornax.rendering import rasterize_to_median

    cameras = len(viewmats)
    radii, means2d, depths, conics, _ = fully_fused_projection(
        means,
        None,
        quats,
        scales,
        viewmats,
        intrinsics,
        width,
        height,
        eps2d=EPS2D,
        packed=False,
        near_plane=NEAR,
        far_plane=FAR,
        radius_clip=0.0,
        sparse_grad=False,
        calc_compensations=False,
        camera_model="pinhole",
        opacities=opacities,
    )
    tile_width, tile_height = math.ceil(width / TILE), math.ceil(height / TILE)
    _, isect_ids, flatten_ids = isect_tiles(
        means2d,
        radii,
        depths,
        TILE,
        tile_width,
        tile_height,
        packed=False,
        n_cameras=cameras,
    )
    offsets = isect_offset_encode(isect_ids, cameras, tile_width, tile_height)
    return rasterize_to_median(
        means2d,
        conics,
        opacities.repeat(cameras, 1),
        depths,
        width,
        height,
        TILE,
        offsets,
        flatten_ids,
    )[0]
