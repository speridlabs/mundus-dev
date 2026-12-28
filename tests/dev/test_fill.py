import numpy as np
import torch

from mundus.dev.mask.fill import close_islands, fill_hole_mask, fillable_component_mask, working_width
from mundus.dev.mask.routes import generated_routes
from mundus.dev.mask.stitch import face_fill_masks, known_canvas, stitch_fill_mask
from mundus.dev.render.faces import CUBE_FACES, euler_rotation
from mundus.dev.render.types import RenderBundle, RenderedPanorama


def test_panoramas_up_to_the_working_width_fill_at_native_resolution() -> None:
    assert [working_width(width) for width in (1920, 2048, 4096, 7680)] == [1920, 2048, 2048, 2048]
    assert working_width(1000) == 992


def test_holes_are_eight_connected_with_a_strict_alpha_and_scaled_area_cutoff() -> None:
    alpha = np.ones((64, 64, 1), dtype=np.float32)
    alpha[1:6, 1:10] = 0.0
    alpha[6, 10] = 0.49
    alpha[30:35, 10:19] = 0.0
    alpha[35, 19] = 0.5

    holes = fill_hole_mask(alpha, base_px=1024)

    assert holes[:7].sum() == 46
    assert not holes[30:].any()
    assert not holes.flags.writeable


def test_component_mean_equal_to_the_threshold_does_not_fill() -> None:
    alpha = np.array([[0.25, 0.75, 1.0, 0.125, 0.75]])
    candidates = np.array([[True, True, False, True, True]])

    mask = fillable_component_mask(alpha, candidates)

    np.testing.assert_array_equal(mask, [[False, False, False, True, True]])


def test_islands_smaller_than_the_mask_around_them_close() -> None:
    mask = np.zeros((200, 400), dtype=bool)
    mask[60:140, 100:220] = True
    mask[90:110, 150:170] = False
    closed = close_islands(mask)
    assert closed[90:110, 150:170].all()


def test_a_large_region_inside_a_thin_ring_of_mask_stays() -> None:
    mask = np.zeros((200, 400), dtype=bool)
    mask[40:160, 100:300] = True
    mask[44:156, 104:296] = False
    assert not close_islands(mask)[44:156, 104:296].any()


def test_islands_across_the_seam_are_one_island() -> None:
    mask = np.zeros((200, 400), dtype=bool)
    mask[60:140, :60] = mask[60:140, 340:] = True
    mask[90:110, :10] = mask[90:110, 390:] = False
    closed = close_islands(mask)
    assert closed[90:110, :10].all()
    assert closed[90:110, 390:].all()


def test_a_large_region_inside_a_thin_silhouette_joined_to_a_large_mask_stays() -> None:
    mask = np.zeros((200, 400), dtype=bool)
    mask[40:160, 100:200] = True
    mask[43:157, 103:197] = False
    mask[80:120, 200:390] = True
    assert not close_islands(mask)[43:157, 103:197].any()


def test_face_fill_includes_invalid_depth_even_at_full_coverage() -> None:
    depth = np.array([[0.0, 1.0, np.inf, np.nan, 2.0]])
    alpha = np.array([[1.0, 1.0, 1.0, 1.0, 0.1]])
    bundle = RenderBundle(np.zeros((1, 5, 3)), alpha, depth, np.eye(4), np.eye(3))

    masks = face_fill_masks([bundle])

    np.testing.assert_array_equal(masks[0], [[True, False, True, True, True]])


def test_generation_keeps_valid_opaque_depth_except_on_closed_islands() -> None:
    alpha = np.array([[0.95, 0.949, 1.0, 1.0, 0.0]])
    depth = np.array([[1.0, 1.0, 0.0, 1.0, 1.0]])
    bundle = RenderBundle(np.zeros((1, 5, 3)), alpha, depth, np.eye(4), np.eye(3))
    mask = np.array([[True, True, True, False, False]])
    islands = np.array([[False, False, False, True, False]])

    routes = generated_routes([bundle], [mask], [islands])

    np.testing.assert_array_equal(routes[0], [[False, True, True, True, False]])


def test_known_canvas_unpremultiplies_with_an_alpha_floor_and_blacks_out_holes() -> None:
    known = RenderedPanorama(torch.full((3, 1, 3), 0.375), torch.tensor([[0.1, 0.75, 1.0]]))

    canvas = known_canvas(known, torch.tensor([[False, False, True]]))

    torch.testing.assert_close(canvas, torch.tensor([[[0.75] * 3, [0.5] * 3, [0.0] * 3]]))


def test_stitch_closes_front_island_and_projects_it_back_to_only_that_face() -> None:
    bundles = []
    matrix = np.array([[32.0, 0, 32.0], [0, 32.0, 32.0], [0, 0, 1.0]])
    for face in CUBE_FACES:
        pose = np.eye(4)
        pose[:3, :3] = euler_rotation(face.pitch, face.yaw).numpy()
        alpha = np.ones((64, 64), dtype=np.float32)
        if face.name == "front":
            alpha[10:54, 10:54] = 0
            alpha[25:39, 25:39] = 1
        bundles.append(RenderBundle(np.zeros((64, 64, 3)), alpha, np.ones_like(alpha), pose, matrix))

    hole, masks, islands = stitch_fill_mask(bundles, 64, device="cpu")

    assert hole[32, 64]
    assert not hole[32, 0]
    assert not masks[0][32, 32]
    assert islands[0][32, 32]
    assert not any(island.any() for island in islands[1:])
