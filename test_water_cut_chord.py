# -*- coding: utf-8 -*-
"""Unit tests for water-cut normal ∩ mask intersection."""

from __future__ import annotations

import numpy as np

from render_contour_centerline import (
    longest_mask_intersection_along_line,
    max_width_perpendicular_to_axis,
)
from yolo_sam_refine import (
    build_prompts_from_oriented_box,
    clip_sam_to_object_interior,
    keep_largest_connected_component,
    prepare_water_cut_box_prompts,
)


def test_intersection_from_outside_start_matches_rect_width() -> None:
    mask = np.zeros((40, 80), dtype=bool)
    mask[10:30, 20:60] = True  # 40px wide, 20px tall
    # Start left of the rectangle on a horizontal line through its middle.
    length, a, b = longest_mask_intersection_along_line(mask, 5.0, 20.0, 1.0, 0.0)
    assert abs(length - 39.0) <= 1.5
    xs = sorted((a[0], b[0]))
    assert xs[0] >= 19.0
    assert xs[1] <= 60.0
    assert mask[int(round(a[1])), int(round(a[0]))]
    assert mask[int(round(b[1])), int(round(b[0]))]


def test_intersection_skips_gap_and_keeps_longest_run() -> None:
    mask = np.zeros((20, 80), dtype=bool)
    mask[8:12, 5:15] = True
    mask[8:12, 20:60] = True  # longer run
    length, a, b = longest_mask_intersection_along_line(mask, 0.0, 10.0, 1.0, 0.0)
    xs = sorted((a[0], b[0]))
    assert xs[0] >= 19.0
    assert xs[1] <= 60.0
    assert abs(length - 39.0) <= 1.5


def test_max_width_uses_intersection_midpoint_inside_mask() -> None:
    mask = np.zeros((50, 50), dtype=bool)
    mask[15:35, 10:40] = True
    path = [(x, 25.0) for x in range(12, 38)]
    c = np.array([25.0, 25.0])
    u = np.array([1.0, 0.0])
    width, center, end_a, end_b, _ = max_width_perpendicular_to_axis(
        mask, path, c, u, n_samples=32
    )
    assert width > 15.0
    assert mask[int(round(center[1])), int(round(center[0]))]
    assert mask[int(round(end_a[1])), int(round(end_a[0]))]
    assert mask[int(round(end_b[1])), int(round(end_b[0]))]
    for pt in (end_a, end_b, center):
        assert 9.0 <= pt[0] <= 40.0
        assert 14.0 <= pt[1] <= 35.0


def test_clip_sam_to_object_interior_drops_crust_leak() -> None:
    obj = np.zeros((80, 80), dtype=bool)
    obj[10:70, 10:70] = True
    sam = np.zeros((80, 80), dtype=bool)
    sam[30:50, 30:50] = True
    sam[10:70, 39:42] = True  # thin leak to the object edge
    clipped = clip_sam_to_object_interior(sam, obj, inset_ratio=0.08, min_inset_px=6)
    assert clipped[40, 40]
    assert not clipped[12, 40]
    assert not clipped[67, 40]


def test_keep_largest_connected_component_drops_small_blob() -> None:
    mask = np.zeros((40, 80), dtype=bool)
    mask[10:30, 30:70] = True  # large
    mask[5:10, 5:12] = True  # small corner
    kept = keep_largest_connected_component(mask)
    assert kept[20, 50]
    assert not kept[7, 8]
    assert int(kept.sum()) == int(mask[10:30, 30:70].sum())


def test_trim_chord_ends_by_depth_ridge_cuts_lip_plateau() -> None:
    from sam_centerline import trim_chord_ends_by_depth_ridge

    # Vertical chord through x=40. Trough in the middle, raised lips, then flat crust.
    # depth smaller => physically higher. Center deep (510), lip peak (500), outer flat (500.2).
    depth = np.full((80, 80), 520.0, dtype=np.float32)
    depth[30:50, 35:45] = 510.0  # trough
    depth[22:30, 35:45] = 500.0  # upper lip peak
    depth[10:22, 35:45] = 500.2  # outer plateau (slightly lower height)
    depth[50:58, 35:45] = 500.0  # lower lip peak
    depth[58:70, 35:45] = 500.2  # outer plateau

    center = (40.0, 40.0)
    end_a = (40.0, 12.0)
    end_b = (40.0, 68.0)
    new_c, a, b, width = trim_chord_ends_by_depth_ridge(
        depth,
        center,
        end_a,
        end_b,
        min_rise_mm=0.8,
        flat_eps_mm=0.4,
        drop_eps_mm=0.3,
        flat_run=2,
        sample_radius=0,
    )
    ys = sorted((a[1], b[1]))
    assert ys[0] >= 20.0
    assert ys[0] <= 31.0
    assert ys[1] >= 49.0
    assert ys[1] <= 60.0
    assert width < abs(end_b[1] - end_a[1]) - 5.0
    assert abs(new_c[0] - 40.0) <= 1.0


def test_oriented_box_prompts_bg_on_screen_horizontal_edges() -> None:
    # Wide box: top/bottom edges are screen-horizontal (length 80).
    box = np.array([[10.0, 10.0], [90.0, 10.0], [90.0, 40.0], [10.0, 40.0]], dtype=np.float64)
    coords, labels = build_prompts_from_oriented_box(box, length_px=80.0, width_px=30.0)
    assert len(coords) == 7
    assert int(np.sum(labels == 1)) == 5
    assert int(np.sum(labels == 0)) == 2
    bg = coords[labels == 0]
    ys = sorted(float(p[1]) for p in bg)
    # Midpoints (50,10)/(50,40) inset 10% of edge length (8px) -> y=18 and y=32.
    assert abs(ys[0] - 18.0) <= 0.6
    assert abs(ys[1] - 32.0) <= 0.6
    assert abs(float(np.mean(bg[:, 0])) - 50.0) <= 0.6


def test_oriented_box_prompts_bg_uses_horizontal_not_long_axis() -> None:
    # Tall box: long axis is vertical, but screen-horizontal edges are still top/bottom.
    box = np.array([[10.0, 10.0], [40.0, 10.0], [40.0, 90.0], [10.0, 90.0]], dtype=np.float64)
    coords, labels = build_prompts_from_oriented_box(box, length_px=80.0, width_px=30.0)
    bg = coords[labels == 0]
    ys = sorted(float(p[1]) for p in bg)
    # Midpoints (25,10)/(25,90) inset 10% of edge length (3px) -> y=13 and y=87.
    assert abs(ys[0] - 13.0) <= 0.6
    assert abs(ys[1] - 87.0) <= 0.6
    assert abs(float(np.mean(bg[:, 0])) - 25.0) <= 0.6
    # Must not fall on the vertical (long) sides.
    assert all(abs(float(p[0]) - 25.0) <= 0.6 for p in bg)


def test_prepare_water_cut_prompts_fg_fixed_at_roi_center() -> None:
    mask = np.zeros((100, 200), dtype=bool)
    # Object sitting off-center; ROI center should still win for FG.
    mask[10:40, 10:70] = True
    roi = (0, 0, 200, 100)  # center at (100, 50)
    preview = prepare_water_cut_box_prompts(mask, extent_ratio=0.01, roi=roi)
    assert preview is not None
    coords = np.asarray(preview.prompt_coords, dtype=np.float32)
    labels = np.asarray(preview.prompt_labels)
    fg = coords[labels == 1]
    assert len(fg) == 5
    center = fg[0]
    assert abs(float(center[0]) - 100.0) <= 0.6
    assert abs(float(center[1]) - 50.0) <= 0.6
    # extent_ratio 0.01 * roi 200x100 -> offsets 2px / 1px
    xs = sorted(float(p[0]) for p in fg)
    ys = sorted(float(p[1]) for p in fg)
    assert abs(xs[0] - 98.0) <= 0.6
    assert abs(xs[-1] - 102.0) <= 0.6
    assert abs(ys[0] - 49.0) <= 0.6
    assert abs(ys[-1] - 51.0) <= 0.6
