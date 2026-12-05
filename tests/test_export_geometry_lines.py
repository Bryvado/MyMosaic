"""The PDF's shared district/place line: the edges that are both."""

from __future__ import annotations

import geopandas as gpd
from shapely.geometry import box

from mosaic.gui.export_geometry import line_paths, shared_boundary


def _grid(cells):
    return gpd.GeoSeries([box(*c) for c in cells])


def test_shared_boundary_is_the_inner_edge_both_groupings_draw():
    # Districts split the 2x1 rectangle at x=1; counties split it at x=1 too,
    # and again at y=0.5 on the right.
    districts = _grid([(0, 0, 1, 1), (1, 0, 2, 1)])
    counties = _grid([(0, 0, 1, 1), (1, 0, 2, 0.5), (1, 0.5, 2, 1)])
    shared = shared_boundary(districts, counties)
    assert shared is not None
    assert shared.length == 1.0                    # only x=1, not the outer edge
    assert shared.bounds == (1.0, 0.0, 1.0, 1.0)
    paths = line_paths(shared)
    assert len(paths) == 1 and set(paths[0].vertices[:, 0]) == {1.0}


def test_no_shared_boundary_when_none_coincide():
    districts = _grid([(0, 0, 1, 1), (1, 0, 2, 1)])
    counties = _grid([(0, 0, 2, 0.5), (0, 0.5, 2, 1)])
    assert shared_boundary(districts, counties) is None
