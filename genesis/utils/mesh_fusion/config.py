"""Per-call fusion tuning and shared geometry requirements."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FusionConfig:
    """Dimensionless tolerances and limits governing every stage of mesh fusion.

    All length tolerances are multiples of the surface resolution (see ``get_resolution``).
    """

    eps_rel: float = 0.5
    """Outward mitred offset so touching parts overlap by at least eps instead of grazing."""

    mitre_max: float = 1.5
    """Cap on mitred vertex displacement to prevent sharp corners from spiking beyond accuracy."""

    shell_rel: float = 0.25
    """Embed depth into mesh A and clearance before B so fill caps cross cleanly without seams."""

    top_rel: float = 10.0
    """Far-end distance below which adjacent footprint cells share one corner vertex to avoid thin slits."""

    needle_rel: float = 2.0
    """Minimum triangle height/edge length kept after cleanup so sliver probes cannot straddle needles."""

    move_rel: float = 0.05
    """Surface displacement budget during needle collapse, staying well inside the 1*r accuracy bound."""

    fallback_move_rel: float = 0.5
    """Larger needle-collapse displacement budget used when local sliver repair stalls with no wall intersection."""

    notch_rel: float = 20.0
    """Maximum notch span between adjacent sweep walls bridged to close narrow re-entrant creases."""

    weld_rel: float = 1e-3
    """Vertex welding tolerance for footprint corners and pinch splitting, safely above float rounding."""

    sagitta_rel: float = 0.2
    """Chordal deviation cap when polygonalizing curved Voronoi and cone arcs so gaps stay covered."""

    bend_depth: int = 8
    """Maximum bisection depth when bending a notch chord inside mesh B without crossing outside."""

    twist_rel: float = 10.0
    """Sweep-wall twist above which a boundary edge subdivides so ruled quads stay close to planar."""

    max_split: int = 16
    """Upper bound on sub-edges per twisted sweep boundary edge to cap output face count."""

    sliver_rel: float = 0.1
    """Half-thickness of sliver probes and local repairs, 10x below tolerance and outside part offsets."""

    fill_embed_rel: float = 0.25
    """Embedding depth of convex-hull and box-enclosure fills into A and B to avoid coplanar caps."""

    enclosure_pad_rel: float = 0.125
    """Outward padding of grid-aligned box enclosures so neighboring fallback cells overlap."""

    enclosure_grid_div: int = 1024
    """Dyadic grid divisor of resolution for box enclosures so coordinates stay exact in float64."""

    hull_exact_margin_rel: float = 0.5
    """Inward margin for exact triangle-hull clipping so grazing boundary contacts do not reject safe hulls."""

    hull_bbox_pad_rel: float = 1.0
    """Bounding-box pad when querying triangles near a planar-group hull so nearby blockers are not missed."""

    planar_cos_tol: float = 0.996
    """Minimum normal cosine (~5 deg) for grouping coplanar footprint cells into one planar hull."""

    repair_box_pad_rel: float = 4.0
    """Bounding-box pad around locally modified faces so neighboring newly exposed slivers are re-checked."""

    max_repair_passes: int = 10
    """Iteration cap on local sliver repair before escalating to global exact self-union."""

    flat_angle_scale: float = 0.2
    """Factor in sqrt(scale * eps / max_gap) bounding dihedral angle of a locally flat patch."""

    offset_spread_base: float = 0.5
    """Base fraction of eps for staggering offsets so coplanar part faces separate into parallel planes."""

    def __post_init__(self) -> None:
        positive_floats = (
            ("eps_rel", self.eps_rel),
            ("mitre_max", self.mitre_max),
            ("shell_rel", self.shell_rel),
            ("top_rel", self.top_rel),
            ("needle_rel", self.needle_rel),
            ("move_rel", self.move_rel),
            ("fallback_move_rel", self.fallback_move_rel),
            ("notch_rel", self.notch_rel),
            ("weld_rel", self.weld_rel),
            ("sagitta_rel", self.sagitta_rel),
            ("twist_rel", self.twist_rel),
            ("sliver_rel", self.sliver_rel),
            ("fill_embed_rel", self.fill_embed_rel),
            ("enclosure_pad_rel", self.enclosure_pad_rel),
            ("hull_exact_margin_rel", self.hull_exact_margin_rel),
            ("hull_bbox_pad_rel", self.hull_bbox_pad_rel),
            ("repair_box_pad_rel", self.repair_box_pad_rel),
            ("flat_angle_scale", self.flat_angle_scale),
        )
        for name, value in positive_floats:
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"FusionConfig.{name} must be finite and positive, got {value}.")
        if not np.isfinite(self.planar_cos_tol) or not (0.0 < self.planar_cos_tol < 1.0):
            raise ValueError(f"FusionConfig.planar_cos_tol must lie in (0, 1), got {self.planar_cos_tol}.")
        if not np.isfinite(self.offset_spread_base) or not (0.0 <= self.offset_spread_base <= 1.0):
            raise ValueError(f"FusionConfig.offset_spread_base must lie in [0, 1], got {self.offset_spread_base}.")
        for name, value in (
            ("bend_depth", self.bend_depth),
            ("max_split", self.max_split),
            ("max_repair_passes", self.max_repair_passes),
            ("enclosure_grid_div", self.enclosure_grid_div),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"FusionConfig.{name} must be an integer, got {type(value).__name__} ({value}).")
        if self.bend_depth < 1:
            raise ValueError(f"FusionConfig.bend_depth must be >= 1, got {self.bend_depth}.")
        if self.max_split < 1:
            raise ValueError(f"FusionConfig.max_split must be >= 1, got {self.max_split}.")
        if self.max_repair_passes < 0:
            raise ValueError(f"FusionConfig.max_repair_passes must be >= 0, got {self.max_repair_passes}.")
        if self.enclosure_grid_div < 1 or (self.enclosure_grid_div & (self.enclosure_grid_div - 1)) != 0:
            raise ValueError(
                f"FusionConfig.enclosure_grid_div must be a positive power of two, got {self.enclosure_grid_div}."
            )


DEFAULT_CONFIG = FusionConfig()

# Floor above float64 subnormal underflow so conservative interval error bounds stay strictly positive
UNDERFLOW_EPS = 64.0 * float(np.finfo(np.float64).tiny)

# Cosine of the 60-degree gap-segment cone around the face normal.
COS_CONE = 0.5


def get_resolution(diag: float) -> float:
    """Return the surface resolution for a scene bounding-box diagonal."""
    return min(1e-5 * diag, 1e-6)
