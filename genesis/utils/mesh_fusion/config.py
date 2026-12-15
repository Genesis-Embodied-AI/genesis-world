"""Dimensionless tolerances and limits governing every stage of mesh fusion.

All length tolerances are multiples of the surface resolution (see ``get_resolution``).
"""

import numpy as np

# Outward mitred offset so touching parts overlap by at least eps instead of grazing.
EPS_REL = 0.5
# Cap on mitred vertex displacement to prevent sharp corners from spiking beyond accuracy.
MITRE_MAX = 1.5
# Embed depth into mesh A and clearance before B so fill caps cross cleanly without seams.
SHELL_REL = 0.25
# Far-end distance below which adjacent footprint cells share one corner vertex to avoid thin slits.
TOP_REL = 10.0
# Minimum triangle height/edge length kept after cleanup so sliver probes cannot straddle needles.
NEEDLE_REL = 2.0
# Surface displacement budget during needle collapse, staying well inside the 1*r accuracy bound.
MOVE_REL = 0.05
# Larger needle-collapse displacement budget used when local sliver repair stalls with no wall intersection.
FALLBACK_MOVE_REL = 0.5
# Maximum notch span between adjacent sweep walls bridged to close narrow re-entrant creases.
NOTCH_REL = 20.0
# Vertex welding tolerance for footprint corners and pinch splitting, safely above float rounding.
WELD_REL = 1e-3
# Chordal deviation cap when polygonalizing curved Voronoi and cone arcs so gaps stay covered.
SAGITTA_REL = 0.2
# Maximum bisection depth when bending a notch chord inside mesh B without crossing outside.
BEND_DEPTH = 8
# Sweep-wall twist above which a boundary edge subdivides so ruled quads stay close to planar.
TWIST_REL = 10.0
# Upper bound on sub-edges per twisted sweep boundary edge to cap output face count.
MAX_SPLIT = 16
# Half-thickness of sliver probes and local repairs, 10x below tolerance and outside part offsets.
SLIVER_REL = 0.1
# Embedding depth of convex-hull and box-enclosure fills into A and B to avoid coplanar caps.
FILL_EMBED_REL = 0.25
# Outward padding of grid-aligned box enclosures so neighboring fallback cells overlap.
ENCLOSURE_PAD_REL = 0.125
# Dyadic grid divisor of resolution for box enclosures so coordinates stay exact in float64.
ENCLOSURE_GRID_DIV = 1024
# Inward margin for exact triangle-hull clipping so grazing boundary contacts do not reject safe hulls.
HULL_EXACT_MARGIN_REL = 0.5
# Bounding-box pad when querying triangles near a planar-group hull so nearby blockers are not missed.
HULL_BBOX_PAD_REL = 1.0
# Minimum normal cosine (~5 deg) for grouping coplanar footprint cells into one planar hull.
PLANAR_COS_TOL = 0.996
# Bounding-box pad around locally modified faces so neighboring newly exposed slivers are re-checked.
REPAIR_BOX_PAD_REL = 4.0
# Iteration cap on local sliver repair before escalating to global exact self-union.
MAX_REPAIR_PASSES = 10
# Factor in sqrt(scale * eps / max_gap) bounding dihedral angle of a locally flat patch.
FLAT_ANGLE_SCALE = 0.2
# Base fraction of eps for staggering offsets so coplanar part faces separate into parallel planes.
OFFSET_SPREAD_BASE = 0.5

# Floor above float64 subnormal underflow so conservative interval error bounds stay strictly positive.
UNDERFLOW_EPS = 64.0 * float(np.finfo(np.float64).tiny)
# Cosine of the 60-degree gap-segment cone around the face normal.
COS_CONE = 0.5


def get_resolution(diag: float) -> float:
    """Return the surface resolution for a scene bounding-box diagonal."""
    return min(1e-5 * diag, 1e-6)
