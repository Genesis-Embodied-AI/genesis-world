from typing import Annotated, Any, Literal

from pydantic import BeforeValidator, Field, StrictBool, StrictInt

from genesis.typing import NonNegativeFloat, NonNegativeInt, PositiveInt, ValidFloat, Vec4FType

from . import indices
from .options import Options


class FoamOptions(Options):
    """
    Options for foam generation.
    """

    radius_scale: float = 0.2  # foam particle radius w.r.t fluid particle radius
    color: Vec4FType = (0.7, 0.7, 0.7, 0.7)
    spray_decay: float = 2.0  # The dissipation rate of spray foam
    foam_decay: float = 1.0  # The dissipation rate of foam foam
    bubble_decay: float = 5.0  # The dissipation rate of bubble foam
    k_foam: float = 1000.0  # amount of foam generated per frame


class CoacdOptions(Options):
    """
    Options for configuring coacd convex decomposition.
    Reference: https://github.com/SarahWeiii/CoACD
    """

    # Main parameter to tune to improve the accuracy.
    # As a rule of thumbs, dividing the threshold by two would double the number of convex hulls.
    threshold: float = 0.1

    max_convex_hull: StrictInt = Field(default=-1, ge=-1)
    preprocess_mode: Literal["on", "off", "auto"] = "auto"
    preprocess_resolution: PositiveInt = 30
    resolution: PositiveInt = 1000
    mcts_nodes: PositiveInt = 20
    mcts_iterations: PositiveInt = 100
    mcts_max_depth: PositiveInt = 3
    pca: StrictBool = False
    merge: StrictBool = True
    decimate: StrictBool = False
    max_ch_vertex: PositiveInt = 256
    extrude: StrictBool = False
    extrude_margin: float = 0.1
    apx_mode: Literal["ch", "box"] = "ch"
    seed: NonNegativeInt = 0


class LinkAttachment(Options):
    """
    Attach the particles of a material point method (MPM) entity to rigid links, as a skin on a skeleton.

    As the scene builds, each particle attaches to the link whose collision geoms lie nearest to it, at the neutral
    configuration of its entity. Every step pulls the particle toward the point of its link it started at, and the
    link takes the reaction force. Add the rigid entities before building the scene, and give the particles a shape
    standing where the links stand at their neutral configuration, such as ``genesis.utils.morphs.link_shell``.

    Particles inside a collision geom get pushed out of it by the coupling of the solvers, against the pull of their
    link. Either keep them outside the geoms, as ``link_shell`` does, or disable the coupling of the rigid entity with
    ``needs_coup=False`` of its material.

    Parameters
    ----------
    links : gs.indices.Entity | gs.indices.Link
        The rigid links the particles attach to, an entity selector standing for all the links of its entities.
    damping : float, optional
        The rate (1/s) at which the pull toward the link fades over a step. A higher value lets the particles lag
        further behind their link. Defaults to 0.0.
    soft_dv_coef : float, optional
        The share of the pull velocity the particles take at each substep. A higher value holds the particles closer
        to their link at the cost of numerical stability, since the link feeds the particles back. Defaults to 0.01.
    """

    links: Annotated[indices.Link, BeforeValidator(indices._coerce_links)]
    damping: NonNegativeFloat = 0.0
    soft_dv_coef: ValidFloat = 0.01
