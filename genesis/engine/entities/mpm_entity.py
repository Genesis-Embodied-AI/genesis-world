import functools
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Self

import numpy as np
import torch

import igl

import quadrants as qd

import genesis as gs
from genesis.constants import STRUCTURE
from genesis.engine.state_change import mutates
from genesis.options.patches import resolve_patch_positions
from genesis.options.surfaces import Surface
from genesis.utils.misc import broadcast_tensor

from .particle_entity import ParticleEntity, ParticleEntityDescription, assert_active

if TYPE_CHECKING:
    from genesis.engine.scene import Scene
    from genesis.engine.solvers.mpm_solver import MPMSolver
    from genesis.engine.solvers.rigid.rigid_solver import RigidSolver


def assert_muscle(method):
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        if not isinstance(self.material, gs.materials.MPM.Muscle):
            gs.raise_exception("This method is only supported by entities with 'MPM.Muscle' material.")
        return method(self, *args, **kwargs)

    return wrapper


@dataclass
class MPMEntityDescription(ParticleEntityDescription):
    """Describe one MPM entity as its resolution left it: its sampled particles and its posed visual mesh.

    The particles that the particle selections of the spec attach to rigid links are listed by 'attached_particles_idx'
    among those of the entity, with the index of their link among the links of the rigid solver and the stiffness of
    their spring (see ``gs.options.Particle``).
    """

    attached_particles_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=gs.np_int))
    attached_links_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=gs.np_int))
    attached_stiffness: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=gs.np_float))

    @classmethod
    def resolve(
        cls,
        spec: "gs.entities.MPM",
        surface: Surface,
        particle_size: float,
        boundary_lower: np.ndarray,
        boundary_upper: np.ndarray,
        rigid_solver: "RigidSolver",
    ) -> Self:
        """Sample the particles of an entity spec, and attach to rigid links those its particle selections attach.

        The other arguments are those of ``ParticleEntityDescription.resolve``, and 'rigid_solver' holds the links the
        selections name, which must be added already.
        """
        desc = super().resolve(spec, surface, particle_size, boundary_lower, boundary_upper)
        patches = [patch for patch in spec.patches if isinstance(patch.options, gs.options.Particle)]
        n_particles = len(desc.init_particles)

        # The distance of each particle to each link that a selector shares particles among, computed once
        links = []
        selectors = [selector for patch in patches for selector in patch.selectors]
        while selectors:
            selector = selectors.pop()
            if selector.members is not None:
                selectors.extend(selector.members)
            elif selector.links is not None:
                links.extend(link for link in selector.links.resolve() if link not in links)
        particles_links_dist = np.zeros((n_particles, 0), dtype=gs.np_float)
        if links:
            links_geoms_mesh = rigid_solver.get_links_neutral_geometry(links)
            particles_links_dist = np.stack(
                [
                    np.min(
                        [igl.signed_distance(desc.init_particles, verts, faces)[0] for verts, faces in geoms_mesh],
                        axis=0,
                    )
                    if geoms_mesh
                    else np.full(n_particles, np.inf)
                    for geoms_mesh in links_geoms_mesh
                ],
                axis=-1,
            )

        # The later of two selections setting a field of one particle applies
        particles_link_idx = np.full(n_particles, -1, dtype=gs.np_int)
        particles_is_stiffness_set = np.zeros(n_particles, dtype=np.bool_)
        stiffness_default = gs.options.Particle().stiffness
        particles_stiffness = np.full(n_particles, stiffness_default, dtype=gs.np_float)
        for patch in patches:
            particles_idx = resolve_patch_positions(patch, particles_links_dist, links)
            if particles_idx.size == 0:
                gs.raise_exception(f"The selection {patch.selection_repr} holds no particle of the MPM entity.")
            fields_set = patch.options.model_fields_set
            if "attached_link" in fields_set:
                link_idx = -1
                if patch.options.attached_link is not None:
                    links_attached = patch.options.attached_link.resolve()
                    if len(links_attached) != 1:
                        gs.raise_exception(
                            f"'attached_link' of {patch.selection_repr} selects {len(links_attached)} links, where it "
                            "takes a single one."
                        )
                    if links_attached[0].entity.solver is not rigid_solver:
                        gs.raise_exception(
                            f"'attached_link' of {patch.selection_repr} selects link '{links_attached[0].name}' of "
                            f"entity '{links_attached[0].entity.name}', where it takes a link of a rigid entity."
                        )
                    link_idx = links_attached[0].idx
                particles_link_idx[particles_idx] = link_idx
                # Detaching particles from their link drops the stiffness of their spring too
                if link_idx < 0:
                    particles_stiffness[particles_idx] = stiffness_default
                    particles_is_stiffness_set[particles_idx] = False
            if "stiffness" in fields_set:
                particles_stiffness[particles_idx] = patch.options.stiffness
                particles_is_stiffness_set[particles_idx] = True

        is_attached = particles_link_idx >= 0
        if (particles_is_stiffness_set & ~is_attached).any():
            gs.raise_exception(
                "'stiffness' of gs.options.Particle sets the spring toward a link, and some of the particles it is set "
                "on are attached to no link."
            )
        desc.attached_particles_idx = np.flatnonzero(is_attached)
        desc.attached_links_idx = particles_link_idx[is_attached]
        desc.attached_stiffness = particles_stiffness[is_attached]
        return desc


@qd.data_oriented
class MPMEntity(ParticleEntity):
    """
    MPM-based particle entity.

    Parameters
    ----------
    scene : Scene
        Scene object this entity belongs to.
    solver : Solver
        The solver responsible for simulating this entity.
    desc : MPMEntityDescription
        The description the entity is created from, holding its spec, its surface and its sampled particles.
    particle_size : float
        Particle size for discretization.
    idx : int
        Unique index of the entity.
    particle_start : int
        Starting particle index.
    """

    _description_cls = MPMEntityDescription

    def __init__(
        self,
        scene: "Scene",
        solver: "MPMSolver",
        desc: MPMEntityDescription,
        particle_size: float,
        idx: int,
        particle_start: int,
    ) -> None:
        need_skinning = desc.spec.material.structure == STRUCTURE.TEARABLE
        super().__init__(scene, solver, desc, particle_size, idx, particle_start, need_skinning)

    def _add_to_solver(self):
        super()._add_to_solver()
        if isinstance(self.material, gs.materials.MPM.Muscle) and isinstance(self._morph, gs.options.morphs.MeshSet):
            self.set_muscle_group(self.mesh_set_group_ids)

    def _add_particles_to_solver(self):
        self._solver.add_particles(self.active, self._particle_start, self.material, self._particles)

    # ------------------------------------------------------------------------------------
    # ---------------------------------- io & control ------------------------------------
    # ------------------------------------------------------------------------------------

    @assert_muscle
    def set_actuation(self, actus, envs_idx=None):
        """
        Set actuation values for each muscle group individually.

        Parameters
        ----------
        actus : int | array_like, shape ([M,] [n_particles,] [n_groups,])
            Tensor of actuation values.
        envs_idx : None | int | array_like, shape (M,), optional
            The indices of the environments to set. If None, all environments will be considered. Defaults to None.
        """
        self.set_particles_actu(actus, envs_idx=envs_idx)

    @gs.assert_built
    @assert_muscle
    def set_particles_actu(self, actus, particles_idx_local=None, envs_idx=None):
        """
        Set particle actuation values.

        Parameters
        ----------
        actus: torch.Tensor, shape (M, N, 3)
            Activation value of each particle.
        particles_idx_local : torch.Tensor, shape (M, N)
            Index of the particles relative to this entity.
        envs_idx : torch.Tensor, shape (M,)
            The indices of the environments to set. If None, all environments will be considered. Defaults to None.
        """
        particles_idx = self._get_global_idx(
            particles_idx_local, self._n_particles, self._particle_start, unsafe=True, batched_idx=True
        )
        self._solver.set_particles_actu(actus, particles_idx, envs_idx, n_groups=self.material.n_groups)

    def get_particles_actu(self, envs_idx=None):
        particles_idx = self._get_global_idx(None, self._n_particles, self._particle_start, unsafe=True)
        return self._solver.get_particles_actu(particles_idx, envs_idx)

    @assert_muscle
    def set_muscle_group(self, muscle_group):
        """
        Set the muscle group index for each particle.

        Parameters
        ----------
        muscle_group : torch.Tensor, shape ([n_particles,])
            A tensor with integer group IDs.
        """
        particles_idx = self._get_global_idx(None, self._n_particles, self._particle_start, unsafe=True)
        self._solver.set_particles_muscle_group(muscle_group, particles_idx)

    @assert_muscle
    @assert_active
    def get_muscle_group(self):
        """
        Retrieve the muscle group index for each particle.

        Returns
        -------
        muscle_group : torch.Tensor, shape (n_particles,)
            A tensor containing the muscle group ID of each particle.
        """
        particles_idx = self._get_global_idx(None, self._n_particles, self._particle_start, unsafe=True)
        return self._solver.get_particles_muscle_group(particles_idx)

    @assert_muscle
    @assert_active
    def set_muscle_direction(self, muscle_direction):
        """
        Set the muscle fiber direction for each particle.

        Parameters
        ----------
        muscle_direction : torch.Tensor, shape ([n_particles,] 3)
            A tensor with unit vectors representing muscle directions.
        """
        particles_idx = self._get_global_idx(None, self._n_particles, self._particle_start, unsafe=True)
        self._solver.set_particles_muscle_direction(muscle_direction, particles_idx)

    @gs.assert_built
    @mutates
    def set_muscle(self, muscle_group=None, muscle_direction=None):
        """
        Set both the muscle group indices and direction vectors.

        Parameters
        ----------
        muscle_group : torch.Tensor, shape ([n_particles,]), optional
            A tensor  with group indices.
        muscle_direction : torch.Tensor, shape ([n_particles,] 3), optional
            A tensor with unit vectors.
        """
        if muscle_group is not None:
            self.set_muscle_group(muscle_group)

        if muscle_direction is not None:
            self.set_muscle_direction(muscle_direction)

    @assert_active
    def set_free(self, free):
        """
        Set particles as free or constrained.

        Parameters
        ----------
        free : torch.Tensor, shape ([n_particles,])
            A tensor indicating if each particle is free (1) or fixed (0).
        """
        particles_idx = self._get_global_idx(None, self._n_particles, self._particle_start, unsafe=True)
        self._solver.set_particles_free(free, particles_idx)

    @assert_active
    def get_free(self):
        """
        Get free/fixed status for all particles.

        Returns
        -------
        free : torch.Tensor, shape (n_particles,)
            A tensor indicating free (1) or fixed (0) status.
        """
        particles_idx = self._get_global_idx(None, self._n_particles, self._particle_start, unsafe=True)
        return self._solver.get_particles_free(particles_idx)

    # ------------------------------------------------------------------------------------
    # ------------------------------ particle constraints --------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_built
    def get_particles_in_bbox(self, bbox_min, bbox_max):
        """
        Get boolean mask for particles within a bounding box.

        Parameters
        ----------
        bbox_min : array_like, shape (3,)
            Minimum corner of the bounding box [x, y, z].
        bbox_max : array_like, shape (3,)
            Maximum corner of the bounding box [x, y, z].

        Returns
        -------
        mask : torch.Tensor, shape (n_envs, n_particles)
            Boolean mask where True indicates particle is within the bounding box.
        """
        bbox_min = torch.as_tensor(bbox_min, dtype=gs.tc_float, device=gs.device)
        bbox_max = torch.as_tensor(bbox_max, dtype=gs.tc_float, device=gs.device)

        # Get particle positions: shape (n_envs, n_particles, 3)
        poss = self.get_particles_pos()
        if poss.ndim == 2:
            poss = poss.unsqueeze(0)  # (1, n_particles, 3)

        # Vectorized bbox check: (n_envs, n_particles)
        mask = ((bbox_min <= poss) & (poss <= bbox_max)).all(dim=-1)
        return mask

    @gs.assert_built
    def set_particle_constraints(self, particles_mask, link_idx, stiffness, *, enable_two_way_coupling=False):
        """
        Attach some particles to a rigid link with critically damped springs.

        Each particle is pulled toward the position it holds now, expressed in the frame of the link.

        Parameters
        ----------
        particles_mask : array_like, shape ([n_envs,] n_particles)
            Boolean mask indicating which particles to constrain.
        link_idx : int
            Global index of the rigid link to attach particles to.
        stiffness : float
            Spring stiffness for the constraint.
        enable_two_way_coupling : bool, optional
            Whether the link also takes the opposite of the spring forces, so that the particles weigh on it and drag
            it. Otherwise the link moves the particles alone. Defaults to False.
        """
        particles_mask = broadcast_tensor(
            particles_mask, gs.tc_bool, (self._solver.n_envs_, self._n_particles), ("envs_idx", "particles_idx")
        )
        self._solver.set_particle_constraints(
            particles_mask,
            link_idx,
            stiffness,
            particles_start=self._particle_start,
            enable_two_way_coupling=enable_two_way_coupling,
        )

    @gs.assert_built
    def remove_particle_constraints(self, particles_mask=None):
        """
        Remove constraints from specified particles, or all if None.

        Parameters
        ----------
        particles_mask : None | array_like, shape ([n_envs,] n_particles), optional
            Boolean mask indicating which particles to unconstrain. If None, removes all constraints for this entity.
        """
        particles_mask = broadcast_tensor(
            True if particles_mask is None else particles_mask,
            gs.tc_bool,
            (self._solver.n_envs_, self._n_particles),
            ("envs_idx", "particles_idx"),
        )
        self._solver.remove_particle_constraints(particles_mask, particles_start=self._particle_start)

    # ------------------------------------------------------------------------------------
    # --------------------------------- naming methods -----------------------------------
    # ------------------------------------------------------------------------------------

    def _get_morph_identifier(self) -> str:
        return f"mpm_{super()._get_morph_identifier()}"
