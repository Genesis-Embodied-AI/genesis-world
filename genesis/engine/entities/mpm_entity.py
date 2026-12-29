import functools
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

import quadrants as qd

import genesis as gs
import genesis.utils.mesh as mu
from genesis.constants import STRUCTURE
from genesis.engine.state_change import mutates
from genesis.utils.misc import broadcast_tensor, sanitize_index, tensor_to_array
from genesis.utils.morph_generator import get_links_neutral_geometry

from .particle_entity import ParticleEntity, ParticleEntityDescription, assert_active

if TYPE_CHECKING:
    from genesis.engine.entities import RigidEntity
    from genesis.engine.scene import Scene
    from genesis.engine.solvers.mpm_solver import MPMSolver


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

    The attachments of particles to rigid links are listed one per attached particle (see 'MPMEntity.attach').
    """

    # FIXME: SIM-767 - The springs of the attachments react explicitly on the links (see 'LegacyCoupler.build').
    attached_particles_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=gs.np_int))
    """The index of each attached particle among the particles of the entity."""
    attached_entities_name: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.str_))
    """The name of the rigid entity holding the link of each attached particle."""
    attached_links_idx_local: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=gs.np_int))
    """The index of the link of each attached particle, among the links of its entity."""
    attached_stiffness: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=gs.np_float))
    """The stiffness of the spring attaching each attached particle."""

    @property
    def coupled_entities(self) -> tuple[str, ...]:
        return tuple(np.unique(self.attached_entities_name).tolist())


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

    @gs.assert_unbuilt
    def attach(
        self,
        parent_entity: "RigidEntity",
        parent_links_name: str | Sequence[str] | None = None,
        particles_idx_local: int | slice | Sequence[int] | np.ndarray | None = None,
        stiffness: float | Sequence[float] | np.ndarray = 2e2,
    ) -> None:
        """
        Attach some particles of this entity to the links of a rigid entity, each particle to the link nearest to it.

        The particles follow their link through springs, and the link carries their weight. Keep the particles outside
        the collision geoms of the links (see ``genesis.utils.morph_generator.link_shell``), since contacts push them
        out. Of two calls selecting the same particle, the later one applies. Place the rigid entity before calling this
        method, 'RigidEntity.attach' included, since the nearest link is the one at the time of the call.

        The scene must use the legacy coupler. After the scene is built, 'set_particle_constraints' and
        'remove_particle_constraints' change the attachment of some particles. Resetting the scene restores the
        attachments of the state it resets to, by default those the scene was built with. The link no longer carries the
        weight of the particles that 'set_particle_constraints' selects.

        Parameters
        ----------
        parent_entity : RigidEntity
            The rigid entity whose links the particles are attached to.
        parent_links_name : str | Sequence[str], optional
            The names of the links the particles are attached to, each holding a collision geom. Defaults to every link
            of the parent entity holding one.
        particles_idx_local : int | slice | array_like, optional
            The indices of the particles to attach, relative to this entity, or a boolean mask over them. Defaults to
            every particle.
        stiffness : float | array_like, optional
            The stiffness (N/m) of the spring holding each particle to its link, one value for all of them or one per
            selected particle. A stiffer spring keeps the skin closer to the link, a softer one lets it sway. A skin
            heavier than the links carrying it can make the simulation diverge: lower the stiffness, or make the skin
            lighter. Defaults to 2e2.
        """
        if not isinstance(parent_entity, gs.engine.entities.RigidEntity):
            gs.raise_exception(f"Particles attach to the links of a rigid entity, got {type(parent_entity).__name__}.")
        # FIXME: SIM-782 - Reads the scenes of both entities, until the entities expose their geometry and their scene
        # to the other solvers before the scene builds (see 'get_links_neutral_geometry').
        if parent_entity.scene is not self.scene:
            gs.raise_exception("Particles attach to the links of an entity of their own scene.")
        if parent_entity.idx > self.idx:
            gs.raise_exception("The rigid entity must be added to the scene before the entity of the particles.")
        if parent_links_name is None:
            links = [link for link in parent_entity.links if link.geoms]
        else:
            links_name = (parent_links_name,) if isinstance(parent_links_name, str) else parent_links_name
            links = [parent_entity.get_link(name) for name in links_name]
        if not links:
            gs.raise_exception(
                f"Particles attach to at least one link of '{parent_entity.name}' with a collision geom."
            )
        if isinstance(self._morph, gs.morphs.Nowhere):
            gs.raise_exception("The particles of an entity without initial position have no nearest link to attach to.")
        if particles_idx_local is not None and not isinstance(particles_idx_local, slice):
            particles_idx = torch.as_tensor(particles_idx_local)
            if particles_idx.is_floating_point() and particles_idx.numel() > 0:
                gs.raise_exception("The indices of the particles to attach must be integers.")
        particles_idx = tensor_to_array(
            sanitize_index(
                particles_idx_local, expected_size=-1, max_size=self._n_particles, dim=0, name="particles_idx_local"
            )
        )
        if particles_idx.size == 0:
            gs.raise_exception("The selection of particles to attach is empty.")
        if ((particles_idx < 0) | (particles_idx >= self._n_particles)).any():
            gs.raise_exception(f"The particles to attach are out of range [0, {self._n_particles}).")
        if np.ndim(stiffness) > 0 and np.shape(stiffness) != particles_idx.shape:
            gs.raise_exception(
                f"Expecting one stiffness per selected particle, got {np.shape(stiffness)} for {particles_idx.shape}."
            )
        particles_stiffness = np.empty(particles_idx.shape, dtype=gs.np_float)
        particles_stiffness[:] = stiffness
        if not ((particles_stiffness > 0.0) & np.isfinite(particles_stiffness)).all():
            gs.raise_exception(f"The stiffness of the springs must be positive and finite, got {stiffness}.")
        # The last stiffness given to a repeated particle applies, as the later of two calls does
        particles_idx, selection_idx = np.unique(particles_idx[::-1], return_index=True)
        particles_stiffness = particles_stiffness[::-1][selection_idx]

        # Each particle goes to the link of the nearest collision geom, at the neutral configuration
        particles_pos = self._particles[particles_idx]
        particles_dist = np.full(len(particles_idx), np.inf)
        particles_link_idx_local = np.full(len(particles_idx), -1, dtype=gs.np_int)
        for link, geoms_mesh in zip(links, get_links_neutral_geometry(links)):
            for verts, faces in geoms_mesh:
                geom_dist = mu.compute_signed_distance(particles_pos, verts, faces)
                is_nearer = geom_dist < particles_dist
                particles_dist[is_nearer] = geom_dist[is_nearer]
                particles_link_idx_local[is_nearer] = link.idx_local
        assert (particles_link_idx_local >= 0).all()

        # The description refers to a link by its entity and its index in it, which a scene exported from it keeps. The
        # global index of a link shifts as entities are added, and several links may share a name.
        desc = self._desc
        is_kept = ~np.isin(desc.attached_particles_idx, particles_idx)
        parent_entities_name = np.full(len(particles_idx), parent_entity.name)
        desc.attached_particles_idx = np.concatenate((desc.attached_particles_idx[is_kept], particles_idx))
        desc.attached_entities_name = np.concatenate((desc.attached_entities_name[is_kept], parent_entities_name))
        desc.attached_links_idx_local = np.concatenate(
            (desc.attached_links_idx_local[is_kept], particles_link_idx_local)
        )
        desc.attached_stiffness = np.concatenate((desc.attached_stiffness[is_kept], particles_stiffness))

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
    def set_particle_constraints(self, particles_mask, link_idx, stiffness):
        """
        Attach some particles to a rigid link with critically damped springs.

        Each particle is pulled toward the position it holds now, expressed in the frame of the link.

        Parameters
        ----------
        particles_mask : array_like, shape ([n_envs,] n_particles)
            Boolean mask indicating which particles to constrain.
        link_idx : int
            Global index of the rigid link to attach particles to.
        stiffness : float | array_like, shape ([n_envs,] n_particles)
            Stiffness (N/m) of the springs, one value for all of them or one per particle of the entity.
        """
        particles_mask = broadcast_tensor(
            particles_mask, torch.bool, (self._solver.n_envs_, self._n_particles), ("envs_idx", "particles_idx")
        )
        self._solver.set_particle_constraints(particles_mask, link_idx, stiffness, particles_start=self._particle_start)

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
