import dataclasses
from collections.abc import Sequence
from itertools import chain
from typing import TYPE_CHECKING, overload

import numpy as np
import torch

import genesis as gs
from genesis.constants import link_ref_frame
from genesis.engine.render_context import DynamicTextureMixin
from genesis.engine.state_change import mutates
from genesis.typing import UnitVec4FType, Vec3FType
from genesis.utils import geom as gu
from genesis.utils.misc import DeprecationError, broadcast_tensor, qd_to_torch

from ..base_entity import Entity
from .description import (
    KinematicAttachmentDescription,
    KinematicEntityDescription,
    KinematicLinkDescription,
    RigidEntityDescription,
    RigidEqualityDescription,
    RigidJointDescription,
    RigidLinkDescription,
    _balanced_variant_mapping,
)
from .inertial import RHO_MUJOCO, RHO_OBJECT, RHO_ROBOT, compose_inertial_from_g_infos, finalize_inertial
from .rigid_equality import RigidEquality
from .rigid_geom import RigidGeom, RigidVisGeom
from .rigid_joint import RigidJoint
from .rigid_link import KinematicLink, RigidLink

if TYPE_CHECKING:
    from genesis.engine.scene import Scene
    from genesis.engine.solvers.kinematic_solver import KinematicSolver
    from genesis.engine.solvers.rigid.rigid_solver import RigidSolver
    from genesis.typing import IndexType


def get_variants_kinematics(entity, n_envs: int):
    """Get the links, joints and qpos0 of every variant of an entity, and the variant each environment carries.

    The first variant holds the live links and joints, which an attach reshapes, and a homogeneous entity holds this
    one alone. The other variants of a heterogeneous entity, which an attach refuses, hold those their descriptions
    state. Returns, for every variant, the descriptions of its links and of its joints and its neutral configuration
    (qpos0), then the variant carried by each of the 'n_envs' environment rows.
    """
    variants = entity.desc.variants[1:]
    variants_links = [[link.desc for link in entity.links], *[variant.links for variant in variants]]
    variants_joints = [
        [joint.desc for joint in entity.joints],
        *[[j_desc for l_desc in variant.links for j_desc in l_desc.joints] for variant in variants],
    ]
    variants_qpos0 = [variant.init_qpos for variant in entity.desc.variants] or [entity.init_qpos]
    envs_variant_idx = _balanced_variant_mapping(len(variants_links), n_envs)
    return variants_links, variants_joints, variants_qpos0, envs_variant_idx


def compute_forward_kinematics(entities, n_envs: int, qpos=None):
    """Compute the world poses of the links and the geoms of rigid entities on the host, from their descriptions alone.

    It reads no solver data, so it runs before the rigid solver allocates any. 'n_envs' is the number of environment
    rows returned, each taking the variant of a heterogeneous entity that the solver dispatches to it (see
    'get_variants_kinematics'). 'qpos' gathers the generalized coordinates of the entities in order, one row per
    environment, and defaults to the neutral configuration (qpos0). The parent of every attached entity must be part of
    'entities'.

    Returns the positions and the quaternions of the links of the entities in order, then those of their geoms, then
    the world anchors and axes of their joints, each with a leading environment dimension. A fixed joint has a null
    axis, and a free joint takes the world vertical axis at the origin of its link.
    """
    links_idx = np.array([link.idx for entity in entities for link in entity.links])
    links_parent_global_idx = np.array([link.parent_idx for entity in entities for link in entity.links])
    links_parent_idx = np.where(links_parent_global_idx == -1, -1, np.searchsorted(links_idx, links_parent_global_idx))
    links_n_joints = np.array([link.n_joints for entity in entities for link in entity.links])
    links_joint_start = np.cumsum(links_n_joints) - links_n_joints
    joints_type = np.array([joint.type for entity in entities for joint in entity.joints])
    joints_n_qs = np.array([joint.n_qs for entity in entities for joint in entity.joints])
    joints_q_start = np.cumsum(joints_n_qs) - joints_n_qs
    geoms_link_idx = np.searchsorted(links_idx, [geom.link.idx for entity in entities for geom in entity.geoms])
    geoms_init_pos = np.array([geom.init_pos for entity in entities for geom in entity.geoms]).reshape((-1, 3))
    geoms_init_quat = np.array([geom.init_quat for entity in entities for geom in entity.geoms]).reshape((-1, 4))
    # Homogeneous entities at their neutral configuration stand at the same poses in every environment
    n_envs_computed = 1 if qpos is None and not any([entity.desc.variants for entity in entities]) else n_envs

    # The parameters of every variant of every entity, then the row each environment reads from
    links_pos_table, links_quat_table, joints_pos_table, joints_axis_table, qpos0_table = [], [], [], [], []
    links_table_idx, joints_table_idx, qs_table_idx = [], [], []
    for entity in entities:
        variants_links, variants_joints, variants_qpos0, envs_variant_idx = get_variants_kinematics(
            entity, n_envs=n_envs_computed
        )
        envs_variant_idx = envs_variant_idx[:, None]
        links_table_idx.append(len(links_pos_table) + envs_variant_idx * entity.n_links + np.arange(entity.n_links))
        joints_table_idx.append(len(joints_pos_table) + envs_variant_idx * entity.n_joints + np.arange(entity.n_joints))
        qs_table_idx.append(len(qpos0_table) + envs_variant_idx * entity.n_qs + np.arange(entity.n_qs))
        for links, joints in zip(variants_links, variants_joints):
            links_pos_table += [l_desc.pos for l_desc in links]
            links_quat_table += [l_desc.quat for l_desc in links]
            joints_pos_table += [j_desc.pos for j_desc in joints]
            # A revolute joint turns about its angular motion axis, a prismatic one slides along its linear one, a fixed
            # one has no axis, and the others take the vertical axis of the link frame
            joints_axis_table += [
                j_desc.dofs_motion_ang[0]
                if j_desc.type == gs.JOINT_TYPE.REVOLUTE
                else j_desc.dofs_motion_vel[0]
                if j_desc.type == gs.JOINT_TYPE.PRISMATIC
                else gu.zero_pos()
                if j_desc.type == gs.JOINT_TYPE.FIXED
                else np.array((0.0, 0.0, 1.0))
                for j_desc in joints
            ]
        qpos0_table += [q for qpos0 in variants_qpos0 for q in qpos0]
    links_pos = np.array(links_pos_table)[np.concatenate(links_table_idx, axis=1)]
    links_quat = np.array(links_quat_table)[np.concatenate(links_table_idx, axis=1)]
    joints_pos = np.array(joints_pos_table).reshape((-1, 3))[np.concatenate(joints_table_idx, axis=1)]
    joints_axis = np.array(joints_axis_table).reshape((-1, 3))[np.concatenate(joints_table_idx, axis=1)]
    qpos0 = np.array(qpos0_table)[np.concatenate(qs_table_idx, axis=1)]
    if qpos is None:
        qpos = qpos0
    joints_xanchor = np.empty_like(joints_pos)
    joints_xaxis = np.empty_like(joints_axis)

    links_depth = np.zeros_like(links_parent_idx)
    links_ancestor_idx = links_parent_idx.copy()
    while (links_ancestor_idx != -1).any():
        has_ancestor_mask = links_ancestor_idx != -1
        links_depth += has_ancestor_mask
        links_ancestor_idx[has_ancestor_mask] = links_parent_idx[links_ancestor_idx[has_ancestor_mask]]

    # Walk the kinematic trees one depth level at a time, the parents of a level being final once it is reached
    for depth in range(links_depth.max() + 1):
        links_level_idx = np.flatnonzero(links_depth == depth)
        if depth > 0:
            links_level_parent_idx = links_parent_idx[links_level_idx]
            links_pos[:, links_level_idx], links_quat[:, links_level_idx] = gu.transform_pos_quat_by_trans_quat(
                links_pos[:, links_level_idx],
                links_quat[:, links_level_idx],
                links_pos[:, links_level_parent_idx],
                links_quat[:, links_level_parent_idx],
            )

        # The joints of a link chain in order, so each slot moves the links that hold that many joints at least.
        # Revolute and prismatic joints move from qpos0, a spherical joint sets the orientation relative to the frame
        # the link stands at, and a free joint sets the world pose. Rotations turn about the joint anchor.
        for i_slot in range(links_n_joints[links_level_idx].max(initial=0)):
            links_slot_idx = links_level_idx[links_n_joints[links_level_idx] > i_slot]
            joints_slot_idx = links_joint_start[links_slot_idx] + i_slot
            joints_slot_type = joints_type[joints_slot_idx]
            joints_slot_q_start = joints_q_start[joints_slot_idx]
            pos, quat = links_pos[:, links_slot_idx], links_quat[:, links_slot_idx]
            xanchor = pos + gu.transform_by_quat(joints_pos[:, joints_slot_idx], quat)
            xaxis = gu.transform_by_quat(joints_axis[:, joints_slot_idx], quat)

            free_mask = joints_slot_type == gs.JOINT_TYPE.FREE
            q_free = qpos[:, joints_slot_q_start[free_mask, None] + np.arange(7)]
            pos[:, free_mask] = xanchor[:, free_mask] = q_free[..., :3]
            quat[:, free_mask] = q_free[..., 3:] / np.linalg.norm(q_free[..., 3:], axis=-1, keepdims=True)
            xaxis[:, free_mask] = (0.0, 0.0, 1.0)

            prismatic_mask = joints_slot_type == gs.JOINT_TYPE.PRISMATIC
            q_prismatic_idx = joints_slot_q_start[prismatic_mask]
            q_prismatic_delta = qpos[:, q_prismatic_idx] - qpos0[:, q_prismatic_idx]
            pos[:, prismatic_mask] += xaxis[:, prismatic_mask] * q_prismatic_delta[..., None]

            revolute_mask = joints_slot_type == gs.JOINT_TYPE.REVOLUTE
            spherical_mask = joints_slot_type == gs.JOINT_TYPE.SPHERICAL
            rotation_mask = revolute_mask | spherical_mask
            q_revolute_idx = joints_slot_q_start[revolute_mask]
            angle = qpos[:, q_revolute_idx] - qpos0[:, q_revolute_idx]
            joint_quat = np.empty((n_envs_computed, rotation_mask.sum(), 4))
            joint_quat[:, revolute_mask[rotation_mask]] = gu.axis_angle_to_quat(
                angle, joints_axis[:, joints_slot_idx[revolute_mask]]
            )
            joint_quat[:, spherical_mask[rotation_mask]] = qpos[
                :, joints_slot_q_start[spherical_mask, None] + np.arange(4)
            ]
            quat[:, rotation_mask] = gu.transform_quat_by_quat(joint_quat, quat[:, rotation_mask])
            anchor_offset = gu.transform_by_quat(joints_pos[:, joints_slot_idx[rotation_mask]], quat[:, rotation_mask])
            pos[:, rotation_mask] = xanchor[:, rotation_mask] - anchor_offset

            links_pos[:, links_slot_idx], links_quat[:, links_slot_idx] = pos, quat
            joints_xanchor[:, joints_slot_idx], joints_xaxis[:, joints_slot_idx] = xanchor, xaxis

    geoms_pos, geoms_quat = gu.transform_pos_quat_by_trans_quat(
        np.tile(geoms_init_pos, (n_envs_computed, 1, 1)),
        np.tile(geoms_init_quat, (n_envs_computed, 1, 1)),
        links_pos[:, geoms_link_idx],
        links_quat[:, geoms_link_idx],
    )
    poses = (links_pos, links_quat, geoms_pos, geoms_quat, joints_xanchor, joints_xaxis)
    return tuple([np.broadcast_to(values, (n_envs, *values.shape[1:])) for values in poses])


class KinematicEntity(DynamicTextureMixin, Entity):
    """
    Base entity class for articulated rigid-body systems (morphology, FK, Jacobian, IK).

    Used directly by KinematicSolver for visualization-only kinematic entities,
    and subclassed by RigidEntity as a type marker for physics-enabled entities.
    """

    # override typing
    _solver: "KinematicSolver"

    _description_cls = KinematicEntityDescription

    def __init__(self, scene: "Scene", solver: "KinematicSolver", idx: int, desc: KinematicEntityDescription):
        # Set heterogeneous support before super().__init__() because _get_morph_identifier() needs it
        self._morph_heterogeneous = desc.spec.morphs[1:]
        self._is_heterogeneous = bool(self._morph_heterogeneous)

        super().__init__(idx, scene, solver, desc)

        # Where this entity's links, joints and geoms begin in the solver: right after those of the entities it holds
        self._link_start: int = solver.n_links
        self._joint_start: int = solver.n_joints
        self._q_start = solver.n_qs
        self._dof_start = solver.n_dofs
        self._vgeom_start = solver.n_vgeoms
        self._vvert_start = solver.n_vverts
        self._vface_start = solver.n_vfaces

        self._is_attached: bool = False

        self._load_model()

    def _add_heterogeneous_variant(self, link, v_link):
        """Give a link the geoms one variant describes for it. A kinematic entity holds visual geoms alone.

        RigidEntity overrides to additionally add collision geoms.
        """
        for g_desc in v_link.vgeoms:
            link._add_vgeom(g_desc)
        link._record_variant_vgeom_range(len(v_link.vgeoms))

    def _reassign_heterogeneous_indices(self):
        """Reassign vgeom indices for multi-link heterogeneous entities.

        RigidEntity overrides to additionally handle collision geom indices.
        """
        running_vgeom_idx = self._vgeom_start
        running_vvert = self._vvert_start
        running_vface = self._vface_start

        for link in self._links:
            for vgeom in link.vgeoms:
                vgeom._idx = running_vgeom_idx
                vgeom._vvert_start = running_vvert
                vgeom._vface_start = running_vface
                running_vgeom_idx += 1
                running_vvert += vgeom.n_vverts
                running_vface += vgeom.n_vfaces

        for link in self._links:
            if link._variant_vgeom_ranges is None:
                continue
            vgeom_counts = [end - start for start, end in link._variant_vgeom_ranges]
            vgeom_cursor = link.vgeoms[0].idx if link.vgeoms else 0
            link._variant_vgeom_ranges = []
            for count in vgeom_counts:
                link._variant_vgeom_ranges.append((vgeom_cursor, vgeom_cursor + count))
                vgeom_cursor += count

    def _load_model(self) -> None:
        """Create the links, joints and geoms the description holds (see 'KinematicEntityDescription')."""
        self._links = gs.List()
        self._joints = gs.List()
        self._n_qs = 0
        self._n_dofs = 0
        for l_desc in self._desc.links:
            self._add_link(l_desc)

        if self._desc.variants:
            # Init variant tracking on ALL links
            for link in self._links:
                link._init_variant_tracking()
            for v_desc in self._desc.variants:
                for link, v_link in zip(self._links, v_desc.links):
                    self._add_heterogeneous_variant(link, v_link)

            # For multi-link entities, reassign indices and recompute variant ranges
            if len(self._links) > 1:
                self._reassign_heterogeneous_indices()

        # Gathered once every variant is added, since the visual geoms of the variants of a link follow its own
        self._vgeoms = gs.List([vgeom for link in self._links for vgeom in link.vgeoms])

    @gs.assert_unbuilt
    def _build(self) -> None:
        for link in self._links:
            link._build()
        for joint in self.joints:
            joint._build()

        self._is_built = True

    def _destroy(self) -> None:
        for link in self._links:
            link._destroy()
        for joint in self.joints:
            joint._destroy()
        super()._destroy()

    def _create_joints(
        self, j_descs: Sequence[RigidJointDescription], link_idx: int, joint_start: int
    ) -> gs.List[RigidJoint]:
        """Create the RigidJoint objects of one link from its described joints.

        Both '_add_link' overrides call this, so a kinematic and a rigid link build their joints the same way.
        """
        joints = gs.List()
        self._joints.append(joints)
        for i_j_, j_desc in enumerate(j_descs):
            if j_desc.dofs_motion_ang is None or j_desc.dofs_motion_vel is None:
                gs.raise_exception(
                    f"Joint '{j_desc.name}' holds {j_desc.n_dofs} degrees of freedom, whose motion axes the asset "
                    "must describe."
                )

            joint = RigidJoint(
                entity=self,
                idx=joint_start + i_j_,
                link_idx=link_idx,
                q_start=self.n_qs + self._q_start,
                dof_start=self.n_dofs + self._dof_start,
                desc=j_desc,
            )
            joints.append(joint)
            self._n_qs += joint.n_qs
            self._n_dofs += joint.n_dofs

        return joints

    def _add_link(self, l_desc: KinematicLinkDescription) -> tuple[KinematicLink, gs.List[RigidJoint]]:
        """Create one link from a description the resolution completed, with the joints and geoms it carries."""
        parent_idx = l_desc.parent_idx
        if parent_idx >= 0:
            parent_idx += self._link_start
        root_idx = l_desc.root_idx
        if root_idx is not None and root_idx >= 0:
            root_idx += self._link_start
        link_idx = self.n_links + self._link_start
        joint_start = self.n_joints + self._joint_start

        joints = self._create_joints(l_desc.joints, link_idx, joint_start)

        # Add child link
        link = KinematicLink(
            entity=self,
            idx=link_idx,
            parent_idx=parent_idx,
            root_idx=root_idx,
            joint_start=joint_start,
            n_joints=len(l_desc.joints),
            vgeom_start=self.n_vgeoms + self._vgeom_start,
            vvert_start=self.n_vverts + self._vvert_start,
            vface_start=self.n_vfaces + self._vface_start,
            desc=l_desc,
        )
        self._links.append(link)

        # Add visual geometries
        for g_desc in l_desc.vgeoms:
            link._add_vgeom(g_desc)

        return link, joints

    @gs.assert_unbuilt
    def attach(
        self,
        parent_entity: "KinematicEntity",
        parent_link_name: str | None = None,
        pos: Vec3FType | None = None,
        quat: UnitVec4FType | None = None,
    ) -> None:
        """
        Merge two entities to act as single one, by attaching the base link of this entity as a child of a given link of
        another entity.

        The merged pair is simulated as one kinematic tree, whose degrees of freedom must form one contiguous range.
        This method enforces it: instantiate attached entities consecutively, attach onto the last kinematic tree of a
        multi-tree parent, and attach all children of an entity onto the same tree.

        Parameters
        ----------
        parent_entity : genesis.Entity
            The entity in the scene that will be a parent of kinematic tree.
        parent_link_name : str
            The name of the link in the parent entity to be linked. Default to the latest link the parent kinematic
            tree.
        pos : array_like, shape (3,), optional
            Mounting position of this entity's base link relative to the parent link frame. If neither `pos` nor
            `quat` is provided, the base link keeps its current local pose, i.e. the morph `pos` / `quat` this entity
            was created with acts as the mounting transform. If only `quat` is provided, defaults to (0, 0, 0).
        quat : array_like, shape (4,), optional
            Mounting orientation (w, x, y, z) of this entity's base link relative to the parent link frame. If only
            `pos` is provided, defaults to the identity quaternion. Providing `pos` and/or `quat` overrides the pose
            inherited from the morph.
        """
        if self._is_attached:
            gs.raise_exception("Entity already attached.")
        if self._solver._requires_grad:
            gs.raise_exception("Attach is not supported yet when requires_grad is True.")

        is_mounting = pos is not None or quat is not None
        if is_mounting:
            mount_pos = gu.zero_pos() if pos is None else np.asarray(pos, dtype=gs.np_float)
            mount_quat = gu.identity_quat() if quat is None else np.asarray(quat, dtype=gs.np_float)
            if mount_pos.shape != (3,):
                gs.raise_exception(f"Mounting 'pos' must have shape (3,), got {mount_pos.shape}.")
            if mount_quat.shape != (4,):
                gs.raise_exception(f"Mounting 'quat' must have shape (4,) (w, x, y, z), got {mount_quat.shape}.")
            if np.linalg.norm(mount_quat) == 0.0:
                gs.raise_exception("Mounting 'quat' cannot be a zero-length quaternion.")
            mount_quat = gu.normalize(mount_quat)

        if not isinstance(parent_entity, KinematicEntity):
            gs.raise_exception("Parent entity must derive from 'KinematicEntity'.")

        if parent_entity is self:
            gs.raise_exception("Cannot attach entity to itself.")

        # The attach merges the pair into one kinematic tree. A tree is numbered within the solver that simulates
        # it, so one solver must simulate both entities.
        if parent_entity.solver is not self._solver:
            gs.raise_exception(
                f"Parent entity is simulated by '{type(parent_entity.solver).__name__}' while this entity is "
                f"simulated by '{type(self._solver).__name__}'. Attaching across solvers is not supported."
            )

        if parent_entity.idx > self.idx:
            gs.raise_exception("Parent entity must be instantiated before child entity.")

        # Attaching reshapes the kinematic tree, but the post-build pass that anchors each heterogeneous variant's
        # inertia and frame runs per free root and cannot follow a reparented (or absorbed) base link.
        if self._is_heterogeneous or parent_entity._is_heterogeneous:
            gs.raise_exception("Attaching heterogeneous entities is not supported.")

        # Check if base link was fixed but no longer is
        base_link = self.links[0]
        parent_link = parent_entity.get_link(parent_link_name)
        if base_link.is_fixed and not parent_link.is_fixed:
            if not self._batch_fixed_verts:
                gs.raise_exception(
                    "Attaching fixed-based entity to parent link requires setting Morph option 'batch_fixed_verts=True'."
                )

        # The merged kinematic tree must keep contiguous DOFs (each mass block is processed as one interval), so every
        # DOF-carrying link numbered between the target tree's root and this entity must already belong to that tree.
        # Each violation cause gets its own actionable error.
        root_link = self._solver.links[parent_link.root_idx]
        for link in self._solver.links[root_link.idx + 1 : self.link_start]:
            if link.n_dofs == 0 or link.root_idx == root_link.idx:
                continue
            foreign_root_link = self._solver.links[link.root_idx]
            if foreign_root_link.entity is root_link.entity:
                is_foreign_tree_merged = any(
                    other_link.root_idx == link.root_idx and other_link.entity is not foreign_root_link.entity
                    for other_link in self._solver.links[link.root_idx :]
                )
                if is_foreign_tree_merged:
                    gs.raise_exception(
                        "Attaching entities onto different kinematic trees of the same parent entity is not "
                        "supported. Load the parent's trees as separate entities."
                    )
                gs.raise_exception(
                    "Attaching an entity onto a kinematic tree that is not the last one declared in its file is not "
                    "supported. Declare the attached-onto tree last, or load the file's other trees as separate "
                    "entities."
                )
            gs.raise_exception(
                "Creating entities between attached entities is not supported. Instantiate attached entities "
                "consecutively."
            )

        # The base joints are removed rather than the world link, which would move its fixed geometries to the parent
        # link and alter the parent entity. The joints, dofs and qs of every later entity shift down accordingly.
        if not base_link.is_fixed:
            n_base_joints = base_link.n_joints
            n_base_dofs = base_link.n_dofs
            n_base_qs = base_link.n_qs

            base_link._n_joints = 0
            self._joints[0].clear()
            self._n_qs -= n_base_qs
            self._n_dofs -= n_base_dofs
            del self._solver._joints[self.joint_start : self.joint_start + n_base_joints]
            self._solver._n_qs -= n_base_qs
            self._solver._n_dofs -= n_base_dofs
            # Indexed within the solver, since a scene index counts the entities of every solver.
            for entity in self._solver.entities[(self._idx_local + 1) :]:
                entity._joint_start -= n_base_joints
                entity._dof_start -= n_base_dofs
                entity._q_start -= n_base_qs
            for joint in self._solver.joints[self.joint_start :]:
                joint._idx -= n_base_joints
                joint._dof_start -= n_base_dofs
                joint._q_start -= n_base_qs
            for link in self._solver.links[(self.link_start + 1) :]:
                link._joint_start -= n_base_joints

            # Joint-equality constraints (e.g. mimic joints) reference joints by global index, which must stay
            # aligned with the dense joint ordering. Shift those references in lockstep with the joint re-indexing
            # above. Link-based equalities (connect/weld) are unaffected since no link is removed here.
            removed_joints_end = self.joint_start + n_base_joints
            for equality in self._solver.equalities:
                if equality.type == gs.EQUALITY_TYPE.JOINT:
                    if equality._eq_obj1id >= removed_joints_end:
                        equality._eq_obj1id -= n_base_joints
                    if equality._eq_obj2id >= removed_joints_end:
                        equality._eq_obj2id -= n_base_joints

        # Overwrite parent link
        base_link._parent_idx = parent_link.idx

        # Re-root every link hanging from this entity's base link - scene-wide, because entities previously attached
        # into this one already share its root and must follow it (chained attaches may run in any order). The trees
        # hanging from the base link follow too, their parent moving from now on (see root_idx in rigid/data.py), while
        # the trees of the same file without parent keep their own root. A link is fixed when its own joints and every
        # joint above it are fixed, the base link's being gone, so the flag follows the parent link's down the tree,
        # which the link order walks parents first.
        links_hanging_idx = {base_link.idx}
        for link in self._solver.links:
            if link.root_idx == base_link.idx or link.parent_idx in links_hanging_idx:
                links_hanging_idx.add(link.idx)
                link._root_idx = parent_link.root_idx
                link._is_fixed = self._solver.links[link.parent_idx].is_fixed and all(
                    joint.type is gs.JOINT_TYPE.FIXED for joint in link.joints
                )

                # The attach moves this link into another kinematic tree, so its old tree's inverse weight no longer
                # applies. The sentinel makes the solver recompute it during its refresh.
                link.desc.invweight = np.full((2,), fill_value=-1.0, dtype=gs.np_float)

        # The anchor of an aligned free root is the center of mass and principal axes of the body the build described,
        # and the attached links now extend that body. Its frame and qpos stay where they are, so the anchor stops
        # standing for the body: the mass block keeps its off-diagonal terms and the midpoint pass turns the body about
        # its actual center of mass (see '_init_tree_fields' and 'func_is_midpoint_aligned').
        root_link.desc.is_aligned = False

        # Apply the explicit mounting transform. Forward kinematics interprets the base link's local pose relative to
        # its (new) parent link, so overwriting it here mounts the entity at (pos, quat) in the parent link frame.
        # Compose with the morph frame offset exactly as '_align_link' does for the morph pose at load time, so the
        # relative pose getters keep stripping the offset correctly.
        if is_mounting:
            base_link.desc.pos, base_link.desc.quat = gu.transform_pos_quat_by_trans_quat(
                base_link.desc.offset_pos, base_link.desc.offset_quat, mount_pos, mount_quat
            )

        self._desc.attachment = KinematicAttachmentDescription(
            entity_name=parent_entity.name, link_name=parent_link.name
        )
        self._is_attached = True

    # ------------------------------------------------------------------------------------
    # ---------------------------------- control & io ------------------------------------
    # ------------------------------------------------------------------------------------

    def get_joint(self, name=None, uid=None):
        """
        Get a RigidJoint object by name or uid.

        Parameters
        ----------
        name : str, optional
            The name of the joint. Defaults to None.
        uid : str, optional
            The uid of the joint. This can be a substring of the joint's uid. Defaults to None.

        Returns
        -------
        joint : RigidJoint
            The joint object.
        """

        if name is not None:
            for joint in self.joints:
                if joint.name == name:
                    return joint
            gs.raise_exception(
                f"Joint not found for name: {name}. Available joint names: {[joint.name for joint in self.joints]}."
            )

        elif uid is not None:
            for joint in self.joints:
                if uid in str(joint.uid):
                    return joint
            gs.raise_exception(f"Joint not found for uid: {uid}.")

        else:
            gs.raise_exception("Neither `name` nor `uid` is provided.")

    def get_link(self, name=None, uid=None):
        """
        Get a RigidLink object by name or uid.

        Parameters
        ----------
        name : str, optional
            The name of the link. Defaults to None.
        uid : str, optional
            The uid of the link. This can be a substring of the link's uid. Defaults to None.

        Returns
        -------
        link : RigidLink
            The link object.
        """

        if name is not None:
            for link in self._links:
                if link.name == name:
                    return link
            gs.raise_exception(
                f"Link not found for name: {name}. Available link names: {[link.name for link in self._links]}."
            )

        elif uid is not None:
            for link in self._links:
                if uid in str(link.uid):
                    return link
            gs.raise_exception(f"Link not found for uid: {uid}.")

        else:
            gs.raise_exception("Neither `name` nor `uid` is provided.")

    @gs.assert_built
    def get_pos(self, envs_idx=None, *, relative=True):
        """
        Returns position of the entity's base link.

        Parameters
        ----------
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        relative : bool, optional
            Whether to report the position of the authored link origin rather than of the internal link origin used by
            the solver. The internal link origin is the authored one moved by the morph 'offset_pos' / 'offset_quat'
            and, on a free root link with 'align=True', by the inertial alignment. Defaults to True.

        Returns
        -------
        pos : torch.Tensor, shape (3,) or (n_envs, 3)
            The position of the entity's base link.
        """
        return self._solver.get_links_pos(self.base_link_idx, envs_idx, relative=relative)[..., 0, :]

    @gs.assert_built
    def get_quat(self, envs_idx=None, *, relative=True):
        """
        Returns quaternion of the entity's base link.

        Parameters
        ----------
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        relative : bool, optional
            Whether to report the orientation of the authored link origin rather than of the internal link origin used
            by the solver. The internal link origin is the authored one moved by the morph 'offset_pos' / 'offset_quat'
            and, on a free root link with 'align=True', by the inertial alignment. Defaults to True.

        Returns
        -------
        quat : torch.Tensor, shape (4,) or (n_envs, 4)
            The quaternion of the entity's base link.
        """
        return self._solver.get_links_quat(self.base_link_idx, envs_idx, relative=relative)[..., 0, :]

    @gs.assert_built
    def get_vel(self, envs_idx=None, *, relative=True):
        """
        Returns linear velocity of the entity's base link.

        Parameters
        ----------
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        relative : bool, optional
            Whether to report the velocity of the authored link origin rather than of the internal link origin used by
            the solver. The internal link origin is the authored one moved by the world-frame vector 'd'. That
            displacement composes the morph 'offset_pos' / 'offset_quat' and, on a free root link with 'align=True', the
            inertial alignment. Both readings are expressed in world coordinates and differ by the transport 'omega x
            d'. Defaults to True.

        Returns
        -------
        vel : torch.Tensor, shape (3,) or (n_envs, 3)
            The linear velocity of the entity's base link.
        """
        return self._solver.get_links_vel(self.base_link_idx, envs_idx, relative=relative)[..., 0, :]

    @gs.assert_built
    def get_ang(self, envs_idx=None):
        """
        Returns angular velocity of the entity's base link.

        Parameters
        ----------
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        ang : torch.Tensor, shape (3,) or (n_envs, 3)
            The angular velocity of the entity's base link.
        """
        return self._solver.get_links_ang(self.base_link_idx, envs_idx)[..., 0, :]

    @gs.assert_built
    def get_links_pos(self, links_idx_local=None, envs_idx=None, *, relative=True):
        """
        Returns the position of a given reference point for all the entity's links.

        Parameters
        ----------
        links_idx_local : None | array_like
            The indices of the links. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        relative : bool, optional
            Whether to report the position of the authored link origin, which is where the morph 'pos' placed it, rather
            than of the internal link origin used by the solver. The internal link origin is the authored one moved by
            the morph 'offset_pos' / 'offset_quat' and, on a free root link with 'align=True', by the inertial
            alignment. Defaults to True.

        Returns
        -------
        pos : torch.Tensor, shape (n_links, 3) or (n_envs, n_links, 3)
            The position of all the entity's links.
        """
        links_idx = self._get_global_idx(links_idx_local, self.n_links, self._link_start, unsafe=True)
        return self._solver.get_links_pos(links_idx, envs_idx, relative=relative)

    @gs.assert_built
    def get_links_quat(self, links_idx_local=None, envs_idx=None, *, relative=True):
        """
        Returns quaternion of all the entity's links.

        Parameters
        ----------
        links_idx_local : None | array_like
            The indices of the links. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        relative : bool, optional
            Whether to report the orientation of the authored link origin, which is where the morph 'quat' / 'euler'
            placed it, rather than of the internal link origin used by the solver. The internal link origin is the
            authored one moved by the morph 'offset_pos' / 'offset_quat' and, on a free root link with 'align=True', by
            the inertial alignment. Defaults to True.

        Returns
        -------
        quat : torch.Tensor, shape (n_links, 4) or (n_envs, n_links, 4)
            The quaternion of all the entity's links.
        """
        links_idx = self._get_global_idx(links_idx_local, self.n_links, self._link_start, unsafe=True)
        return self._solver.get_links_quat(links_idx, envs_idx, relative=relative)

    @gs.assert_built
    def get_vAABB(self, envs_idx=None):
        """
        Get the axis-aligned bounding box (AABB) of the entity in world frame by aggregating all the visual
        geometries associated with this entity.

        Parameters
        ----------
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        aabb : torch.Tensor, shape (2, 3) or (n_envs, 2, 3)
            The AABB of the entity, where `[:, 0] = min_corner (x_min, y_min, z_min)` and
            `[:, 1] = max_corner (x_max, y_max, z_max)`.
        """
        if self.n_vgeoms == 0:
            gs.raise_exception("Entity has no visual geometries.")

        # For heterogeneous entities, compute AABB per-environment respecting active_envs_idx
        if self._is_heterogeneous:
            envs_idx = self._solver.sim.sanitize_envs_idx(envs_idx)
            n_envs = len(envs_idx)
            aabb_min = torch.full((n_envs, 3), float("inf"), dtype=gs.tc_float, device=gs.device)
            aabb_max = torch.full((n_envs, 3), float("-inf"), dtype=gs.tc_float, device=gs.device)
            for vgeom in self.vgeoms:
                vgeom_aabb = vgeom.get_vAABB(envs_idx)
                active_envs_mask = vgeom.active_envs_mask[envs_idx] if vgeom.active_envs_mask is not None else ()
                aabb_min[active_envs_mask] = torch.minimum(aabb_min[active_envs_mask], vgeom_aabb[active_envs_mask, 0])
                aabb_max[active_envs_mask] = torch.maximum(aabb_max[active_envs_mask], vgeom_aabb[active_envs_mask, 1])
            return torch.stack((aabb_min, aabb_max), dim=-2)

        aabbs = torch.stack([vgeom.get_vAABB(envs_idx) for vgeom in self._vgeoms], dim=-3)
        return torch.stack((aabbs[..., 0, :].min(dim=-2).values, aabbs[..., 1, :].max(dim=-2).values), dim=-2)

    @gs.assert_built
    def get_links_vel(self, links_idx_local=None, envs_idx=None, *, relative=True):
        """
        Returns linear velocity of all the entity's links expressed at a given reference position in world coordinates.

        Parameters
        ----------
        links_idx_local : None | array_like
            The indices of the links. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        relative : bool, optional
            Whether to report the velocity of the authored link origin rather than of the internal link origin used by
            the solver. The internal link origin is the authored one moved by the world-frame vector 'd'. That
            displacement composes the morph 'offset_pos' / 'offset_quat' and, on a free root link with 'align=True', the
            inertial alignment. Both readings are expressed in world coordinates and differ by the transport 'omega x
            d'. Defaults to True.

        Returns
        -------
        vel : torch.Tensor, shape (n_links, 3) or (n_envs, n_links, 3)
            The linear velocity of all the entity's links.
        """
        links_idx = self._get_global_idx(links_idx_local, self.n_links, self._link_start, unsafe=True)
        return self._solver.get_links_vel(links_idx, envs_idx, relative=relative)

    @gs.assert_built
    def get_links_ang(self, links_idx_local=None, envs_idx=None):
        """
        Returns angular velocity of all the entity's links in world coordinates.

        Parameters
        ----------
        links_idx_local : None | array_like
            The indices of the links. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        ang : torch.Tensor, shape (n_links, 3) or (n_envs, n_links, 3)
            The angular velocity of all the entity's links.
        """
        links_idx = self._get_global_idx(links_idx_local, self.n_links, self._link_start, unsafe=True)
        return self._solver.get_links_ang(links_idx, envs_idx)

    @gs.assert_built
    @mutates
    def set_pos(self, pos, envs_idx=None, *, zero_velocity=False, relative=True):
        """
        Set position of the entity's base link.

        Parameters
        ----------
        pos : array_like
            The position to set.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        zero_velocity : bool, optional
            Whether to zero the velocity of all the entity's dofs. Defaults to False.
        relative : bool, optional
            Whether 'pos' places the authored link origin rather than directly the internal link origin used by the
            solver. The internal link origin is the authored one moved by the morph 'offset_pos' / 'offset_quat' and, on
            a free root link with 'align=True', by the inertial alignment. Defaults to True.
        """
        # Throw exception in entity no longer has a "true" base link becaused it has attached
        if self._is_attached:
            gs.raise_exception("Impossible to set position of an entity that has been attached.")
        if zero_velocity:
            self.zero_all_dofs_velocity(envs_idx=envs_idx)
        self._solver.set_base_links_pos(pos, self.base_link_idx, envs_idx, relative=relative)

    @gs.assert_built
    @mutates
    def set_quat(self, quat, envs_idx=None, *, zero_velocity=False, relative=True):
        """
        Set quaternion of the entity's base link.

        Parameters
        ----------
        quat : array_like
            The quaternion to set.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        zero_velocity : bool, optional
            Whether to zero the velocity of all the entity's dofs. Defaults to False.
        relative : bool, optional
            Whether 'quat' orients the authored link origin rather than directly the internal link origin used by the
            solver. The internal link origin is the authored one moved by the morph 'offset_pos' / 'offset_quat' and, on
            a free root link with 'align=True', by the inertial alignment. Defaults to True.
        """
        if self._is_attached:
            gs.raise_exception("Impossible to set position of an entity that has been attached.")
        if zero_velocity:
            self.zero_all_dofs_velocity(envs_idx=envs_idx)
        self._solver.set_base_links_quat(quat, self.base_link_idx, envs_idx, relative=relative)

    @gs.assert_built
    @mutates
    def set_qpos(self, qpos, qs_idx_local=None, envs_idx=None, *, zero_velocity=False):
        """
        Set the entity's qpos.

        Parameters
        ----------
        qpos : array_like
            The qpos to set.
        qs_idx_local : None | array_like, optional
            The indices of the qpos to set. If None, all qpos will be set. Note that here this uses the local `q_idx`,
            not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        zero_velocity : bool, optional
            Whether to zero the velocity of all the entity's dofs. Defaults to False.
        """
        qs_idx = self._get_global_idx(qs_idx_local, self.n_qs, self._q_start, unsafe=True)
        if zero_velocity:
            self.zero_all_dofs_velocity(envs_idx=envs_idx)
        self._solver.set_qpos(qpos, qs_idx, envs_idx)

    @gs.assert_built
    def set_dofs_velocity(self, velocity=None, dofs_idx_local=None, envs_idx=None):
        """
        Set the entity's dofs' velocity.

        Parameters
        ----------
        velocity : array_like | None
            The velocity to set. Zero if not specified.
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to set. If None, all dofs will be set. Note that here this uses the local `q_idx`, not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        self._solver.set_dofs_velocity(velocity, dofs_idx, envs_idx)

    @gs.assert_built
    @mutates
    def set_dofs_position(self, position, dofs_idx_local=None, envs_idx=None, *, zero_velocity=False):
        """
        Set the entity's dofs' position.

        Parameters
        ----------
        position : array_like
            The position to set.
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to set. If None, all dofs will be set. Note that here this uses the local `q_idx`,
            not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        zero_velocity : bool, optional
            Whether to zero the velocity of all the entity's dofs. Defaults to False.
        """
        if zero_velocity:
            self.zero_all_dofs_velocity(envs_idx=envs_idx)
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        self._solver.set_dofs_position(position, dofs_idx, envs_idx)

    @gs.assert_built
    def get_qpos(self, qs_idx_local=None, envs_idx=None):
        """
        Get the entity's qpos.

        For a free joint, the qpos holds the world-frame pose of the (solver) link origin: it is the raw generalized
        coordinate and is never expressed in the user/offset frame, unlike the relative `get_pos`/`get_quat`.

        Parameters
        ----------
        qs_idx_local : None | array_like, optional
            The indices of the qpos to get. If None, all qpos will be returned. Note that here this uses the local `q_idx`, not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        qpos : torch.Tensor, shape (n_qs,) or (n_envs, n_qs)
            The entity's qpos.
        """
        qs_idx = self._get_global_idx(qs_idx_local, self.n_qs, self._q_start, unsafe=True)
        return self._solver.get_qpos(qs_idx, envs_idx)

    @gs.assert_built
    def get_dofs_velocity(self, dofs_idx_local=None, envs_idx=None):
        """
        Get the entity's dofs' velocity.

        Parameters
        ----------
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to get. If None, all dofs will be returned. Note that here this uses the local `q_idx`, not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        velocity : torch.Tensor, shape (n_dofs,) or (n_envs, n_dofs)
            The entity's dofs' velocity.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        return self._solver.get_dofs_velocity(dofs_idx, envs_idx)

    @gs.assert_built
    def get_dofs_position(self, dofs_idx_local=None, envs_idx=None):
        """
        Get the entity's dofs' position.

        Parameters
        ----------
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to get. If None, all dofs will be returned. Note that here this uses the local `q_idx`, not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        position : torch.Tensor, shape (n_dofs,) or (n_envs, n_dofs)
            The entity's dofs' position.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        return self._solver.get_dofs_position(dofs_idx, envs_idx)

    @gs.assert_built
    def get_dofs_limit(self, dofs_idx_local=None, envs_idx=None):
        """
        Get the positional limits (min and max) for the entity's dofs.

        Parameters
        ----------
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to get. If None, all dofs will be returned. Note that here this uses the local `q_idx`, not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        lower_limit : torch.Tensor, shape (n_dofs,) or (n_envs, n_dofs)
            The lower limit of the positional limits for the entity's dofs.
        upper_limit : torch.Tensor, shape (n_dofs,) or (n_envs, n_dofs)
            The upper limit of the positional limits for the entity's dofs.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        return self._solver.get_dofs_limit(dofs_idx, envs_idx)

    @gs.assert_built
    def get_dofs_vel_limit(self, dofs_idx_local=None, envs_idx=None):
        """
        Get the velocity limits (maximum absolute speed) for the entity's dofs.

        Parameters
        ----------
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to get. If None, all dofs will be returned. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        vel_limit : torch.Tensor, shape (n_dofs,) or (n_envs, n_dofs)
            Maximum absolute velocity for each dof, infinite where unset.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        return self._solver.get_dofs_vel_limit(dofs_idx, envs_idx)

    @gs.assert_built
    def zero_all_dofs_velocity(self, envs_idx=None):
        """
        Zero the velocity of all the entity's dofs.

        Parameters
        ----------
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        self.set_dofs_velocity(None, slice(0, self._n_dofs), envs_idx)

    # ------------------------------------------------------------------------------------
    # --------------------------------- naming methods -----------------------------------
    # ------------------------------------------------------------------------------------

    def _get_morph_identifier(self) -> str:
        if self._is_heterogeneous:
            return "heterogeneous"
        return self._morph._identifier()

    # ------------------------------------------------------------------------------------
    # ----------------------------------- properties -------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def is_attached(self):
        """
        Whether this rigid entity has already been attached to another one.
        """
        return self._is_attached

    @property
    def init_qpos(self):
        """The initial qpos of the entity."""
        if self.joints:
            return np.concatenate([joint.init_qpos for joint in self.joints])
        return np.array([])

    @property
    def n_qs(self) -> int:
        """The number of `q` (generalized coordinates) of the entity."""
        return self._n_qs

    @property
    def n_links(self):
        """The number of `RigidLink` in the entity."""
        return len(self._links)

    @property
    def morph(self):
        """The morph of the entity.

        Raises an exception for heterogeneous entities, which have multiple morph variants: use morphs for all
        variants, or main_morph for the first one.
        """
        if self._is_heterogeneous:
            gs.raise_exception(
                "Heterogeneous entities have multiple morph variants. Use `.morphs` for all variants, "
                "or `.main_morph` only when explicitly using the first variant."
            )
        return self._morph

    @property
    def main_morph(self):
        """The main morph of the entity (first morph for heterogeneous entities)."""
        return self._morph

    @property
    def morphs(self):
        """All morphs of the entity (main morph + heterogeneous variants if any)."""
        return gs.List((self._morph, *self._morph_heterogeneous))

    @property
    def desc(self) -> KinematicEntityDescription:
        """The description this entity was built from, holding the values its resolution decided.

        Every link and constraint was built from one of the descriptions here and keeps it, so a change made
        through either is visible here.
        """
        return self._desc

    def _repr_morph(self):
        if self._is_heterogeneous:
            return f"{len(self.morphs)} morph variants"
        return f"{self.main_morph}"

    @property
    def n_joints(self):
        """The number of `RigidJoint` in the entity."""
        return sum(map(len, self._joints))

    @property
    def n_dofs(self) -> int:
        """The number of degrees of freedom (DOFs) of the entity."""
        return self._n_dofs

    @property
    def n_vgeoms(self):
        """The number of vgeoms (visual geoms - `RigidVisGeom`) in the entity."""
        return sum(link.n_vgeoms for link in self._links)

    @property
    def n_vverts(self):
        """The number of vverts (visual vertices, from vgeoms) in the entity."""
        return sum([link.n_vverts for link in self._links])

    @property
    def n_vfaces(self):
        """The number of vfaces (visual faces, from vgeoms) in the entity."""
        return sum([link.n_vfaces for link in self._links])

    @property
    def base_link_idx(self):
        """The index of the entity's base link in the scene."""
        return self._link_start

    @property
    def link_start(self):
        """The index of the entity's first RigidLink in the scene."""
        return self._link_start

    @property
    def link_end(self):
        """The index of the entity's last RigidLink in the scene *plus one*."""
        return self._link_start + self.n_links

    @property
    def joint_start(self):
        """The index of the entity's first RigidJoint in the scene."""
        return self._joint_start

    @property
    def joint_end(self):
        """The index of the entity's last RigidJoint in the scene *plus one*."""
        return self._joint_start + self.n_joints

    @property
    def dof_start(self):
        """The index of the entity's first degree of freedom (DOF) in the scene."""
        return self._dof_start

    @property
    def dof_end(self):
        """The index of the entity's last degree of freedom (DOF) in the scene *plus one*."""
        return self._dof_start + self.n_dofs

    @property
    def vvert_start(self):
        """The index of the entity's first `vvert` (visual vertex) in the scene."""
        return self._vvert_start

    @property
    def vface_start(self):
        """The index of the entity's first `vface` (visual face) in the scene."""
        return self._vface_start

    @property
    def q_start(self):
        """The index of the entity's first `q` (generalized coordinates) in the scene."""
        return self._q_start

    @property
    def q_end(self):
        """The index of the entity's last `q` (generalized coordinates) in the scene *plus one*."""
        return self._q_start + self.n_qs

    @property
    def vgeoms(self) -> gs.List[RigidVisGeom]:
        """The list of visual geoms (`RigidVisGeom`) in the entity, as a copy."""
        return gs.List(self._vgeoms)

    @overload
    def set_vverts(self, vverts: "np.typing.ArrayLike", envs_idx: "IndexType | None" = None) -> None: ...

    @overload
    def set_vverts(
        self,
        vverts: None = None,
        envs_idx: "IndexType | None" = None,
        *,
        variant: "int | str | Sequence[int | str] | None" = None,
    ) -> None: ...

    @gs.assert_built
    def set_vverts(
        self,
        vverts: "np.typing.ArrayLike | None" = None,
        envs_idx: "IndexType | None" = None,
        *,
        variant: "int | str | Sequence[int | str] | None" = None,
    ) -> None:
        """Write the batched variant of the DynamicVertices of the visual geom of this entity and show it, or show one
        of its variants, giving both raising.

        The entity holds a single visual geom, whose 'set_vverts' this is (see ``RigidVisGeom.set_vverts``).
        """
        if len(self._vgeoms) != 1:
            gs.raise_exception(
                f"'entity.set_vverts' requires an entity with a single visual geom, got {len(self._vgeoms)}. Use "
                "'vgeom.set_vverts' of its visual geoms instead."
            )
        self._vgeoms[0].set_vverts(vverts, envs_idx, variant=variant)

    @gs.assert_built
    def get_vverts(self, envs_idx: "IndexType | None" = None) -> torch.Tensor:
        """Return a copy of the world position of the vertices of the visual geoms of this entity, as drawn.

        The vertices of the visual geoms follow one another in their order (see ``RigidVisGeom.get_vverts``).
        """
        tensor = self._solver.render_context.get_vverts(self._vgeoms, envs_idx)
        return tensor[0] if self._solver.n_envs == 0 else tensor

    @property
    def links(self) -> gs.List[RigidLink]:
        """The list of links (`RigidLink`) in the entity, as a copy."""
        return gs.List(self._links)

    @property
    def joints(self) -> list[RigidJoint]:
        """The list of joints (`RigidJoint`) in the entity."""
        return gs.List(chain.from_iterable(self._joints))

    @property
    def joints_by_links(self):
        """The list of joints (`RigidJoint`) in the entity grouped by parent links."""
        return self._joints

    @property
    def base_link(self) -> RigidLink:
        """The base link of the entity"""
        return self._links[0]

    @property
    def base_joint(self) -> RigidJoint:
        """The base joint of the entity"""
        return self._joints[0][0]

    # ------------------------------------------------------------------------------------
    # --------------------------------- Jacobian & IK ------------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_built
    def get_jacobian(self, link, local_point=None):
        """
        Get the spatial Jacobian for a point on a target link.

        Parameters
        ----------
        link : RigidLink
            The target link.
        local_point : torch.Tensor or None, shape (3,)
            Coordinates of the point in the link's *local* frame.
            If None, the link origin is used (back-compat).

        Returns
        -------
        jacobian : torch.Tensor
            The Jacobian matrix of shape (n_envs, 6, entity.n_dofs) or (6, entity.n_dofs) if n_envs == 0.
        """
        if self.n_dofs == 0:
            gs.raise_exception("Entity has zero dofs.")

        if local_point is not None:
            local_point = torch.as_tensor(local_point, dtype=gs.tc_float, device=gs.device)
            if local_point.shape != (3,):
                gs.raise_exception("Must be a vector of length 3")

        jacobian = self._solver.get_links_jacobian(link.idx, self._dof_start, self.n_dofs, local_point)
        if self._solver.n_envs == 0:
            jacobian = jacobian[0]

        return jacobian

    @gs.assert_built
    def inverse_kinematics(
        self,
        link,
        pos=None,
        quat=None,
        local_point=None,
        init_qpos=None,
        respect_joint_limit=True,
        max_samples=50,
        max_solver_iters=20,
        damping=0.01,
        pos_tol=5e-4,  # 0.5 mm
        rot_tol=5e-3,  # 0.28 degree
        pos_mask=[True, True, True],
        rot_mask=[True, True, True],
        max_step_size=0.5,
        seed=None,
        dofs_idx_local=None,
        return_error=False,
        envs_idx=None,
    ):
        """
        Compute inverse kinematics for a single target link.

        The target `pos`/`quat` are interpreted in the world frame (the morph pose offset is not applied), matching the
        world-frame link poses reported by `get_links_pos` and `get_links_quat` with `relative=False`.

        Parameters
        ----------
        link : RigidLink
            The link to be used as the end-effector.
        pos : None | array_like, shape (3,) or (n_selected_envs, 3), optional
            The target position, either shared by every selected environment or given per environment. If None,
            position error will not be considered. Defaults to None.
        quat : None | array_like, shape (4,) or (n_selected_envs, 4), optional
            The target orientation, either shared by every selected environment or given per environment. If None,
            orientation error will not be considered. Defaults to None.
        local_point : None | array_like, shape (3,), optional
            A point in the link's local frame to be positioned at `pos`. If None, the link origin is used. This is
            useful for positioning a tool center point (TCP) or fingertip that is offset from the link origin. Defaults
            to None (equivalent to [0, 0, 0]).
        init_qpos : None | array_like, shape (n_dofs,), optional
            Initial qpos used for solving IK. If None, the current qpos will be used. Defaults to None.
        respect_joint_limit : bool, optional
            Whether to respect joint limits. Defaults to True.
        max_samples : int, optional
            Number of resample attempts. Defaults to 50.
        max_solver_iters : int, optional
            Maximum number of solver iterations per sample. Defaults to 20.
        damping : float, optional
            Damping for damped least squares. A larger value takes shorter, more stable steps near singular
            configurations, but more iterations to converge. In single precision, values <1e-3 can stall convergence.
            Defaults to 0.01.
        pos_tol : float, optional
            Position tolerance for normalized position error (in meter). Defaults to 1e-4.
        rot_tol : float, optional
            Rotation tolerance for normalized rotation vector error (in radian). Defaults to 1e-4.
        pos_mask : list, shape (3,), optional
            Mask for position error. Defaults to [True, True, True]. E.g.: If you only care about position along x and
            y, you can set it to [True, True, False].
        rot_mask : list, shape (3,), optional
            Mask for rotation axis alignment. Defaults to [True, True, True]. E.g.: If you only want the link's Z-axis
            to be aligned with the Z-axis in the given quat, you can set it to [False, False, True].
        max_step_size : float, optional
            Maximum step size in q space for each IK solver step. Defaults to 0.5.
        seed : None | int, optional
            Seed of the joint-limit resampling that escapes unreachable local branches. Repeated calls with the same
            seed and inputs return the same solution; vary it to explore different branches. Defaults to None (a fixed
            internal seed).
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to set. If None, all dofs will be set. Note that here this uses the local `q_idx`,
            not the scene-level one. Defaults to None. This is used to specify which dofs the IK is applied to.
        return_error : bool, optional
            Whether to return the final errorqpos. Defaults to False.
        envs_idx: None | array_like, optional
            The indices of the environments to set. If None, all environments will be set. Defaults to None.

        Returns
        -------
        qpos : array_like, shape (n_dofs,) or (n_envs, n_dofs) or (len(envs_idx), n_dofs)
            Solver qpos (joint positions).
        (optional) error_pose : array_like, shape (6,) or (n_envs, 6) or (len(envs_idx), 6)
            Pose error for each target. The 6-vector is [err_pos_x, err_pos_y, err_pos_z, err_rot_x, err_rot_y,
            err_rot_z]. Only returned if `return_error` is True.
        """
        ret = self.inverse_kinematics_multilink(
            links=[link],
            poss=[pos] if pos is not None else [],
            quats=[quat] if quat is not None else [],
            local_points=[local_point] if local_point is not None else [],
            init_qpos=init_qpos,
            respect_joint_limit=respect_joint_limit,
            max_samples=max_samples,
            max_solver_iters=max_solver_iters,
            damping=damping,
            pos_tol=pos_tol,
            rot_tol=rot_tol,
            pos_mask=pos_mask,
            rot_mask=rot_mask,
            max_step_size=max_step_size,
            seed=seed,
            dofs_idx_local=dofs_idx_local,
            return_error=return_error,
            envs_idx=envs_idx,
        )

        if return_error:
            qpos, error_pose = ret
            return qpos, error_pose[..., 0, :]
        return ret

    @gs.assert_built
    def inverse_kinematics_multilink(
        self,
        links,
        poss=None,
        quats=None,
        local_points=None,
        init_qpos=None,
        respect_joint_limit=True,
        max_samples=50,
        max_solver_iters=20,
        damping=0.01,
        pos_tol=5e-4,  # 0.5 mm
        rot_tol=5e-3,  # 0.28 degree
        pos_mask=[True, True, True],
        rot_mask=[True, True, True],
        max_step_size=0.5,
        seed=None,
        dofs_idx_local=None,
        return_error=False,
        envs_idx=None,
    ):
        """
        Compute inverse kinematics for multiple target links.

        Parameters
        ----------
        links : list of RigidLink
            List of links to be used as the end-effectors.
        poss : list, optional
            List of target positions. If empty, position error will not be considered. Defaults to None.
        quats : list, optional
            List of target orientations. If empty, orientation error will not be considered. Defaults to None.
        local_points : list, optional
            List of local points (one per link) in each link's local frame to be positioned at the corresponding target
            position. If empty or None, link origins are used. Each element should be array_like of shape (3,) or None.
            This is useful for positioning tool center points (TCP) or fingertips that are offset from the link origin.
            Defaults to None.
        init_qpos : array_like, shape (n_dofs,), optional
            Initial qpos used for solving IK. If None, the current qpos will be used. Defaults to None.
        respect_joint_limit : bool, optional
            Whether to respect joint limits. Defaults to True.
        max_samples : int, optional
            Number of resample attempts. Defaults to 50.
        max_solver_iters : int, optional
            Maximum number of solver iterations per sample. Defaults to 20.
        damping : float, optional
            Damping for damped least squares. A larger value takes shorter, more stable steps near singular
            configurations, but more iterations to converge. In single precision, values <1e-3 can stall convergence.
            Defaults to 0.01.
        pos_tol : float, optional
            Position tolerance for normalized position error (in meter). Defaults to 1e-4.
        rot_tol : float, optional
            Rotation tolerance for normalized rotation vector error (in radian). Defaults to 1e-4.
        pos_mask : list, shape (3,), optional
            Mask for position error. Defaults to [True, True, True]. E.g.: If you only care about position along x and
            y, you can set it to [True, True, False].
        rot_mask : list, shape (3,), optional
            Mask for rotation axis alignment. Defaults to [True, True, True]. E.g.: If you only want the link's Z-axis
            to be aligned with the Z-axis in the given quat, you can set it to [False, False, True].
        max_step_size : float, optional
            Maximum step size in q space for each IK solver step. Defaults to 0.5.
        seed : None | int, optional
            Seed of the joint-limit resampling that escapes unreachable local branches. Repeated calls with the same
            seed and inputs return the same solution; vary it to explore different branches. Defaults to None (a fixed
            internal seed).
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to set. If None, all dofs will be set. Note that here this uses the local `q_idx`,
            not the scene-level one. Defaults to None. This is used to specify which dofs the IK is applied to.
        return_error : bool, optional
            Whether to return the final errorqpos. Defaults to False.
        envs_idx : None | array_like, optional
            The indices of the environments to set. If None, all environments will be set. Defaults to None.

        Returns
        -------
        qpos : array_like, shape (n_dofs,) or (n_envs, n_dofs) or (len(envs_idx), n_dofs)
            Solver qpos (joint positions).
        (optional) error_pose : array_like, shape (6,) or (n_envs, 6) or (len(envs_idx), 6)
            Pose error for each target. The 6-vector is [err_pos_x, err_pos_y, err_pos_z, err_rot_x, err_rot_y,
            err_rot_z]. Only returned if `return_error` is True.
        """
        envs_idx = self._solver.sim.sanitize_envs_idx(envs_idx)

        if self.n_dofs == 0:
            gs.raise_exception("Entity has zero dofs.")

        n_links = len(links)
        if n_links == 0:
            gs.raise_exception("Target link not provided.")

        poss = list(poss) if poss is not None else []
        if not poss:
            poss = [None for _ in range(n_links)]
            pos_mask = [False, False, False]
        elif len(poss) != n_links:
            gs.raise_exception("Accepting only `poss` with length equal to `links` or empty list.")

        quats = list(quats) if quats is not None else []
        if not quats:
            quats = [None for _ in range(n_links)]
            rot_mask = [False, False, False]
        elif len(quats) != n_links:
            gs.raise_exception("Accepting only `quats` with length equal to `links` or empty list.")

        # Process local_points - default to origin [0, 0, 0] for each link
        local_points = list(local_points) if local_points is not None else []
        if not local_points:
            local_points = [None for _ in range(n_links)]
        elif len(local_points) != n_links:
            gs.raise_exception("Accepting only `local_points` with length equal to `links` or empty list.")
        for i, lp in enumerate(local_points):
            if lp is None:
                lp = [0.0, 0.0, 0.0]
            local_points[i] = torch.as_tensor(lp, dtype=gs.tc_float, device=gs.device)
        local_points = torch.stack(local_points, dim=0)  # (n_links, 3)

        link_pos_mask, link_rot_mask = [], []
        for i, (pos, quat) in enumerate(zip(poss, quats)):
            if pos is None and quat is None:
                gs.raise_exception("At least one of `poss` or `quats` must be provided.")
            link_pos_mask.append(pos is not None)
            # The mask zeroes the residual by multiplication, which an uninitialized NaN would survive
            if pos is None:
                pos = (0.0, 0.0, 0.0)
            poss[i] = broadcast_tensor(pos, gs.tc_float, (len(envs_idx), 3), ("envs_idx", "")).contiguous()
            link_rot_mask.append(quat is not None)
            if quat is None:
                quat = gu.identity_quat()
            quats[i] = broadcast_tensor(quat, gs.tc_float, (len(envs_idx), 4), ("envs_idx", "")).contiguous()
        link_pos_mask = torch.tensor(link_pos_mask, dtype=gs.tc_int, device=gs.device)
        link_rot_mask = torch.tensor(link_rot_mask, dtype=gs.tc_int, device=gs.device)
        poss = torch.stack(poss, dim=0)
        quats = torch.stack(quats, dim=0)

        has_custom_init_qpos = init_qpos is not None
        init_qpos = broadcast_tensor(
            init_qpos, gs.tc_float, (len(envs_idx), self.n_qs), ("envs_idx", "qs_idx")
        ).contiguous()

        # pos and rot mask
        pos_mask = broadcast_tensor(pos_mask, gs.tc_bool, (3,)).contiguous()
        rot_mask = broadcast_tensor(rot_mask, gs.tc_bool, (3,)).contiguous()
        err_rot_mask = rot_mask
        if (num_axis := rot_mask.sum()) == 1:
            err_rot_mask = ~rot_mask if gs.tc_bool == torch.bool else 1 - rot_mask
        elif num_axis == 2:
            gs.raise_exception("You can only align 0, 1 axis or all 3 axes.")

        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs)
        n_dofs = len(dofs_idx)
        if n_dofs == 0:
            gs.raise_exception("Target dofs not provided.")

        links_idx = torch.tensor([link.idx for link in links], dtype=gs.tc_int, device=gs.device)

        qpos, err_pose = self._solver.inverse_kinematics(
            self._idx_local,
            self._q_start,
            self._link_start,
            self._joint_start,
            links_idx,
            dofs_idx,
            envs_idx,
            poss,
            quats,
            local_points,
            init_qpos,
            pos_mask,
            err_rot_mask,
            link_pos_mask,
            link_rot_mask,
            self.n_qs,
            self.n_dofs,
            has_custom_init_qpos,
            max_samples,
            max_solver_iters,
            damping,
            pos_tol,
            rot_tol,
            max_step_size,
            seed if seed is not None else 0,
            respect_joint_limit,
        )

        qpos = qpos[0] if self._solver.n_envs == 0 else qpos[envs_idx]
        if return_error:
            error_pose = err_pose[0] if self._solver.n_envs == 0 else err_pose[envs_idx]
            return qpos, error_pose
        return qpos


class RigidEntity(KinematicEntity):
    """
    Physics-enabled rigid entity (collision, constraints, dynamics).

    Inherits morphology, FK, IK, and DOF position get/set from KinematicEntity.
    Adds physics simulation methods: forces, velocities, contacts, etc.
    """

    if TYPE_CHECKING:
        material: gs.materials.Rigid
        _solver: "RigidSolver"

    _description_cls = RigidEntityDescription

    def __init__(self, scene: "Scene", solver: "RigidSolver", idx: int, desc: RigidEntityDescription):
        self._geom_start = solver.n_geoms
        self._vert_start = solver.n_verts
        self._face_start = solver.n_faces
        self._edge_start = solver.n_edges
        self._free_verts_state_start = solver.n_free_verts
        self._fixed_verts_state_start = solver.n_fixed_verts
        self._equality_start = solver.n_equalities
        self._free_verts_idx_local = torch.tensor([], dtype=gs.tc_int, device=gs.device)
        self._fixed_verts_idx_local = torch.tensor([], dtype=gs.tc_int, device=gs.device)
        self._visualize_contact: bool = desc.spec.visualize_contact

        self._batch_fixed_verts: bool = desc.spec.morphs[0].batch_fixed_verts

        super().__init__(scene, solver, idx, desc)

    def _add_heterogeneous_variant(self, link, v_link):
        # Add collision geometries
        coup_links = self.material.coup_links
        for g_desc in v_link.geoms:
            needs_coup = self.material.needs_coup and (coup_links is None or link.name in coup_links)
            link._add_geom(g_desc, needs_coup=needs_coup)

        # Add visual geoms and record vgeom range via parent
        super()._add_heterogeneous_variant(link, v_link)

        # Record geom range on the link (vgeom range already recorded by parent)
        link._record_variant_geom_range(len(v_link.geoms))

    def _reassign_heterogeneous_indices(self):
        """Reassign collision and visual geom indices for multi-link heterogeneous entities."""
        # Reassign collision geom indices sequentially
        running_idx = self._geom_start
        running_vert = self._vert_start
        running_face = self._face_start
        running_edge = self._edge_start
        running_free_vs = self._free_verts_state_start
        running_fixed_vs = self._fixed_verts_state_start

        for link in self._links:
            for geom in link.geoms:
                geom._idx = running_idx
                geom._vert_start = running_vert
                geom._face_start = running_face
                geom._edge_start = running_edge
                if link.is_fixed and not self._batch_fixed_verts:
                    geom._verts_state_start = running_fixed_vs
                    running_fixed_vs += geom.n_verts
                else:
                    geom._verts_state_start = running_free_vs
                    running_free_vs += geom.n_verts
                running_idx += 1
                running_vert += geom.n_verts
                running_face += geom.n_faces
                running_edge += geom.n_edges

        # Reassign visual geom indices and recompute variant ranges via parent
        super()._reassign_heterogeneous_indices()

        # Recompute collision geom variant ranges from counts and reassigned indices
        for link in self._links:
            if link._variant_geom_ranges is None:
                continue
            geom_counts = [end - start for start, end in link._variant_geom_ranges]
            geom_cursor = link.geoms[0].idx if link.geoms else 0
            link._variant_geom_ranges = []
            for count in geom_counts:
                link._variant_geom_ranges.append((geom_cursor, geom_cursor + count))
                geom_cursor += count

    def _load_model(self) -> None:
        self._equalities = gs.List()
        # The contype/conaffinity bitmasks of an MJCF or USD asset are authored for its own geoms alone: applied across
        # entities, they would spuriously disable collision against geoms whose masks the asset never accounted for
        # (e.g. the ground plane).
        self._is_local_collision_mask = isinstance(self._morph, (gs.morphs.MJCF, gs.morphs.USD))

        super()._load_model()

        # Gathered once every variant is added, since the collision geoms of the variants of a link follow its own
        self._geoms = gs.List([geom for link in self._links for geom in link.geoms])

        # Add equality constraints sequentially
        for e_desc in self._desc.equalities:
            self._add_equality(e_desc)

    @gs.assert_unbuilt
    def attach(
        self,
        parent_entity: "KinematicEntity",
        parent_link_name: str | None = None,
        pos: Vec3FType | None = None,
        quat: UnitVec4FType | None = None,
    ) -> None:
        """Attach this entity as ``KinematicEntity.attach`` does, then resolve the inertia of its links that start
        moving, from the density of their entity.

        The slots of its collision vertices follow the fixed flags the attach leaves. The parameters are those of
        ``KinematicEntity.attach``.
        """
        # The links the attach re-roots, scene-wide since entities attached beneath this one share its root, among
        # which those fixed so far.
        base_link = self.links[0]
        links_fixed = [link for link in self._solver.links if link.root_idx == base_link.idx and link.is_fixed]
        super().attach(parent_entity, parent_link_name, pos, quat)

        # Inertial resolution skips the geometry estimate for a world-carried link (see '_describe_link'), so a link
        # that starts moving recomputes it from its geoms at the density its entity simulates. Values the asset states
        # still win over the estimate.
        for link in links_fixed:
            if link.is_fixed:
                continue
            desc = link.desc
            # An entity attached beneath this one shares its root, so the density comes from the link's own entity
            # rather than from this one.
            rho = link.entity.material.rho
            if rho is None:
                if self._solver._enable_mujoco_compatibility:
                    rho = RHO_MUJOCO
                else:
                    rho = RHO_ROBOT if desc.is_robot else RHO_OBJECT
            # A geom description holds the fields a parse states it with, so one composition serves either.
            hint = compose_inertial_from_g_infos([vars(g_desc) for g_desc in (desc.geoms or desc.vgeoms)], rho)
            # A fixed link holds what the asset states and None elsewhere (see 'RigidLinkDescription'), so this
            # resolves it exactly as '_describe_link' resolves a moving link.
            desc.mass, desc.inertial_pos, desc.inertial_quat, desc.inertia = finalize_inertial(
                desc.mass, desc.inertial_pos, desc.inertial_quat, desc.inertia, *hint
            )

        # This entity's links and geoms move between the free and fixed pools, and the rigid entities created after it
        # shift behind them, the totals of the solver following
        n_free_verts = self._free_verts_state_start
        n_fixed_verts = self._fixed_verts_state_start
        for entity in self._solver.entities[self._idx_local :]:
            if isinstance(entity, RigidEntity):
                entity._free_verts_state_start = n_free_verts
                entity._fixed_verts_state_start = n_fixed_verts
                for link in entity.links:
                    is_fixed_pool = link.is_fixed and not entity._batch_fixed_verts
                    link._verts_state_start = n_fixed_verts if is_fixed_pool else n_free_verts
                    for geom in link.geoms:
                        if is_fixed_pool:
                            geom._verts_state_start = n_fixed_verts
                            n_fixed_verts += geom.n_verts
                        else:
                            geom._verts_state_start = n_free_verts
                            n_free_verts += geom.n_verts
        self._solver._n_free_verts = n_free_verts
        self._solver._n_fixed_verts = n_fixed_verts

    def _add_link(self, l_desc: RigidLinkDescription) -> tuple[RigidLink, gs.List[RigidJoint]]:
        """Create one link from a description the resolution completed, with the joints and geoms it carries."""
        parent_idx = l_desc.parent_idx
        if parent_idx >= 0:
            parent_idx += self._link_start
        root_idx = l_desc.root_idx
        if root_idx is not None and root_idx >= 0:
            root_idx += self._link_start
        link_idx = self.n_links + self._link_start
        joint_start = self.n_joints + self._joint_start
        geom_start = self._geom_start
        free_verts_start, fixed_verts_start = self._free_verts_state_start, self._fixed_verts_state_start
        for added_link in self.links:
            geom_start += added_link.n_geoms
            if added_link.is_fixed and not self._batch_fixed_verts:
                fixed_verts_start += added_link.n_verts
            else:
                free_verts_start += added_link.n_verts

        joints = self._create_joints(l_desc.joints, link_idx, joint_start)

        # Add child link
        link = RigidLink(
            entity=self,
            idx=link_idx,
            parent_idx=parent_idx,
            root_idx=root_idx,
            joint_start=joint_start,
            n_joints=len(l_desc.joints),
            geom_start=geom_start,
            vert_start=self.n_verts + self._vert_start,
            face_start=self.n_faces + self._face_start,
            edge_start=self.n_edges + self._edge_start,
            free_verts_state_start=free_verts_start,
            fixed_verts_state_start=fixed_verts_start,
            vgeom_start=self.n_vgeoms + self._vgeom_start,
            vvert_start=self.n_vverts + self._vvert_start,
            vface_start=self.n_vfaces + self._vface_start,
            visualize_contact=self.visualize_contact,
            desc=l_desc,
        )
        self._links.append(link)

        # Add visual geometries
        for g_desc in l_desc.vgeoms:
            link._add_vgeom(g_desc)
        coup_links = self.material.coup_links
        for g_desc in l_desc.geoms:
            needs_coup = self.material.needs_coup and (coup_links is None or link.name in coup_links)
            link._add_geom(g_desc, needs_coup=needs_coup)

        return link, joints

    @gs.assert_unbuilt
    def _build(self) -> None:
        super()._build()

        for equality in self._equalities:
            equality._build()

        verts_start = 0
        free_verts_idx_local, fixed_verts_idx_local = [], []
        for link in self.links:
            verts_idx = torch.arange(verts_start, verts_start + link.n_verts, dtype=gs.tc_int, device=gs.device)
            if link.is_fixed and not self._batch_fixed_verts:
                fixed_verts_idx_local.append(verts_idx)
            else:
                free_verts_idx_local.append(verts_idx)
            verts_start += link.n_verts
        if free_verts_idx_local:
            self._free_verts_idx_local = torch.cat(free_verts_idx_local)
        if fixed_verts_idx_local:
            self._fixed_verts_idx_local = torch.cat(fixed_verts_idx_local)

    def _destroy(self) -> None:
        for equality in self._equalities:
            equality._destroy()
        super()._destroy()

    def _add_equality(self, desc: RigidEqualityDescription):
        match desc.type:
            case gs.EQUALITY_TYPE.CONNECT | gs.EQUALITY_TYPE.WELD:
                objs_id = [self.get_link(obj_name).idx for obj_name in desc.objs_name]
            case gs.EQUALITY_TYPE.JOINT:
                objs_id = [self.get_joint(obj_name).idx if obj_name is not None else -1 for obj_name in desc.objs_name]
            case _:
                gs.raise_exception(
                    f"Equality type {desc.type} not supported. Only CONNECT, JOINT, and WELD are supported."
                )

        equality = RigidEquality(
            entity=self,
            idx=self.n_equalities + self._equality_start,
            eq_obj1id=objs_id[0],
            eq_obj2id=objs_id[1],
            desc=desc,
        )
        self._equalities.append(equality)
        return equality

    # ------------------------------------------------------------------------------------
    # --------------------------------- motion planing -----------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_built
    def plan_path(
        self,
        qpos_goal=None,
        qpos_start=None,
        num_waypoints=None,
        max_retry=4,
        safety_margin=0.0,
        ignore_collision=False,
        envs_idx=None,
        *,
        goal_link=None,
        goal_pos=None,
        goal_quat=None,
        ee_link_name=None,
        with_entity=None,
        attach_held_entities=True,
        seed=None,
    ):
        """Plan a collision-free, time-parametrized path to a joint-space or Cartesian goal.

        Planning leaves the scene state untouched by snapshotting obstacles and running on planner-owned scratch
        buffers. Entities currently held by the robot are carried along automatically when attach_held_entities is
        enabled, and returned trajectories are certified collision-free along their continuous sweep at safety_margin.

        Parameters
        ----------
        qpos_goal : None | array_like, optional
            Joint-space goal of shape [n_qs] or [B, n_qs]. Exactly one of qpos_goal or a Cartesian goal (goal_pos
            and/or goal_quat with goal_link) must be given. Defaults to None.
        qpos_start : None | array_like, optional
            Start configuration. If None, the current configuration is used. Defaults to None.
        num_waypoints : None | int, optional
            Output waypoint count. If None, waypoints are spaced at the scene dt (padded with a terminal hold to a
            shared batch length). Defaults to None.
        max_retry : int, optional
            Maximum extra planning attempts for unsolved environments. Already solved environments stop early, so
            raising this cap only spends time on environments that need it. Defaults to 4.
        safety_margin : float, optional
            Minimum clearance in meters maintained from every obstacle along the certified path. Larger margins absorb
            tracking error at the cost of narrowing feasible passages. Defaults to 0.0.
        ignore_collision : bool, optional
            Skip collision checking and return a retimed straight-line interpolation. Defaults to False.
        envs_idx : None | array_like, optional
            Environment indices to plan for. If None, all environments are planned. Defaults to None.
        goal_link : None | RigidLink, optional
            Target link of a Cartesian goal. Defaults to None.
        goal_pos : None | array_like, optional
            World-frame target position of goal_link, shape [3] or [B, 3]. Defaults to None.
        goal_quat : None | array_like, optional
            World-frame target orientation of goal_link, shape [4] or [B, 4]. Defaults to None.
        ee_link_name : None | str, optional
            Name of the link rigidly carrying with_entity during planning. Defaults to None.
        with_entity : None | RigidEntity, optional
            Non-articulated entity rigidly carried during planning, excluded from auto-grasp detection. Defaults to None.
        attach_held_entities : bool, optional
            Whether to detect and carry entities squeezed between robot links automatically. Defaults to True.
        seed : None | int, optional
            Deterministic seed for this plan call. If None, derived from the global seed and a call counter. Defaults
            to None.

        Returns
        -------
        path : PlannerPath
            Planned trajectory carrying qpos, dofs_vel, dofs_acc, per-environment spacing dt, and certification mask
            is_valid.
        """
        if (qpos_goal is None) == (goal_pos is None and goal_quat is None):
            gs.raise_exception("Exactly one of 'qpos_goal' or a Cartesian goal ('goal_pos'/'goal_quat') is required.")
        if (goal_pos is not None or goal_quat is not None) and goal_link is None:
            gs.raise_exception("'goal_link' is required for a Cartesian goal.")
        if (ee_link_name is None) != (with_entity is None):
            gs.raise_exception("'ee_link_name' and 'with_entity' must be specified together.")
        explicit_attachments = []
        if with_entity is not None:
            if len(with_entity.links) != 1:
                gs.raise_exception("Only non-articulated entities can be attached during planning.")
            explicit_attachments.append((with_entity, self.get_link(ee_link_name)))

        path = self._solver.planner.plan(
            self,
            qpos_goal=qpos_goal,
            qpos_start=qpos_start,
            num_waypoints=num_waypoints,
            max_retry=max_retry,
            safety_margin=safety_margin,
            ignore_collision=ignore_collision,
            envs_idx=envs_idx,
            goal_link=goal_link,
            goal_pos=goal_pos,
            goal_quat=goal_quat,
            explicit_attachments=explicit_attachments,
            attach_held_entities=attach_held_entities,
            seed=seed,
        )
        if self._solver.n_envs > 0:
            return dataclasses.replace(
                path,
                qpos=path.qpos.transpose(0, 1),
                dofs_vel=path.dofs_vel.transpose(0, 1),
                dofs_acc=path.dofs_acc.transpose(0, 1),
            )
        return path

    # ------------------------------------------------------------------------------------
    # -------------------------------- vertices / AABB -----------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_built
    def get_AABB(self, envs_idx=None, *, allow_fast_approx: bool = False):
        """
        Get the axis-aligned bounding box (AABB) of the entity in world frame by aggregating all the collision
        geometries associated with this entity.

        Parameters
        ----------
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        allow_fast_approx : bool
            Whether to approximate each collision geometry by its pre-computed AABB in geometry-local frame, which is
            faster but looser than the box of its vertices. The approximate box of a plane spans the whole plane rather
            than the size it is drawn at. Defaults to False.

        Returns
        -------
        aabb : torch.Tensor, shape (2, 3) or (n_envs, 2, 3)
            The AABB of the entity, where `[:, 0] = min_corner (x_min, y_min, z_min)` and
            `[:, 1] = max_corner (x_max, y_max, z_max)`.
        """
        if self.n_geoms == 0:
            gs.raise_exception("Entity has no collision geometries.")

        # Already computed internally by the solver. Let's access it directly for efficiency.
        if allow_fast_approx:
            return self._solver.get_AABB(entities_idx=[self._idx_local], envs_idx=envs_idx)[..., 0, :]

        # For heterogeneous entities, compute AABB per-environment respecting active_envs_idx.
        # FIXME: Remove this branch after implementing 'get_verts'.
        if self._is_heterogeneous and self._solver.n_envs > 0:
            envs_idx = self._solver.sim.sanitize_envs_idx(envs_idx)
            n_envs = len(envs_idx)
            aabb_min = torch.full((n_envs, 3), float("inf"), dtype=gs.tc_float, device=gs.device)
            aabb_max = torch.full((n_envs, 3), float("-inf"), dtype=gs.tc_float, device=gs.device)
            for geom in self.geoms:
                # See RigidLink.get_AABB
                geom_aabb = geom.get_AABB().expand((self._solver.n_envs, 2, 3))
                active_envs_mask = geom.active_envs_mask[envs_idx] if geom.active_envs_mask is not None else ()
                aabb_min[active_envs_mask] = torch.minimum(
                    aabb_min[active_envs_mask], geom_aabb[envs_idx[active_envs_mask], 0]
                )
                aabb_max[active_envs_mask] = torch.maximum(
                    aabb_max[active_envs_mask], geom_aabb[envs_idx[active_envs_mask], 1]
                )
            return torch.stack((aabb_min, aabb_max), dim=-2)

        # Compute the AABB on-the-fly based on the positions of all the vertices
        verts = self.get_verts()[envs_idx if envs_idx is not None else ()]
        return torch.stack((verts.min(dim=-2).values, verts.max(dim=-2).values), dim=-2)

    def get_aabb(self):
        raise DeprecationError("This method has been removed. Please use 'get_AABB()' instead.")

    @gs.assert_built
    def get_links_pos(
        self,
        links_idx_local=None,
        envs_idx=None,
        *,
        ref: link_ref_frame = link_ref_frame.link_origin,
        relative=True,
    ):
        """
        Returns the position of a given reference point for all the entity's links.

        Parameters
        ----------
        links_idx_local : None | array_like
            The indices of the links. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        ref: gs.link_ref_frame, optional
            The reference point used to express the position of each link: its origin ('link_origin'), its center of
            mass ('link_COM'), or the center of mass of the sub-entity it belongs to ('root_COM'). A single
            'RigidEntity' may comprise several physical sub-entities, each a kinematic sub-tree with at most one free
            joint at its root. Defaults to 'link_origin'.
        relative : bool, optional
            Whether to report the position of the authored link origin rather than of the internal link origin used by
            the solver. The internal link origin is the authored one moved by the morph 'offset_pos' / 'offset_quat'
            and, on a free root link with 'align=True', by the inertial alignment. Only
            'ref=gs.link_ref_frame.link_origin' is affected, since the offset is defined on the link origin. Defaults to
            True.

        Returns
        -------
        pos : torch.Tensor, shape (n_links, 3) or (n_envs, n_links, 3)
            The position of all the entity's links.
        """
        links_idx = self._get_global_idx(links_idx_local, self.n_links, self._link_start, unsafe=True)
        return self._solver.get_links_pos(links_idx, envs_idx, ref=ref, relative=relative)

    @gs.assert_built
    def get_links_vel(
        self, links_idx_local=None, envs_idx=None, *, ref: link_ref_frame = link_ref_frame.link_origin, relative=True
    ):
        """
        Returns linear velocity of all the entity's links expressed at a given reference position in world coordinates.

        Parameters
        ----------
        links_idx_local : None | array_like
            The indices of the links. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        ref: gs.link_ref_frame, optional
            The reference point used to express the velocity of each link: its origin ('link_origin') or its center of
            mass ('link_COM'). Defaults to 'link_origin'.
        relative : bool, optional
            Whether to report the velocity of the authored link origin rather than of the internal link origin used by
            the solver. The internal link origin is the authored one moved by the world-frame vector 'd'. That
            displacement composes the morph 'offset_pos' / 'offset_quat' and, on a free root link with 'align=True', the
            inertial alignment. Both readings are expressed in world coordinates and differ by the transport 'omega x
            d'. Only 'ref=gs.link_ref_frame.link_origin' is affected. Defaults to True.

        Returns
        -------
        vel : torch.Tensor, shape (n_links, 3) or (n_envs, n_links, 3)
            The linear velocity of all the entity's links.
        """
        links_idx = self._get_global_idx(links_idx_local, self.n_links, self._link_start, unsafe=True)
        return self._solver.get_links_vel(links_idx, envs_idx, ref=ref, relative=relative)

    @gs.assert_built
    def get_links_acc(self, links_idx_local=None, envs_idx=None, *, relative=True):
        """
        Returns classical linear acceleration of all the entity's links expressed at their origin in world coordinates.

        The acceleration is the one of the last substep, at its start: it lags one substep behind the pose and velocity
        the other getters report, since the acceleration at the end of a step depends on forces not known yet.

        Parameters
        ----------
        links_idx_local : None | array_like
            The indices of the links. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        relative : bool, optional
            Whether to report the acceleration of the authored link origin rather than of the internal link origin used
            by the solver. The internal link origin is the authored one moved by the world-frame vector 'd'. That
            displacement composes the morph 'offset_pos' / 'offset_quat' and, on a free root link with 'align=True', the
            inertial alignment. Both readings are expressed in world coordinates and differ by the transport 'alpha x d
            + omega x (omega x d)'. Defaults to True.

        Returns
        -------
        acc : torch.Tensor | None, shape (n_links, 3) or (n_envs, n_links, 3)
            The classical linear acceleration of all the entity's links.
            None after a change of the state or of the model, until the next step computes it anew.
        """
        links_idx = self._get_global_idx(links_idx_local, self.n_links, self._link_start, unsafe=True)
        return self._solver.get_links_acc(links_idx, envs_idx, relative=relative)

    @gs.assert_built
    def get_links_acc_ang(self, links_idx_local=None, envs_idx=None):
        links_idx = self._get_global_idx(links_idx_local, self.n_links, self._link_start, unsafe=True)
        return self._solver.get_links_acc_ang(links_idx, envs_idx)

    @gs.assert_built
    def apply_links_external_wrench(
        self,
        force=None,
        torque=None,
        links_idx_local=None,
        envs_idx=None,
        *,
        pos=None,
        ref: link_ref_frame = link_ref_frame.link_origin,
        local: bool = False,
    ):
        """
        Apply an external wrench over one simulation step on a set of the entity's links.

        If a link or environment appears more than once, its forces and torques add up. Each force contributes the
        moment about the center of mass from its own application point.

        Parameters
        ----------
        force : None | array_like, optional
            The linear force to apply. None for a pure torque. Defaults to None.
        torque : None | array_like, optional
            The torque to apply, on top of the moment induced by the linear force. Defaults to None.
        links_idx_local : None | array_like, optional
            The indices of the links. None to specify all the entity's links. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        pos : None | array_like, optional
            Where the linear force is applied, which sets the moment arm of the induced torque. With `local=True`, an
            offset from the origin of the `ref` frame, so the point follows each link as it moves; otherwise a world
            position. None applies the force at the origin of the `ref` frame. Defaults to None.
        ref: gs.link_ref_frame, optional
            The reference frame: the origin of each link ('link_origin'), or its center of mass ('link_COM'). It fixes
            where the linear force acts when `pos` is None, and the axes of the input coordinates when `local=True`.
            Defaults to 'link_origin'.
        local: bool, optional
            Whether `force`, `torque` and `pos` are expressed in the coordinates of the `ref` frame rather than the
            world frame, a convenience to set a world wrench from local coordinates. The wrench is converted to world
            when the call is made and held constant in world over the substeps of the step, so it does not turn with the
            link during the step. Defaults to False.
        """
        links_idx = self._get_global_idx(links_idx_local, self.n_links, self._link_start, unsafe=True)
        self._solver.apply_links_external_wrench(force, torque, links_idx, envs_idx, pos=pos, ref=ref, local=local)

    # ------------------------------------------------------------------------------------
    # ----------------------------- links mass properties --------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_built
    def get_links_mass(self, links_idx_local=None, envs_idx=None):
        """
        Get the mass of each link, in kg.

        Parameters
        ----------
        links_idx_local : None | array_like, optional
            The indices of the links on this entity. If None, all links are considered. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments are returned. Defaults to None.

        Returns
        -------
        mass : torch.Tensor, shape (n_links,) or (n_envs, n_links)
            The mass of each link, per environment for a scene whose link info is batched.
        """
        links_idx = self._get_global_idx(links_idx_local, self.n_links, self._link_start, unsafe=True)
        return self._solver.get_links_mass(links_idx, envs_idx)

    @gs.assert_built
    def get_links_COM(self, links_idx_local=None, envs_idx=None):
        """
        Get the center of mass (COM) of each link, as an offset in its local frame.

        That local frame is the one specified by the morph, except for a floating-base link loaded with `align=True`:
        Genesis then moves its origin onto the center of mass and rotates its axes onto the principal axes of inertia,
        so the offset returned for such a link is zero.

        Parameters
        ----------
        links_idx_local : None | array_like, optional
            The indices of the links on this entity. If None, all links are considered. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments are returned. Defaults to None.

        Returns
        -------
        com : torch.Tensor, shape (n_links, 3) or (n_envs, n_links, 3)
            The center of mass of each link, per environment for a scene whose link info is batched.
        """
        links_idx = self._get_global_idx(links_idx_local, self.n_links, self._link_start, unsafe=True)
        return self._solver.get_links_COM(links_idx, envs_idx)

    @gs.assert_built
    def get_links_inertia(self, links_idx_local=None, envs_idx=None):
        """
        Get the inertia matrix of each link, expressed in its inertial frame.

        Parameters
        ----------
        links_idx_local : None | array_like, optional
            The indices of the links on this entity. If None, all links are considered. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments are returned. Defaults to None.

        Returns
        -------
        inertia : torch.Tensor, shape (n_links, 3, 3) or (n_envs, n_links, 3, 3)
            The inertia matrix of each link, per environment for a scene whose link info is batched.
        """
        links_idx = self._get_global_idx(links_idx_local, self.n_links, self._link_start, unsafe=True)
        return self._solver.get_links_inertia(links_idx, envs_idx)

    @gs.assert_built
    def get_links_invweight(self, links_idx_local=None, envs_idx=None):
        """
        Get the constraint inverse weights of each link: one for forces, one for torques.

        The constraint solver models contacts, joint limits and equalities softly, and the regularization it adds to a
        row is proportional to the inverse weights of the links that row couples. That normalizes the row by the
        acceleration a unit impulse produces on them, so these weights change the solution the solve converges to. In
        practice, they are tuned to make the solver parameters independent of how heavy the bodies are. These
        regularization parameters are computed from the mass, the center of mass and the inertia of a link, and from the
        armature of the degrees of freedom between it and the root of its tree, and are recomputed whenever one of these
        quantities changes.

        Parameters
        ----------
        links_idx_local : None | array_like, optional
            The indices of the links on this entity. If None, all links are considered. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments are returned. Defaults to None.

        Returns
        -------
        invweight : torch.Tensor, shape (n_links, 2) or (n_envs, n_links, 2)
            The translational and rotational inverse weight of each link, per environment for a scene whose link info
            is batched.
        """
        links_idx = self._get_global_idx(links_idx_local, self.n_links, self._link_start, unsafe=True)
        return self._solver.get_links_invweight(links_idx, envs_idx)

    # ------------------------------------------------------------------------------------
    # ----------------------------- base pos/quat get/set --------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_built
    def set_pos(self, pos, envs_idx=None, *, zero_velocity=True, relative=True):
        """
        Set position of the entity's base link.

        Parameters
        ----------
        pos : array_like
            The position to set.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        zero_velocity : bool, optional
            Whether to zero the velocity of all the entity's dofs. Defaults to True. This is a safety measure after a
            sudden change in entity pose.
        relative : bool, optional
            Whether 'pos' places the authored link origin rather than directly the internal link origin used by the
            solver. The internal link origin is the authored one moved by the morph 'offset_pos' / 'offset_quat' and, on
            a free root link with 'align=True', by the inertial alignment. Defaults to True.
        """
        from genesis.engine.couplers import IPCCoupler

        if (
            isinstance(self._solver.sim.coupler, IPCCoupler)
            and self.material.coup_type is not None
            and self.base_link.is_fixed
        ):
            gs.raise_exception(
                "This method is only supported by `RigidMaterial.coup_type=None` for fixed-based rigid entities."
            )
        super().set_pos(pos, envs_idx, zero_velocity=zero_velocity, relative=relative)

    @gs.assert_built
    def set_quat(self, quat, envs_idx=None, *, zero_velocity=True, relative=True):
        """
        Set quaternion of the entity's base link.

        Parameters
        ----------
        quat : array_like
            The quaternion to set.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        zero_velocity : bool, optional
            Whether to zero the velocity of all the entity's dofs. Defaults to True. This is a safety measure after a
            sudden change in entity pose.
        relative : bool, optional
            Whether 'quat' orients the authored link origin rather than directly the internal link origin used by the
            solver. The internal link origin is the authored one moved by the morph 'offset_pos' / 'offset_quat' and, on
            a free root link with 'align=True', by the inertial alignment. Defaults to True.
        """
        from genesis.engine.couplers import IPCCoupler

        if (
            isinstance(self._solver.sim.coupler, IPCCoupler)
            and self.material.coup_type is not None
            and self.base_link.is_fixed
        ):
            gs.raise_exception(
                "This method is only supported by `RigidMaterial.coup_type=None` for fixed-based rigid entities."
            )
        super().set_quat(quat, envs_idx, zero_velocity=zero_velocity, relative=relative)

    @gs.assert_built
    def get_verts(self) -> torch.Tensor:
        """
        Get the all vertices of the entity based on collision geometries.

        Returns
        -------
        verts : torch.Tensor, shape (n_envs, n_verts, 3)
            The vertices of the entity.
        """
        if self._is_heterogeneous:
            gs.raise_exception("This method is not supported by heterogeneous entities.")

        self._solver.update_verts_for_geoms(slice(self.geom_start, self.geom_end))

        n_fixed_verts, n_free_verts = len(self._fixed_verts_idx_local), len(self._free_verts_idx_local)
        verts_pos = torch.empty(
            (self._solver.n_envs_, n_fixed_verts + n_free_verts, 3), dtype=gs.tc_float, device=gs.device
        )

        if n_fixed_verts > 0:
            verts_idx = slice(self._fixed_verts_state_start, self._fixed_verts_state_start + n_fixed_verts)
            fixed_verts_pos = qd_to_torch(self._solver.dyn_state.fixed_verts.pos, verts_idx)
            verts_pos[:, self._fixed_verts_idx_local] = fixed_verts_pos
        if n_free_verts > 0:
            verts_idx = slice(self._free_verts_state_start, self._free_verts_state_start + n_free_verts)
            free_verts_pos = qd_to_torch(self._solver.dyn_state.free_verts.pos, None, verts_idx, transpose=True)
            verts_pos[:, self._free_verts_idx_local] = free_verts_pos

        if self._solver.n_envs == 0:
            verts_pos = verts_pos[0]
        return verts_pos

    # ------------------------------------------------------------------------------------
    # --------------------------------- qpos get/set -------------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_built
    def set_qpos(self, qpos, qs_idx_local=None, envs_idx=None, *, zero_velocity=True):
        """
        Set the entity's qpos.

        Parameters
        ----------
        qpos : array_like
            The qpos to set.
        qs_idx_local : None | array_like, optional
            The indices of the qpos to set. If None, all qpos will be set. Note that here this uses the local `q_idx`,
            not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        zero_velocity : bool, optional
            Whether to zero the velocity of all the entity's dofs. Defaults to True. This is a safety measure after a
            sudden change in entity pose.
        """
        from genesis.engine.couplers import IPCCoupler

        if isinstance(self._solver.sim.coupler, IPCCoupler) and self.material.coup_type == "external_articulation":
            gs.raise_exception("This method is not supported by `RigidMaterial.coup_type='external_articulation'`.")
        super().set_qpos(qpos, qs_idx_local, envs_idx, zero_velocity=zero_velocity)

    @gs.assert_built
    def set_dofs_kp(self, kp, dofs_idx_local=None, envs_idx=None):
        """
        Set the entity's dofs' positional gains for the PD controller.

        Parameters
        ----------
        kp : array_like
            The positional gains to set.
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to set. If None, all dofs will be set. Note that here this uses the local `q_idx`, not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        self._solver.set_dofs_kp(kp, dofs_idx, envs_idx)

    @gs.assert_built
    def set_dofs_kv(self, kv, dofs_idx_local=None, envs_idx=None):
        """
        Set the entity's dofs' velocity gains for the PD controller.

        Parameters
        ----------
        kv : array_like
            The velocity gains to set.
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to set. If None, all dofs will be set. Note that here this uses the local `q_idx`, not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        self._solver.set_dofs_kv(kv, dofs_idx, envs_idx)

    @gs.assert_built
    def set_dofs_act_gain(self, act_gain, dofs_idx_local=None, envs_idx=None):
        """
        Set the actuator gain for the entity's dofs. Invalidates PD-reducibility.

        Parameters
        ----------
        act_gain : array_like
            The actuator gain values.
        dofs_idx_local : None | array_like, optional
            The indices of the dofs. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. Defaults to None.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        self._solver.set_dofs_act_gain(act_gain, dofs_idx, envs_idx)

    @gs.assert_built
    def set_dofs_act_bias(self, bias0, bias1, bias2, dofs_idx_local=None, envs_idx=None):
        """
        Set the actuator bias for the entity's dofs.

        Parameters
        ----------
        bias0 : array_like
            Constant bias term.
        bias1 : array_like
            Position coefficient.
        bias2 : array_like
            Velocity coefficient.
        dofs_idx_local : None | array_like, optional
            The indices of the dofs. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. Defaults to None.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        self._solver.set_dofs_act_bias(bias0, bias1, bias2, dofs_idx, envs_idx)

    @gs.assert_built
    def set_dofs_force_range(self, lower, upper, dofs_idx_local=None, envs_idx=None):
        """
        Set the entity's dofs' force range.

        A dof whose drive reaches a bound applies that force, whatever its gains. With a high velocity gain and a small
        inertia, the drive may then oscillate from one bound to the other instead of settling. Raising the armature of
        the dof (see `set_dofs_armature`), which makes it respond slower, or decreasing the timestep prevents it. The
        default armature of the joints of a robot file is usually enough, but MuJoCo compatibility leaves it out.

        Parameters
        ----------
        lower : array_like
            The lower bounds of the force range.
        upper : array_like
            The upper bounds of the force range.
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to set. If None, all dofs will be set. Note that here this uses the local `q_idx`, not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        self._solver.set_dofs_force_range(lower, upper, dofs_idx, envs_idx)

    @gs.assert_built
    def set_dofs_no_load_velocity(self, no_load_velocity, stall_force=None, dofs_idx_local=None, envs_idx=None):
        """
        Set the torque-speed curve for the entity's dofs.

        A real motor gets weaker the faster it spins, until it reaches its top speed. The available force falls linearly
        from the stall force at rest to zero at the no-load velocity. Above that velocity, the motor brakes the dof. The
        force range still applies.

        A light dof can oscillate around the no-load velocity. To prevent this, increase `substeps` in `SimOptions` or
        the armature of the dof (see `set_dofs_armature`).

        Parameters
        ----------
        no_load_velocity : array_like
            The no-load speed on the motor's datasheet, in rad/s (m/s for a prismatic dof). Must be positive. Infinity
            turns the curve off, which is the default.
        stall_force : None | array_like, optional
            The force available at rest, in N*m (N for a prismatic dof). Must be positive and finite. If None, the
            largest magnitude of the current force range is used, which must be finite. Defaults to None.
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to set. If None, all dofs will be set. Note that these are local indices, not
            scene-level indices. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Ignored unless
            `batch_dofs_info=True` in `RigidOptions`. Defaults to None.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        self._solver.set_dofs_no_load_velocity(no_load_velocity, stall_force, dofs_idx, envs_idx)

    @gs.assert_built
    def set_dofs_limit(self, lower, upper, dofs_idx_local=None, envs_idx=None):
        """
        Set the positional limits for the entity's dofs.

        Parameters
        ----------
        lower : array_like
            The lower positional limits.
        upper : array_like
            The upper positional limits.
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to set. If None, all dofs will be set. Note that these are local indices, not
            scene-level indices. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        self._solver.set_dofs_limit(lower, upper, dofs_idx, envs_idx)

    @gs.assert_built
    def set_dofs_vel_limit(self, vel_limit, dofs_idx_local=None, envs_idx=None):
        """
        Set the velocity limits (maximum absolute speed) for the entity's dofs.

        Parameters
        ----------
        vel_limit : array_like
            The maximum absolute velocity per dof.
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to set. If None, all dofs will be set. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        self._solver.set_dofs_vel_limit(vel_limit, dofs_idx, envs_idx)

    @gs.assert_built
    def set_dofs_stiffness(self, stiffness, dofs_idx_local=None, envs_idx=None):
        """
        Set the stiffness of the joint springs of the entity's dofs, pulling each joint toward its neutral position.

        The three dofs of a ball joint make one spring, which pulls its orientation back along the shortest rotation to
        the neutral one. It is meant for deflections well below half a turn. A physical spring keeps winding up past
        that point, whereas this one is at its strongest there and abruptly reverses, pulling from the opposite side.

        Free joints have no spring.

        Parameters
        ----------
        stiffness : float | array_like
            The stiffness of each dof, in N/m for a translation and N.m/rad for a rotation.
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to set. If None, all the dofs of the entity will be set. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments, which requires `RigidOptions.batch_dofs_info`. If None, all environments
            will be considered. Defaults to None.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        self._solver.set_dofs_stiffness(stiffness, dofs_idx, envs_idx)

    @gs.assert_built
    def set_dofs_invweight(self, invweight, dofs_idx_local=None, envs_idx=None):
        raise DeprecationError(
            "This method has been removed because dof invweights are supposed to be a by-product of link properties "
            "(mass, pose, and inertia matrix), joint placements, and dof armatures. Please consider using the "
            "considering setters instead."
        )

    @gs.assert_built
    def set_dofs_armature(self, armature, dofs_idx_local=None, envs_idx=None):
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        self._solver.set_dofs_armature(armature, dofs_idx, envs_idx)

    @gs.assert_built
    def set_dofs_damping(self, damping, dofs_idx_local=None, envs_idx=None):
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        self._solver.set_dofs_damping(damping, dofs_idx, envs_idx)

    @gs.assert_built
    def set_dofs_frictionloss(self, frictionloss, dofs_idx_local=None, envs_idx=None):
        """
        Set the entity's dofs' friction loss.
        Parameters
        ----------
        frictionloss : array_like
            The friction loss values to set.
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to set. If None, all dofs will be set. Note that here this uses the local `q_idx`, not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        self._solver.set_dofs_frictionloss(frictionloss, dofs_idx, envs_idx)

    # ------------------------------------------------------------------------------------
    # ----------------------------- DOF property setters ---------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_built
    def set_dofs_position(self, position, dofs_idx_local=None, envs_idx=None, *, zero_velocity=True):
        """
        Set the entity's dofs' position.

        Parameters
        ----------
        position : array_like
            The position to set.
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to set. If None, all dofs will be set. Note that here this uses the local `q_idx`,
            not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        zero_velocity : bool, optional
            Whether to zero the velocity of all the entity's dofs. Defaults to True. This is a safety measure after a
            sudden change in entity pose.
        """
        from genesis.engine.couplers import IPCCoupler

        if isinstance(self._solver.sim.coupler, IPCCoupler) and self.material.coup_type == "external_articulation":
            gs.raise_exception("This method is not supported by `RigidMaterial.coup_type='external_articulation'`.")
        super().set_dofs_position(position, dofs_idx_local, envs_idx, zero_velocity=zero_velocity)

    # ------------------------------------------------------------------------------------
    # ---------------------------------- PD control --------------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_built
    def control_dofs_force(self, force, dofs_idx_local=None, envs_idx=None):
        """
        Control the entity's dofs' motor force. This is used for force/torque control.

        Parameters
        ----------
        force : array_like
            The force to apply.
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to control. If None, all dofs will be controlled. Note that here this uses the local `q_idx`, not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        from genesis.engine.couplers import IPCCoupler

        if isinstance(self._solver.sim.coupler, IPCCoupler) and self.material.coup_type == "ipc_only":
            gs.raise_exception("This method is not supported for `coup_type='ipc_only'` entities.")

        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        self._solver.control_dofs_force(force, dofs_idx, envs_idx)

    @gs.assert_built
    def control_dofs_velocity(self, velocity, dofs_idx_local=None, envs_idx=None):
        """
        Set the PD controller's target velocity for the entity's dofs. This is used for velocity control.

        Parameters
        ----------
        velocity : array_like
            The target velocity to set.
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to control. If None, all dofs will be controlled. Note that here this uses the local `q_idx`, not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        from genesis.engine.couplers import IPCCoupler

        if isinstance(self._solver.sim.coupler, IPCCoupler) and self.material.coup_type == "ipc_only":
            gs.raise_exception("This method is not supported for `coup_type='ipc_only'` entities.")

        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        self._solver.control_dofs_velocity(velocity, dofs_idx, envs_idx)

    @gs.assert_built
    def control_dofs_position(self, position, dofs_idx_local=None, envs_idx=None):
        """
        Set the position controller's target position for the entity's dofs. The controller is a proportional term
        plus a velocity damping term (virtual friction).

        Parameters
        ----------
        position : array_like
            The target position to set.
        dofs_idx_local : array_like, optional
            The indices of the dofs to control. If None, all dofs will be controlled. Note that here this uses the local `q_idx`, not the scene-level one. Defaults to None.
        envs_idx : array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        from genesis.engine.couplers import IPCCoupler

        if isinstance(self._solver.sim.coupler, IPCCoupler) and self.material.coup_type == "ipc_only":
            gs.raise_exception("This method is not supported for `coup_type='ipc_only'` entities.")

        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        self._solver.control_dofs_position(position, dofs_idx, envs_idx)

    @gs.assert_built
    def control_dofs_position_velocity(self, position, velocity, dofs_idx_local=None, envs_idx=None):
        """
        Set a PD controller's target position and velocity for the entity's dofs. This is used for position control.

        Parameters
        ----------
        position : array_like
            The target position to set.
        velocity : array_like
            The target velocity
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to control. If None, all dofs will be controlled. Note that here this uses the local `q_idx`, not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        from genesis.engine.couplers import IPCCoupler

        if isinstance(self._solver.sim.coupler, IPCCoupler) and self.material.coup_type == "ipc_only":
            gs.raise_exception("This method is not supported for `coup_type='ipc_only'` entities.")

        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        self._solver.control_dofs_position_velocity(position, velocity, dofs_idx, envs_idx)

    @gs.assert_built
    def get_dofs_control_force(self, dofs_idx_local=None, envs_idx=None):
        """
        Get the control force the last step applied to the entity's dofs, clamped to their force range.

        A force is discontinuous at a step, so this getter reports it over the last step, like `get_dofs_force`. A target
        set since then shows in the force of the next step.

        Parameters
        ----------
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to get. If None, all dofs will be returned. Note that here this uses the local `q_idx`, not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        control_force : torch.Tensor | None, shape (n_dofs,) or (n_envs, n_dofs)
            The control force of the entity's dofs.
            None after a change of the state or of the model, until the next step computes it anew.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        return self._solver.get_dofs_control_force(dofs_idx, envs_idx)

    @gs.assert_built
    def get_dofs_actuator_force(self, dofs_idx_local=None, envs_idx=None):
        """
        Get the effort the last step transmitted to the entity's dofs at the actuator output, after gearbox losses.

        It is the control force of the step minus the armature-inertia load, plus the dissipative frictionloss and
        passive damping efforts, a torque for revolute dofs and a force for prismatic ones.

        Parameters
        ----------
        dofs_idx_local : None | array_like, optional
            The local indices of the dofs within the entity. If None, all the dofs of the entity are returned.
            Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        actuator_force : torch.Tensor | None, shape (n_dofs,) or (n_envs, n_dofs)
            The actuator force of the entity's dofs.
            None after a change of the state or of the model, until the next step computes it anew.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        return self._solver.get_dofs_actuator_force(dofs_idx, envs_idx)

    @gs.assert_built
    def get_dofs_force(self, dofs_idx_local=None, envs_idx=None):
        """
        Get the smooth force on the entity's dofs over the last step.

        It sums the control force the step applied and the passive forces of damping and stiffness, minus the bias
        forces of gravity, Coriolis and centrifugal effects. Constraint, contact and external forces are left out.

        Parameters
        ----------
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to get. If None, all dofs will be returned. Note that here this uses the local `q_idx`, not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        force : torch.Tensor | None, shape (n_dofs,) or (n_envs, n_dofs)
            The entity's dofs' force.
            None after a change of the state or of the model, until the next step computes it anew.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        return self._solver.get_dofs_force(dofs_idx, envs_idx)

    def get_dofs_acc(self, dofs_idx_local=None, envs_idx=None):
        """
        Get the entity's dofs' acceleration at the current time step, the one the last step integrated.

        Parameters
        ----------
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to get. If None, all dofs will be returned. Note that here this uses the local
            `q_idx`, not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        acc : torch.Tensor | None, shape (n_dofs,) or (n_envs, n_dofs)
            The entity's dofs' acceleration.
            None after a change of the state or of the model, until the next step computes it anew.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        return self._solver.get_dofs_acc(dofs_idx, envs_idx)

    # ------------------------------------------------------------------------------------
    # ----------------------------- DOF property getters ---------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_built
    def get_dofs_kp(self, dofs_idx_local=None, envs_idx=None):
        """
        Get the positional gain (kp) for the entity's dofs used by the PD controller.

        Parameters
        ----------
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to get. If None, all dofs will be returned. Note that here this uses the local `q_idx`, not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        kp : torch.Tensor, shape (n_dofs,) or (n_envs, n_dofs)
            The positional gain (kp) for the entity's dofs.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        return self._solver.get_dofs_kp(dofs_idx, envs_idx)

    @gs.assert_built
    def get_dofs_kv(self, dofs_idx_local=None, envs_idx=None):
        """
        Get the velocity gain (kv) for the entity's dofs used by the PD controller.

        Parameters
        ----------
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to get. If None, all dofs will be returned. Note that here this uses the local `q_idx`, not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        kv : torch.Tensor, shape (n_dofs,) or (n_envs, n_dofs)
            The velocity gain (kv) for the entity's dofs.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        return self._solver.get_dofs_kv(dofs_idx, envs_idx)

    @gs.assert_built
    def get_dofs_act_gain(self, dofs_idx_local=None, envs_idx=None):
        """
        Get the actuator gain for the entity's dofs.

        Returns
        -------
        act_gain : torch.Tensor, shape (n_dofs,) or (n_envs, n_dofs)
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        return self._solver.get_dofs_act_gain(dofs_idx, envs_idx)

    @gs.assert_built
    def get_dofs_act_bias(self, dofs_idx_local=None, envs_idx=None):
        """
        Get the actuator bias [constant, pos_coeff, vel_coeff] for the entity's dofs.

        Returns
        -------
        bias0, bias1, bias2 : tuple of torch.Tensor
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        return self._solver.get_dofs_act_bias(dofs_idx, envs_idx)

    @gs.assert_built
    def get_dofs_force_range(self, dofs_idx_local=None, envs_idx=None):
        """
        Get the force range (min and max limits) for the entity's dofs.

        Parameters
        ----------
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to get. If None, all dofs will be returned. Note that here this uses the local `q_idx`, not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        lower_limit : torch.Tensor, shape (n_dofs,) or (n_envs, n_dofs)
            The lower limit of the force range for the entity's dofs.
        upper_limit : torch.Tensor, shape (n_dofs,) or (n_envs, n_dofs)
            The upper limit of the force range for the entity's dofs.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        return self._solver.get_dofs_force_range(dofs_idx, envs_idx)

    @gs.assert_built
    def get_dofs_no_load_velocity(self, dofs_idx_local=None, envs_idx=None):
        """
        Get the torque-speed curve for the entity's dofs.

        Parameters
        ----------
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to get. If None, all dofs will be returned. Note that these are local indices,
            not scene-level indices. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        no_load_velocity : torch.Tensor, shape (n_dofs,) or (n_envs, n_dofs)
            The velocity at which the available force reaches zero, infinite where the curve is off.
        stall_force : torch.Tensor, shape (n_dofs,) or (n_envs, n_dofs)
            The force available at rest, infinite where the curve is off.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        return self._solver.get_dofs_no_load_velocity(dofs_idx, envs_idx)

    @gs.assert_built
    def get_dofs_stiffness(self, dofs_idx_local=None, envs_idx=None):
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        return self._solver.get_dofs_stiffness(dofs_idx, envs_idx)

    @gs.assert_built
    def get_dofs_invweight(self, dofs_idx_local=None, envs_idx=None):
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        return self._solver.get_dofs_invweight(dofs_idx, envs_idx)

    @gs.assert_built
    def get_dofs_armature(self, dofs_idx_local=None, envs_idx=None):
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        return self._solver.get_dofs_armature(dofs_idx, envs_idx)

    @gs.assert_built
    def get_dofs_damping(self, dofs_idx_local=None, envs_idx=None):
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        return self._solver.get_dofs_damping(dofs_idx, envs_idx)

    @gs.assert_built
    def get_dofs_frictionloss(self, dofs_idx_local=None, envs_idx=None):
        """
        Get the friction loss for the entity's dofs.

        Parameters
        ----------
        dofs_idx_local : None | array_like, optional
            The indices of the dofs to get. If None, all dofs will be returned. Note that here this uses the local `q_idx`, not the scene-level one. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        frictionloss : torch.Tensor, shape (n_dofs,) or (n_envs, n_dofs)
            The friction loss for the entity's dofs.
        """
        dofs_idx = self._get_global_idx(dofs_idx_local, self.n_dofs, self._dof_start, unsafe=True)
        return self._solver.get_dofs_frictionloss(dofs_idx, envs_idx)

    # ------------------------------------------------------------------------------------
    # -------------------------------- physics queries -----------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_built
    def get_mass_mat(self, envs_idx=None, decompose=False):
        """Return the joint-space mass matrix of the dofs of the entity at the current configuration, armature included.

        See 'RigidSolver.get_mass_mat'.

        Parameters
        ----------
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        decompose : bool, optional
            Whether to return the lower-triangular factor and the inverse of the diagonal of its LDL^T decomposition
            instead. Defaults to False.

        Returns
        -------
        mass_mat : torch.Tensor | tuple[torch.Tensor, torch.Tensor]
            The mass matrix, or the lower-triangular factor and the inverse of the diagonal of its decomposition.
        """
        dofs_idx = self._get_global_idx(None, self.n_dofs, self._dof_start, unsafe=True)
        return self._solver.get_mass_mat(dofs_idx, envs_idx, decompose)

    @gs.assert_built
    def get_kinetic_energy(self, envs_idx=None) -> torch.Tensor:
        """Get the total kinetic energy of the entity in Joules [J] (translational + rotational).

        Summed over the entity's links, each contributing ``0.5 * V^T * I * V`` for its spatial velocity ``V`` and
        spatial inertia ``I`` about the center of mass (COM) of its kinematic tree, plus the motor armature
        contribution ``0.5 * sum_d(armature_d * dq_d^2)`` of its DOFs.

        Parameters
        ----------
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        kinetic_energy : torch.Tensor, shape () or (n_envs,)
        """
        links_idx = self._get_global_idx(None, self.n_links, self._link_start, unsafe=True)
        dofs_idx = self._get_global_idx(None, self.n_dofs, self._dof_start, unsafe=True)
        return self._solver.get_kinetic_energy(links_idx, dofs_idx, envs_idx)

    @gs.assert_built
    def get_potential_energy(self, envs_idx=None) -> torch.Tensor:
        """Get the total potential energy of the entity in Joules [J] (gravitational + joint springs).

        Gravity contributes ``-sum_i(m_i * g^T * p_i)`` over the links of the entity free to move, where ``p_i`` is the
        center-of-mass position of link *i* and ``g`` is the gravity vector obtained from the solver. Its joint springs
        contribute ``0.5 * sum_d(stiffness_d * (q_d - q0_d)^2)``, the elastic energy stored by holding each DOF away
        from its neutral position. The deflection of the three DOFs of a ball joint is the rotation vector from its
        neutral orientation.

        Parameters
        ----------
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        potential_energy : torch.Tensor, shape () or (n_envs,)
        """
        links_idx = self._get_global_idx(None, self.n_links, self._link_start, unsafe=True)
        dofs_idx = self._get_global_idx(None, self.n_dofs, self._dof_start, unsafe=True)
        return self._solver.get_potential_energy(links_idx, dofs_idx, envs_idx)

    @gs.assert_built
    def get_total_energy(self, envs_idx=None) -> torch.Tensor:
        """Get the total mechanical energy of the entity in Joules [J] (kinetic + potential).

        Parameters
        ----------
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.

        Returns
        -------
        total_energy : torch.Tensor, shape () or (n_envs,)
        """
        return self.get_kinetic_energy(envs_idx=envs_idx) + self.get_potential_energy(envs_idx=envs_idx)

    @gs.assert_built
    def detect_collision(
        self, envs_idx=None, with_entity=None, exclude_self_contact: bool = False, is_padded: bool = False
    ) -> torch.Tensor:
        """Detect collisions involving this entity in the selected environments and return the colliding geom pairs.

        Runs collision detection on the selected environments at their current poses without stepping physics, leaving
        unselected environments and their solved contact forces intact. Environments already detected at their current
        pose are skipped.

        Parameters
        ----------
        envs_idx : None | array_like, optional
            The environments to detect and read, all of them if None. Defaults to None.
        with_entity : RigidEntity, optional
            The entity to check collision with, any entity if None. Pass ``self`` for self-collisions only.
            Defaults to None.
        exclude_self_contact : bool, optional
            Exclude self-collisions from the returned pairs. Defaults to False.
        is_padded : bool, optional
            Return tensors padded to a fixed capacity along the contact axis instead of trimmed to the live contact
            count, with -1 in invalid or non-matching slots. This avoids a device-to-host synchronization.
            Defaults to False.

        Returns
        -------
        collision_pairs : torch.Tensor
            Integer tensor of colliding ``(geom_a, geom_b)`` pairs with shape ``(n_contacts, 2)`` for non-parallelized
            scenes or ``(n_envs, n_contacts, 2)`` for parallelized scenes. Non-matching and unused slots hold -1 when
            parallelized or padded.
        """
        if with_entity is not None and self.idx == with_entity.idx and exclude_self_contact:
            gs.raise_exception("`with_entity` is self but `exclude_self_contact` is True.")
        if self._solver.collider._n_valid_geom_pairs == 0:
            return self._solver.detect_collision(envs_idx=envs_idx, is_padded=is_padded)
        contacts = self.get_contacts(
            with_entity=with_entity,
            exclude_self_contact=exclude_self_contact,
            is_padded=is_padded,
            envs_idx=envs_idx,
            force_update=True,
        )
        pairs = torch.stack((contacts["geom_a"], contacts["geom_b"]), dim=-1)
        if self._solver.n_envs > 0 or is_padded:
            return pairs.masked_fill_(~contacts["valid_mask"][..., None], -1)
        return pairs

    @gs.assert_built
    def get_contacts(
        self,
        with_entity=None,
        exclude_self_contact: bool = False,
        is_padded: bool = False,
        envs_idx=None,
        force_update: bool = False,
    ):
        """
        Returns contact information computed during the most recent `scene.step()` or collision detection.
        If `with_entity` is provided, only returns contact information involving the caller and the specified entity.
        Otherwise, returns all contact information involving the caller entity.
        When `with_entity` is `self`, it will return the self-collision only.

        The returned dict contains the following keys (a contact pair consists of two geoms: A and B):

        - 'geom_a'     : The global geom index of geom A in the contact pair.
        - 'geom_b'     : The global geom index of geom B in the contact pair.
        - 'link_a'     : The global link index of link A (that contains geom A) in the contact pair.
        - 'link_b'     : The global link index of link B (that contains geom B) in the contact pair.
        - 'position'   : The contact position in world frame.
        - 'force_a'    : The contact force applied to geom A.
        - 'force_b'    : The contact force applied to geom B.
        - 'torque_a'   : The contact torque from torsional and rolling friction applied to geom A
                         (present when torsional friction is enabled).
        - 'torque_b'   : The contact torque from torsional and rolling friction applied to geom B
                         (present when torsional friction is enabled).
        - 'valid_mask' : A boolean mask indicating whether the contact information is valid.
                        (Only when scene is parallelized)

        The shape of each entry is (n_envs, n_contacts, ...) for scene with parallel envs, n_envs being the number of
        environments read, and (n_contacts, ...) for non-parallelized scene.

        Parameters
        ----------
        with_entity : RigidEntity, optional
            The entity to check contact with. Defaults to None.
        exclude_self_contact: bool
            Exclude the self collision from the returning contacts. Defaults to False.
        is_padded: bool
            Return tensors padded to a fixed capacity along the contact axis instead of trimmed to the live
            contact count, with 'valid_mask' flagging the real contacts. This avoids a per-step device-to-host
            synchronization; the values are otherwise identical on every backend. Defaults to False.
        envs_idx : None | array_like, optional
            The environments to read, all of them if None. The contacts of the other environments may be stale.
            Defaults to None.
        force_update : bool, optional
            Run collision detection on the selected environments before reading their contacts, leaving unselected
            environments and their solved forces intact. Defaults to False.

        Returns
        -------
        contact_info : dict | None
            The contact information. None after a change of the configuration or of the model in one of the
            environments read, a dynamic constraint added or removed included, until the next step or detection, which
            finds the contacts anew. 'force_a' and 'force_b' are None after any other change or a detection, until the
            next step.
        """
        logical_operation = torch.logical_xor if exclude_self_contact else torch.logical_or
        if with_entity is not None and self.idx == with_entity.idx:
            if exclude_self_contact:
                gs.raise_exception("`with_entity` is self but `exclude_self_contact` is True.")
            logical_operation = torch.logical_and

        # The masking of the trimmed contacts of a scene without parallel environments makes new tensors
        is_passed_through = self._solver.n_envs > 0 or is_padded
        contact_data = self._solver.collider.get_contacts(
            as_tensor=True,
            to_torch=True,
            is_padded=is_padded,
            envs_idx=envs_idx,
            force_update=force_update,
            copy=is_passed_through,
        )
        if contact_data is None:
            return None
        n_contacts = contact_data["n_contacts"] if is_padded else None
        if is_padded:
            del contact_data["n_contacts"]

        valid_mask = logical_operation(
            torch.logical_and(contact_data["geom_a"] >= self.geom_start, contact_data["geom_a"] < self.geom_end),
            torch.logical_and(contact_data["geom_b"] >= self.geom_start, contact_data["geom_b"] < self.geom_end),
        )
        if with_entity is not None and self.idx != with_entity.idx:
            valid_mask = torch.logical_and(
                valid_mask,
                torch.logical_or(
                    torch.logical_and(
                        contact_data["geom_a"] >= with_entity.geom_start, contact_data["geom_a"] < with_entity.geom_end
                    ),
                    torch.logical_and(
                        contact_data["geom_b"] >= with_entity.geom_start, contact_data["geom_b"] < with_entity.geom_end
                    ),
                ),
            )

        if n_contacts is not None:
            slots = torch.arange(valid_mask.shape[-1], device=valid_mask.device)
            if self._solver.n_envs == 0:
                valid_mask = torch.logical_and(valid_mask, slots < n_contacts.reshape(()))
            else:
                valid_mask = torch.logical_and(valid_mask, slots[None, :] < n_contacts[:, None])

        force = contact_data.pop("force")
        has_torque = "torque" in contact_data
        torque = contact_data.pop("torque", None)
        if self._solver.n_envs == 0 and not is_padded:
            contact_data = {key: value[valid_mask] for key, value in contact_data.items()}
            force = None if force is None else force[valid_mask]
            torque = None if torque is None else torque[valid_mask]
        else:
            contact_data["valid_mask"] = valid_mask
        contact_data["force_a"] = None if force is None else -force
        contact_data["force_b"] = None if force is None else +force
        if has_torque:
            contact_data["torque_a"] = None if torque is None else -torque
            contact_data["torque_b"] = None if torque is None else +torque

        return contact_data

    def get_links_net_contact_force(self, envs_idx=None):
        """
        Returns net force applied on each links due to direct external contacts.

        Returns
        -------
        entity_links_force : torch.Tensor | None, shape (n_links, 3) or (n_envs, n_links, 3)
            The net force applied on each links due to direct external contacts.
            None after a change of the state or of the model in one of the environments read, until the next step
            computes it anew.
        """
        links_idx = self._get_global_idx(None, self.n_links, self._link_start, unsafe=True)
        return self._solver.get_links_net_contact_force(links_idx, envs_idx)

    # ------------------------------------------------------------------------------------
    # ----------------------------------- friction ---------------------------------------
    # ------------------------------------------------------------------------------------

    def set_friction_ratio(self, friction_ratio, links_idx_local=None, envs_idx=None):
        """
        Set the friction ratio of the geoms of the specified links.

        Scales the friction of every contact of those geoms, including contacts whose friction is set by a material pair
        (see ``Scene.set_material_pair``).

        Parameters
        ----------
        friction_ratio : torch.Tensor, shape (n_envs, n_links)
            The friction ratio
        links_idx_local : array_like
            The indices of the links to set friction ratio.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        links_idx_local = self._get_global_idx(links_idx_local, self.n_links, 0, unsafe=True)

        links_n_geoms = torch.tensor(
            [self._links[i_l].n_geoms for i_l in links_idx_local], dtype=gs.tc_int, device=gs.device
        )
        links_friction_ratio = torch.as_tensor(friction_ratio, dtype=gs.tc_float, device=gs.device)
        geoms_friction_ratio = torch.repeat_interleave(links_friction_ratio, links_n_geoms, dim=-1)
        geoms_idx = [
            i_g for i_l in links_idx_local for i_g in range(self._links[i_l].geom_start, self._links[i_l].geom_end)
        ]

        self._solver.set_geoms_friction_ratio(geoms_friction_ratio, geoms_idx, envs_idx)

    @gs.assert_built
    def set_friction(self, friction):
        """
        Set the sliding friction coefficient of all geometries of the rigid entity.

        Note
        ----
        The friction coefficient associated with a pair of geometries in contact is defined as the maximum between
        their respective values, so one must be careful to set the friction coefficient properly for both of them.
        Contacts whose friction is set by a material pair keep that pair value (see ``Scene.set_material_pair``).

        Warning
        -------
        The friction coefficient must be in range [0.0, 5.0] for simulation stability.

        Parameters
        ----------
        friction : float | torch.Tensor
            The friction coefficient to set.
        """
        self._solver.set_geoms_friction(friction, slice(self.geom_start, self.geom_end))

    @gs.assert_built
    def set_friction_torsional(self, friction_torsional):
        """
        Set the torsional friction coefficient of all geometries of the rigid entity.

        Note
        ----
        The torsional friction coefficient associated with a pair of geometries in contact is defined as the maximum
        between their respective values, unless a material pair sets it (see ``gs.materials.Rigid`` and
        ``Scene.set_material_pair``). Only effective when torsional friction is enabled at the scene level (see
        ``RigidOptions.enable_torsional_friction``).

        Parameters
        ----------
        friction_torsional : float | torch.Tensor
            The torsional friction coefficient to set.
        """
        self._solver.set_geoms_friction_torsional(friction_torsional, slice(self.geom_start, self.geom_end))

    @gs.assert_built
    def set_friction_rolling(self, friction_rolling):
        """
        Set the rolling friction coefficient of all geometries of the rigid entity.

        Note
        ----
        The rolling friction coefficient associated with a pair of geometries in contact is defined as the maximum
        between their respective values, unless a material pair sets it (see ``gs.materials.Rigid`` and
        ``Scene.set_material_pair``). Only effective when rolling friction is enabled at the scene level (see
        ``RigidOptions.enable_rolling_friction``).

        Parameters
        ----------
        friction_rolling : float | torch.Tensor
            The rolling friction coefficient to set.
        """
        self._solver.set_geoms_friction_rolling(friction_rolling, slice(self.geom_start, self.geom_end))

    # ------------------------------------------------------------------------------------
    # --------------------------------- mass / inertia -----------------------------------
    # ------------------------------------------------------------------------------------

    @gs.assert_built
    def set_links_mass(self, mass, links_idx_local=None, envs_idx=None):
        """
        Set the mass of the given links, in kg.

        The inertia of a link is left unchanged. Use `set_links_inertia` to change it too, or `set_mass` to set the
        total mass of the entity, which keeps the ratios between the masses of its links and scales their inertia along
        with them.

        Parameters
        ----------
        mass : array_like, shape (n_links,) or (n_envs, n_links)
            The mass of each link, in kg. Per-environment values require `RigidOptions.batch_links_info=True`.
        links_idx_local : None | array_like, optional
            The indices of the links. If None, all links are considered. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        links_idx = self._get_global_idx(links_idx_local, self.n_links, self._link_start, unsafe=True)
        self._solver.set_links_mass(mass, links_idx, envs_idx)

    @gs.assert_built
    def set_links_invweight(self, invweight, links_idx_local=None, envs_idx=None):
        """
        Removed: Genesis computes the inverse weights of a link from its mass, its center of mass, its inertia and
        the armature of the degrees of freedom above it, so write one of those instead.
        """
        raise DeprecationError("This method has been removed because links invweights are supposed to be a by-product.")

    @gs.assert_built
    def set_links_COM(self, com, links_idx_local=None, envs_idx=None):
        """
        Set the center of mass (COM) of the given links, as an offset in their local frame.

        Parameters
        ----------
        com : array_like, shape (n_links, 3) or (n_envs, n_links, 3)
            The center of mass of each link. Per-environment values require `RigidOptions.batch_links_info=True`.
        links_idx_local : None | array_like, optional
            The indices of the links. If None, all links are considered. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        links_idx = self._get_global_idx(links_idx_local, self.n_links, self._link_start, unsafe=True)
        self._solver.set_links_COM(com, links_idx, envs_idx)

    @gs.assert_built
    def set_links_inertia(self, inertia, links_idx_local=None, envs_idx=None):
        """
        Set the inertia matrix of the given links, expressed in their inertial frame.

        Parameters
        ----------
        inertia : array_like, shape (n_links, 3, 3) or (n_envs, n_links, 3, 3)
            The inertia matrix of each link, which must be symmetric positive definite. Per-environment values require
            `RigidOptions.batch_links_info=True`.
        links_idx_local : None | array_like, optional
            The indices of the links. If None, all links are considered. Defaults to None.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        links_idx = self._get_global_idx(links_idx_local, self.n_links, self._link_start, unsafe=True)
        self._solver.set_links_inertia(inertia, links_idx, envs_idx)

    @gs.assert_built
    def set_mass(self, mass, envs_idx=None):
        """
        Set the total mass of the entity, in kg, keeping the ratios between the masses of its links.

        The inertia of each link is scaled by the same factor as its mass, exactly how a body of the same shape made
        heavier would behave. `RigidLink.set_mass` sets the mass of a single link and leaves its inertia unchanged.

        An entity whose links are all fixed to the world moves no mass, so setting its total mass is ill-defined and
        raises.

        Parameters
        ----------
        mass : float | array_like, shape (n_envs,)
            The mass to set. Per-environment values require `RigidOptions.batch_links_info=True`.
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments will be considered. Defaults to None.
        """
        # The mass of an entity is the mass it moves, so a link fixed to the world takes no part in the total nor in
        # the fractions.
        links_idx = [link.idx for link in self.links if not link.is_fixed]
        links_mass = self._solver.get_links_mass(links_idx, envs_idx)
        mass_entity = links_mass.sum(dim=-1, keepdim=True)
        dim_names = ("envs_idx", "") if self._solver.is_links_info_batched else ("",)
        mass_target = broadcast_tensor(mass, gs.tc_float, mass_entity.shape, dim_names)
        # A body brought to a mass behaves as one built at it, so the inertia of every link grows with its share.
        self._solver.set_links_mass(links_mass * mass_target / mass_entity, links_idx, envs_idx, scale_inertia=True)

    @gs.assert_built
    def get_mass(self, envs_idx=None):
        """
        Get the total mass of the entity, in kg.

        Sums the links that are not fixed to the world, a fixed link never being accelerated, causing its mass to be
        ill-defined as it is indistinguishable from the world itself.

        Parameters
        ----------
        envs_idx : None | array_like, optional
            The indices of the environments. If None, all environments are returned. Defaults to None.

        Returns
        -------
        mass : torch.Tensor, shape (n_envs,) or scalar
            The total mass of the entity in kg.
        """
        links_idx = [link.idx for link in self.links if not link.is_fixed]
        return self._solver.get_links_mass(links_idx, envs_idx).sum(dim=-1)

    # ------------------------------------------------------------------------------------
    # ----------------------------------- properties -------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def visualize_contact(self):
        """Whether to visualize contact force."""
        return self._visualize_contact

    @property
    def n_geoms(self) -> int:
        """The number of collision geom `RigidGeom` in the entity."""
        return len(self._geoms)

    @property
    def n_verts(self):
        """The number of vertices (from collision geom `RigidGeom`) in the entity."""
        return sum(link.n_verts for link in self._links)

    @property
    def n_faces(self):
        """The number of faces (from collision geom `RigidGeom`) in the entity."""
        return sum(link.n_faces for link in self._links)

    @property
    def n_edges(self):
        """The number of edges (from collision geom `RigidGeom`) in the entity."""
        return sum(link.n_edges for link in self._links)

    @property
    def geom_start(self):
        """The index of the entity's first RigidGeom in the scene."""
        return self._geom_start

    @property
    def geom_end(self):
        """The index of the entity's last RigidGeom in the scene *plus one*."""
        return self._geom_start + self.n_geoms

    @property
    def gravity_compensation(self):
        """Apply a force to compensate gravity. A value of 1 will make a zero-gravity behavior. Default to 0"""
        return self.material.gravity_compensation

    @property
    def vert_start(self):
        """The index of the entity's first `vert` (collision vertex) in the scene."""
        return self._vert_start

    @property
    def face_start(self):
        """The index of the entity's first `face` (collision face) in the scene."""
        return self._face_start

    @property
    def edge_start(self):
        """The index of the entity's first `edge` (collision edge) in the scene."""
        return self._edge_start

    @property
    def geoms(self) -> gs.List[RigidGeom]:
        """The list of collision geoms (`RigidGeom`) in the entity, as a copy."""
        return gs.List(self._geoms)

    @property
    def n_equalities(self):
        """The number of equality constraints in the entity."""
        return len(self._equalities)

    @property
    def equality_start(self):
        """The index of the entity's first RigidEquality in the scene."""
        return self._equality_start

    @property
    def equality_end(self):
        """The index of the entity's last RigidEquality in the scene *plus one*."""
        return self._equality_start + self.n_equalities

    @property
    def equalities(self) -> gs.List[RigidEquality]:
        """The list of equality constraints (`RigidEquality`) in the entity, as a copy."""
        return gs.List(self._equalities)

    @property
    def is_free(self) -> bool:
        raise DeprecationError("This property has been removed.")

    @property
    def is_local_collision_mask(self):
        """Whether the contype and conaffinity bitmasks of this entity only applies to self-collision."""
        return self._is_local_collision_mask
