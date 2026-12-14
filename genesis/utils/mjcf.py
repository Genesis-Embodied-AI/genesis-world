import os
import xml.etree.ElementTree as ET
from bisect import bisect_right
from pathlib import Path
from typing import Any

import numpy as np

# Note the importing mujoco with env var `MUJOCO_GL=EGL` forcibly defines `PYOPENGL_PLATFORM=egl`
import mujoco
import trimesh
from PIL import Image
from trimesh.visual.texture import TextureVisuals

import genesis as gs
from genesis.constants import XACRO_FORMAT
from genesis.ext import urdfpy

from . import geom as gu
from . import mesh as mu
from . import urdf as uu
from .misc import get_assets_dir, redirect_libc_stderr, unique_rows


MIN_TIMECONST = np.finfo(np.double).eps


def get_model_name(file_path):
    """
    Extract the model name from an MJCF file, if specified.

    The name is extracted from the optional ``<mujoco model="...">`` attribute.

    Reference: https://mujoco.readthedocs.io/en/stable/XMLreference.html#mujoco

    Parameters
    ----------
    file_path : str or Path
        Path to the MJCF file.

    Returns
    -------
    str or None
        The model name, or None if not specified.

    Raises
    ------
    ET.ParseError
        If the file cannot be parsed as XML.
    FileNotFoundError
        If the file does not exist.
    OSError
        If there is an error reading the file.
    """
    try:
        # Inline XML content parses directly; a file path does not and falls back to reading from disk.
        root = ET.fromstring(file_path)
    except ET.ParseError:
        root = ET.parse(os.path.join(get_assets_dir(), file_path)).getroot()
    if root.tag == "mujoco":
        return root.attrib.get("model")
    return None


def build_model(
    xml,
    discard_visual,
    merge_fixed_links=False,
    exclude_ground_plane=False,
    links_to_keep=(),
):
    if isinstance(xml, (str, Path, urdfpy.URDF)):
        if isinstance(xml, urdfpy.URDF):
            is_urdf_file = True
            # An in-memory model resolves its relative mesh paths against the working directory, as the URDF pass does
            # (see parse_urdf in urdf.py), so that both passes read the same files.
            asset_path = os.getcwd()
            root = xml.to_xml()
            mjcf = ET.SubElement(root, "mujoco")
        else:
            # Make sure that it is pointing to a valid XML content (either file path or string)
            path = os.path.join(get_assets_dir(), xml)
            is_valid_path = False
            try:
                if os.path.exists(path):
                    xml = ET.parse(path)
                    is_valid_path = True
                else:
                    xml = ET.fromstring(xml)
            except ET.ParseError:
                gs.raise_exception_from(f"'{xml}' is not a valid XML file path or string.")

            # Best guess for the search path
            asset_path = os.path.dirname(path) if is_valid_path else os.getcwd()

            # Detect whether it is a URDF file or a Mujoco MJCF file. `ET.parse` yields an ElementTree, while
            # `ET.fromstring` (inline XML content) yields the root Element directly.
            root = xml.getroot() if isinstance(xml, ET.ElementTree) else xml
            is_urdf_file = root.tag == "robot"
            mjcf = ET.SubElement(root, "mujoco") if is_urdf_file else root

        # Parse all included sub-models, splicing each <include> element in place inside its parent element. The tree is
        # walked depth-first in document order with an explicit stack, so that deeply nested models cannot exhaust the
        # Python recursion limit. Each pending item holds the parent element, the child to visit, the directory of the
        # file that child comes from, and the chain of resolved files being included, which detects include cycles.
        compiler_dir_attrs = ("assetdir", "meshdir", "texturedir")
        asset_tag_attrs = (
            ("mesh", "meshdir", ("file",)),
            ("texture", "texturedir", ("file", "fileright", "fileleft", "fileup", "filedown", "filefront", "fileback")),
            ("hfield", "assetdir", ("file",)),
            ("skin", "assetdir", ("file",)),
        )
        active_compiler_dirs: dict[str, str] = {}
        pending = [(mjcf, child, Path(""), ()) for child in reversed(mjcf)]
        while pending:
            parent_elem, child, current_dir, include_chain = pending.pop()
            if child.tag == "compiler":
                active_compiler_dirs.update({k: child.attrib[k] for k in compiler_dir_attrs if k in child.attrib})
                continue
            if child.tag != "include":
                pending.extend((child, grandchild, current_dir, include_chain) for grandchild in reversed(child))
                continue

            rel_include = Path(child.attrib["file"])
            candidate = current_dir / rel_include
            include_path = candidate if (Path(asset_path) / candidate).exists() else rel_include
            # Cycles are detected on the resolved file, so aliases such as 'sub/../a.xml' or symlinks are caught.
            include_id = (Path(asset_path) / include_path).resolve()
            if include_id in include_chain:
                gs.raise_exception(f"Cyclic <include> of '{include_path}' in MJCF file.")
            include_root = ET.parse(Path(asset_path) / include_path).getroot()

            local_compiler_dirs = dict(active_compiler_dirs)
            for inc_comp in include_root.findall("compiler"):
                for dir_attr in compiler_dir_attrs:
                    if (
                        dir_attr in inc_comp.attrib
                        and not os.path.isabs(inc_comp.attrib[dir_attr])
                        and (Path(asset_path) / include_path.parent / inc_comp.attrib[dir_attr]).exists()
                    ):
                        inc_comp.attrib[dir_attr] = str(include_path.parent / inc_comp.attrib[dir_attr])
                local_compiler_dirs.update({k: inc_comp.attrib[k] for k in compiler_dir_attrs if k in inc_comp.attrib})

            # Rewrite the asset file paths of the fragment relative to its own directory, unless an active <compiler>
            # asset/mesh/texture directory already resolves the file. Assets are either nested in an <asset> element of
            # the fragment, or direct children of it when the <include> sits inside an <asset> element. A per-type
            # directory authored as empty takes precedence over 'assetdir'.
            for tag, dir_attr, file_attrs in asset_tag_attrs:
                comp_dir = local_compiler_dirs.get(dir_attr, local_compiler_dirs.get("assetdir"))
                for include_elem in (*include_root.findall(f".//asset/{tag}"), *include_root.findall(f"./{tag}")):
                    for file_attr in file_attrs:
                        asset_file = include_elem.attrib.get(file_attr)
                        if asset_file is None or os.path.isabs(asset_file):
                            continue
                        if comp_dir is not None:
                            comp_base = Path(comp_dir) if os.path.isabs(comp_dir) else Path(asset_path) / comp_dir
                            if (comp_base / asset_file).exists():
                                continue
                        if (Path(asset_path) / include_path.parent / asset_file).exists():
                            # os.path.abspath normalizes '..' without resolving symlinks (preserving extensions).
                            include_elem.attrib[file_attr] = os.path.abspath(
                                Path(asset_path) / include_path.parent / asset_file
                            )

            # Splice the fragment in place of the <include> element, then visit the spliced elements, which may be
            # <include> elements themselves, with the directory of the fragment.
            elem_idx = list(parent_elem).index(child)
            parent_elem.remove(child)
            for offset, inc_child in enumerate(list(include_root)):
                parent_elem.insert(elem_idx + offset, inc_child)
            pending.extend(
                (parent_elem, inc_child, include_path.parent, (*include_chain, include_id))
                for inc_child in reversed(include_root)
            )

        # Drop ground planes authored directly under the worldbody so a model that embeds its own floor can be
        # loaded into a scene that already provides a ground. Removing the source geoms before compilation leaves
        # planes authored under child bodies untouched, even when the compiler fuses them into the worldbody.
        if not is_urdf_file and exclude_ground_plane:
            for worldbody in mjcf.findall("worldbody"):
                for geom in tuple(worldbody.findall("geom")):
                    if geom.attrib.get("type") == "plane":
                        worldbody.remove(geom)

        # Make sure compiler options are defined across every <compiler> block (included fragments may add their own).
        compilers = mjcf.findall("compiler")
        if not compilers:
            compilers = [ET.SubElement(mjcf, "compiler")]
        compiler = compilers[-1]

        # Resolve any explicitly authored asset directories on each <compiler>, and seed defaults on the first block
        # so a later <compiler angle="radian"/> without meshdir does not clobber an earlier meshdir.
        for comp in compilers:
            for name in ("assetdir", "meshdir", "texturedir"):
                if name in comp.attrib:
                    val = comp.attrib[name]
                    comp.attrib[name] = val if os.path.isabs(val) else str(Path(asset_path) / val)
        for name in ("assetdir", "meshdir", "texturedir"):
            compilers[0].attrib.setdefault(name, str(Path(asset_path)))

        # Set default constraint solver time constant.
        # Note that these default options are ignored when parsing URDF files.
        default = mjcf.find("default")
        if default is None:
            default = ET.SubElement(mjcf, "default")
        for group_name, params_name in (
            ("geom", ("solref",)),
            ("joint", ("solreflimit", "solreffriction")),
            ("equality", ("solref",)),
        ):
            group = default.find(group_name)
            if group is None:
                group = ET.SubElement(default, group_name)
            for param_name in params_name:
                # 0.0 cannot be used because it is considered as an error, so that it will fallback to the original
                # default value...
                group.attrib.setdefault(param_name, str(MIN_TIMECONST))

        # Must pre-process URDF to overwrite default Mujoco compile flags
        if is_urdf_file:
            robot = urdfpy.URDF._from_xml(root, root, asset_path)

            # Merge fixed links if requested
            if merge_fixed_links:
                robot = uu.merge_fixed_links(robot, links_to_keep)
                root = robot.to_xml()
                root.append(mjcf)

            # Enforce some compiler options
            compiler.attrib |= dict(
                fusestatic="false",
                strippath="false",
                inertiafromgeom="false",
                balanceinertia="false",
                discardvisual="true" if discard_visual else "false",
                autolimits="true",
            )

            # MuJoCo rejects a moving body whose mass or inertia is below 'mjMINVAL'. Bounding both at that value keeps
            # a zero or missing inertial compilable, and the placeholder is discarded below.
            compiler.attrib |= dict(
                boundmass=str(mujoco.mjMINVAL),
                boundinertia=str(mujoco.mjMINVAL),
            )

            # Resolve relative mesh paths
            for elem in root.findall(".//mesh"):
                mesh_path = elem.get("filename")
                if mesh_path.startswith("package://"):
                    mesh_path = mesh_path[10:]
                # Beware symlinks must NOT be resolved, otherwise it may break the file extension, which is used by
                # Mujoco MJCF parser to determine how to load mesh files.
                elem.set("filename", str(Path(asset_path) / mesh_path))

        with open(os.devnull, "w") as stderr, redirect_libc_stderr(stderr):
            # Parse updated URDF file as a string
            data = ET.tostring(root, encoding="utf8")
            mj = mujoco.MjModel.from_xml_string(data)

            # Special treatment for URDF
            if is_urdf_file:
                # Discard placeholder inertias that were used to avoid parsing failure
                for link in robot.links:
                    inertial = link.inertial
                    mass = (inertial.mass or 0.0) if inertial is not None else 0.0
                    is_inertia_defined = inertial is not None and np.linalg.norm(inertial.inertia, np.inf) > 0.0
                    if mass > 0.0 and is_inertia_defined:
                        continue
                    body = mj.body(link.name)
                    body.mass[:] = mass
                    # Keep non-zero authored inertia with invalid diagonal so the consistency check reports it
                    if not is_inertia_defined:
                        body.inertia[:] = 0.0
                    # invweight0 derives from placeholder mass and inertia; zero triggers recomputation
                    body.invweight0[:] = 0.0

                # Set default constraint solver time constant
                mj.jnt_solref[:, 0] = MIN_TIMECONST
                mj.geom_solref[:, 0] = MIN_TIMECONST
                mj.eq_solref[:, 0] = MIN_TIMECONST
    elif isinstance(xml, mujoco.MjModel):
        mj = xml
    else:
        gs.raise_exception(f"'{xml}' is not a valid MJCF or URDF file.")

    return mj


def parse_xml(morph, surface, rigid_options=None):
    # Always merge fixed links unless explicitly asked not to do so
    merge_fixed_links, links_to_keep = False, ()
    if isinstance(morph, (gs.morphs.URDF, gs.morphs.Drone)):
        merge_fixed_links = morph.merge_fixed_links
        links_to_keep = morph.links_to_keep

    # Build model from XML (either URDF or MJCF). A XACRO file is expanded into its URDF model here, by the parser
    # reading it, so that the morph keeps the file provided by the user: an option holds what it was created with, and
    # the expanded model is only ever read by the parsers.
    exclude_ground_plane = isinstance(morph, gs.morphs.MJCF) and morph.exclude_ground_plane
    file = uu.load_xacro(morph.file, morph.xacro_args) if morph.is_format(XACRO_FORMAT) else morph.file
    mj = build_model(
        file,
        not morph.visualization,
        merge_fixed_links,
        exclude_ground_plane,
        links_to_keep,
    )

    # We have another more informative warning later so we suppress this one
    # gs.logger.warning(f"(MJCF) Approximating tendon by joint actuator for `{j_info['name']}`")
    # if mj.ntendon:
    #     gs.logger.warning("(MJCF) Tendon not supported")

    # Parse all geometries grouped by parent joint (or world)
    links_g_infos = parse_geoms(mj, morph.scale, surface, file)

    # Parse all bodies (links and joints)
    l_infos, links_j_infos = parse_links(mj, morph.scale)

    # Every body pair excluded from collision is recorded on the link of its first body, naming the second. A body
    # without geometry has nothing to collide, and leaving it out spares the geometry-less world link removed later on.
    for exclude_signature in mj.exclude_signature:
        i_l1, i_l2 = exclude_signature >> 16, exclude_signature & 0xFFFF
        if mj.body_geomnum[i_l1] and mj.body_geomnum[i_l2]:
            l_infos[i_l1].setdefault("contact_exclusions", []).append(l_infos[i_l2]["name"])

    # Re-order kinematic tree info
    l_infos, links_j_infos, links_g_infos, _ = uu.order_links_depth_first(l_infos, links_j_infos, links_g_infos)

    # Parsing all equality constraints
    eqs_info = parse_equalities(mj, morph.scale)

    # Friction features the model declares but the rigid options leave disabled parse to inert values; warn so their
    # absence in the simulation is no surprise. rigid_options is None on the secondary URDF parse, whose compiled
    # model only carries MuJoCo defaults.
    if rigid_options is not None:
        if mj.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC and rigid_options.friction_cone != gs.friction_cone.elliptic:
            gs.logger.warning(
                "(MJCF) The model declares the elliptic friction cone; set 'friction_cone' to "
                "'gs.friction_cone.elliptic' to honor it."
            )
        geoms_max_condim = mj.geom_condim.max() if mj.ngeom else 3
        if geoms_max_condim >= 4 and not rigid_options.enable_torsional_friction:
            gs.logger.warning(
                "(MJCF) The model declares torsional friction (geom condim >= 4); enable "
                "'enable_torsional_friction' to honor the parsed coefficients."
            )
        if geoms_max_condim >= 6 and not rigid_options.enable_rolling_friction:
            gs.logger.warning(
                "(MJCF) The model declares rolling friction (geom condim >= 6); enable "
                "'enable_rolling_friction' to honor the parsed coefficients."
            )

    return l_infos, links_j_infos, links_g_infos, eqs_info


def parse_link(mj, i_l, scale):
    # mj.body
    l_info = dict()

    name_start = mj.name_bodyadr[i_l]
    l_info["name"], *_ = mj.names[name_start:].decode("utf-8").split("\x00")

    l_info["pos"] = mj.body_pos[i_l]
    l_info["quat"] = mj.body_quat[i_l]
    l_info["inertial_pos"] = mj.body_ipos[i_l]
    l_info["inertial_quat"] = mj.body_iquat[i_l]
    l_info["inertial_i"] = np.diag(mj.body_inertia[i_l])
    l_info["inertial_mass"] = float(mj.body_mass[i_l])
    if mj.body_parentid[i_l] == i_l:
        l_info["parent_idx"] = -1
    else:
        l_info["parent_idx"] = int(mj.body_parentid[i_l])
    l_info["root_idx"] = int(mj.body_rootid[i_l])
    # FIXME: MuJoCo 3.10 weighs a childless body sliding on the world along its own axes as 1 / mass, leaving out the
    # armature and the two locked axes its general J M^-1 J^T path accounts for, so those weights are recomputed at build.
    is_simple_slider = mj.body_simple[i_l] == 2
    l_info["invweight"] = np.full((2,), -1.0) if is_simple_slider else mj.body_invweight0[i_l]

    jnt_adr = mj.body_jntadr[i_l]
    jnt_num = mj.body_jntnum[i_l]

    j_infos = []
    for i_j in range(jnt_adr, jnt_adr + max(jnt_num, 1)):
        j_info = dict()

        # Parsing joint type
        mj_type = mj.jnt_type[i_j] if i_j != -1 else None
        if mj_type is None:
            gs_type = gs.JOINT_TYPE.FIXED
            n_qs, n_dofs = 0, 0
        elif mj_type == mujoco.mjtJoint.mjJNT_FREE:
            gs_type = gs.JOINT_TYPE.FREE
            n_qs, n_dofs = 7, 6
        elif mj_type == mujoco.mjtJoint.mjJNT_HINGE:
            gs_type = gs.JOINT_TYPE.REVOLUTE
            n_qs, n_dofs = 1, 1
        elif mj_type == mujoco.mjtJoint.mjJNT_SLIDE:
            gs_type = gs.JOINT_TYPE.PRISMATIC
            n_qs, n_dofs = 1, 1
        elif mj_type == mujoco.mjtJoint.mjJNT_BALL:
            gs_type = gs.JOINT_TYPE.SPHERICAL
            n_qs, n_dofs = 4, 3
        else:
            gs.raise_exception(f"Unsupported MJCF joint type: {mj_type}")
        j_info["type"], j_info["n_qs"], j_info["n_dofs"] = gs_type, n_qs, n_dofs

        # Parsing joint parameters that are type-agnostic
        mj_dof_offset = mj.jnt_dofadr[i_j] if i_j != -1 else 0
        mj_qpos_offset = mj.jnt_qposadr[i_j] if i_j != -1 else 0
        if i_j == -1:
            j_info["name"] = l_info["name"]
            j_info["pos"] = np.array([0.0, 0.0, 0.0])
        else:
            name_start = mj.name_jntadr[i_j]
            joint_name, *_ = mj.names[name_start:].decode("utf-8").split("\x00")
            if not joint_name:
                joint_name = l_info["name"]
            j_info["name"] = joint_name
            j_info["pos"] = mj.jnt_pos[i_j]
        j_info["quat"] = np.array([1.0, 0.0, 0.0, 0.0])
        j_info["init_qpos"] = np.array(mj.qpos0[mj_qpos_offset : (mj_qpos_offset + n_qs)])
        j_info["dofs_damping"] = mj.dof_damping[mj_dof_offset : (mj_dof_offset + n_dofs)]
        if is_simple_slider:
            j_info["dofs_invweight"] = np.full((n_dofs,), -1.0)
        else:
            j_info["dofs_invweight"] = mj.dof_invweight0[mj_dof_offset : (mj_dof_offset + n_dofs)]
        j_info["dofs_armature"] = mj.dof_armature[mj_dof_offset : (mj_dof_offset + n_dofs)]
        j_info["dofs_frictionloss"] = mj.dof_frictionloss[mj_dof_offset : (mj_dof_offset + n_dofs)]
        if mj.njnt > 0:
            mj_jnt_offset = i_j if i_j != -1 else 0
            j_info["sol_params"] = np.concatenate((mj.jnt_solref[mj_jnt_offset], mj.jnt_solimp[mj_jnt_offset]))
        else:
            j_info["sol_params"] = gu.default_solver_params()  # Placeholder. It will not be used anyway.

        # Parsing joint parameters that are type-specific
        mj_stiffness = mj.jnt_stiffness[i_j] if i_j != -1 else 0.0
        mj_is_limited = mj.jnt_limited[i_j] == 1 if i_j != -1 else False
        if gs_type == gs.JOINT_TYPE.FIXED:
            j_info["dofs_motion_ang"] = np.zeros((0, 3))
            j_info["dofs_motion_vel"] = np.zeros((0, 3))
            j_info["dofs_limit"] = np.zeros((0, 2))
            j_info["dofs_stiffness"] = np.zeros((0))
        elif gs_type == gs.JOINT_TYPE.FREE:
            if mj_stiffness > 0.0:
                gs.raise_exception("(MJCF) Joint stiffness not supported for free joints")

            j_info["dofs_motion_ang"] = np.eye(6, 3, -3)
            j_info["dofs_motion_vel"] = np.eye(6, 3)
            j_info["dofs_limit"] = np.tile([-np.inf, np.inf], (6, 1))
            j_info["dofs_stiffness"] = np.zeros(6)
            j_info["init_qpos"][:3] *= scale
        elif gs_type == gs.JOINT_TYPE.SPHERICAL:
            if mj_is_limited:
                gs.logger.warning("(MJCF) Joint limit ignored for ball joints")

            j_info["dofs_motion_ang"] = np.eye(3)
            j_info["dofs_motion_vel"] = np.zeros((3, 3))
            j_info["dofs_limit"] = np.tile([-np.inf, np.inf], (3, 1))
            j_info["dofs_stiffness"] = np.full((3,), mj_stiffness)
        else:
            mj_axis = mj.jnt_axis[i_j]
            mj_limit = mj.jnt_range[i_j] if mj_is_limited else np.array([-np.inf, np.inf])

            if gs_type == gs.JOINT_TYPE.REVOLUTE:
                j_info["dofs_motion_ang"] = np.array([mj_axis])
                j_info["dofs_motion_vel"] = np.zeros((1, 3))
                j_info["dofs_limit"] = np.array([mj_limit])
                j_info["dofs_stiffness"] = np.array([mj_stiffness])
            else:  # gs_type == gs.JOINT_TYPE.PRISMATIC:
                j_info["dofs_motion_ang"] = np.zeros((1, 3))
                j_info["dofs_motion_vel"] = np.array([mj_axis])
                j_info["dofs_limit"] = np.array([mj_limit]) * scale
                j_info["dofs_stiffness"] = np.array([mj_stiffness])
                j_info["init_qpos"] *= scale

        # Parsing actuator parameters.
        # MuJoCo general actuator model (gaintype=FIXED, biastype=AFFINE):
        #   force = gainprm[0] * ctrl + biasprm[0] + biasprm[1] * pos + biasprm[2] * vel
        # See: https://mujoco.readthedocs.io/en/stable/XMLreference.html#actuator-general
        j_info["dofs_act_gain"] = np.zeros((n_dofs,), dtype=gs.np_float)
        j_info["dofs_act_bias"] = np.zeros((n_dofs, 3), dtype=gs.np_float)

        # Every bound the file states on the actuator force of the joint applies, one after the other in the order
        # MuJoCo clamps: a motor's control range through its gear, the actuator's own force range, and the joint-level
        # 'actuatorfrcrange' clamping whatever drives the joint. They are collected here and composed below.
        force_ranges = []
        i_a = -1
        try:
            actuator_mask_j = (mj.actuator_trnid[:, 0] == i_j) & (mj.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
            if actuator_mask_j.any():
                (i_a,) = np.nonzero(actuator_mask_j)[0]
            else:  # No actuator directly attached to the joint via mechanical transmission
                # Special case where all tendon are attached to joint. Very common in practice.
                if (mj.wrap_type == mujoco.mjtWrap.mjWRAP_JOINT).all():
                    if i_j in mj.wrap_objid:
                        (m,) = np.nonzero(mj.wrap_objid == i_j)[0]
                        i_t = bisect_right(np.cumsum(mj.tendon_num), m)
                        actuator_mask_t = (mj.actuator_trnid[:, 0] == i_t) & (
                            mj.actuator_trntype == mujoco.mjtTrn.mjTRN_TENDON
                        )
                        (i_a,) = np.nonzero(actuator_mask_t)[0]
                        gs.logger.warning(f"(MJCF) Approximating tendon by joint actuator for `{j_info['name']}`")
        except ValueError:
            gs.logger.warning(f"(MJCF) Failed to parse actuator for joint `{j_info['name']}`.")

        if i_a >= 0:
            if mj.actuator_dyntype[i_a] != mujoco.mjtDyn.mjDYN_NONE:
                gs.logger.warning("(MJCF) Actuator internal dynamics not supported")
            gaintype = mujoco.mjtGain(mj.actuator_gaintype[i_a])
            if gaintype != mujoco.mjtGain.mjGAIN_FIXED:
                gs.logger.warning(f"(MJCF) Actuator control gain of type '{gaintype}' not supported")
            biastype = mujoco.mjtBias(mj.actuator_biastype[i_a])
            if biastype not in (mujoco.mjtBias.mjBIAS_NONE, mujoco.mjtBias.mjBIAS_AFFINE):
                gs.logger.warning(f"(MJCF) Actuator control bias of type '{biastype}' not supported")
            if n_dofs > 1 and not (mj.actuator_gear[i_a, :n_dofs] == 1.0).all():
                gs.logger.warning("(MJCF) Actuator transmission gear is only supported of 1DoF joints")

            gear = mj.actuator_gear[i_a, 0]

            if biastype == mujoco.mjtBias.mjBIAS_NONE:
                # Direct-drive (motor): force = gainprm[0] * ctrl
                # FORCE mode handles this directly; store gainprm for model consistency.
                j_info["dofs_act_gain"] = np.full(
                    (n_dofs,), float(gear * mj.actuator_gainprm[i_a, 0] * scale**3), dtype=gs.np_float
                )
            else:
                # General actuator: force = gainprm[0] * ctrl + biasprm[0] + biasprm[1] * pos + biasprm[2] * vel
                gainprm = mj.actuator_gainprm[i_a]
                biasprm = mj.actuator_biasprm[i_a]
                j_info["dofs_act_gain"] = np.full((n_dofs,), float(gear * gainprm[0] * scale**3), dtype=gs.np_float)
                j_info["dofs_act_bias"] = np.tile(gear * biasprm[:3] * scale**3, (n_dofs, 1)).astype(gs.np_float)

            if mj.actuator_ctrllimited[i_a] and biastype == mujoco.mjtBias.mjBIAS_NONE:
                # A negative gear swaps the bounds.
                force_ranges.append(np.sort(gear * mj.actuator_ctrlrange[i_a]))
            if mj.actuator_forcelimited[i_a]:
                force_ranges.append(mj.actuator_forcerange[i_a])
        elif gs_type not in (gs.JOINT_TYPE.FIXED, gs.JOINT_TYPE.FREE):
            gs.logger.debug(f"(MJCF) No actuator found for joint `{j_info['name']}`")

        if i_j != -1 and mj.jnt_actfrclimited[i_j]:
            force_ranges.append(mj.jnt_actfrcrange[i_j])
        # Clamping the bounds themselves composes the clamps: overlapping ranges intersect, and a range lying past the
        # previous one collapses the force onto its nearest bound, as clamping twice does.
        force_range = np.array([-np.inf, np.inf])
        for lower, upper in force_ranges:
            force_range = np.clip(force_range, lower, upper)
        j_info["dofs_force_range"] = np.tile(force_range, (n_dofs, 1))

        j_infos.append(j_info)

    # Applying scale if necessary.
    # Note that the mass matrix of a poly-articulated robot does not scale trivially as it is a copnfiguration-depends
    # mixing of s ** 3 factor for masses and s ** 5 factor for inertia tensors. As a result, it is much simpler to
    # consider invweight indefined, which will trigger recomputation at build time.
    if abs(1.0 - scale) > np.finfo(np.double).eps:
        l_info["pos"] *= scale
        l_info["inertial_pos"] *= scale
        l_info["inertial_mass"] *= scale**3
        l_info["inertial_i"] *= scale**5
        l_info["invweight"][:] = -1.0
        for j_info in j_infos:
            j_info["pos"] *= scale
            j_info["dofs_invweight"][:] = -1.0

    return l_info, j_infos


def parse_links(mj, scale):
    l_infos = []
    j_infos = []

    for i_l in range(mj.nbody):
        l_info, j_info = parse_link(mj, i_l, scale)

        l_infos.append(l_info)
        j_infos.append(j_info)

    return l_infos, j_infos


def parse_geom(
    mj: mujoco.MjModel, i_g: int, scale: float, surface: "gs.surfaces.Surface", xml_path: str
) -> list[dict[str, Any]]:
    mj_geom = mj.geom(i_g)

    geom_size = mj_geom.size
    is_col = mj_geom.contype or mj_geom.conaffinity
    metadata = {}

    # Store geom name in metadata
    name_start = mj.name_geomadr[i_g]
    metadata["name"] = mj.names[name_start : mj.names.find(b"\x00", name_start)].decode("utf-8")

    mj_mat_id = int(mj_geom.matid[0])
    is_2d_texture = False
    has_explicit_texcoords = False
    if mj_mat_id >= 0:
        mj_mat = mj.mat(mj_mat_id)
        tex_id_RGB = mj_mat.texid[mujoco.mjtTextureRole.mjTEXROLE_RGB]
        tex_id_RGBA = mj_mat.texid[mujoco.mjtTextureRole.mjTEXROLE_RGBA]
        tex_id = tex_id_RGB if tex_id_RGB >= 0 else tex_id_RGBA
        if tex_id >= 0:
            mj_tex = mj.tex(tex_id)
            is_2d_texture = mj_tex.type[0] == mujoco.mjtTexture.mjTEXTURE_2D
            H, W, C = mj_tex.height[0], mj_tex.width[0], mj_tex.nchannel[0]
            mj_mat_img = mj.tex_data[mj_tex.adr[0] : (mj_tex.adr[0] + H * W * C)].reshape(H, W, C)
            mj_mat_img = Image.fromarray(mj_mat_img)
        else:
            mj_mat_img = None
        mj_rgba = np.asarray(mj_mat.rgba, dtype=np.float32)
        mj_specular = np.full(3, mj_mat.specular[0], dtype=np.float32)
        mj_glossiness = mj_mat.shininess[0] * 128.0
        tmesh_mat = trimesh.visual.material.SimpleMaterial(
            image=mj_mat_img,
            diffuse=mj_rgba,
            specular=mj_specular,
            glossiness=mj_glossiness,
        )
    else:
        mj_rgba = np.asarray(mj_geom.rgba, dtype=np.float32)
        mj_mat = None
        tmesh_mat = trimesh.visual.material.SimpleMaterial(diffuse=mj_rgba)

    match mj_geom.type:
        case mujoco.mjtGeom.mjGEOM_PLANE:
            length, width, _ = geom_size
            length = length or 1e3
            width = width or 1e3

            uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
            mesh_params = dict(
                vertices=np.array(
                    [[-length, width, 0.0], [length, width, 0.0], [-length, -width, 0.0], [length, -width, 0.0]],
                    dtype=np.float32,
                ),
                faces=np.array([[0, 2, 3], [0, 3, 1]], dtype=np.int64),
                face_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32),
            )
            geom_data = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            gs_type = gs.GEOM_TYPE.PLANE

        case mujoco.mjtGeom.mjGEOM_SPHERE:
            radius = geom_size[0]
            if is_col:
                tmesh = trimesh.creation.icosphere(radius=radius, subdivisions=2)
            else:
                tmesh = trimesh.creation.icosphere(radius=radius)
            mesh_params = dict(vertices=tmesh.vertices, faces=tmesh.faces)
            uv = None
            gs_type = gs.GEOM_TYPE.SPHERE
            geom_data = np.array([radius * scale])

        case mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            tmesh = mu.create_ellipsoid(radii=geom_size, subdivisions=2 if is_col else 3, color=None)
            mesh_params = dict(vertices=tmesh.vertices, faces=tmesh.faces)
            uv = None
            gs_type = gs.GEOM_TYPE.ELLIPSOID
            geom_data = geom_size * scale

        case mujoco.mjtGeom.mjGEOM_CAPSULE:
            radius = geom_size[0]
            height = geom_size[1] * 2
            count = mu.COLLISION_CAPSULE_COUNT if is_col else None
            tmesh = mu.create_capsule(radius=radius, height=height, count=count, color=None)
            mesh_params = dict(vertices=tmesh.vertices, faces=tmesh.faces)
            uv = None
            gs_type = gs.GEOM_TYPE.CAPSULE
            geom_data = np.array([radius * scale, height * scale])

        case mujoco.mjtGeom.mjGEOM_CYLINDER:
            radius = geom_size[0]
            height = geom_size[1] * 2
            tmesh = trimesh.creation.cylinder(radius=radius, height=height)
            mesh_params = dict(vertices=tmesh.vertices, faces=tmesh.faces)
            uv = None
            gs_type = gs.GEOM_TYPE.CYLINDER
            geom_data = np.array([radius * scale, height * scale])

        case mujoco.mjtGeom.mjGEOM_BOX:
            tmesh = trimesh.creation.box(extents=geom_size * 2)
            mesh_params = dict(vertices=tmesh.vertices, faces=tmesh.faces)
            uv = tmesh.vertices[:, :2].copy()
            uv -= uv.min(axis=0)
            uv /= uv.max(axis=0)
            gs_type = gs.GEOM_TYPE.BOX
            geom_data = 2 * geom_size * scale

        case mujoco.mjtGeom.mjGEOM_MESH:
            mj_mesh = mj.mesh(mj_geom.dataid[0])

            vert_start = mj_mesh.vertadr[0]
            vert_end = vert_start + mj_mesh.vertnum[0]

            norm_start = int(mj.mesh_normaladr[mj_mesh.id])
            norm_end = norm_start + int(mj.mesh_normalnum[mj_mesh.id])

            face_start = mj_mesh.faceadr[0]
            face_end = face_start + mj_mesh.facenum[0]

            vertices = mj.mesh_vert[vert_start:vert_end]
            normals = mj.mesh_normal[norm_start:norm_end]
            faces = mj.mesh_face[face_start:face_end]
            norm_faces = mj.mesh_facenormal[face_start:face_end]

            tex_vert_start = int(mj.mesh_texcoordadr[mj_mesh.id])
            tex_vert_end = tex_vert_start + int(mj.mesh_texcoordnum[mj_mesh.id])

            # MuJoCo stores vertices, normals and texcoords in independently-addressed blocks, with each face
            # carrying separate vertex/normal/texcoord index triplets. Split shared vertices so that every unique
            # (vertex, normal[, texcoord]) combination becomes a single trimesh vertex.
            index_faces = [faces.ravel(), norm_faces.ravel()]
            if tex_vert_start != -1:  # -1 means no texcoord
                tex_faces = mj.mesh_facetexcoord[face_start:face_end]
                # This slice is a view of MuJoCo-owned data; transformations create new arrays
                uv = mj.mesh_texcoord[tex_vert_start:tex_vert_end]
                has_explicit_texcoords = True
                index_faces.append(tex_faces.ravel())
            else:
                uv = None

            pairs = np.stack(index_faces, axis=1)  # (face_num * 3, 2 or 3)
            uniq, _, inv, _ = unique_rows(pairs)

            vertices = vertices[uniq[:, 0]]
            normals = normals[uniq[:, 1]]
            if uv is not None:
                uv = uv[uniq[:, 2]]
                uv[:, 1] = 1.0 - uv[:, 1]
            faces = inv.reshape(-1, 3).astype(np.int64)

            mesh_params = dict(vertices=vertices, faces=faces, vertex_normals=normals)
            gs_type = gs.GEOM_TYPE.MESH
            geom_data = None

            mesh_path_start = mj.mesh_pathadr[mj_mesh.id]
            if mesh_path_start >= 0:
                # MuJoCo mixes separators in the paths it stores on Windows, so the path is normalized to name the file as
                # every other asset does.
                mesh_path, *_ = mj.paths[mesh_path_start:].decode("utf-8").split("\x00")
                metadata["mesh_path"] = os.path.normpath(mesh_path)
            # MuJoCo moves the vertices of a mesh into a frame of its own as it compiles them, which the scale of the morph
            # then scales. A mesh stated in an MJCF given as text has no file.
            asset_file = metadata.get("mesh_path", xml_path)
            if os.path.isfile(asset_file):
                metadata["asset"] = mu.MjcfAsset(
                    asset_file,
                    mj_mesh.name,
                    scale=tuple((mj.mesh_scale[mj_mesh.id] * scale).tolist()),
                    pos=tuple((mj.mesh_pos[mj_mesh.id] * scale).tolist()),
                    quat=tuple(mj.mesh_quat[mj_mesh.id].tolist()),
                )
        case _:
            gs.logger.warning(f"Unsupported MJCF geom type '{mj_geom.type}'.")
            return []

    if mj_mat is not None:
        if is_2d_texture and not has_explicit_texcoords:
            render_size = geom_size[:2].copy()
            if mj_geom.type[0] in (
                mujoco.mjtGeom.mjGEOM_SPHERE,
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                mujoco.mjtGeom.mjGEOM_CYLINDER,
            ):
                render_size[1] = render_size[0]
            is_size_finite = render_size > 0

            object_xy = mesh_params["vertices"][:, :2].copy()
            if mj_geom.type[0] != mujoco.mjtGeom.mjGEOM_MESH:
                # Normalize finite primitive axes; true meshes and infinite plane axes remain spatial
                np.divide(object_xy, render_size, out=object_xy, where=is_size_finite)

            repeat = mj_mat.texrepeat.copy()
            if mj_geom.dataid[0] >= 0:
                # MuJoCo divides by geom size for every retained mesh dataid, including mesh-fitted primitives
                np.divide(repeat, render_size, out=repeat, where=is_size_finite)
            if mj_mat.texuniform[0]:
                # Spatial repetition includes the scale applied by the Genesis morph
                repeat *= np.where(is_size_finite, render_size, 1.0) * scale

            # MuJoCo's object-linear two-dimensional texture mapping
            #   s =  0.5 * repeat_x * x - 0.5
            #   t = -0.5 * repeat_y * y - 0.5
            uv = np.empty_like(object_xy)
            uv[:, 0] = 0.5 * repeat[0] * object_xy[:, 0] - 0.5
            uv[:, 1] = -0.5 * repeat[1] * object_xy[:, 1] - 0.5

            # Trimesh measures the vertical texture coordinate from the top edge
            uv[:, 1] = 1.0 - uv[:, 1]
        elif uv is not None and not is_2d_texture:
            uv = uv * mj_mat.texrepeat
    tmesh = trimesh.Trimesh(
        **mesh_params,
        visual=TextureVisuals(uv=uv, material=tmesh_mat),
        process=False,
    )
    info = {
        "type": gs_type,
        "pos": mj_geom.pos * scale,
        "quat": mj_geom.quat,
        "contype": mj_geom.contype[0],
        "conaffinity": mj_geom.conaffinity[0],
        "group": mj_geom.group[0],
        "data": geom_data,
        "friction": mj_geom.friction[0],
        # MuJoCo only applies torsional friction from condim 4 and rolling friction from condim 6 onward, and the
        # friction vector carries its defaults on every geom regardless, so the coefficients of a lower-condim geom
        # must parse as inert or the geom would resist spin or rolling that MuJoCo leaves free.
        "friction_torsional": mj_geom.friction[1] if mj_geom.condim[0] >= 4 else 0.0,
        "friction_rolling": mj_geom.friction[2] if mj_geom.condim[0] >= 6 else 0.0,
        "sol_params": np.concatenate((mj_geom.solref, mj_geom.solimp)),
    }
    g_infos = []
    if is_col:
        mesh = gs.Mesh.from_trimesh(tmesh, scale=scale, surface=gs.surfaces.Collision(), metadata=metadata.copy())
        g_infos.append({**info, "mesh": mesh})

    # Geometries of visual groups (0, 1 or 2) are rendered in accordance with MuJoCo, collision ones included
    if not is_col or info["group"] in (0, 1, 2):
        vmesh = gs.Mesh.from_trimesh(tmesh, scale=scale, surface=surface, metadata=metadata)
        g_infos.append({**info, "vmesh": vmesh, "contype": 0, "conaffinity": 0})

    return g_infos


def parse_geoms(mj, scale, surface, xml_path):
    links_g_info = [[] for _ in range(mj.nbody)]

    # Loop over all geometries sequentially
    for i_g in range(mj.ngeom):
        if mj.geom_bodyid[i_g] < 0:
            continue

        # Parse a given geometry as its collision and visual geometries
        g_infos = parse_geom(mj, i_g, scale, surface, xml_path)

        # Assign geoms to link
        link_idx = mj.geom_bodyid[i_g]
        links_g_info[link_idx] += g_infos

    return links_g_info


def parse_equalities(mj, scale):
    eqs_info = []
    for i_eq in range(mj.neq):
        mj_equality = mj.equality(i_eq)

        eq_info = dict()
        eq_info["name"] = mj_equality.name
        eq_info["data"] = mj.eq_data[i_eq]
        eq_info["sol_params"] = np.concatenate((mj.eq_solref[i_eq], mj.eq_solimp[i_eq]))

        objs_idx = [mj.eq_obj1id[i_eq], mj.eq_obj2id[i_eq]]
        if mj.eq_objtype[i_eq] == mujoco.mjtObj.mjOBJ_SITE:
            # Must convert site into relative link position because Genesis does not implement site abstraction
            name_objadr = mj.name_bodyadr
            sites_pos, sites_quat = [], []
            for i, site_idx in enumerate(objs_idx):
                objs_idx[i] = mj.site_bodyid[site_idx]
                sites_pos.append(mj.site_pos[site_idx])
                sites_quat.append(mj.site_quat[site_idx])
            if mj.eq_type[i_eq] == mujoco.mjtEq.mjEQ_WELD:
                eq_info["data"][:3], eq_info["data"][3:6] = (sites_pos[1], sites_pos[0])
                eq_info["data"][6:10] = gu.transform_quat_by_quat(gu.inv_quat(sites_quat[1]), sites_quat[0])
            else:
                eq_info["data"][:3], eq_info["data"][3:6] = (sites_pos[0], sites_pos[1])
        elif mj.eq_type[i_eq] == mujoco.mjtEq.mjEQ_JOINT:
            name_objadr = mj.name_jntadr
        elif mj.eq_objtype[i_eq] == mujoco.mjtObj.mjOBJ_BODY:
            name_objadr = mj.name_bodyadr
        else:
            gs.raise_exception(f"Unsupported MJCF equality object type: {mj.eq_objtype[i_eq]}")

        if mj.eq_type[i_eq] == mujoco.mjtEq.mjEQ_CONNECT:
            eq_info["type"] = gs.EQUALITY_TYPE.CONNECT
            eq_info["data"][:6] *= scale
        elif mj.eq_type[i_eq] == mujoco.mjtEq.mjEQ_WELD:
            eq_info["type"] = gs.EQUALITY_TYPE.WELD
            eq_info["data"][:6] *= scale
        elif mj.eq_type[i_eq] == mujoco.mjtEq.mjEQ_JOINT:
            eq_info["type"] = gs.EQUALITY_TYPE.JOINT
            follower_scale = scale if mj.jnt_type[objs_idx[0]] == mujoco.mjtJoint.mjJNT_SLIDE else 1.0
            driver_scale = (
                scale if objs_idx[1] >= 0 and mj.jnt_type[objs_idx[1]] == mujoco.mjtJoint.mjJNT_SLIDE else 1.0
            )

            # eq_data[0:5] stores a0..a4 in q_follower - q_follower0 = sum(a_k * (q_driver - q_driver0)^k).
            # A model scale transforms a_k to s_f * a_k / s_d**k, where s_f and s_d are scale for prismatic
            # coordinates and 1.0 for revolute coordinates.
            eq_info["data"][:5] *= follower_scale / driver_scale ** np.arange(5)
        else:
            gs.raise_exception(f"Unsupported MJCF equality type: {mj.eq_type[i_eq]}")

        objs_name = []
        for obj_idx in objs_idx:
            if obj_idx < 0:
                obj_name = None
            else:
                name_start = name_objadr[obj_idx]
                obj_name, *_ = mj.names[name_start:].decode("utf-8").split("\x00")
            objs_name.append(obj_name)
        eq_info["objs_name"] = tuple(objs_name)

        eqs_info.append(eq_info)

    return eqs_info
