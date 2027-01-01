import numpy as np
import pytest

import genesis as gs

from ..utils.assertions import assert_allclose


@pytest.mark.parametrize("n_envs", [0, pytest.param(2, marks=pytest.mark.required)])
@pytest.mark.parametrize(
    "muscle_material, use_implicit_solver",
    [
        (gs.materials.MPM.Muscle, False),
        (gs.materials.MPM.Muscle, True),
        (gs.materials.FEM.Muscle, False),
        (gs.materials.FEM.Muscle, True),
    ],
)
def test_muscle(n_envs, muscle_material, use_implicit_solver, show_viewer):
    is_mpm_implicit = muscle_material is gs.materials.MPM.Muscle and use_implicit_solver
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-2 if is_mpm_implicit else 5e-4,
            substeps=1 if is_mpm_implicit else 10,
        ),
        mpm_options=gs.options.MPMOptions(
            lower_bound=(-1.0, -1.0, -0.2),
            upper_bound=(1.0, 1.0, 1.0),
            use_implicit_solver=use_implicit_solver,
        ),
        fem_options=gs.options.FEMOptions(
            use_implicit_solver=use_implicit_solver,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.0, -0.6, 0.5),
            camera_lookat=(0.0, 0.0, 0.05),
            camera_fov=40,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(),
        material=gs.materials.Rigid(
            coup_friction=5.0,
        ),
    )
    # The tetrahedralization is refined, surface included, so that every muscle group spans many tetrahedra. Its
    # well-shaped tetrahedra keep the explicit FEM integration stable at the substep MPM needs.
    box = scene.add_entity(
        morph=gs.morphs.Box(
            nobisect=False,
            maxvolume=2e-5,
            pos=(0.0, 0.0, 0.05),
            size=(0.1, 0.5, 0.1),
        ),
        material=muscle_material(
            E=5e5,
            nu=0.45,
            rho=10000.0,
            n_groups=4,
        ),
    )
    scene.build(n_envs=n_envs)

    is_mpm = isinstance(box.material, gs.materials.MPM.Muscle)
    get_pos = box.get_particles_pos if is_mpm else box.get_verts_pos
    pos = get_pos() if n_envs == 0 else get_pos()[0]
    if not is_mpm:
        pos = pos[box.get_el2v()].mean(1)

    # Four groups: upper or lower part of the body, fore or hind part
    pos_min, pos_max = pos.amin(0), pos.amax(0)
    is_lower = pos[:, 2] <= pos_min[2] + 0.3 * (pos_max[2] - pos_min[2])
    is_hind = pos[:, 1] >= pos_min[1] + 0.6 * (pos_max[1] - pos_min[1])
    box.set_muscle(muscle_group=2 * is_lower + is_hind, muscle_direction=(0.0, 1.0, 0.0))

    # The implicit solver settles onto the plane first, whose contact holds it at its softness below sampling height
    if is_mpm_implicit:
        for _ in range(20):
            scene.step()
    pos_init = get_pos()
    for i in range(50):
        actu_active = 0.5 + np.sin(0.005 * np.pi * i)
        if is_mpm_implicit and n_envs == 2:
            # Implicit MPM clamps negative actuation to zero so fiber energy stays convex; env 1 tests this directly
            box.set_actuation(([0.0, 0.0, 0.0, actu_active], [-1.0, -1.0, -1.0, actu_active]))
        else:
            box.set_actuation([0.0, 0.0, 0.0, actu_active])
        scene.step()
    pos = get_pos()

    # Contracting the lower hind fibers along the body axis shortens the body, and bends its hind part upward off the
    # plane, which raises its center of mass
    length_init = pos_init[..., 1].amax(-1) - pos_init[..., 1].amin(-1)
    length = pos[..., 1].amax(-1) - pos[..., 1].amin(-1)
    if is_mpm_implicit and n_envs == 2:
        assert_allclose(length[0], length[1], atol=5e-3)
    assert (length < length_init - 5e-3).all()
    assert (pos[..., 2].mean(-1) > pos_init[..., 2].mean(-1) + 5e-4).all()
    assert (pos[..., 2] > -gs.EPS).all()
