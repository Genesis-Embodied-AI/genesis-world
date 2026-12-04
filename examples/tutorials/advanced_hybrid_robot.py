"""
An inflatable companion robot: the ragdoll of the MuJoCo humanoid with a big soft belly and soft shoes.

The belly is an MPM sphere around the trunk, and the shoes are an MPM shell around the feet (``link_shell``). Each
particle is attached to the link nearest to it, so that the skin follows the skeleton and the skeleton feels the weight
and the contacts of the skin.

Headless, the ragdoll collapses onto the floor and the script exits. With the viewer (-v), drag the ragdoll around
with the mouse, and press esc to quit.
"""

import argparse
import os

import genesis as gs
from genesis.utils.morph_generator import link_shell
from genesis.vis.keybindings import Key, KeyAction, Keybind


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Drag the ragdoll with the mouse in the viewer")
    parser.add_argument("-r", "--record", action="store_true", help="Record the scripted scenario to video")
    parser.add_argument("-c", "--cpu", action="store_true", help="Run on CPU instead of GPU")
    args = parser.parse_args()

    gs.init(backend=gs.cpu if args.cpu else gs.gpu, precision="32")

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1e-2,
            substeps=10,
        ),
        # The domain spans wherever the mouse may drag the ragdoll: a skin held at its boundary stretches the springs
        # attaching it without bound
        mpm_options=gs.options.MPMOptions(
            grid_density=24,
            lower_bound=(-4.0, -4.0, -0.15),
            upper_bound=(4.0, 4.0, 2.2),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(3.0, 2.0, 1.6),
            camera_lookat=(0.0, 0.0, 0.5),
            camera_fov=40,
        ),
        show_viewer=args.vis,
    )
    # The MuJoCo humanoid and its floor
    robot = scene.add_entity(
        morph=gs.morphs.MJCF(
            file="xml/humanoid.xml",
        ),
    )

    # An inflatable skin, light enough for the links to carry: a skin much heavier than its links makes them unstable
    # (see gs.options.Particle.stiffness)
    skin_material = gs.materials.MPM.Elastic(
        E=1e4,
        nu=0.3,
        rho=20.0,
    )
    skin_surface = gs.surfaces.Default(
        color=(0.96, 0.96, 0.96),
        opacity=0.5,
    )

    # A round soft belly around the trunk, each particle attached to the trunk link nearest to it
    trunk_links = [robot.get_link(name) for name in ("torso", "waist_lower", "pelvis")]
    belly_spec = gs.entities.MPM(
        morph=gs.morphs.Sphere(
            pos=(0.0, 0.0, 1.03),
            radius=0.33,
        ),
        material=skin_material,
        surface=skin_surface,
    )
    for link in trunk_links:
        belly_spec.select(gs.indices.Particle.nearest(trunk_links, link)).set_attached_link(link)
    scene.add_entity(spec=belly_spec)

    # Soft shoes, a shell around the feet
    feet_links = [robot.get_link(name) for name in ("foot_left", "foot_right")]
    shoes_spec = gs.entities.MPM(
        morph=link_shell(feet_links, thickness=0.04),
        material=skin_material,
        surface=skin_surface,
    )
    for link in feet_links:
        shoes_spec.select(gs.indices.Particle.nearest(feet_links, link)).set_attached_link(link)
    scene.add_entity(spec=shoes_spec)

    if args.vis:
        scene.viewer.add_plugin(
            gs.vis.viewer_plugins.MouseInteractionPlugin(
                use_force=True,
            ),
        )
    else:
        camera = scene.add_camera(
            res=(960, 720),
            pos=(3.0, 2.0, 1.6),
            lookat=(0.0, 0.0, 0.5),
            fov=40,
        )

    scene.build()

    if not args.vis:
        if args.record:
            camera.start_recording(save_to_filename="out/advanced_hybrid_robot.mp4", fps=30)
        horizon = 300 if "PYTEST_VERSION" not in os.environ else 5
        for i in range(horizon):
            scene.step()
            if args.record and i % 3 == 0:
                camera.render()
        if args.record:
            camera.stop_recording()
        return

    is_running = True

    def stop():
        nonlocal is_running
        is_running = False

    scene.viewer.register_keybinds(
        Keybind("quit", Key.ESCAPE, KeyAction.RELEASE, callback=stop),
    )
    while is_running and scene.viewer.is_alive():
        scene.step()


if __name__ == "__main__":
    main()
