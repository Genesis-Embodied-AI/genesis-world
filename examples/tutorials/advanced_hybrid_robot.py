"""
An inflatable companion robot: the ragdoll of the MuJoCo humanoid with a soft belly and soft mitts.

The belly and the hands are MPM entities sampled from shells around links of the skeleton (``link_shell``), each
particle attached to the link nearest to it, so that the skin follows the skeleton and the skeleton feels the weight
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
        mpm_options=gs.options.MPMOptions(
            grid_density=32,
            lower_bound=(-1.5, -1.5, -0.15),
            upper_bound=(1.5, 1.5, 1.9),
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

    # A big soft belly around the trunk and soft mitts around the hands, each particle attached to the link nearest to it
    for links_name, thickness in ((("torso", "waist_lower", "pelvis"), 0.12), (("hand_left", "hand_right"), 0.05)):
        links = [robot.get_link(name) for name in links_name]
        skin_spec = gs.entities.MPM(
            morph=link_shell(links, thickness=thickness),
            material=gs.materials.MPM.Elastic(
                E=1e4,
                nu=0.3,
                rho=100.0,
            ),
            surface=gs.surfaces.Default(
                color=(0.96, 0.96, 0.96),
                opacity=0.5,
            ),
        )
        for link in links:
            skin_spec.select(gs.indices.Particle.nearest(links, link)).set_attached_link(link)
        scene.add_entity(spec=skin_spec)

    if args.vis:
        scene.viewer.add_plugin(
            gs.vis.viewer_plugins.MouseInteractionPlugin(),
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
    while is_running:
        scene.step()


if __name__ == "__main__":
    main()
