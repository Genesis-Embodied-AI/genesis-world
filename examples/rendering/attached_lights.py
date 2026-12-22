"""A spot light held by a robot arm and a ball light floating above a box, following their links in every environment.

The ball light has a color of its own in each environment. Without the viewer, the arm sweeps its light over the box on
its own. With it, the keyboard teleoperates the arm of every environment at once, and the mouse drags the box of the
environment it points at:
Up / Down     - Move the hand away from / toward the viewer
Left / Right  - Move the hand left / right
K / J         - Move the hand up / down
N / M         - Turn the hand about its axis
T / G         - Tilt the hand up / down
Space         - Close the gripper while pressed
1 / 2         - Switch the light of the arm / of the box
C             - Draw a random color for the ball light of each environment
Backslash     - Reset the scene
Esc           - Quit
Left mouse    - Drag the box
"""

import argparse
import math
import os

import numpy as np

import genesis as gs
import genesis.utils.geom as gu
from genesis.vis.keybindings import Key, KeyAction, Keybind
from genesis.vis.viewer_plugins import MouseInteractionPlugin

DPOS = 0.004
DROT = 0.02
CAMERA_POS = (3.6, 0.0, 2.8)
CAMERA_LOOKAT = (0.0, 0.0, 0.0)
HAND_INIT_POS = (0.05, 0.0, 0.45)
BOX_SIZE = 0.05
BALL_RADIUS = 0.02
BALL_HEIGHT = 0.1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Show visualization GUI")
    parser.add_argument("-g", "--gpu", action="store_true", help="Run on GPU instead of CPU")
    parser.add_argument("-b", "--num-envs", type=int, default=4, help="Number of parallel environments")
    parser.add_argument("-r", "--record", action="store_true", help="Save a video of the headless run")
    args = parser.parse_args()

    gs.init(backend=gs.gpu if args.gpu else gs.cpu)

    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=CAMERA_POS,
            camera_lookat=CAMERA_LOOKAT,
        ),
        vis_options=gs.options.VisOptions(
            ambient_light=(0.03, 0.03, 0.03),
        ),
        show_viewer=args.vis,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(),
        surface=gs.surfaces.Rough(
            color=(0.5, 0.5, 0.5),
        ),
    )
    franka = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/franka_emika_panda/panda.xml",
            pos=(-0.45, 0.0, 0.0),
        ),
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
            pos=(0.15, 0.15, 0.5 * BOX_SIZE),
        ),
        surface=gs.surfaces.Default(
            color=(0.8, 0.8, 0.8),
        ),
    )
    # Obstacles casting shadows
    for y in (-0.25, 0.3):
        scene.add_entity(
            morph=gs.morphs.Cylinder(
                radius=0.03,
                height=0.2,
                pos=(0.3, y, 0.1),
            ),
            surface=gs.surfaces.Default(
                color=(0.6, 0.7, 0.9),
            ),
        )

    # Each light reaches its own environment alone, whose cell of the grid is wide enough for the light to fade out in.
    # The hand points along its +z axis, and a light along its own -z axis
    hand = franka.get_link("hand")
    arm_light = scene.add_light(
        gs.lights.SpotLight(
            intensity=1.0,
            inner_angle=15.0,
            outer_angle=30.0,
        ),
    )
    hand.attach_light(arm_light, pos=(0.07, 0.0, 0.05), quat=(0.0, 1.0, 0.0, 0.0))
    box_light = scene.add_light(
        gs.lights.AreaLight(
            intensity=gs.lights.Nit(200.0),
            shape=gs.lights.Sphere(
                radii=BALL_RADIUS,
            ),
        ),
    )
    box.base_link.attach_light(box_light, pos=(0.0, 0.0, BALL_HEIGHT))

    if args.vis:
        scene.viewer.add_plugin(MouseInteractionPlugin())
    cam = None
    if args.record:
        cam = scene.add_camera(
            res=(1280, 720),
            pos=CAMERA_POS,
            lookat=CAMERA_LOOKAT,
        )
    scene.build(n_envs=args.num_envs, env_spacing=(2.0, 2.0))
    if args.record:
        # The camera stands in the frame of environment 0, while the viewer centers the grid at its origin
        cam.set_pose(pos=CAMERA_POS - scene.envs_offset[0], lookat=CAMERA_LOOKAT - scene.envs_offset[0])

    n_colors = max(args.num_envs, 1)
    motors_dof = np.arange(franka.n_dofs - 2)
    fingers_dof = np.arange(franka.n_dofs - 2, franka.n_dofs)
    # The model drives the fingers through a tendon, which leaves them without gains of their own
    franka.set_dofs_kp(1000.0, fingers_dof)
    franka.set_dofs_kv(50.0, fingers_dof)
    target_pos = np.array(HAND_INIT_POS)
    # The hand points down
    target_quat = np.array((0.0, 1.0, 0.0, 0.0))
    is_running = True

    def solve_arm():
        # The same target in every environment
        pos, quat = target_pos, target_quat
        if args.num_envs > 0:
            pos, quat = np.tile(pos, (args.num_envs, 1)), np.tile(quat, (args.num_envs, 1))
        return franka.inverse_kinematics(link=hand, pos=pos, quat=quat, dofs_idx_local=motors_dof)[..., motors_dof]

    def move(dpos):
        target_pos[:] += dpos

    def rotate(drot):
        target_quat[:] = gu.transform_quat_by_quat(gu.xyz_to_quat(np.array(drot)), target_quat)

    def toggle_gripper(close):
        franka.control_dofs_position(0.0 if close else 0.04, fingers_dof)

    def switch(light):
        light.set_dimmer(1.0 - light.get_dimmer())

    def draw_colors():
        colors = np.random.uniform(0.1, 1.0, (n_colors, 3))
        box_light.set_color(colors if args.num_envs > 0 else colors[0])

    def reset():
        scene.reset()
        target_pos[:] = HAND_INIT_POS
        target_quat[:] = (0.0, 1.0, 0.0, 0.0)
        franka.set_dofs_position(solve_arm(), motors_dof)
        toggle_gripper(False)
        draw_colors()

    def stop():
        nonlocal is_running
        is_running = False

    if args.vis:
        scene.viewer.register_keybinds(
            Keybind("move_away", Key.UP, KeyAction.HOLD, callback=move, args=((-DPOS, 0.0, 0.0),)),
            Keybind("move_toward", Key.DOWN, KeyAction.HOLD, callback=move, args=((DPOS, 0.0, 0.0),)),
            Keybind("move_left", Key.LEFT, KeyAction.HOLD, callback=move, args=((0.0, -DPOS, 0.0),)),
            Keybind("move_right", Key.RIGHT, KeyAction.HOLD, callback=move, args=((0.0, DPOS, 0.0),)),
            Keybind("move_up", Key.K, KeyAction.HOLD, callback=move, args=((0.0, 0.0, DPOS),)),
            Keybind("move_down", Key.J, KeyAction.HOLD, callback=move, args=((0.0, 0.0, -DPOS),)),
            Keybind("turn_ccw", Key.N, KeyAction.HOLD, callback=rotate, args=((0.0, 0.0, DROT),)),
            Keybind("turn_cw", Key.M, KeyAction.HOLD, callback=rotate, args=((0.0, 0.0, -DROT),)),
            Keybind("tilt_up", Key.T, KeyAction.HOLD, callback=rotate, args=((0.0, -DROT, 0.0),)),
            Keybind("tilt_down", Key.G, KeyAction.HOLD, callback=rotate, args=((0.0, DROT, 0.0),)),
            Keybind("close_gripper", Key.SPACE, KeyAction.PRESS, callback=toggle_gripper, args=(True,)),
            Keybind("open_gripper", Key.SPACE, KeyAction.RELEASE, callback=toggle_gripper, args=(False,)),
            Keybind("switch_arm_light", Key._1, KeyAction.PRESS, callback=switch, args=(arm_light,)),
            Keybind("switch_box_light", Key._2, KeyAction.PRESS, callback=switch, args=(box_light,)),
            Keybind("draw_colors", Key.C, KeyAction.PRESS, callback=draw_colors),
            Keybind("reset_scene", Key.BACKSLASH, KeyAction.RELEASE, callback=reset),
            Keybind("quit", Key.ESCAPE, KeyAction.RELEASE, callback=stop),
        )
        horizon = math.inf
    else:
        horizon = 400 if "PYTEST_VERSION" not in os.environ else 5

    reset()
    if args.record:
        os.makedirs("out", exist_ok=True)
        cam.start_recording("out/attached_lights.mp4", fps=60)
    step = 0
    while is_running and step < horizon:
        if not args.vis:
            target_pos[1] = HAND_INIT_POS[1] + 0.25 * np.sin(2.0 * np.pi * step / 200)
        franka.control_dofs_position(solve_arm(), motors_dof)
        scene.step()
        if args.record:
            cam.render()
        step += 1
    if args.record:
        cam.stop_recording()


if __name__ == "__main__":
    main()
