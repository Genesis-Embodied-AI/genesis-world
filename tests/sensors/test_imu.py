import numpy as np
import pytest
import torch

import genesis as gs
import genesis.utils.geom as gu

from ..utils.assertions import assert_allclose, assert_equal


@pytest.mark.required
@pytest.mark.parametrize("n_envs", [0, 2])
def test_sensor(free_box, show_viewer, tol, n_envs):
    GRAVITY = -10.0
    DT = 1e-2
    BIAS = (0.1, 0.2, 0.3)
    DELAY_STEPS = 2
    MAG_FIELD = (0.3, 0.1, 0.5)  # arbitrary world magnetic field

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            substeps=1,
            gravity=(0.0, 0.0, GRAVITY),
        ),
        profiling_options=gs.options.ProfilingOptions(
            show_FPS=False,
        ),
        show_viewer=show_viewer,
    )

    scene.add_entity(gs.morphs.Plane())

    box = scene.add_entity(
        gs.morphs.MJCF(
            file=free_box((0.05, 0.05, 0.05), 600),
            pos=(0.0, 0.0, 0.2),
            align=False,
            default_armature=0.0,
        ),
    )

    imu = box.add_sensor(
        gs.sensors.IMU(
            magnetic_field=MAG_FIELD,
        )
    )
    imu_delayed = box.add_sensor(
        gs.sensors.IMU(
            delay=DT * DELAY_STEPS,
            magnetic_field=MAG_FIELD,
        )
    )
    imu_coupled = box.add_sensor(
        gs.sensors.IMU(
            acc_cross_axis_coupling=0.1,
            gyro_cross_axis_coupling=0.1,
            mag_cross_axis_coupling=0.1,
            magnetic_field=MAG_FIELD,
        )
    )
    imu_noisy = box.add_sensor(
        gs.sensors.IMU(
            acc_cross_axis_coupling=0.01,
            gyro_cross_axis_coupling=(0.02, 0.03, 0.04),
            mag_cross_axis_coupling=0.01,
            acc_noise=(0.01, 0.01, 0.01),
            gyro_noise=(0.01, 0.01, 0.01),
            mag_noise=(0.01, 0.01, 0.01),
            acc_random_walk=(0.001, 0.001, 0.001),
            gyro_random_walk=(0.001, 0.001, 0.001),
            mag_random_walk=(0.001, 0.001, 0.001),
            delay=DT,
            magnetic_field=MAG_FIELD,
            jitter=DT * 0.1,
        )
    )

    scene.build(n_envs=n_envs)

    # box is in freefall
    for _ in range(10):
        scene.step()

    # IMU should calculate "classical linear acceleration" using the local frame without accounting for gravity
    # acc_classical_lin_z = - theta_dot ** 2 - cos(theta) * g
    assert_allclose(imu.read().lin_acc, 0.0, tol=tol)
    assert_allclose(imu.read().ang_vel, 0.0, tol=tol)
    assert_allclose(imu.read().mag, MAG_FIELD, tol=tol)
    assert_allclose(imu_noisy.read().lin_acc, 0.0, tol=1e-1)
    assert_allclose(imu_noisy.read().ang_vel, 0.0, tol=1e-1)
    assert_allclose(imu_noisy.read().mag, MAG_FIELD, tol=1e-1)

    # shift COM to induce angular velocity
    box.set_links_COM([0.05, 0.05, 0.05])

    # update noise and bias for accelerometer, gyroscope and magnetometer
    imu_noisy.set_noise((0.01, 0.01, 0.01, 0.02, 0.02, 0.02, 0.05, 0.05, 0.05))
    imu_noisy.set_bias((0.01, 0.01, 0.01, 0.02, 0.02, 0.02, 0.05, 0.05, 0.05))
    imu_noisy.set_jitter(0.001)

    for _ in range(10 - DELAY_STEPS):
        scene.step()

    true_imu_delayed_reading = imu_delayed.read_ground_truth()

    for _ in range(DELAY_STEPS):
        scene.step()

    assert_equal(imu_delayed.read().lin_acc, true_imu_delayed_reading.lin_acc)
    assert_equal(imu_delayed.read().ang_vel, true_imu_delayed_reading.ang_vel)
    assert_equal(imu_delayed.read().mag, true_imu_delayed_reading.mag)

    # check that position offset affects linear acceleration
    imu.set_pos_offset((0.5, 0.0, 0.0))
    lin_acc_no_offset = imu.read().lin_acc
    scene.step()
    lin_acc_with_offset = imu.read().lin_acc
    with np.testing.assert_raises(AssertionError):
        assert_allclose(lin_acc_no_offset, lin_acc_with_offset, atol=0.2)
    imu.set_pos_offset((0.0, 0.0, 0.0))

    # let box collide with ground
    for _ in range(20):
        scene.step()

    assert_equal(imu.read_ground_truth().lin_acc, imu_delayed.read_ground_truth().lin_acc)
    assert_equal(imu.read_ground_truth().ang_vel, imu_delayed.read_ground_truth().ang_vel)
    assert_equal(imu.read_ground_truth().mag, imu_delayed.read_ground_truth().mag)

    with np.testing.assert_raises(AssertionError, msg="Angular velocity should not be zero due to COM shift"):
        assert_allclose(imu.read_ground_truth().ang_vel, 0.0, tol=tol)

    for data, data_coupled in zip(imu.read(), imu_coupled.read()):
        assert_allclose(data_coupled - data, 0.1 * (data.sum(dim=-1, keepdim=True) - data), tol=tol)

    envs_idx = [0] if n_envs else None
    imu_coupled.set_acc_cross_axis_coupling(cross_axis_coupling=0.2, envs_idx=envs_idx)
    imu_coupled.set_gyro_cross_axis_coupling(cross_axis_coupling=np.array(0.2), envs_idx=envs_idx)
    imu_coupled.set_mag_cross_axis_coupling(
        cross_axis_coupling=torch.full((3,), 0.2, dtype=gs.tc_float, device=gs.device), envs_idx=envs_idx
    )
    with pytest.raises(gs.GenesisException):
        imu_coupled.set_acc_cross_axis_coupling(cross_axis_coupling=(0.2, 0.2))
    scene.step()
    coupling = torch.full((max(n_envs, 1), 1), 0.1, dtype=gs.tc_float, device=gs.device)
    coupling[0] = 0.2
    for data, data_coupled in zip(imu.read(), imu_coupled.read()):
        assert_allclose(data_coupled - data, coupling * (data.sum(dim=-1, keepdim=True) - data), tol=tol)

    with np.testing.assert_raises(AssertionError, msg="Delayed accl data should not be equal to the ground truth data"):
        assert_equal(imu_delayed.read().lin_acc - imu_delayed.read_ground_truth().lin_acc, 0.0)

    with np.testing.assert_raises(AssertionError, msg="Delayed mag data should not be equal to the ground truth data"):
        assert_equal(imu_delayed.read().mag - imu_delayed.read_ground_truth().mag, 0.0)

    box.set_links_COM([0.0, 0.0, 0.0])
    box.set_quat((0.0, 0.0, 0.0, 1.0))  # pi rotation around z-axis

    # wait for the box to be stationary on ground
    for _ in range(50):
        scene.step()

    assert_allclose(imu.read().lin_acc, (0.0, 0.0, -GRAVITY), tol=5e-6)
    assert_allclose(imu.read().ang_vel, (0.0, 0.0, 0.0), tol=1e-5)
    assert_allclose(imu.read().mag, (-MAG_FIELD[0], -MAG_FIELD[1], MAG_FIELD[2]), tol=tol)

    # Rotate IMU +90 deg around the link's X axis (sensor_quat = link * offset): sensor +Y points along link +Z (world
    # +Z), so proper acceleration stays along +Y regardless of the link's 180 deg Z rotation, and sensor +Z points along
    # link -Y (world +Y).
    imu.set_quat_offset(gu.euler_to_quat((90.0, 0.0, 0.0)))
    scene.step()
    assert_allclose(imu.read().lin_acc, (0.0, -GRAVITY, 0.0), tol=5e-6)
    assert_allclose(imu.read().mag, (-MAG_FIELD[0], MAG_FIELD[2], MAG_FIELD[1]), tol=tol)

    imu.set_acc_cross_axis_coupling((0.0, 1.0, 0.0))
    scene.step()
    assert_allclose(imu.read().lin_acc, -GRAVITY, tol=5e-6)

    # Compose a two-axis mount offset on a generally rotated spinning link (link * offset != offset * link) and verify
    # angular velocity and magnetic field in the sensor frame.
    imu.set_acc_cross_axis_coupling((0.0, 0.0, 0.0))
    scene.reset()
    offset_quat = torch.as_tensor(gu.euler_to_quat((-90.0, 0.0, 90.0)), dtype=gs.tc_float, device=gs.device)
    box.set_quat(gu.euler_to_quat((30.0, -45.0, 60.0)))
    box.set_dofs_velocity((1.0, 2.0, 3.0), dofs_idx_local=slice(3, None))
    imu.set_quat_offset(offset_quat)
    scene.step()
    link_quat = box.get_quat()
    sensor_quat = gu.transform_quat_by_quat(offset_quat.expand_as(link_quat), link_quat)
    mag_world = torch.as_tensor(MAG_FIELD, dtype=gs.tc_float, device=gs.device).expand((*link_quat.shape[:-1], 3))
    assert_allclose(imu.read_ground_truth().ang_vel, gu.inv_transform_by_quat(box.get_ang(), sensor_quat), tol=tol)
    assert_allclose(imu.read_ground_truth().mag, gu.inv_transform_by_quat(mag_world, sensor_quat), tol=tol)

    imu.set_quat_offset((1.0, 0.0, 0.0, 0.0))
    scene.reset()

    # Free-falling spinning and translating symmetric box: proper acceleration at the COM is zero.
    box.set_dofs_velocity((1.0, -2.0, 3.0, 4.0, 5.0, 6.0))
    if n_envs > 0:
        imu_delayed.set_jitter(DT, envs_idx=1)
    mags_gt, mags_read = [], []
    for _ in range(5):
        scene.step()
        mags_gt.append(imu_delayed.read_ground_truth().mag)
        mags_read.append(imu_delayed.read().mag)
    assert_allclose(imu.read_ground_truth().lin_acc, 0.0, tol=tol)
    assert_allclose(box.get_links_acc(), (0.0, 0.0, GRAVITY), tol=tol)
    # The magnetic field rotates in the frame of the spinning box, so that a read one step late differs from one on
    # time. A jittered read is late with probability 1/2, so that no late read among these has a probability below 1e-8.
    if n_envs > 0:
        for _ in range(25):
            scene.step()
            mags_gt.append(imu_delayed.read_ground_truth().mag)
            mags_read.append(imu_delayed.read().mag)
        mag_gt, mag_read = torch.stack(mags_gt), torch.stack(mags_read)
        assert_equal(mag_read[DELAY_STEPS:, 0], mag_gt[:-DELAY_STEPS, 0])
        mag_read_jittered = mag_read[DELAY_STEPS + 1 :, 1]
        is_on_time = (mag_read_jittered - mag_gt[1:-DELAY_STEPS, 1]).abs().amax(dim=-1) < gs.EPS
        is_late = (mag_read_jittered - mag_gt[: -DELAY_STEPS - 1, 1]).abs().amax(dim=-1) < gs.EPS
        assert (is_on_time | is_late).all()
        assert (is_late & ~is_on_time).any()
    scene.reset()

    # Symmetric box spinning about its y axis under a thrust and a torque fixed in its frame: an IMU at a mounting
    # offset r measures the thrust acceleration plus alpha x r + w x (w x r), with the angular velocity w the step
    # starts with. Spin and torque share the y axis, which the rotation leaves fixed, so w and alpha read the same in
    # world and link coordinates.
    THRUST = 9.0
    POS_OFFSET = (0.5, -0.2, 0.1)
    imu.set_pos_offset(POS_OFFSET)
    box.set_dofs_velocity((0.0, 0.0, 0.0, 0.0, 6.0, 0.0))
    offset = torch.tensor(POS_OFFSET, dtype=gs.tc_float, device=gs.device)
    thrust_acc = torch.tensor((0.0, 0.0, THRUST), dtype=gs.tc_float, device=gs.device) / box.get_mass()[..., None]
    for _ in range(3):
        ang_vel = box.get_ang()
        box.apply_links_external_wrench(
            force=(0.0, 0.0, THRUST),
            torque=(0.0, 0.01, 0.0),
            ref=gs.link_ref_frame.link_COM,
            local=True,
        )
        scene.step()
        ang_acc = box.get_links_acc_ang()[..., 0, :]
        centripetal_acc = torch.linalg.cross(ang_vel, torch.linalg.cross(ang_vel, offset.expand_as(ang_vel)))
        expected_lin_acc = thrust_acc + torch.linalg.cross(ang_acc, offset.expand_as(ang_acc)) + centripetal_acc
        assert_allclose(imu.read_ground_truth().lin_acc, expected_lin_acc, tol=tol)
    imu.set_pos_offset((0.0, 0.0, 0.0))
    scene.reset()

    assert_allclose(imu.read().lin_acc, 0.0, tol=gs.EPS)  # biased, but cache hasn't been updated yet
    assert_allclose(imu_delayed.read().lin_acc, 0.0, tol=gs.EPS)
    assert_allclose(imu_noisy.read().ang_vel, 0.0, tol=gs.EPS)
    assert_allclose(imu_noisy.read().mag, 0.0, tol=gs.EPS)  # biased

    imu.set_bias(BIAS + 2 * (0.0, 0.0, 0.0), envs_idx=envs_idx)
    scene.step()
    assert_allclose(imu.read(envs_idx).lin_acc, BIAS, tol=tol)
    assert_allclose(imu.read().mag, MAG_FIELD, tol=tol)
    if n_envs > 0:
        assert_allclose(imu.read(1).lin_acc, 0.0, tol=tol)


@pytest.mark.parametrize("n_envs", [0, pytest.param(2, marks=pytest.mark.required)])
def test_lone_sensor_resolution_and_offset_setter(show_viewer, n_envs):
    # IMU with only `*_resolution` set (no other noise/delay) returns acceleration components quantized to that
    # resolution. Being the only sensor of its class, this scene also covers the per-sensor metadata tables in the
    # configuration where a single entry spans the whole batch.
    GRAVITY = -10.0
    RESOLUTION = 0.5
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=(0.0, 0.0, GRAVITY),
        ),
        profiling_options=gs.options.ProfilingOptions(
            show_FPS=False,
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    box = scene.add_entity(
        gs.morphs.Box(
            size=(0.1, 0.1, 0.1),
            pos=(0.0, 0.0, 0.05),
        ),
    )
    imu = box.add_sensor(
        gs.sensors.IMU(
            acc_resolution=RESOLUTION,
        ),
    )
    scene.build(n_envs=n_envs)
    # Step until the contact force balances gravity: a free-falling sensor reads zero, which quantizes trivially
    for _ in range(8):
        scene.step()

    measured = imu.read().lin_acc
    remainders = (measured / RESOLUTION) - torch.round(measured / RESOLUTION)
    assert_allclose(remainders, 0.0, tol=gs.EPS)

    # At rest the accelerometer measures proper acceleration, i.e. gravity reversed and expressed in the sensor frame,
    # so rotating the sensor frame by 90 degrees about X moves it from +Z to +Y.
    assert_allclose(imu.read().lin_acc, (0.0, 0.0, -GRAVITY), tol=RESOLUTION)
    imu.set_quat_offset(gu.euler_to_quat((90.0, 0.0, 0.0)))
    scene.step()
    assert_allclose(imu.read().lin_acc, (0.0, -GRAVITY, 0.0), tol=RESOLUTION)
