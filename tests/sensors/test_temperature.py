import pytest
import torch

import genesis as gs
from genesis.engine.render_context import DynamicMesh

from ..utils.assertions import assert_allclose, assert_equal


@pytest.mark.parametrize("n_envs", [0, pytest.param(2, marks=pytest.mark.required)])
def test_grid_sensor_contact_and_reset(show_viewer, tol, n_envs):
    BOX_SIZE = 0.06
    PLATFORM_SIZE = 0.2
    FAR_POS = (PLATFORM_SIZE * 1.5, PLATFORM_SIZE * 1.5, PLATFORM_SIZE * 1.5)
    GRID_SIZE = (3, 3, 1)
    GRID_CENTER = (GRID_SIZE[0] // 2, GRID_SIZE[1] // 2, GRID_SIZE[2] // 2)
    BASE_TEMP = 22.0
    DIFF_TEMP = 0.5

    scene = gs.Scene(show_viewer=show_viewer)
    scene.add_entity(gs.morphs.Plane())
    platform = scene.add_entity(
        gs.morphs.Box(
            size=(PLATFORM_SIZE, PLATFORM_SIZE, PLATFORM_SIZE),
            pos=(0.0, 0.0, PLATFORM_SIZE / 2),
            fixed=True,
        ),
        name="platform",
    )
    hot_box = scene.add_entity(
        gs.morphs.Box(
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
            pos=(0.0, 0.0, PLATFORM_SIZE + BOX_SIZE / 2),
        ),
        name="hot_box",
    )
    cold_box = scene.add_entity(
        gs.morphs.Box(
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
            pos=FAR_POS,
        ),
    )
    TemperatureProperties = gs.sensors.TemperatureProperties
    sensor = platform.add_sensor(
        gs.sensors.TemperatureGrid(
            ambient_temperature=BASE_TEMP,
            convection_coefficient=200.0,
            simulate_all_link_temperatures=False,
            draw_debug=True,
            grid_size=GRID_SIZE,
            properties_dict={
                gs.indices.Entity.named("platform"): TemperatureProperties(
                    base_temperature=BASE_TEMP,
                    conductivity=400.0,
                    density=2000.0,
                    specific_heat=1.0,
                    emissivity=0.95,
                ),
                gs.indices.Entity.named("hot_box"): TemperatureProperties(
                    base_temperature=BASE_TEMP + 100.0,
                    conductivity=200.0,
                    density=3000.0,
                    specific_heat=1.0,
                    emissivity=0.1,
                ),
            },
            # should apply to the cold box
            default_properties=TemperatureProperties(
                base_temperature=BASE_TEMP - 100.0,
                conductivity=150.0,
                density=8000.0,
                specific_heat=1.0,
                emissivity=0.2,
            ),
        )
    )
    with pytest.raises(gs.GenesisException, match="is attached to an entity"):
        scene.add_sensor(gs.sensors.TemperatureGrid())
    scene.build(n_envs=n_envs)

    # After build, all cells at base temperature
    assert_allclose(sensor.read_ground_truth(), BASE_TEMP, tol=tol)
    assert_allclose(sensor.read(), BASE_TEMP, tol=tol)

    # Hot box on center
    hot_box.set_pos((0.0, 0.0, PLATFORM_SIZE + BOX_SIZE / 2))
    for _ in range(50):
        scene.step()
    data = sensor.read()
    assert (data > BASE_TEMP + DIFF_TEMP).all(), f"Hot box should have heated the grid by at least {DIFF_TEMP} C"
    assert (data[..., GRID_CENTER[0], GRID_CENTER[1], GRID_CENTER[2]] > data[0, 0, 0]).all(), (
        "Center cell should be hotter than corner"
    )
    # The marker of the grid draws the top face of every cell, the hotter cells redder
    (cells_marker,) = (shape for shape in scene.sim.render_context.get_markers() if isinstance(shape, DynamicMesh))
    center_cell_idx = (GRID_CENTER[0] * GRID_SIZE[1] + GRID_CENTER[1]) * GRID_SIZE[2] + GRID_CENTER[2]
    assert (cells_marker.colors[:, 4 * center_cell_idx, 0] > cells_marker.colors[:, 0, 0]).all()

    # Reset: exactly base temperature everywhere
    scene.reset()
    assert_allclose(sensor.read_ground_truth(), BASE_TEMP, tol=tol)
    assert_allclose(sensor.read(), BASE_TEMP, tol=tol)

    # Cold box on center
    hot_box.set_pos(FAR_POS)
    cold_box.set_pos((0.0, 0.0, PLATFORM_SIZE + BOX_SIZE / 2))
    for _ in range(50):
        scene.step()
    data = sensor.read()
    assert (data < BASE_TEMP - DIFF_TEMP).all(), f"Cold box should have cooled the grid by at least {DIFF_TEMP} C"
    assert (data[..., GRID_CENTER[0], GRID_CENTER[1], GRID_CENTER[2]] < data[0, 0, 0]).all(), (
        "Center cell should be colder than corner"
    )

    # Move both away; step until grid returns near base
    hot_box.set_pos(FAR_POS)
    cold_box.set_pos((-FAR_POS[0], -FAR_POS[1], FAR_POS[2]))
    for _ in range(150):
        scene.step()
    data = sensor.read()
    assert_allclose(data, BASE_TEMP, tol=5e-2)


@pytest.mark.parametrize("n_envs", [0, pytest.param(2, marks=pytest.mark.required)])
def test_grid_link_heat_exchange(show_viewer, tol, n_envs):
    BOX_SIZE = 0.06
    BASE_TEMP = 22.0
    HOT_BASE = BASE_TEMP + 80.0
    COLD_BASE = BASE_TEMP - 80.0

    scene = gs.Scene(show_viewer=show_viewer)
    scene.add_entity(gs.morphs.Plane())
    hot_box = scene.add_entity(
        gs.morphs.Box(
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
            pos=(0.0, 0.0, BOX_SIZE),
        ),
        name="hot_box",
    )
    cold_box = scene.add_entity(
        gs.morphs.Box(
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
            pos=(0.0, 0.0, BOX_SIZE * 2 + 0.001),
        ),
        name="cold_box",
    )
    sensor1 = hot_box.add_sensor(
        gs.sensors.TemperatureGrid(
            grid_size=(1, 1, 1),
            ambient_temperature=BASE_TEMP,
            properties_dict={
                gs.indices.Entity.named("hot_box"): gs.sensors.TemperatureProperties(
                    base_temperature=HOT_BASE,
                    conductivity=200.0,
                    density=2000.0,
                    specific_heat=1.0,
                    emissivity=0.1,
                ),
            },
            simulate_all_link_temperatures=True,
        )
    )
    sensor2 = cold_box.add_sensor(
        gs.sensors.TemperatureGrid(
            grid_size=(1, 1, 1),
            properties_dict={
                gs.indices.Entity.named("cold_box"): gs.sensors.TemperatureProperties(
                    base_temperature=COLD_BASE,
                    conductivity=200.0,
                    density=2000.0,
                    specific_heat=1.0,
                    emissivity=0.1,
                ),
            },
        )
    )
    scene.build(n_envs=n_envs)

    link_temps = sensor1.link_temperatures  # (n_envs, n_links)

    assert_equal(link_temps[..., hot_box.base_link_idx], HOT_BASE)
    assert_equal(link_temps[..., cold_box.base_link_idx], COLD_BASE)

    cold_box.set_pos((0.0, 0.0, BOX_SIZE / 2))
    for _ in range(100):
        scene.step()

    link_temps = sensor1.link_temperatures
    assert (link_temps[..., hot_box.base_link_idx] < HOT_BASE - 1.0).all(), "Hot box link should have cooled"
    assert (link_temps[..., cold_box.base_link_idx] > COLD_BASE + 1.0).all(), "Cold box link should have heated up"

    assert_allclose(torch.mean(sensor1.read()), link_temps[..., hot_box.base_link_idx], tol=2e-2)
    assert_allclose(torch.mean(sensor2.read()), link_temps[..., cold_box.base_link_idx], tol=2e-2)

    # Reset restores both per-link temperatures and sensor grids to their material base temperatures
    scene.reset()
    link_temps_reset = sensor1.link_temperatures
    assert_equal(link_temps_reset[..., hot_box.base_link_idx], HOT_BASE)
    assert_equal(link_temps_reset[..., cold_box.base_link_idx], COLD_BASE)
    assert_equal(sensor1.read(), HOT_BASE)
    assert_equal(sensor2.read(), COLD_BASE)


@pytest.mark.required
def test_insulated_heat_diffusion(show_viewer, tol):
    DT = 0.01
    SIZE = (0.24, 0.2, 0.12)
    MATERIAL = gs.sensors.TemperatureProperties(
        base_temperature=0.0,
        conductivity=100.0,
        density=1000.0,
        specific_heat=1.0,
        emissivity=0.0,
    )
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, 0.0),
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.25, -0.5, 0.72),
            camera_lookat=(0.25, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    # The same heat flux raises a full-depth cell by one degree and a half-depth cell by two.
    flux = SIZE[2] * MATERIAL.density * MATERIAL.specific_heat / DT
    uniform_flux = (((flux,),),)
    checkerboard = (((flux, 0.0), (0.0, flux)), ((0.0, flux), (flux, 0.0)))
    stripes = (((2 * flux,), (flux,), (0.0,)),) * 3
    grids = (((1, 1, 1), uniform_flux), ((2, 2, 2), checkerboard), ((3, 3, 1), stripes))
    sensors = []
    for i_box, (shape, heat) in enumerate(grids):
        # Show the cells alone. Their top faces coincide with the box and would flicker.
        box = scene.add_entity(
            spec=gs.entities.Rigid(
                morph=gs.morphs.Box(
                    pos=(0.25 * i_box, 0.0, 0.0),
                    size=SIZE,
                    visualization=False,
                ),
                vis=gs.options.EntityVisOptions(
                    debug=False,
                ),
            ),
        )
        sensors.append(
            box.add_sensor(
                gs.sensors.TemperatureGrid(
                    default_properties=MATERIAL,
                    convection_coefficient=0.0,
                    grid_size=shape,
                    heat_generation=heat,
                    draw_debug=show_viewer,
                    debug_temperature_range=(0.0, 4.0),
                )
            )
        )
    scene.build(n_envs=2)

    # Each source adds one degree on average. Only the spatial variation diffuses between pulses.
    scene.step()
    scene.step()
    uniform, patterned, thin = sensors
    assert_allclose(uniform.read_ground_truth(), 2.0, tol=tol)
    kx_sq, ky_sq, kz_sq = ((torch.pi / length) ** 2 for length in SIZE)
    alpha = MATERIAL.conductivity / (MATERIAL.density * MATERIAL.specific_heat)
    amplitude = 1.0 + 1.0 / (1.0 + DT * alpha * (kx_sq + ky_sq + kz_sq))
    temperatures = patterned.read_ground_truth()
    assert_allclose(temperatures.mean(dim=(1, 2, 3)), 2.0, tol=tol)
    assert_allclose(temperatures[:, 0, 0, 0], 2.0 + amplitude, tol=tol)
    assert_allclose(temperatures[:, 0, 0, 1], 2.0 - amplitude, tol=tol)

    # The thin grid samples the first cosine mode along y at three cell centers, with no variation along x.
    amplitude_y = 1.0 + 1.0 / (1.0 + DT * alpha * ky_sq)
    assert_allclose(thin.read_ground_truth()[..., 0], (2.0 + amplitude_y, 2.0, 2.0 - amplitude_y), tol=tol)


@pytest.mark.required
def test_grid_cooling_and_link_rotation(show_viewer, tol):
    DT = 0.002
    N_STEPS = 20
    BOX_SIZE = (0.04, 0.02, 0.01)
    T_BASE = 80.0
    T_HOT = 120.0
    T_AMB = 21.0
    H_CONV = 1.0
    CONDUCTIVITY = 200.0
    RHO = 2700.0
    CP = 900.0
    EMISSIVITY = 0.9
    STEFAN_BOLTZMANN = 5.670374419e-8
    KELVIN_OFFSET = 273.15

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.5, -1.2, 0.7),
            camera_lookat=(0.5, 0.0, 0.25),
        ),
        show_viewer=show_viewer,
    )
    props = gs.sensors.TemperatureProperties(
        base_temperature=T_BASE,
        conductivity=CONDUCTIVITY,
        density=RHO,
        specific_heat=CP,
        emissivity=EMISSIVITY,
    )
    hot_props = gs.sensors.TemperatureProperties(
        base_temperature=T_HOT,
        conductivity=CONDUCTIVITY,
        density=RHO,
        specific_heat=CP,
        emissivity=EMISSIVITY,
    )

    box_aligned = scene.add_entity(
        gs.morphs.Box(
            pos=(0.0, 0.0, 0.5),
            fixed=True,
            size=BOX_SIZE,
        ),
    )
    box_yaw90 = scene.add_entity(
        gs.morphs.Box(
            pos=(0.2, 0.0, 0.5),
            euler=(0.0, 0.0, 90.0),
            fixed=True,
            size=BOX_SIZE,
        ),
    )
    box_tilted_multi = scene.add_entity(
        gs.morphs.Box(
            pos=(0.4, 0.0, 0.5),
            euler=(35.0, -25.0, 90.0),
            fixed=True,
            size=BOX_SIZE,
        ),
    )

    pad_aligned = scene.add_entity(
        gs.morphs.Box(
            pos=(0.8, 0.0, 0.005),
            fixed=True,
            size=BOX_SIZE,
        ),
    )
    weight_aligned = scene.add_entity(
        gs.morphs.Box(
            pos=(0.8, 0.0, 0.015),
            size=(0.01, 0.01, 0.01),
        ),
        name="weight_aligned",
    )
    pad_yaw90 = scene.add_entity(
        gs.morphs.Box(
            pos=(1.0, 0.0, 0.005),
            euler=(0.0, 0.0, 90.0),
            fixed=True,
            size=BOX_SIZE,
        ),
    )
    weight_yaw90 = scene.add_entity(
        gs.morphs.Box(
            pos=(1.0, 0.0, 0.015),
            euler=(0.0, 0.0, 90.0),
            size=(0.01, 0.01, 0.01),
        ),
        name="weight_yaw90",
    )

    contact_props_dict = {
        gs.indices.Entity.named("weight_aligned"): hot_props,
        gs.indices.Entity.named("weight_yaw90"): hot_props,
    }
    sensor_aligned = box_aligned.add_sensor(
        gs.sensors.TemperatureGrid(
            properties_dict=contact_props_dict,
            default_properties=props,
            ambient_temperature=T_AMB,
            convection_coefficient=H_CONV,
            simulate_all_link_temperatures=True,
            grid_size=(1, 1, 1),
        ),
    )
    sensor_yaw90 = box_yaw90.add_sensor(
        gs.sensors.TemperatureGrid(
            default_properties=props,
            ambient_temperature=T_AMB,
            convection_coefficient=H_CONV,
            grid_size=(1, 1, 1),
        ),
    )
    sensor_tilted_multi = box_tilted_multi.add_sensor(
        gs.sensors.TemperatureGrid(
            default_properties=props,
            ambient_temperature=T_AMB,
            convection_coefficient=H_CONV,
            grid_size=(2, 2, 2),
        ),
    )
    sensor_pad_aligned = pad_aligned.add_sensor(
        gs.sensors.TemperatureGrid(
            default_properties=props,
            ambient_temperature=T_AMB,
            convection_coefficient=H_CONV,
            grid_size=(2, 2, 1),
        ),
    )
    sensor_pad_yaw90 = pad_yaw90.add_sensor(
        gs.sensors.TemperatureGrid(
            default_properties=props,
            ambient_temperature=T_AMB,
            convection_coefficient=H_CONV,
            grid_size=(2, 2, 1),
        ),
    )

    scene.build(n_envs=2)
    for _ in range(N_STEPS):
        scene.step()

    vol = BOX_SIZE[0] * BOX_SIZE[1] * BOX_SIZE[2]
    area = 2.0 * (BOX_SIZE[0] * BOX_SIZE[1] + BOX_SIZE[0] * BOX_SIZE[2] + BOX_SIZE[1] * BOX_SIZE[2])
    t_expected = T_BASE
    for _ in range(N_STEPS):
        q_rad = EMISSIVITY * STEFAN_BOLTZMANN * ((t_expected + KELVIN_OFFSET) ** 4 - (T_AMB + KELVIN_OFFSET) ** 4)
        q_conv = H_CONV * (t_expected - T_AMB)
        t_expected -= DT * area * (q_rad + q_conv) / (RHO * CP * vol)

    assert_allclose(sensor_aligned.read_ground_truth(), t_expected, atol=tol)
    assert_allclose(sensor_yaw90.read_ground_truth(), sensor_aligned.read_ground_truth(), atol=tol)
    assert_allclose(sensor_tilted_multi.read_ground_truth().mean(dim=(-3, -2, -1)), t_expected, atol=tol)
    link_temps = sensor_aligned.link_temperatures
    assert_allclose(link_temps[..., box_aligned.base_link_idx], t_expected, atol=tol)
    assert_allclose(link_temps[..., box_yaw90.base_link_idx], t_expected, atol=tol)

    pad_aligned_t = sensor_pad_aligned.read_ground_truth()
    pad_yaw90_t = sensor_pad_yaw90.read_ground_truth()
    assert ((pad_yaw90_t > T_BASE) & (pad_yaw90_t < T_HOT)).all()
    assert_allclose(pad_yaw90_t, pad_aligned_t, atol=5 * tol)
