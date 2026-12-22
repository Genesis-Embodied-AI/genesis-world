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
            convection_coefficient=0.0,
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
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.25, -0.85, 0.38),
            camera_lookat=(0.25, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    # The same heat flux raises a full-depth cell by one degree and a half-depth cell by two.
    flux = SIZE[2] * MATERIAL.density * MATERIAL.specific_heat / DT
    uniform_flux = (((flux,),),)
    checkerboard = (((flux, 0.0), (0.0, flux)), ((0.0, flux), (flux, 0.0)))
    sensors = []
    for i_box, (shape, heat) in enumerate((((1, 1, 1), uniform_flux), ((2, 2, 2), checkerboard))):
        box = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(0.5 * i_box, 0.0, 0.0),
                size=SIZE,
            ),
        )
        sensors.append(
            box.add_sensor(
                gs.sensors.TemperatureGrid(
                    default_properties=MATERIAL,
                    convection_coefficient=0.0,
                    grid_size=shape,
                    heat_generation=heat,
                )
            )
        )
    scene.build(n_envs=2)

    # Each source adds one degree on average. Only the alternating part diffuses between the two pulses.
    scene.step()
    scene.step()
    uniform, patterned = sensors
    assert_allclose(uniform.read_ground_truth(), 2.0, tol=tol)
    k_sq = sum((torch.pi / length) ** 2 for length in SIZE)
    alpha = MATERIAL.conductivity / (MATERIAL.density * MATERIAL.specific_heat)
    amplitude = 1.0 + 1.0 / (1.0 + DT * alpha * k_sq)
    temperatures = patterned.read_ground_truth()
    assert_allclose(temperatures.mean(dim=(1, 2, 3)), 2.0, tol=tol)
    assert_allclose(temperatures[:, 0, 0, 0], 2.0 + amplitude, tol=tol)
    assert_allclose(temperatures[:, 0, 0, 1], 2.0 - amplitude, tol=tol)
