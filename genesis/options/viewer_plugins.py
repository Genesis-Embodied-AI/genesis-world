"""The options of the plugins of the interactive viewer, each creating the plugin class registered for it."""

from typing import TYPE_CHECKING

from pydantic import StrictBool

from genesis.typing import NonNegativeInt, PositiveFloat, PositiveInt, UnitIntervalVec4Type

from .options import Options

if TYPE_CHECKING:
    from genesis.vis.viewer_plugins import ViewerPlugin


class ViewerPluginOptions[PluginT: "ViewerPlugin"](Options):
    """
    Base class of the options of a viewer plugin.

    Pass them to ``ViewerOptions.plugins`` or to ``scene.viewer.add_plugin`` to attach the plugin they configure.

    The plugin of an extension derives its options from this class and states them as its generic argument, e.g.
    ``class MyPlugin(ViewerPlugin[MyPluginOptions]): ...``. Naming the plugin in turn, e.g.
    ``class MyPluginOptions(ViewerPluginOptions["MyPlugin"]): ...``, lets Genesis find it in the package of its options
    without importing it beforehand.
    """


class DefaultControlsOptions(ViewerPluginOptions):
    """The options of the default keyboard controls of the viewer (see ``ViewerOptions.enable_default_keybinds``)."""


class MouseInteractionOptions(ViewerPluginOptions):
    """
    The options of the plugin dragging rigid entities around with the mouse.

    Parameters
    ----------
    use_force : bool, optional
        Drag the grabbed link with a spring force, leaving the solver to resolve it against gravity, contacts and the
        rest of the kinematic tree, so the drag never breaks the physics. False instead moves the link onto the cursor
        outright, which tracks exactly but drives it through anything in the way and jolts whatever it is attached to.
        Defaults to True.
    spring_slack : float, optional
        How far below the cursor a grabbed entity hangs once it settles, in meters, when grabbed by the link holding
        most of its mass. A light link the rest of the entity hangs from lets it hang lower. The stiffness of the spring
        follows from this and the inertia of the entity as seen from the grabbed link, so heavy and light entities
        follow the cursor alike, whichever of their links is grabbed. Lower it for a grab that tracks the cursor
        closely, at the cost of pushing entities through whatever they touch on the way. Raise it to let contacts win
        instead, at the cost of trailing behind a fast cursor. The distance holds at standard gravity, a weaker gravity
        holding entities closer still. Only used when `use_force` is True. Defaults to 0.02.
    color : tuple of float, optional
        RGBA color of the line, handle and drag plane drawn while an entity is held. Defaults to (0.2, 0.8, 0.8, 0.6).
    use_visual_geom : bool, optional
        Cast against the visual meshes rather than the collision meshes, so picking follows what is drawn on screen and
        reaches entities carrying visual geometry alone. The cost is re-scanning every visual triangle whenever they
        move, several times the price of the collision meshes on detailed geometry. Only entities whose spec sets
        ``use_visual_raycasting=True`` are visible to the cast. Defaults to False.
    """

    use_force: StrictBool = True
    spring_slack: PositiveFloat = 0.02
    color: UnitIntervalVec4Type = (0.2, 0.8, 0.8, 0.6)
    use_visual_geom: StrictBool = False


class ImGuiOverlayOptions(ViewerPluginOptions):
    """
    The options of the graphical control panel of the viewer (see ``ViewerOptions.enable_gui``).

    Parameters
    ----------
    controlled_env_idx : int, optional
        The environment the panel shows and controls. Defaults to 0.
    free_joint_pos_limit : float, optional
        The range of the position sliders of a free joint, in meters on either side of the origin. Defaults to 10.0.
    panel_width : int | None, optional
        The width of the panel, in pixels. If None, the panel fits its content. Defaults to None.
    """

    controlled_env_idx: NonNegativeInt = 0
    free_joint_pos_limit: PositiveFloat = 10.0
    panel_width: PositiveInt | None = None
