from typing import TYPE_CHECKING, ClassVar, Literal

from genesis.options.viewer_plugins import ViewerPluginOptions
from genesis.utils.registry import Registry

if TYPE_CHECKING:
    from genesis.engine.scene import Scene
    from genesis.vis.rasterizer.scene import Node
    from genesis.vis.rasterizer.viewer import Viewer


EVENT_HANDLE_STATE = Literal[True] | None
EVENT_HANDLED: Literal[True] = True


# The plugin class of each class of viewer plugin options, as 'ViewerPlugin.__init_subclass__' records it
VIEWER_PLUGINS_MAP: Registry[ViewerPluginOptions, "ViewerPlugin"] = Registry()


class ViewerPlugin[OptionsT: ViewerPluginOptions]:
    """
    Base class for handling pyglet.window.Window events.

    A plugin class states the class of the options configuring it as its generic argument, such as
    ``class MyPlugin(ViewerPlugin[MyPluginOptions])``, and takes an instance of them as its only required argument. The
    viewer then creates it from these options, or from a subclass of them, given to ``ViewerOptions.plugins`` or to
    ``Viewer.add_plugin``. A plugin stating no options is instantiated by the user and given to ``Viewer.add_plugin``.
    """

    overlay_label: ClassVar[str | None] = None
    """The name under which the control panel of the viewer lets the user attach and detach the plugin at runtime.

    None leaves the plugin out of the panel. A plugin naming itself must support being built and closed on a live viewer,
    and its options must have a default for every field.
    """

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        VIEWER_PLUGINS_MAP.record(cls, ViewerPlugin)

    def __init__(self, options: OptionsT | None = None):
        self.options = options
        self.viewer: "Viewer | None" = None
        self.camera: "Node | None" = None
        self.scene: "Scene | None" = None

    def build(self, viewer: "Viewer", camera: "Node", scene: "Scene"):
        """Build and initialize the plugin with the viewer context."""

        self.viewer = viewer
        self.camera = camera
        self.scene = scene

    def on_mouse_motion(self, x: int, y: int, dx: int, dy: int) -> EVENT_HANDLE_STATE:
        pass

    def on_mouse_drag(self, x: int, y: int, dx: int, dy: int, buttons: int, modifiers: int) -> EVENT_HANDLE_STATE:
        pass

    def on_mouse_press(self, x: int, y: int, button: int, modifiers: int) -> EVENT_HANDLE_STATE:
        pass

    def on_mouse_release(self, x: int, y: int, button: int, modifiers: int) -> EVENT_HANDLE_STATE:
        pass

    def on_mouse_scroll(self, x: int, y: int, dx: int, dy: int) -> EVENT_HANDLE_STATE:
        pass

    def on_key_press(self, symbol: int, modifiers: int) -> EVENT_HANDLE_STATE:
        pass

    def on_key_release(self, symbol: int, modifiers: int) -> EVENT_HANDLE_STATE:
        pass

    def on_resize(self, width: int, height: int) -> EVENT_HANDLE_STATE:
        pass

    def update_on_sim_step(self, advanced: bool) -> None:
        """Run once per step of the simulation, from the thread stepping it.

        Parameters
        ----------
        advanced : bool
            Whether the step advanced the simulation, False while the scene is paused.
        """
        pass

    def on_draw(self) -> None:
        pass

    def on_close(self) -> None:
        pass
