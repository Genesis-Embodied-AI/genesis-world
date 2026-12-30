from typing import TYPE_CHECKING

from pydantic import StrictBool

from .options import Options

if TYPE_CHECKING:
    from genesis.vis.base_renderer import Renderer


class RendererOptions[RendererT: "Renderer"](Options):
    """
    Base class for all `gs.renderers.*` classes, the options selecting the renderer of a scene and configuring it.

    The renderer of an extension derives its options from this class and states them as its generic argument, e.g.
    ``class MyRenderer(Renderer[MyRendererOptions]): ...``. Naming the renderer in turn, e.g.
    ``class MyRendererOptions(RendererOptions["MyRenderer"]): ...``, lets Genesis find it in the package of its options
    without importing it beforehand.
    """

    pass


class Rasterizer(RendererOptions):
    """
    Rasterizer renderer. This has no parameter to be configured.

    Note
    ----
    You can set which renderer to use for cameras, but the interactive viewer always uses the rasterizer rendering
    backend. If you want to configure properties like shadow, you should use `gs.options.VisOptions` instead, and
    `scene.add_light` for the lights.
    """

    pass


class BatchRenderer(RendererOptions):
    """
    BatchRenderer renderer.

    Note
    ----
    This renderer is used to render the scene in a batch.

    Parameters
    ----------
    use_rasterizer : bool, optional
        Whether to use the rasterizer renderer. Defaults to False.
    """

    use_rasterizer: StrictBool = False
