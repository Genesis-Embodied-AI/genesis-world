from genesis.utils.misc import DeprecationError


class Hybrid:
    def __init__(self, *args, **kwargs):
        raise DeprecationError(
            "'gs.materials.Hybrid' has been removed. Please add the rigid entity, then an MPM entity whose morph is "
            "'genesis.utils.morph_generator.link_shell' of its links, and attach the particles of each link with "
            "'gs.indices.Particle.nearest' and 'gs.options.Particle.attached_link' (see "
            "'examples/tutorials/advanced_hybrid_robot.py')."
        )
