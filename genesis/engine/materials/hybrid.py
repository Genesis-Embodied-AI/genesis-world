from genesis.utils.misc import DeprecationError


class Hybrid:
    def __init__(self, *args, **kwargs):
        raise DeprecationError(
            "The hybrid entity ('gs.materials.Hybrid', 'gs.entities.Hybrid') has been removed. Please add the rigid "
            "entity, then an MPM entity whose morph is 'genesis.utils.morph_generator.link_shell' of its links, and "
            "attach its particles to these links with 'gs.options.Particle.attached_link'."
        )
