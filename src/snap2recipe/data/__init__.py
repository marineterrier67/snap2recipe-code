"""Data loading (Food-101 is imported only when needed, so torch is optional)."""
_FOOD101 = {"build_food101_loaders", "get_transforms", "IMAGENET_MEAN", "IMAGENET_STD"}


def __getattr__(name):
    if name in _FOOD101:
        from . import food101
        return getattr(food101, name)
    raise AttributeError(name)
