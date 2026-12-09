"""V61 single-bucket graph adapter; uses V60 modern masked capture contract.

One fixed-capacity graph performs all eight shared shallow stages, the V61
cross-tile deep pass, shared point head and Top-K. The model supplies its own
`deep_from_committed`; this module never changes V60 files or semantics.
"""
from .modern_single import capture_buckets as _capture_modern


def capture_buckets(model,image,state,route,rect,capacities,*,mark=None):
    return _capture_modern(model,image,state,route,rect,capacities,mark=mark)
