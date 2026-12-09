"""V61 single-bucket graph adapter; uses V60 modern masked capture contract.

One fixed-capacity graph performs all eight shared shallow stages, the V61
cross-tile deep pass, shared point head and Top-K. The model supplies its own
`deep_from_committed`; this module never changes V60 files or semantics.
"""
import torch
from .modern_single import capture_buckets as _capture_modern


def capture_buckets(model,image,state,route,rect,capacities,*,mark=None):
    return _capture_modern(model,image,state,route,rect,capacities,mark=mark)


def materialize_candidates(levels):
    """Reuse a single set of valid indices for all three candidate fields."""
    valid = torch.cat([level['valid'] for level in levels], dim=1)
    fields = {name: torch.cat([level[name] for level in levels], dim=1)
              for name in ('boxes', 'scores', 'labels')}
    candidates = []
    for i, mask in enumerate(valid):
        indices = mask.nonzero(as_tuple=True)[0]
        candidates.append({name: value[i].index_select(0, indices)
                           for name, value in fields.items()})
    return candidates
