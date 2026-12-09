"""V61 single-bucket graph adapter; uses V60 modern masked capture contract.

One fixed-capacity graph performs all eight shared shallow stages, the V61
cross-tile deep pass, shared point head and Top-K. The model supplies its own
`deep_from_committed`; this module never changes V60 files or semantics.
"""
import torch
from torchvision.ops import batched_nms
from v3.data import invert_boxes
from .modern_single import capture_buckets as _capture_modern


def capture_buckets(model,image,state,route,rect,capacities,*,mark=None):
    return _capture_modern(model,image,state,route,rect,capacities,mark=mark)


def postprocess_graph_candidates(levels, geometry):
    """Run the same score-ordered NMS directly on the fixed-size B1 outputs."""
    valid = torch.cat([level['valid'][0] for level in levels])
    boxes = torch.cat([level['boxes'][0] for level in levels])
    scores = torch.cat([level['scores'][0] for level in levels])
    labels = torch.cat([level['labels'][0] for level in levels])
    # Invalid slots trail all detections and contribute zero to the class offset.
    boxes = boxes.masked_fill(~valid[:, None], 0)
    scores = scores.masked_fill(~valid, -torch.inf)
    keep = batched_nms(boxes, scores, labels, 0.6)[:500]
    original_boxes = invert_boxes(boxes[keep], geometry)
    selected = torch.cat((original_boxes, scores[keep, None], labels[keep, None].float()), dim=1)
    # Copy the small final result once and drop any invalid tail on the CPU.
    selected = selected.cpu()
    selected = selected[torch.isfinite(selected[:, 4])]
    return {'boxes': selected[:, :4], 'scores': selected[:, 4], 'labels': selected[:, 5].long()}
