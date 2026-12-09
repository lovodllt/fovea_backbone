"""Independent CPU reference for V7 camera registration."""
import torch


def motion(previous, current, *, details=False):
    prev, cur = previous.detach().cpu().float().mean(1), current.detach().cpu().float().mean(1)
    batch, h, w = cur.shape
    offsets = sorted(((y, x) for y in range(-4, 5) for x in range(-4, 5)),
                     key=lambda p: (abs(p[0]) + abs(p[1]), *p))
    output = []
    indices, confidence = [], []
    for b in range(batch):
        costs = []
        for dy, dx in offsets:
            total = 0.; count = 0
            for y in range(0, h, 2):
                for x in range(0, w, 2):
                    py, px = y-dy, x-dx
                    if 0 <= py < h and 0 <= px < w:
                        total += abs(float(cur[b,y,x])-float(prev[b,py,px])); count += 1
            costs.append(total/count if count*4 >= ((h+1)//2)*((w+1)//2) else float('inf'))
        ranked = sorted(range(len(costs)), key=costs.__getitem__)
        first, second = costs[ranked[0]], costs[ranked[1]]
        output.append(offsets[ranked[0]])
        indices.append(ranked[0])
        confidence.append((second - first) / max(second, 1e-8) if second < float('inf') else 0.)
    offsets = torch.tensor(output, device=current.device, dtype=torch.long)
    if details:
        return (offsets, torch.tensor(indices, device=current.device),
                torch.tensor(confidence, device=current.device))
    return offsets


def mosaic(reference, origin, stamp, camera):
    ref = reference.detach().cpu(); origin = origin.detach().cpu(); stamp = stamp.detach().cpu(); camera = camera.detach().cpu()
    b, c, h, w = ref.shape
    result = torch.zeros_like(ref); covered = torch.zeros((b,1,h,w),dtype=torch.bool)
    for n in range(b):
        priority = torch.full((h,w), -1, dtype=torch.long)
        for y in range(h):
            for x in range(w):
                tile = (y//4)*(w//4)+x//4
                dy, dx = (camera[n]-origin[n,tile]).to(torch.long).tolist(); yy, xx = y+dy, x+dx
                rank = int(stamp[n,tile])*h*w+y*w+x
                if 0 <= yy < h and 0 <= xx < w and rank > priority[yy,xx]:
                    priority[yy,xx] = rank; result[n,:,yy,xx] = ref[n,:,y,x]; covered[n,0,yy,xx] = True
    return result.to(reference.device), covered.to(reference.device)


def router_motion_checks(previous, current, actual):
    from project_config import V62_CONF_MIN

    displacement, indices, confidence = motion(previous, current, details=True)
    dy_dx, index, score = actual
    return {
        'motion': torch.equal(displacement, dy_dx),
        'index': torch.equal(indices, index),
        'confidence': torch.allclose(confidence, score, atol=1e-6, rtol=0),
        'history_threshold': torch.equal(confidence >= V62_CONF_MIN, score >= V62_CONF_MIN),
    }


def router_tile_checks(reference, current, origins, timestamps, camera, foreground, theta, actual):
    from torch.nn import functional as F

    registered, covered = mosaic(reference, origins, timestamps, camera)
    # The native gather maps the zero-priority sentinel to the final source pixel.
    sampled = torch.where(covered, registered, reference[:, :, -1:, -1:])
    error = (current - sampled).abs().amax(1, keepdim=True)
    drive = F.max_pool2d(error, 4).flatten(1)
    threshold = theta * (1 - .5 * foreground.float())
    missing = F.max_pool2d((~covered).float(), 4).flatten(1) > 0
    stale = (camera[:, None] - origins).abs().amax(-1) > 2
    drive = torch.where(missing | stale, torch.maximum(drive, threshold + 1), drive)
    active, got_threshold, got_drive = actual
    return {
        'active': torch.equal(active, drive > threshold),
        'threshold': torch.equal(got_threshold, threshold),
        'membrane': torch.equal(got_drive, drive),
    }


def synthetic_router_checks(device, theta):
    from project_config import V62_CONF_MIN
    from v6_snn_backbone import v7_router
    from v6_snn_backbone.v7_model import motion_offsets

    generator = torch.Generator().manual_seed(215)
    previous = torch.rand((3, 3, 12, 20), generator=generator).to(device)
    previous[2].zero_()
    known = ((2, -3), (-3, 1), (0, 0))
    current = torch.stack([frame.roll(shift, (-2, -1))
                           for frame, shift in zip(previous, known, strict=True)])
    result = v7_router.estimate_motion(previous, current, motion_offsets(device))
    checks = router_motion_checks(previous, current, result)
    checks['known_signed_motion'] = result[0].tolist() == [list(row) for row in known]
    checks['both_history_threshold_branches'] = (result[2] >= V62_CONF_MIN).tolist() == [True, True, False]
    # Deterministic mixtures put confidence about two ten-thousandths either side of the gate.
    near_previous = previous[:1].expand(2, -1, -1, -1)
    near_current = torch.stack([previous[0].lerp(current[0], amount)
                                for amount in (.47645, .47655)])
    near = v7_router.estimate_motion(near_previous, near_current, motion_offsets(device))
    checks.update({f'near_cutoff_{key}': value for key, value in
                   router_motion_checks(near_previous, near_current, near).items()})
    checks['both_near_cutoff_branches'] = ((near[2] >= V62_CONF_MIN).tolist() == [True, False]
                                          and bool((near[2] - V62_CONF_MIN).abs().max() < .001))

    # Tiles 0 and 1 overlap and leave holes. Batch 0 chooses tile 0 by stamp;
    # batch 1 chooses tile 1 by source pixel index on an equal stamp.
    reference = torch.linspace(0, 35, 3 * 4 * 12, device=device).reshape(1, 3, 4, 12).repeat(2, 1, 1, 1)
    origins = torch.tensor([[[0., -1.], [0., 0.], [3.75, 0.]]] * 2, device=device)
    stamps = torch.tensor([[2, 1, 0], [1, 1, 0]], device=device)
    camera = torch.zeros((2, 2), device=device)
    foreground = torch.tensor([[False, True, True], [True, False, True]], device=device)
    registered, covered = mosaic(reference, origins, stamps, camera)
    checks['mixed_age_fixture'] = (torch.equal(registered[0, :, 0, 4], reference[0, :, 0, 3])
                                   and torch.equal(registered[1, :, 0, 4], reference[1, :, 0, 4])
                                   and bool(covered[:, :, :, 4:8].all()))
    checks['uncovered_fixture'] = bool((~covered[:, :, :, 0]).all())
    current = registered
    actual = v7_router.route(reference, current, origins, stamps, camera, foreground, theta)
    checks.update(router_tile_checks(reference, current, origins, stamps, camera, foreground, theta, actual))
    return checks
