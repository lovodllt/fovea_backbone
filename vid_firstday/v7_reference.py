"""Independent CPU reference for V7 camera registration."""
import torch


def motion(previous, current):
    prev, cur = previous.detach().cpu().float().mean(1), current.detach().cpu().float().mean(1)
    batch, h, w = cur.shape
    offsets = sorted(((y, x) for y in range(-4, 5) for x in range(-4, 5)),
                     key=lambda p: (abs(p[0]) + abs(p[1]), *p))
    output = []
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
        output.append(offsets[min(range(len(costs)), key=costs.__getitem__)])
    return torch.tensor(output, device=current.device, dtype=torch.long)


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
