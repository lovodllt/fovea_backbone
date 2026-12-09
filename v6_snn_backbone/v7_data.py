"""Deterministic two-frame VisDrone clips and shared spatial augmentation."""
from collections import defaultdict
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from project_config import SEED, V62_CROP, V62_ZOOM
from stage1.data import parse_annotations
from v3.data import make_batch


class Clips:
    def __init__(self, root):
        root = Path(root)
        self.frames = {}
        self.annotations = {}
        self.pairs = []
        for path in sorted((root / 'annotations').glob('*.txt')):
            name = path.stem
            frames = {int(p.stem): p for p in sorted((root / 'sequences' / name).glob('*.jpg'))}
            if not frames:
                raise ValueError(f'Missing sequence {name}')
            rows = defaultdict(list)
            for line in path.read_bytes().splitlines():
                if line.strip():
                    frame, _, box = line.split(b',', 2)
                    rows[int(frame)].append(box)
            self.frames[name] = frames
            self.annotations[name] = {frame: b'\n'.join(boxes) for frame, boxes in rows.items()}
            self.pairs.extend((name, left, left + delta) for left in frames
                              for delta in (1, 2, 3) if left + delta in frames
                              and left in rows and left + delta in rows)
        if not self.pairs:
            raise ValueError(f'No annotated training clips at {root}')

    def __len__(self):
        return len(self.pairs)

    def frame(self, name, frame, index, clip_id):
        with Image.open(self.frames[name][frame]) as image:
            pixels = np.array(image.convert('RGB'))
        h, w = pixels.shape[:2]
        entries = parse_annotations(self.annotations[name][frame], w, h)
        valid = [entry for entry in entries if not entry.ignore]
        boxes = torch.tensor([entry.xyxy for entry in valid], dtype=torch.float32).reshape(-1, 4)
        return torch.from_numpy(pixels), {
            'id': clip_id,
            'row_index': index,
            'original_hw': (h, w),
            'boxes': boxes,
            'labels': torch.tensor([entry.category_id for entry in valid], dtype=torch.long),
            'ignore_boxes': torch.tensor([entry.xyxy for entry in entries if entry.ignore],
                                         dtype=torch.float32).reshape(-1, 4),
            'frames': (name, frame),
        }

    def __getitem__(self, index):
        name, left, right = self.pairs[index]
        clip_id = f'{name}/{left}/{right}'
        first = self.frame(name, left, index, clip_id)
        second = self.frame(name, right, index, clip_id)
        if first[1]['original_hw'] != second[1]['original_hw']:
            raise ValueError(f'Frame dimensions changed within {clip_id}')
        return first, second


def collate(rows):
    return [(torch.as_tensor(rgb), target) for rgb, target in rows] if isinstance(rows[0][1], dict) else rows


def loader(dataset, groups, workers, pin):
    prefetch = {'prefetch_factor': 1, 'multiprocessing_context': 'spawn'} if workers else {}
    return DataLoader(dataset, batch_sampler=groups, collate_fn=collate, num_workers=workers,
                      pin_memory=pin, generator=torch.Generator().manual_seed(SEED), **prefetch)


def epoch_groups(dataset_size, count, effective, epoch, salt):
    rng = random.Random(f'v7/{SEED}/{epoch}/{salt}')
    order = rng.sample(range(dataset_size), count)
    return [order[i:i + effective] for i in range(0, count, effective)]


def localized(groups, rank, world, micro):
    """Yield (indices, real count, sync) with zero-weight dummies on short ranks."""
    for group in groups:
        for start in range(0, len(group), world * micro):
            chunk = group[start:start + world * micro]
            start_local = rank * micro
            local = chunk[start_local:start_local + micro]
            yield local or [chunk[0]], len(local), start + world * micro >= len(group)


def prepare(rows, hw, device, epoch, temporal):
    options = dict(epoch=epoch, augment=True, augmentation={'zoom': V62_ZOOM, 'crop': V62_CROP})
    first_rows, second_rows = zip(*rows, strict=True) if temporal else (rows, None)
    cold = make_batch(first_rows, hw, device, **options)
    warm = make_batch(second_rows, hw, device, **options) if temporal else None
    if warm is not None and cold[3] != warm[3]:
        raise RuntimeError('Both frames must share the same augmented geometry')
    return cold[:3], warm[:3] if warm is not None else None
