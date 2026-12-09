"""Verified manifest and extracted JPEG reader; same geometry as Stage 1B."""
from pathlib import Path
import torch
from stage1b.data import read_manifest
from stage1.data import DetectionData as OriginalDataset

class DetectionData(OriginalDataset):
    def __init__(self, root, split, training=False, *, verify_each_read=False):
        root = Path(root)
        self.manifest = read_manifest(root, split)
        self.rows = self.manifest['images']
        self.training = training
        self.verify_each_read = verify_each_read
        candidates = [root / f'VisDrone2019-DET-{split}', root / split,
                      root / f'{split}_extracted' / f'VisDrone2019-DET-{split}']
        self.split_root = next((p for p in candidates if (p / 'images').is_dir() and (p / 'annotations').is_dir()), None)
        if self.split_root is None:
            raise FileNotFoundError(f'extracted {split} directory not found; tried {candidates}')

    def raw_annotation(self, index):
        return (self.split_root / self.rows[index]['annotation']).read_bytes()

class OrderedSampler(torch.utils.data.Sampler):
    def __init__(self, order): self.order = order
    def __iter__(self): return iter(self.order)
    def __len__(self): return len(self.order)

class Batch:
    """Keep RGB as NumPy across the worker queue; pin only in the parent."""
    def __init__(self, rows):
        self.rows = rows

    def pin_memory(self):
        self.rows = [(torch.from_numpy(rgb).pin_memory(), target)
                     for rgb, target in self.rows]
        return self

    def __iter__(self):
        # On CPU-only hosts DataLoader does not run its pinning thread.
        return ((torch.from_numpy(rgb) if not isinstance(rgb, torch.Tensor) else rgb, target)
                for rgb, target in self.rows)

    def __len__(self):
        return len(self.rows)


def collate(rows):
    return Batch(rows)


def loader(data, order, batch_size=4):
    return torch.utils.data.DataLoader(
        data, batch_size=batch_size, sampler=OrderedSampler(order),
        num_workers=4, pin_memory=True, persistent_workers=False, prefetch_factor=1,
        collate_fn=collate, drop_last=False, generator=torch.Generator().manual_seed(0))
