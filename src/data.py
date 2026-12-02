import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import random
from io import BytesIO

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset, IterableDataset
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True

# Class ids shared by every dataset and every loading mode.
CLASS_MAP = {
    "real": 0,
    "full_synthetic": 1,
    "tampered": 2,
}
TAMPERED = CLASS_MAP["tampered"]


class CustomDataset(Dataset):
    """Dataset stored locally on disk.

    Expected layout, where `root` is the dataset root directory:

        <root>/<split>/real/*
        <root>/<split>/full_synthetic/*
        <root>/<split>/tampered/*
        <root>/<split>/masks/<image_basename>_mask.png

    Only the tampered class is expected to have masks; images of the other
    two classes get an all-zero mask so that every sample has the same shape.
    """

    def __init__(self, root, split="test", transforms=None, augment=None,
                 tampered_only=False, mask_dirname="masks", mask_suffix="_mask.png",
                 return_filename=False):
        if root is None:
            raise ValueError(
                "CustomDataset needs the dataset root directory. "
                "Pass root=... (or set mode='hf'/'streaming' to download instead)."
            )
        self.root = root
        self.split = split
        self.transforms = transforms
        self.augment = augment
        self.return_filename = return_filename

        split_dir = os.path.join(root, split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        mask_dir = os.path.join(split_dir, mask_dirname)

        self.images = []
        for class_name, label in CLASS_MAP.items():
            if tampered_only and label != TAMPERED:
                continue

            class_dir = os.path.join(split_dir, class_name)
            if not os.path.isdir(class_dir):
                continue

            for fname in sorted(os.listdir(class_dir)):
                image_path = os.path.join(class_dir, fname)
                if not os.path.isfile(image_path):
                    continue

                mask_path = None
                if label == TAMPERED:  # tampered -> a mask should exist
                    base, _ = os.path.splitext(fname)
                    mask_path = os.path.join(mask_dir, f"{base}{mask_suffix}")

                self.images.append((image_path, label, mask_path))

        if not self.images:
            raise RuntimeError(f"No images found under {split_dir}")

        random.shuffle(self.images)  # shuffle loaded images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        image_path, label, mask_path = self.images[idx]
        image = Image.open(image_path).convert("RGB")

        mask = None
        if label == TAMPERED and mask_path and os.path.exists(mask_path):
            mask = Image.open(mask_path).convert("L")

        image, mask = mask_unaware_crop(image, mask)

        if self.augment is not None:
            image, mask = self.augment(image, mask, label)

        if self.transforms is not None:
            image = self.transforms(image)

        if self.return_filename:
            return image, label, mask, os.path.basename(image_path)
        return image, label, mask


class HuggingFaceDataset(Dataset):
    """A fully downloaded (map-style) Hugging Face split."""

    def __init__(self, hf_dataset, transforms=None, augment=None, return_filename=False):
        """
        hf_dataset: a Hugging Face Dataset split (train/validation/test)
        transforms: torchvision transforms to apply
        return_filename: also return the sample's filename (evaluation only)
        """
        self.dataset = hf_dataset
        self.transforms = transforms
        self.augment = augment
        self.return_filename = return_filename

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        example = self.dataset[idx]

        image = _decode_image(example["image"])
        label = _normalize_label(example["label"])

        mask = None
        if label == TAMPERED:
            mask = _decode_mask(example.get("mask", None))

        image, mask = mask_unaware_crop(image, mask)

        if self.augment is not None:
            image, mask = self.augment(image, mask, label)

        if self.transforms is not None:
            image = self.transforms(image)

        if self.return_filename:
            filename = example.get("filename", example.get("image_id", "unknown"))
            return image, label, mask, str(filename)
        return image, label, mask


class StreamingHFDataset(IterableDataset):
    """A Hugging Face split consumed in streaming mode, so nothing is stored
    locally. Corrupted samples are skipped instead of killing the run.

    Set return_filename=True to yield (image, label, mask, filename) instead of
    (image, label, mask) — the evaluation scripts need the filename to name the
    images they dump to disk, the training loops do not.
    """

    def __init__(self, hf_dataset, transforms=None, augment=None, return_filename=False):
        self.dataset = hf_dataset
        self.transforms = transforms
        self.augment = augment
        self.return_filename = return_filename

    def __iter__(self):
        # Create an iterator from the huggingface dataset
        dataset_iter = iter(self.dataset)

        while True:
            # 1. Catch errors thrown by Hugging Face's automatic decoding
            try:
                example = next(dataset_iter)
            except StopIteration:
                break  # End of the dataset
            except Exception as e:
                # This catches the PIL.UnidentifiedImageError from HF
                print(f"Skipping corrupted sample during HF fetch: {e}")
                continue

            # 2. Catch any manual decoding/processing errors
            try:
                image = _decode_image(example["image"])
                label = _normalize_label(example["label"])
                filename = example.get("filename", example.get("image_id", "unknown"))

                mask = _decode_mask(example.get("mask", None))

                image, mask = mask_unaware_crop(image, mask)

                if self.augment is not None:
                    image, mask = self.augment(image, mask, label)

                if self.transforms is not None:
                    image = self.transforms(image)

                if self.return_filename:
                    yield image, label, mask, filename
                else:
                    yield image, label, mask

            except Exception as e:
                # Catch errors if the manual BytesIO or transforms hit a corrupted file
                print(f"Skipping sample during manual processing: {e}")
                continue


def _decode_image(image):
    """Turn whatever the dataset gave us into an RGB PIL image."""
    if isinstance(image, dict):
        # HF streaming format when decode=False was used
        image = Image.open(BytesIO(image["bytes"]))
    elif not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    return image.convert("RGB")


def _decode_mask(mask):
    """Masks may arrive as a bytes dict, an array, or already as a PIL image."""
    if mask is None:
        return None
    if isinstance(mask, dict):
        return Image.open(BytesIO(mask["bytes"]))
    if isinstance(mask, np.ndarray):
        return Image.fromarray(mask)
    return mask


def _normalize_label(label):
    """Labels are ints in some splits and strings ("tampered", ...) in others."""
    if isinstance(label, str):
        return CLASS_MAP[label]
    return int(label)


def mask_unaware_crop(img, mask=None, crop_big=518):
    """Center-crop image and mask to crop_big (518, the DINOv2 input size).

    Always returns the mask as a [crop_big, crop_big] uint8 tensor of 0/1, so
    that all three dataset classes agree on the mask shape. Samples with no
    mask (real / full_synthetic, or a tampered image whose mask is missing)
    get an all-zero mask.
    """
    trans_img = transforms.Compose([
        transforms.CenterCrop(crop_big),
    ])

    img_crop = trans_img(img)

    if mask is None:
        mask_tensor = torch.zeros((crop_big, crop_big), dtype=torch.uint8)
    else:
        # Ensure mask is PIL for these transforms
        if isinstance(mask, torch.Tensor):
            mask = transforms.ToPILImage()(mask)

        trans_mask = transforms.Compose([
            transforms.CenterCrop(crop_big),
            transforms.ToTensor()
        ])

        mask_tensor = trans_mask(mask)[0]  # remove channel dimension
        mask_tensor = (mask_tensor > 0.5).to(torch.uint8)

    return img_crop, mask_tensor


# --------------------------------------------------------------------------
# Dataset selection
# --------------------------------------------------------------------------

# Each entry says where the train/validation splits live and where the test
# split lives, because So-Fake keeps its out-of-distribution test set in a
# separate Hugging Face repository.
DATASETS = {
    # Neither dataset publishes a test split on the hub: both provide only train
    # and validation. Following the protocol used for these experiments, the
    # validation split doubles as the test set, so val_split and test_split are
    # the same data. To evaluate on a genuinely held-out set instead, use
    # mode="local" and point DATA_ROOT at your own <root>/test/ directory.
    "so-fake": {
        "hf_id": "saberzl/So-Fake-Set",
        "train_split": "train",
        "val_split": "validation",
        "test_hf_id": "saberzl/So-Fake-Set",
        "test_split": "validation",
    },
    "sid-set": {
        "hf_id": "saberzl/SID_Set",
        "train_split": "train",
        "val_split": "validation",
        "test_hf_id": "saberzl/SID_Set",
        "test_split": "validation",
    },
}

MODES = ("local", "hf", "streaming")
SPLITS = ("train", "val", "test")

# Directory names used by CustomDataset in "local" mode, per logical split.
_LOCAL_DIRNAME = {"train": "train", "val": "validation", "test": "test"}


def _is_tampered(example):
    return example["label"] in (TAMPERED, "tampered")


def build_dataset(dataset_name, split, mode, transforms, augment=None,
                  local_root=None, tampered_only=False, return_filename=False,
                  num_shards=1, shuffle=False, shuffle_buffer=10000, seed=42):
    """Build one split of one dataset.

    dataset_name : key of DATASETS, e.g. "so-fake" or "sid-set"
    split        : "train", "val" or "test" -- the logical split. Which
                   repository and which underlying split name that maps to is
                   defined per dataset in DATASETS.
    mode         : "local"     -> read from local_root with CustomDataset
                   "hf"        -> download the split, then HuggingFaceDataset
                   "streaming" -> stream the split, then StreamingHFDataset
    tampered_only: keep only tampered samples (the segmentation branch is
                   trained and evaluated on tampered images only)
    num_shards   : >1 keeps only 1/num_shards of the streamed data, for quick runs
    shuffle      : shuffle the stream (training only; a DataLoader cannot
                   shuffle an IterableDataset)
    """
    if dataset_name not in DATASETS:
        raise ValueError(
            f"Unknown dataset {dataset_name!r}. Available: {sorted(DATASETS)}"
        )
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}. Available: {list(MODES)}")
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}. Available: {list(SPLITS)}")

    cfg = DATASETS[dataset_name]

    if mode == "local":
        return CustomDataset(local_root, split=_LOCAL_DIRNAME[split],
                             transforms=transforms, augment=augment,
                             tampered_only=tampered_only,
                             return_filename=return_filename)

    # Imported here so that "local" mode does not require the datasets package.
    from datasets import load_dataset

    streaming = mode == "streaming"
    hf_id = cfg["test_hf_id"] if split == "test" else cfg["hf_id"]
    hf_split = cfg[f"{split}_split"]

    try:
        hf = load_dataset(hf_id, split=hf_split, streaming=streaming)
    except ValueError as e:
        raise ValueError(
            f"Could not load the {split} split of {dataset_name!r}: {hf_id} has "
            f"no split named {hf_split!r}. Fix the '{split}_split' entry for "
            f"{dataset_name!r} in DATASETS (src/data.py). Original error: {e}"
        ) from e

    if tampered_only:
        hf = hf.filter(_is_tampered)

    if streaming:
        if num_shards > 1:
            hf = hf.shard(num_shards=num_shards, index=0)
        if shuffle:
            hf = hf.shuffle(seed=seed, buffer_size=shuffle_buffer)
        return StreamingHFDataset(hf, transforms=transforms, augment=augment,
                                  return_filename=return_filename)

    return HuggingFaceDataset(hf, transforms=transforms, augment=augment,
                              return_filename=return_filename)


def build_datasets(dataset_name, mode, transforms_train, transforms_test,
                   augment=None, local_root=None, tampered_only=False,
                   return_filename=False, num_shards=1, shuffle_buffer=10000,
                   seed=42):
    """Build the (train, val, test) datasets for one dataset and one loading
    mode. Augmentation and shuffling apply to the training split only."""
    common = dict(dataset_name=dataset_name, mode=mode, local_root=local_root,
                  tampered_only=tampered_only, return_filename=return_filename,
                  num_shards=num_shards, shuffle_buffer=shuffle_buffer, seed=seed)

    train_ds = build_dataset(split="train", transforms=transforms_train,
                             augment=augment, shuffle=True, **common)
    val_ds = build_dataset(split="val", transforms=transforms_train, **common)
    test_ds = build_dataset(split="test", transforms=transforms_test, **common)
    return train_ds, val_ds, test_ds
