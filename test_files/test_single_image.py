"""
test_single_image.py

Single-image inference: classify one image as real / fully generated /
tampered and, only when it is predicted tampered, localize the tampered
region.

Both stages share one frozen backbone and one forward pass. The
classification pass stores the patch tokens of the selected blocks, and the
segmentation head decodes its mask from those stored tokens, so the backbone
is never run a second time.

The script reports per-class probabilities, the predicted class, the
tampered-area coverage, and a timing breakdown.

Run it from the root of the repository, so that `src/` is importable.

Usage
-----
python test_files/test_single_image.py \
    --image_path ./demo/image.jpg \
    --ckpt_cls $CKPT_DIR/<classification_checkpoint>.pth \
    --ckpt_seg $CKPT_DIR/<segmentation_checkpoint>.pth \
    --output_dir ./demo/output \
    --warmup
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Get the directory of the current script (folder a)
current_dir = os.path.dirname(os.path.abspath(__file__))

# Get the parent directory (folder b)
parent_dir = os.path.dirname(current_dir)

# Add the parent directory to sys.path
sys.path.append(parent_dir)
from src.utils_detection import get_transforms_multiclass
from src.utils_localization import get_model
from src.paths import OUTPUT_DIR

from src.data import mask_unaware_crop
from src.segmentation_head import TamperSegHead


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Single-image detection and tamper localization")
    parser.add_argument("--image_path", required=True, help="Path to a single input image")
    parser.add_argument("--ckpt_cls", required=True, help="Path to classification checkpoint (.pth)")
    parser.add_argument("--ckpt_seg", required=True, help="Path to segmentation head checkpoint (.pth)")
    parser.add_argument("--output_dir", default=str(OUTPUT_DIR / "single_image"), type=str,
                         help="Where to save the predicted mask / overlay")
    parser.add_argument("--backbone", default="vit_base_patch14_dinov2", type=str,
                         help="Frozen backbone shared by both heads")
    parser.add_argument("--selected_layers", default="2,5,8,11", type=str,
                         help="Comma-separated block indices whose patch tokens feed "
                              "the segmentation head (0-indexed)")
    parser.add_argument("--nproj", default=2, type=int)
    parser.add_argument("--proj_dim", default=512, type=int)
    parser.add_argument("--mask_threshold", default=0.1, type=float,
                         help="Threshold on sigmoid mask probability to binarize the mask")
    parser.add_argument(
        "--warmup", action="store_true", default=False,
        help="Run one throwaway forward pass before timing (recommended on "
             "GPU, since the first call pays for CUDA kernel warmup).",
    )
    return parser.parse_args(argv)


def load_models(args, device):
    """Load the classification model (which owns the frozen backbone) and the
    segmentation head. Returns both, the test transform, and the load time."""
    t0 = time.perf_counter()

    cls_model = get_model(
        device=device,
        backbone=args.backbone,
        ckpt_path=args.ckpt_cls,
        selected_layers=args.selected_layers,
        nproj=args.nproj,
        proj_dim=args.proj_dim,
    )
    cls_model.to(device).eval()

    seg_head = TamperSegHead()
    seg_head.to(device)
    ckpt = torch.load(args.ckpt_seg, map_location="cpu")
    if "model_state_dict" in ckpt:
        seg_head.load_state_dict(ckpt["model_state_dict"])
    else:
        seg_head.load_state_dict(ckpt)
    seg_head.eval()

    _, _, transforms_test = get_transforms_multiclass()

    load_time = time.perf_counter() - t0
    return cls_model, seg_head, transforms_test, load_time


def preprocess_image(image_path, transforms_test, device):
    """Load the image, apply the center crop, and turn it into the tensor the
    backbone expects."""
    t0 = time.perf_counter()

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")
    image, _ = mask_unaware_crop(image, None)
    tensor = transforms_test(image).unsqueeze(0).to(device)

    preprocess_time = time.perf_counter() - t0
    return image, tensor, preprocess_time


def run_classification(cls_model, tensor, device):
    """Classify the image. This is the single backbone pass: it also stores
    the patch tokens that the segmentation head will reuse."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        logits, _ = cls_model(tensor)
        probabilities = F.softmax(logits, dim=1)

    if device.type == "cuda":
        torch.cuda.synchronize()
    cls_time = time.perf_counter() - t0

    probabilities = probabilities.detach().cpu().numpy()[0]
    pred_class = int(probabilities.argmax())
    return probabilities, pred_class, cls_time


def run_segmentation(cls_model, seg_head, tensor, layers, device):
    """Decode the tamper mask from the patch tokens the classification pass
    already produced. The backbone is not run a second time."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    patch_size = cls_model.dino.patch_embed.patch_size[0]
    patch_h = tensor.shape[2] // patch_size
    patch_w = tensor.shape[3] // patch_size

    with torch.no_grad():
        fmaps = []
        for layer_idx in layers:
            tokens = cls_model.get_patch_tokens(layer_idx)
            if tokens is None:
                raise RuntimeError(
                    f"No patch tokens stored for block {layer_idx}. Run "
                    f"classification first, and pass --selected_layers matching "
                    f"the blocks the segmentation head was trained on."
                )
            # the backbone stores them on CPU to keep memory down
            fmaps.append(tokens.float().to(device))

        mask_pred = seg_head(fmaps, patch_h, patch_w)
        mask_pred = F.interpolate(
            mask_pred, size=(tensor.shape[2], tensor.shape[3]),
            mode="bilinear", align_corners=True,
        )
        mask_prob = torch.sigmoid(mask_pred)

    if device.type == "cuda":
        torch.cuda.synchronize()
    seg_time = time.perf_counter() - t0

    return mask_prob, seg_time


def save_mask_outputs(mask_prob, threshold, image_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(image_path))[0]

    mask_np = mask_prob.detach().squeeze().cpu().numpy()
    mask_binary = (mask_np > threshold).astype(np.float32)

    mask_color = (mask_np * 255).astype(np.uint8)
    mask_color = cv2.applyColorMap(mask_color, cv2.COLORMAP_JET)
    color_path = os.path.join(output_dir, base + "_predicted_mask_color.png")
    cv2.imwrite(color_path, mask_color)

    binary_path = os.path.join(output_dir, base + "_predicted_mask_binary.png")
    cv2.imwrite(binary_path, (mask_binary * 255).astype(np.uint8))

    coverage = 100.0 * mask_binary.sum() / mask_binary.size
    return color_path, binary_path, coverage


def main(argv):
    args = parse_args(argv)
    args.selected_layers = [int(x) for x in args.selected_layers.split(",")]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("WARNING: CUDA not available, running on CPU (will be slow).")

    print("Loading models (backbone=%s) ..." % args.backbone)
    cls_model, seg_head, transforms_test, load_time = load_models(args, device)
    print("Model load time: %.3fs" % load_time)

    image, tensor, preprocess_time = preprocess_image(args.image_path, transforms_test, device)
    print("Preprocessing time: %.2f ms" % (preprocess_time * 1000))

    if args.warmup and device.type == "cuda":
        print("Running warmup pass (not timed) ...")
        run_classification(cls_model, tensor, device)
        run_segmentation(cls_model, seg_head, tensor, args.selected_layers, device)

    probabilities, pred_class, cls_time = run_classification(cls_model, tensor, device)

    if pred_class == 2:
        print("Predicted class is 2 (tampered), running segmentation ...")
        mask_prob, seg_time = run_segmentation(
            cls_model, seg_head, tensor, args.selected_layers, device
        )
        color_path, binary_path, coverage = save_mask_outputs(
            mask_prob, args.mask_threshold, args.image_path, args.output_dir
        )
        print("Tampered-area coverage (mask > %.2f): %.2f%%" % (args.mask_threshold, coverage))
        print("Saved mask (color)  : %s" % color_path)
        print("Saved mask (binary) : %s" % binary_path)
    else:
        seg_time = 0.0

    print("\n===== Output =====")
    print("Image           : %s" % args.image_path)
    for cls_id, prob in enumerate(probabilities):
        print("  class %d: %.1f%%" % (cls_id, prob * 100))
    print("Predicted class : %d" % pred_class)

    print("\n===== Timing summary =====")
    print("Model load time         : %.3f s" % load_time)
    print("Preprocessing time      : %.2f ms" % (preprocess_time * 1000))
    print("Classification inference: %.2f ms" % (cls_time * 1000))
    print("Segmentation decode     : %.2f ms" % (seg_time * 1000))
    print("Total (excl. load)      : %.2f ms" % ((preprocess_time + cls_time + seg_time) * 1000))


if __name__ == "__main__":
    main(sys.argv[1:])
