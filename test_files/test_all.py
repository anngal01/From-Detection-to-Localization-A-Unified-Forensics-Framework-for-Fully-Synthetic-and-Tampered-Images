import argparse
import os
import sys

import cv2
import multiprocessing

import numpy as np

import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import DataLoader

from sklearn.metrics import (
    average_precision_score,
    f1_score,
    accuracy_score,
    classification_report,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

# Get the directory of the current script (folder a)
current_dir = os.path.dirname(os.path.abspath(__file__))

# Get the parent directory (folder b)
parent_dir = os.path.dirname(current_dir)

# Add the parent directory to sys.path
sys.path.append(parent_dir)

from src.utils_detection import get_transforms_multiclass
from src.data import build_dataset, DATASETS, SPLITS, MODES
from src.segmentation_head import TamperSegHead
from src.utils_localization import get_model
from src.paths import OUTPUT_DIR, DATA_ROOT, ensure_dir

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#########################################################################
def save_mask_bw(mask, path, threshold=None):
    """Save a single mask as black-and-white image.

    If threshold is None, preserve the mask probability values scaled to [0,255].
    Otherwise, binarize the mask at the threshold.
    """
    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu().numpy()
    mask = np.array(mask)
    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask.squeeze(0)

    if threshold is not None:
        mask = (mask > threshold).astype(np.uint8) * 255
    else:
        mask = mask.astype(np.float32)
        if mask.max() <= 1.0 and mask.min() >= 0.0:
            mask = (mask * 255.0)
        else:
            mask = 255.0 * (mask - mask.min()) / (mask.max() - mask.min() + 1e-6)
        mask = mask.clip(0, 255)
    mask = mask.astype(np.uint8)
    cv2.imwrite(path, mask)


def save_image_rgb(tensor, path):
    """Save a single RGB image tensor to disk, undoing normalization."""
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu()
    if tensor.ndim == 3 and tensor.shape[0] in (1, 3):
        tensor = tensor.permute(1, 2, 0)
    img = tensor.numpy().astype(np.float32)

    # Undo normalization if the image was normalized with the standard DINOv2/ImageNet mean/std.
    if img.min() < 0.0 or img.max() > 1.0:
        mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
        std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
        img = img * std.reshape(1, 1, 3) + mean.reshape(1, 1, 3)

    img = (img * 255).clip(0, 255).astype(np.uint8)
    cv2.imwrite(path, img[:, :, ::-1])  # RGB -> BGR

############################################# DATASET LOADING ###########
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate classification + tamper localization on So-Fake"
    )
    parser.add_argument("--ckpt_cls", required=True,
                        help="Path to the classification checkpoint (.pth)")
    parser.add_argument("--ckpt_seg", required=True,
                        help="Path to the segmentation head checkpoint (.pth)")
    parser.add_argument("--save_failure_cases", action="store_true", default=False,
                        help="Also dump the images of low-IoU (failure) and high-IoU "
                             "(success) cases. Off by default: the evaluation only "
                             "reports metrics unless you ask for the images.")
    parser.add_argument("--output_dir", default=str(OUTPUT_DIR / "failure_cases"),
                        help="Where to save the case images (--save_failure_cases only)")
    parser.add_argument("--max_saved", default=50, type=int,
                        help="Maximum number of failure and of success cases to save")
    parser.add_argument("--batch_size", default=128, type=int)
    parser.add_argument("--dataset", default="so-fake", choices=sorted(DATASETS),
                        help="Which dataset to evaluate on")
    parser.add_argument("--split", default="test", choices=list(SPLITS),
                        help="Which split to evaluate on")
    parser.add_argument("--mode", default="streaming", choices=list(MODES),
                        help="How to load it: stream, download, or read locally")
    parser.add_argument("--num_shards", default=1, type=int,
                        help=">1 evaluates on 1/num_shards of the data, for quick runs")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    _, _, transforms_test = get_transforms_multiclass()
    testing_dataset = build_dataset(
        dataset_name=args.dataset,
        split=args.split,
        mode=args.mode,
        transforms=transforms_test,
        local_root=DATA_ROOT,
        return_filename=True,
        num_shards=args.num_shards,
    )
    test = DataLoader(
        testing_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    ckpt_cls_path = args.ckpt_cls
    ckpt_seg_path = args.ckpt_seg


    proj_dim = 512
    nproj = 2
    frozen_backbone = "vit_base_patch14_dinov2"
    selected_layers = [2, 5, 8, 11]

    cls_model = get_model(device, frozen_backbone, ckpt_cls_path, selected_layers,
                      nproj=nproj, proj_dim=proj_dim)
    cls_model.eval()

    seg_head = TamperSegHead().to(device)
    ckpt = torch.load(ckpt_seg_path, map_location="cpu")
    seg_head.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    seg_head.eval()

    #########################################################################

    patch_size = 14

    # Classification accumulators
    y_true_cls = []
    y_pred_cls = []
    y_probs_cls = []

    # Segmentation accumulators
    seg_ious = []
    seg_aucs = []
    seg_f1s = []

    softmax = F.softmax
    sigmoid = torch.sigmoid

# Directory for failure cases -- only created when we are actually saving them
    save_dir = ensure_dir(args.output_dir) if args.save_failure_cases else None
    saved_failure_count = 0
    saved_good_count = 0
    max_saved = args.max_saved
    i =0
    with torch.no_grad():
        for images, labels, masks, filenames in test:
            if i % 20 == 0:
                print(f"Processing batch {i} ")
            i+=1
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True).float().unsqueeze(1)

            B, _, H, W = images.shape
            patch_h, patch_w = H // patch_size, W // patch_size

            # -----------------------------------------
            # CLASSIFICATION STEP
            # -----------------------------------------
            logits, _ = cls_model(images)
            probs = softmax(logits, dim=1)
            preds = probs.argmax(dim=1)

            probs_np = probs.cpu().numpy()
            preds_np = preds.cpu().numpy()
            labels_np = labels.cpu().numpy()

            # accumulate
            y_true_cls.extend(labels_np.tolist())
            y_pred_cls.extend(preds_np.tolist())
            y_probs_cls.extend(probs_np)

            # -----------------------------------------
            # SEGMENTATION (only for class == 2)
            # -----------------------------------------
            for b in range(B):

                if preds_np[b] != 2:
                    continue

                fmaps = []
                missing = False

                for layer_idx in cls_model.selected_layers:
                    ptoks = cls_model.get_patch_tokens(layer_idx)
                    if ptoks is None:
                        missing = True
                        break

                    if ptoks.shape[0] != B:
                        missing = True
                        break
                    tok = ptoks[b]

                    fmaps.append(tok.unsqueeze(0).float().to(device))

                if missing or not fmaps:
                    continue

                mask_pred = seg_head(fmaps, patch_h, patch_w)
                mask_pred = F.interpolate(mask_pred, size=(H, W),
                                          mode='bilinear', align_corners=True)
                mask_prob = sigmoid(mask_pred)

                # CPU numpy conversion
                mask_prob_np = mask_prob.squeeze().cpu().numpy()

                # metrics
                y_true_mask = masks[b].cpu().numpy().ravel()
                y_score_mask = mask_prob_np.ravel()
                y_pred_mask = (y_score_mask > 0.5).astype(np.float32)

                # IoU
                inter = (y_true_mask * y_pred_mask).sum()
                union = np.clip(y_true_mask + y_pred_mask, 0, 1).sum()
                iou = float(inter / (union + 1e-6))
                seg_ious.append(iou)

                # Save failure cases efficiently
                
                if args.save_failure_cases and (0.10 <= iou <= 0.30) and saved_failure_count < max_saved:
                    filename = filenames[b]                          # already have it
                    filename_no_ext = os.path.splitext(filename)[0]
                    orig_path = os.path.join(save_dir, f"{filename_no_ext}_{saved_failure_count:02d}_iou_{iou:.3f}_orig.png")
                    save_image_rgb(images[b], orig_path)
                    prob_path = os.path.join(save_dir, f"{filename_no_ext}_{saved_failure_count:02d}_iou_{iou:.3f}_pred_prob_bw.png")
                    save_mask_bw(mask_prob_np, prob_path, threshold=None)
                    path = os.path.join(save_dir, f"{filename_no_ext}_{saved_failure_count:02d}_iou_{iou:.3f}_pred_mask.png")
                    save_mask_bw(mask_prob_np, path, threshold=0.5)
                    path_gt = os.path.join(save_dir, f"{filename_no_ext}_{saved_failure_count:02d}_iou_{iou:.3f}_gt_mask.png")
                    save_mask_bw(masks[b].squeeze().cpu().numpy(), path_gt, threshold=0.5)
                    saved_failure_count += 1

                if args.save_failure_cases and (iou >= 0.90) and saved_good_count < max_saved:
                    filename = filenames[b]                          # already have it
                    filename_no_ext = os.path.splitext(filename)[0]
                    orig_path = os.path.join(save_dir, f"{filename_no_ext}_{saved_good_count:02d}_iou_{iou:.3f}_orig.png")
                    save_image_rgb(images[b], orig_path)
                    prob_path = os.path.join(save_dir, f"{filename_no_ext}_{saved_good_count:02d}_iou_{iou:.3f}_pred_prob_bw.png")
                    save_mask_bw(mask_prob_np, prob_path, threshold=None)
                    path = os.path.join(save_dir, f"{filename_no_ext}_{saved_good_count:02d}_iou_{iou:.3f}_pred_mask.png")
                    save_mask_bw(mask_prob_np, path, threshold=0.5)
                    path_gt = os.path.join(save_dir, f"{filename_no_ext}_{saved_good_count:02d}_iou_{iou:.3f}_gt_mask.png")
                    save_mask_bw(masks[b].squeeze().cpu().numpy(), path_gt, threshold=0.5)
                    saved_good_count += 1

                # AUC only when valid
                if y_true_mask.sum() > 0 and (len(y_true_mask) - y_true_mask.sum()) > 0:
                    #y_true_mask = (y_true_mask > 0).astype(np.uint8)
                    seg_aucs.append(float(roc_auc_score(y_true_mask, y_score_mask)))

                seg_f1s.append(float(f1_score(y_true_mask, y_pred_mask, zero_division=0)))

    # ------------------- Classification metrics -------------------

    y_true_cls = np.array(y_true_cls)
    y_pred_cls = np.array(y_pred_cls)
    y_probs_cls = np.vstack(y_probs_cls) if len(y_probs_cls) > 0 else np.zeros((0,3))

    class_ids = [0,1,2]
    target_names = ['real','fake','tampered']

    print("\nClassification accuracy:", accuracy_score(y_true_cls, y_pred_cls))

    print(classification_report(
        y_true_cls, y_pred_cls,
        labels=class_ids, target_names=target_names,
        zero_division=0
    ))

    # AP (macro)
    try:
        y_true_onehot = label_binarize(y_true_cls, classes=class_ids)
        test_ap_macro = average_precision_score(y_true_onehot, y_probs_cls, average="macro")
    except ValueError:
        test_ap_macro = None

    print("Macro AP:", test_ap_macro)

    # ------------------- Segmentation metrics -------------------

    mean_iou = float(np.mean(seg_ious)) if seg_ious else 0.0
    mean_auc = float(np.mean(seg_aucs)) if seg_aucs else 0.0
    mean_f1 = float(np.mean(seg_f1s)) if seg_f1s else 0.0

    print("\nSegmentation results:")
    print("Mean IoU:", mean_iou)
    print("Mean AUC:", mean_auc)
    print("Mean F1:", mean_f1)


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn', force=True)
    main()
