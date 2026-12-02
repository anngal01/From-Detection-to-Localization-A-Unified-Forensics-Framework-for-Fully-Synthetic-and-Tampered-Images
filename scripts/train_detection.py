import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils_detection import train_multiclass
from src.paths import CKPT_DIR, DATA_ROOT
import random
import torch
import numpy as np

# this function guarantees reproductivity
# other packages also support seed options, you can add to this function
def seed_everything(TORCH_SEED):
    random.seed(TORCH_SEED)
    os.environ["PYTHONHASHSEED"] = str(TORCH_SEED)
    np.random.seed(TORCH_SEED)
    torch.manual_seed(TORCH_SEED)
    torch.cuda.manual_seed_all(TORCH_SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():

    seed_everything(0)


    device = "cuda:0"
    workers = 0

    # Which dataset to train on ("so-fake" or "sid-set") and how to load it:
    #   "streaming" -> stream from the Hugging Face hub, nothing stored locally
    #   "hf"        -> download the dataset once, then read it from the cache
    #   "local"     -> read from data_root, laid out as <data_root>/<split>/<class>/
    dataset = "so-fake"
    mode = "streaming"
    data_root = DATA_ROOT  # set the DATA_ROOT env var; only used when mode == "local"
    num_shards = 1    # >1 trains on 1/num_shards of the data, for quick runs

    epochss = [3]
    epochs_reduce_lr = [6]
    backbones = [("vit_base_patch14_dinov2", 768)]
    factors = [0.2]
    nprojs = [2]
    proj_dims = [1024]
    batch_sizes = [128]
    lrs = [1e-3]
    experiments = []
    for backbone in backbones:
        for factor in factors:
            for nproj in nprojs:
                for proj_dim in proj_dims:
                    for batch_size in batch_sizes:
                        for lr in lrs:
                            experiments.append(
                                {
                                    "backbone": backbone,
                                    "factor": factor,
                                    "nproj": nproj,
                                    "proj_dim": proj_dim,
                                    "batch_size": batch_size,
                                    "lr": lr,
                                    "dataset": dataset,
                                    "mode": mode,
                                    "data_root": data_root,
                                    "num_shards": num_shards,
                                    "savpath": str(CKPT_DIR / f"{backbone[0].replace('/', '-')}_{factor}_{nproj}_{proj_dim}_{batch_size}_{lr}"),
                                }
                            )

    for experiment in experiments:
        for epoch in epochss:
            train_multiclass(
                model_setting=experiment,
                epochs=epoch,
                epochs_reduce_lr=epochs_reduce_lr,
                workers=workers,
                device=device
            )

if __name__ == "__main__":
    main()
