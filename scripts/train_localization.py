import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.utils_localization import train_segmentation_branch
from src.paths import DATA_ROOT

def main():
    device = "cuda:0"
    workers = 0

    # Which dataset to train on ("so-fake" or "sid-set") and how to load it:
    #   "streaming" -> stream from the Hugging Face hub, nothing stored locally
    #   "hf"        -> download the dataset once, then read it from the cache
    #   "local"     -> read from data_root, laid out as <data_root>/<split>/<class>/
    # The segmentation branch keeps only the tampered images either way.
    dataset = "so-fake"
    mode = "streaming"
    data_root = DATA_ROOT  # set the DATA_ROOT env var; only used when mode == "local"
    num_shards = 1    # >1 trains on 1/num_shards of the data, for quick runs

    epochss = [5, 10]
    epochs_reduce_lr = [6]
    backbones = [("vit_base_patch14_dinov2", 768)]
    layers = [(2,5,8,11)] # correspond to 3,6,9,12 because 0-indexed
    proj_dims = [512]
    batch_sizes = [128]
    lrs = [1e-3]
    experiments = []
    for backbone in backbones:
        for layer in layers:
            for proj_dim in proj_dims:
                for batch_size in batch_sizes:
                    for lr in lrs:
                        experiments.append(
                            {
                                "backbone": backbone,
                                "layers": layer,
                                "proj_dim": proj_dim,
                                "batch_size": batch_size,
                                "lr": lr,
                                "dataset": dataset,
                                "mode": mode,
                                "data_root": data_root,
                                "num_shards": num_shards,
                            }
                        )

    for experiment in experiments:
        for epoch in epochss:
            train_segmentation_branch(
                num_epochs=epoch,
                run_setting=experiment,
                workers=workers,
                device=device
            )

if __name__ == "__main__":
    main()