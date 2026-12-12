"""Verify that replicating greyscale to 3 channels is a sound way to feed the ImageNet-pretrained ResNet-50.

Checks
 1. Pretrained weights really load (encoder differs from a random init; BN running stats are non-trivial).
 2. Equivalence: with identical normalisation on all channels, a 3-channel model on replicated grey gives the
    same output as a 1-channel model whose first conv is the channel-sum of the pretrained kernel (what smp's
    in_channels=1 does). Replication therefore loses nothing and adds only negligible input cost.
 3. Encoder activation health on real Mars training images under each normalisation candidate (ImageNet vs
    train-split statistics): fraction of active (non-zero) post-ReLU units and feature spread per stage.
Usage: python -I src/verify_rgb.py   ->  reports/phase2/rgb_verification.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import project_env  # noqa: E402
import segmentation_models_pytorch as smp  # noqa: E402
import torch  # noqa: E402

from data import AI4MarsDataset, gpu_preprocess  # noqa: E402


@torch.no_grad()
def main():
    dev = "cuda"
    stats = json.load(open(os.path.join(project_env.MANIFESTS, "train_stats_v1.json")))
    norms = stats["normalisation_candidates"]
    res = {}

    torch.manual_seed(0)
    m3 = smp.DeepLabV3Plus("resnet50", encoder_weights="imagenet", classes=4).to(dev).eval()
    torch.manual_seed(0)
    rnd = smp.DeepLabV3Plus("resnet50", encoder_weights=None, classes=4).to(dev).eval()
    w = m3.encoder.conv1.weight
    res["1_pretrained_loaded"] = {
        "conv1_weight_shape": list(w.shape),
        "conv1_differs_from_random_init": bool(not torch.allclose(w, rnd.encoder.conv1.weight)),
        "bn1_running_mean_abs_mean": round(float(m3.encoder.bn1.running_mean.abs().mean()), 4),
        "bn1_running_var_mean": round(float(m3.encoder.bn1.running_var.mean()), 4),
        "random_init_bn1_running_var_mean": round(float(rnd.encoder.bn1.running_var.mean()), 4),
    }

    # 2. equivalence 3ch-replicated vs 1ch summed kernel
    torch.manual_seed(0)
    m1 = smp.DeepLabV3Plus("resnet50", encoder_weights="imagenet", classes=4, in_channels=1).to(dev).eval()
    sd = m3.state_dict()
    sd["encoder.conv1.weight"] = m3.encoder.conv1.weight.sum(1, keepdim=True)
    m1.load_state_dict(sd)
    cdir = os.path.join(project_env.DATA, "cache", "files_subset")
    if not os.path.isdir(cdir):  # cloud runs only have the full cache
        cdir = project_env.CACHE_DIR
    ds = AI4MarsDataset("train", size=512, mode="downscale", augment=False, source="cache", cache_dir=cdir)
    have = {f[:-4] for f in os.listdir(os.path.join(cdir, "img"))}
    ds.df = ds.df[ds.df["img_path"].str[:-4].isin(have)].head(16).reset_index(drop=True)
    x8 = torch.stack([ds[i]["image"] for i in range(len(ds))]).to(dev)
    c = norms["train_stats"]
    x3 = gpu_preprocess(x8, c["mean"], c["std"], channels_last=False)
    o3 = m3(x3)
    o1 = m1(x3[:, :1])
    res["2_equivalence_replicated_vs_1ch_summed_kernel"] = {
        "max_abs_logit_diff": float((o3 - o1).abs().max()), "max_abs_logit": float(o3.abs().max()),
        "argmax_agreement": float((o3.argmax(1) == o1.argmax(1)).float().mean()),
    }
    sd_check = smp.DeepLabV3Plus("resnet50", encoder_weights="imagenet", classes=4, in_channels=1).encoder.conv1.weight
    res["2b_smp_in_channels1_equals_channel_sum"] = bool(torch.allclose(
        sd_check.to(dev), m3.encoder.conv1.weight.sum(1, keepdim=True), atol=1e-6))

    # 3. activation health per normalisation
    enc = m3.encoder
    for name, cfg in norms.items():
        x = gpu_preprocess(x8, cfg["mean"], cfg["std"], channels_last=False)
        feats = enc(x)
        res[f"3_encoder_activations_{name}"] = {
            "input_mean_std": [round(float(x.mean()), 3), round(float(x.std()), 3)],
            "stage_active_fraction": [round(float((f > 0).float().mean()), 3) for f in feats[2:]],
            "stage_mean": [round(float(f.mean()), 3) for f in feats[2:]],
            "stage_spatial_std": [round(float(f.std((2, 3)).mean()), 3) for f in feats[2:]],
        }
    out = os.path.join(project_env.RESULTS, "rgb_verification.json")
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
