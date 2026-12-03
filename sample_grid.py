"""
Quick-start script to sample a grid of ImageNet-256 images with SRC.

Two modes:
  1. Default mode: samples a grid of images for selected ImageNet classes at a fixed (K, R).
  2. Progression mode (--progression): samples identical noise seeds across increasing
     (K, R) budgets (e.g. K0R0 -> K0R1 -> K2R1 -> K4R2) so each row visualizes the
     SRC refinement effect side-by-side.

Usage:
  python sample_grid.py --config configs/src_b/inference_src.yaml --ckpt_path <ckpt.pt>
  python sample_grid.py --config configs/src_b/inference_src.yaml --ckpt_path <ckpt.pt> --progression
"""

import argparse
import os

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw

from datasets.img_latent_dataset import ImgLatentDataset
from inference import build_model, load_checkpoint
from tokenizer.vavae import VA_VAE
from transport import Sampler, create_transport


DEFAULT_CLASSES = [975, 207, 388, 979, 279, 88, 387, 3]
DEFAULT_PROGRESSION = [(0, 0), (0, 1), (2, 1), (4, 2)]


def parse_progression(spec: str):
    pairs = []
    for token in spec.strip().split():
        k_s, r_s = token.split(",")
        pairs.append((int(k_s), int(r_s)))
    return pairs


def make_grid(images, n_rows: int, n_cols: int, col_labels=None):
    h, w, c = images[0].shape
    header_h = 32 if col_labels else 0
    canvas = Image.new("RGB", (n_cols * w, n_rows * h + header_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    if col_labels:
        for col_idx, text in enumerate(col_labels):
            draw.text((col_idx * w + 8, 8), text, fill=(20, 20, 20))

    for idx, img_arr in enumerate(images):
        r_idx, c_idx = divmod(idx, n_cols)
        canvas.paste(Image.fromarray(img_arr), (c_idx * w, header_h + r_idx * h))
    return canvas


@torch.no_grad()
def sample_batch(model, sampler, vae, z, y, cfg, latent_mean, latent_std, k, r, scout_dt):
    scfg = cfg["sample"]
    cfg_scale = scfg["cfg_scale"]
    cfg_interval_start = scfg.get("cfg_interval_start", 0.0)
    timestep_shift = scfg.get("timestep_shift", 0.0)
    latent_multiplier = cfg["data"].get("latent_multiplier", 1.0)
    using_cfg = cfg_scale > 1.0

    sg_kwargs = dict(cfg.get("self-guidance", {}))
    sg_kwargs["sc_inference_mode"] = "dynamic_scout_fixed_dt"
    sg_kwargs["scout_num_steps"] = k
    sg_kwargs["scout_rounds"] = r
    sg_kwargs["scout_dt"] = scout_dt
    sg_kwargs["scout_active_pct"] = 1.0

    sample_fn = sampler.sample_ode(
        sampling_method=scfg["sampling_method"],
        num_steps=scfg["num_sampling_steps"],
        atol=scfg["atol"],
        rtol=scfg["rtol"],
        reverse=scfg["reverse"],
        timestep_shift=timestep_shift,
        self_conditioning="self-guidance" in cfg,
        sg_kwargs=sg_kwargs,
    )

    if using_cfg:
        z_in = torch.cat([z, z], dim=0)
        y_null = torch.full_like(y, 1000)
        y_in = torch.cat([y, y_null], dim=0)
        model_kwargs = dict(
            y=y_in,
            cfg_scale=cfg_scale,
            cfg_interval=True,
            cfg_interval_start=cfg_interval_start,
        )
        model_fn = model.forward_with_cfg
    else:
        z_in = z
        model_kwargs = dict(y=y)
        model_fn = model.forward

    latents = sample_fn(z_in, model_fn, **model_kwargs)[-1]
    if using_cfg:
        latents, _ = latents.chunk(2, dim=0)
    latents = (latents * latent_std) / latent_multiplier + latent_mean
    return vae.decode_to_images(latents)


def main():
    parser = argparse.ArgumentParser(description="Quick-start image grid sampling for SRC.")
    parser.add_argument("--config", type=str, default="configs/src_b/inference_src.yaml")
    parser.add_argument("--ckpt_path", type=str, default=None, help="Override checkpoint path")
    parser.add_argument("--K", type=int, default=4, help="Scout depth K (single-grid mode)")
    parser.add_argument("--R", type=int, default=2, help="Refinement rounds R (single-grid mode)")
    parser.add_argument("--scout_dt", type=float, default=0.02, help="Fixed scout step size delta")
    parser.add_argument("--cfg_scale", type=float, default=None, help="Override CFG scale")
    parser.add_argument("--classes", type=int, nargs="+", default=DEFAULT_CLASSES, help="ImageNet class IDs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--progression", action="store_true", help="Show SRC refinement progression across (K, R)")
    parser.add_argument("--progression_cells", type=str, default="0,0 0,1 2,1 4,2", help='Space-separated "K,R" list')
    parser.add_argument("--out", type=str, default="demo_images/src_grid.png", help="Output PNG path")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.ckpt_path is not None:
        cfg["ckpt_path"] = args.ckpt_path
    if args.cfg_scale is not None:
        cfg["sample"]["cfg_scale"] = args.cfg_scale

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True

    downsample_ratio = cfg["vae"].get("downsample_ratio", 16)
    latent_size = cfg["data"]["image_size"] // downsample_ratio

    model = build_model(cfg, latent_size)
    model = load_checkpoint(model, cfg["ckpt_path"], rank=0).eval().to(device)

    transport = create_transport(
        cfg["transport"]["path_type"],
        cfg["transport"]["prediction"],
        cfg["transport"]["loss_weight"],
        cfg["transport"]["train_eps"],
        cfg["transport"]["sample_eps"],
        use_cosine_loss=cfg["transport"].get("use_cosine_loss", False),
        use_lognorm=cfg["transport"].get("use_lognorm", False),
    )
    sampler = Sampler(transport)
    vae = VA_VAE(f"tokenizer/configs/{cfg['vae']['model_name']}.yaml")

    dataset = ImgLatentDataset(
        data_dir=cfg["data"]["data_path"],
        latent_norm=cfg["data"].get("latent_norm", False),
        latent_multiplier=cfg["data"].get("latent_multiplier", 1.0),
    )
    latent_mean, latent_std = dataset.get_latent_stats()
    latent_mean = latent_mean.clone().detach().to(device)
    latent_std = latent_std.clone().detach().to(device)

    torch.manual_seed(args.seed)
    classes = args.classes
    z = torch.randn(len(classes), model.in_channels, latent_size, latent_size, device=device)
    y = torch.tensor(classes, device=device)
    num_steps = int(cfg["sample"]["num_sampling_steps"])

    if args.progression:
        pairs = parse_progression(args.progression_cells)
        col_imgs = []
        col_labels = []
        for k, r in pairs:
            nfe = num_steps if r == 0 else num_steps * (r * (k + 1) + 1)
            col_labels.append(f"K={k}, R={r} (NFE {nfe})")
            imgs = sample_batch(model, sampler, vae, z, y, cfg, latent_mean, latent_std, k, r, args.scout_dt)
            col_imgs.append(imgs)
        # Reorder row-major: row = sample, col = (K, R)
        ordered = [col_imgs[c][r_i] for r_i in range(len(classes)) for c in range(len(pairs))]
        grid = make_grid(ordered, n_rows=len(classes), n_cols=len(pairs), col_labels=col_labels)
    else:
        imgs = sample_batch(model, sampler, vae, z, y, cfg, latent_mean, latent_std, args.K, args.R, args.scout_dt)
        n_cols = min(4, len(classes))
        n_rows = int(np.ceil(len(classes) / n_cols))
        # Pad if needed
        while len(imgs) < n_rows * n_cols:
            imgs = list(imgs) + [np.full_like(imgs[0], 255)]
        grid = make_grid(list(imgs), n_rows=n_rows, n_cols=n_cols)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    grid.save(args.out)
    print(f"Saved sample grid to {args.out}")


if __name__ == "__main__":
    main()
