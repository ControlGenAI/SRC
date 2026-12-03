"""
Sampling & FID evaluation script for Scout-Refine-Correct (SRC) on LightningDiT.

Supports:
  1. Standard SRC KxR inference (`sc_inference_mode: dynamic_scout_fixed_dt`)
  2. FID-oracle Best-of-N baseline (`verifier_model: fid`, `N_candidates > 1`)
  3. Joint Best-of-N + SRC:
     - Setup A (refine-then-select): `verifier_model: fid`, `N_candidates > 1` with SRC KxR
     - Setup B (select-then-refine): `bestofn_mode: then_refine` (N cheap candidates ->
       FID-oracle selection without mutating stats -> refine only the winner from its noise z)
  4. Demo 2x4 image grid (`--demo`)
"""

import argparse
import math
import os
from time import strftime

import numpy as np
import torch
import yaml
from accelerate import Accelerator
from PIL import Image
from tqdm import tqdm

from datasets.img_latent_dataset import ImgLatentDataset
from models.lightningdit import LightningDiT_models
from tokenizer.vavae import VA_VAE
from transport import Sampler, create_transport
from verifiers import FIDOracleVerifier, NaiveVerifier


def get_verifier_model(verifier_model_name, train_config=None):
    if verifier_model_name == "fid":
        assert train_config is not None and "fid_reference_file" in train_config.get("data", {}), (
            "fid_reference_file must be specified in config['data'] to use the FID oracle verifier"
        )
        return FIDOracleVerifier(ref_stats_path=train_config["data"]["fid_reference_file"])
    if verifier_model_name == "naive":
        return NaiveVerifier()
    raise ValueError(
        f"Unsupported verifier_model: {verifier_model_name!r}. Expected 'naive' or 'fid'."
    )


class ModelCallCounter:
    """Callable wrapper around a model function that counts forward invocations (NFEs)."""

    def __init__(self, model_fn):
        self.model_fn = model_fn
        self.count = 0
        self.total = 0
        self.__self__ = getattr(model_fn, "__self__", None)
        self.__func__ = getattr(model_fn, "__func__", None)

    def __call__(self, *args, **kwargs):
        self.count += 1
        self.total += 1
        return self.model_fn(*args, **kwargs)

    def reset(self):
        self.count = 0


def print_with_prefix(*messages):
    prefix = f"\033[34m[SRC-Sampling {strftime('%Y-%m-%d %H:%M:%S')}]\033[0m"
    print(f"{prefix}: {' '.join(map(str, messages))}")


def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_model(train_config, latent_size):
    mcfg = train_config["model"]
    return LightningDiT_models[mcfg["model_type"]](
        input_size=latent_size,
        num_classes=train_config["data"]["num_classes"],
        use_qknorm=mcfg.get("use_qknorm", False),
        use_swiglu=mcfg.get("use_swiglu", False),
        use_rope=mcfg.get("use_rope", False),
        use_rmsnorm=mcfg.get("use_rmsnorm", False),
        wo_shift=mcfg.get("wo_shift", False),
        in_channels=mcfg.get("in_chans", 32),
        learn_sigma=mcfg.get("learn_sigma", False),
        trainable_pos_embed=mcfg.get("trainable_pos_embed", False),
        adapt_rope_ft=mcfg.get("adapt_rope_ft", False),
        separate_s_embedder=mcfg.get("separate_s_embedder", False),
        add_offset_to_s=mcfg.get("add_offset_to_s", False),
        e_s_init_std=mcfg.get("e_s_init_std", 0.0),
        drop_null_s_tokens=mcfg.get("drop_null_s_tokens", False),
    )


def load_checkpoint(model, ckpt_path, rank=0):
    checkpoint = torch.load(ckpt_path, map_location=lambda storage, loc: storage)
    if "ema" in checkpoint:
        checkpoint = checkpoint["ema"]
    elif "model" in checkpoint:
        checkpoint = checkpoint["model"]
    missing, unexpected = model.load_state_dict(checkpoint, strict=False)
    if missing and rank == 0:
        print_with_prefix(f"[WARNING] Missing keys: {missing}")
    if unexpected and rank == 0:
        print_with_prefix(f"[WARNING] Unexpected keys: {unexpected}")
    return model


def _build_folder_name(train_config, ckpt_path, cfg_scale, bestofn_b=False):
    scfg = train_config["sample"]
    cfg_interval_start = scfg.get("cfg_interval_start", 0.0)
    timestep_shift = scfg.get("timestep_shift", 0.0)
    ckpt_tag = os.path.basename(ckpt_path).split(".")[0]
    parts = [
        train_config["model"]["model_type"].replace("/", "-"),
        f"ckpt-{ckpt_tag}",
        scfg["sampling_method"],
        str(scfg["num_sampling_steps"]),
        f"interval{cfg_interval_start:.2f}",
        f"cfg{cfg_scale:.2f}",
        f"shift{timestep_shift:.2f}",
    ]
    if "self-guidance" in train_config:
        sg = train_config["self-guidance"]
        k = sg.get("scout_num_steps", 0)
        r = sg.get("scout_rounds", 0)
        parts.append(f"k{k}-r{r}")
    if scfg.get("N_candidates", 1) > 1:
        tag = "bestofn-b" if bestofn_b else "bestofn"
        parts.append(f"{tag}-n{scfg['N_candidates']}-{scfg.get('verifier_model', 'naive')}")
    if scfg.get("run_tag"):
        parts.append(str(scfg["run_tag"]))
    return "-".join(parts).lower()


def do_sample(
    train_config,
    accelerator,
    ckpt_path,
    model,
    demo_sample_mode=False,
    out_image_name="demo_samples.png",
    out_dir_override=None,
    just_eval=False,
):
    """Run sampling for single-sample SRC, Best-of-N baseline, or Best-of-N Setup A."""
    scfg = train_config["sample"]
    cfg_scale = scfg["cfg_scale"]
    cfg_interval_start = scfg.get("cfg_interval_start", 0.0)
    timestep_shift = scfg.get("timestep_shift", 0.0)
    N = scfg.get("N_candidates", 1)
    verifier_name = scfg.get("verifier_model", "naive")
    verifier_model = get_verifier_model(verifier_name, train_config=train_config)

    if out_dir_override is not None:
        sample_folder_dir = out_dir_override
    else:
        folder_name = _build_folder_name(train_config, ckpt_path, cfg_scale, bestofn_b=False)
        sample_folder_dir = os.path.join(
            train_config["train"]["output_dir"], train_config["train"]["exp_name"], folder_name
        )

    if accelerator.process_index == 0:
        print_with_prefix("Sample_folder_dir=", sample_folder_dir)
        print_with_prefix("ckpt_path=", ckpt_path)
        print_with_prefix("cfg_scale=", cfg_scale)
        print_with_prefix("N_candidates=", N, "verifier_model=", verifier_name)

    if just_eval:
        return sample_folder_dir

    if not demo_sample_mode:
        if os.path.exists(sample_folder_dir):
            png_files = [f for f in os.listdir(sample_folder_dir) if f.endswith(".png")]
            if len(png_files) >= scfg["fid_num"]:
                if accelerator.process_index == 0:
                    print_with_prefix(
                        f"Found {len(png_files)} PNG files in {sample_folder_dir}, skipping sampling."
                    )
                return sample_folder_dir
        elif accelerator.process_index == 0:
            os.makedirs(sample_folder_dir, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = True
    assert torch.cuda.is_available(), "Sampling requires at least one GPU."
    torch.set_grad_enabled(False)

    device = accelerator.device
    rank = accelerator.local_process_index
    seed = train_config["train"]["global_seed"] * accelerator.num_processes + accelerator.process_index
    torch.manual_seed(seed)

    downsample_ratio = train_config["vae"].get("downsample_ratio", 16)
    latent_size = train_config["data"]["image_size"] // downsample_ratio

    model = load_checkpoint(model, ckpt_path, rank=rank)
    model.eval().to(device)

    transport = create_transport(
        train_config["transport"]["path_type"],
        train_config["transport"]["prediction"],
        train_config["transport"]["loss_weight"],
        train_config["transport"]["train_eps"],
        train_config["transport"]["sample_eps"],
        use_cosine_loss=train_config["transport"].get("use_cosine_loss", False),
        use_lognorm=train_config["transport"].get("use_lognorm", False),
    )
    sampler = Sampler(transport)

    use_self_conditioning = "self-guidance" in train_config
    sg_kwargs = train_config.get("self-guidance", {})
    sample_fn = sampler.sample_ode(
        sampling_method=scfg["sampling_method"],
        num_steps=scfg["num_sampling_steps"],
        atol=scfg["atol"],
        rtol=scfg["rtol"],
        reverse=scfg["reverse"],
        timestep_shift=timestep_shift,
        self_conditioning=use_self_conditioning,
        sg_kwargs=sg_kwargs,
    )

    vae = VA_VAE(f"tokenizer/configs/{train_config['vae']['model_name']}.yaml")
    dataset = ImgLatentDataset(
        data_dir=train_config["data"]["data_path"],
        latent_norm=train_config["data"].get("latent_norm", False),
        latent_multiplier=train_config["data"].get("latent_multiplier", 0.18215),
    )
    latent_mean, latent_std = dataset.get_latent_stats()
    latent_multiplier = train_config["data"].get("latent_multiplier", 0.18215)
    latent_mean = latent_mean.clone().detach().to(device)
    latent_std = latent_std.clone().detach().to(device)

    using_cfg = cfg_scale > 1.0
    _nfe_base_fn = model.forward_with_cfg if using_cfg else model.forward
    nfe_counter = ModelCallCounter(_nfe_base_fn)
    nfe_logged = [False]

    if demo_sample_mode:
        if accelerator.process_index == 0:
            images = []
            for label in tqdm([975, 3, 207, 387, 388, 88, 979, 279], desc="Demo grid"):
                z = torch.randn(1, model.in_channels, latent_size, latent_size, device=device)
                y = torch.tensor([label], device=device)
                if using_cfg:
                    z = torch.cat([z, z], 0)
                    y = torch.cat([y, torch.tensor([1000], device=device)], 0)
                    model_kwargs = dict(
                        y=y,
                        cfg_scale=cfg_scale,
                        cfg_interval=True,
                        cfg_interval_start=cfg_interval_start,
                    )
                else:
                    model_kwargs = dict(y=y)
                nfe_counter.reset()
                latents = sample_fn(z, nfe_counter, **model_kwargs)[-1]
                if not nfe_logged[0]:
                    print_with_prefix(f"NFE per sample: {nfe_counter.count}")
                    nfe_logged[0] = True
                if using_cfg:
                    latents, _ = latents.chunk(2, dim=0)
                latents = (latents * latent_std) / latent_multiplier + latent_mean
                images.append(vae.decode_to_images(latents)[0])

            all_images = np.stack(images)
            h, w = all_images.shape[1:3]
            grid = np.zeros((2 * h, 4 * w, 3), dtype=np.uint8)
            for idx, img in enumerate(all_images):
                r_idx, c_idx = divmod(idx, 4)
                grid[r_idx * h : (r_idx + 1) * h, c_idx * w : (c_idx + 1) * w] = img

            save_path = (
                out_image_name
                if os.sep in out_image_name or "/" in out_image_name
                else os.path.join("demo_images", out_image_name)
            )
            os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
            Image.fromarray(grid).save(save_path)
            print_with_prefix(f"Saved demo grid to {save_path}")
        return None

    accelerator.wait_for_everyone()
    n = scfg["per_proc_batch_size"]
    global_batch_size = n * accelerator.num_processes
    total_samples = int(math.ceil(scfg["fid_num"] / global_batch_size) * global_batch_size)
    samples_needed_this_gpu = total_samples // accelerator.num_processes
    iterations = samples_needed_this_gpu // n

    valid_num_samples = len(
        [
            f
            for f in os.listdir(sample_folder_dir)
            if f.endswith(".png") and os.path.getsize(os.path.join(sample_folder_dir, f)) > 0
        ]
    )
    done_iterations = (valid_num_samples // accelerator.num_processes) // n
    if done_iterations > 0 and accelerator.process_index == 0:
        print_with_prefix(f"Resuming: skipping {done_iterations} completed iterations ({valid_num_samples} images).")

    pbar = range(done_iterations, iterations)
    pbar = tqdm(pbar, total=iterations - done_iterations) if rank == 0 else pbar
    total = done_iterations * global_batch_size

    for _ in pbar:
        candidate_images = []
        y = torch.randint(0, train_config["data"]["num_classes"], (n,), device=device)
        for _ in range(N):
            z = torch.randn(n, model.in_channels, latent_size, latent_size, device=device)
            if using_cfg:
                z_in = torch.cat([z, z], 0)
                y_in = torch.cat([y, torch.tensor([1000] * n, device=device)], 0)
                model_kwargs = dict(
                    y=y_in,
                    cfg_scale=cfg_scale,
                    cfg_interval=True,
                    cfg_interval_start=cfg_interval_start,
                )
            else:
                z_in = z
                model_kwargs = dict(y=y)

            nfe_counter.reset()
            samples = sample_fn(z_in, nfe_counter, **model_kwargs)[-1]
            if accelerator.process_index == 0 and not nfe_logged[0]:
                print_with_prefix(f"NFE per candidate: {nfe_counter.count} (total NFE/sample: {nfe_counter.count * N})")
                nfe_logged[0] = True
            if using_cfg:
                samples, _ = samples.chunk(2, dim=0)
            samples = (samples * latent_std) / latent_multiplier + latent_mean
            candidate_images.append(vae.decode_to_images(samples))

        if isinstance(verifier_model, FIDOracleVerifier):
            best_idx = verifier_model.select_best_batch(candidate_images)
            samples = list(candidate_images[best_idx])
        else:
            samples = list(candidate_images[0])

        for j, sample in enumerate(samples):
            index = j * accelerator.num_processes + accelerator.process_index + total
            out_path = os.path.join(sample_folder_dir, f"{index:06d}.png")
            if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                continue
            Image.fromarray(sample).save(out_path)
        total += global_batch_size
        accelerator.wait_for_everyone()

    return sample_folder_dir


def do_sample_bestofn_then_refine(
    train_config,
    accelerator,
    ckpt_path,
    model,
    out_dir_override=None,
    just_eval=False,
):
    """Joint Best-of-N + SRC Setup B (select-then-refine):
    Draw N cheap candidates -> select winner via FIDOracleVerifier without mutating
    running stats -> refine only the winner from its initial noise z -> update stats.
    """
    assert "bestofn_cheap_self_guidance" in train_config, (
        "bestofn_mode: then_refine requires train_config['bestofn_cheap_self_guidance']"
    )
    assert "self-guidance" in train_config, (
        "bestofn_mode: then_refine requires train_config['self-guidance'] for the refine pass"
    )

    scfg = train_config["sample"]
    cfg_scale = scfg["cfg_scale"]
    cfg_interval_start = scfg.get("cfg_interval_start", 0.0)
    timestep_shift = scfg.get("timestep_shift", 0.0)
    N = scfg["N_candidates"]
    verifier_model = get_verifier_model(scfg["verifier_model"], train_config=train_config)
    assert isinstance(verifier_model, FIDOracleVerifier), (
        "bestofn_mode: then_refine requires sample.verifier_model: fid"
    )

    if out_dir_override is not None:
        sample_folder_dir = out_dir_override
    else:
        folder_name = _build_folder_name(train_config, ckpt_path, cfg_scale, bestofn_b=True)
        sample_folder_dir = os.path.join(
            train_config["train"]["output_dir"], train_config["train"]["exp_name"], folder_name
        )

    if accelerator.process_index == 0:
        print_with_prefix("Sample_folder_dir=", sample_folder_dir)
        print_with_prefix("ckpt_path=", ckpt_path)
        print_with_prefix("Setup B (select-then-refine) N_candidates=", N)

    if just_eval:
        return sample_folder_dir

    if os.path.exists(sample_folder_dir):
        png_files = [f for f in os.listdir(sample_folder_dir) if f.endswith(".png")]
        if len(png_files) >= scfg["fid_num"]:
            if accelerator.process_index == 0:
                print_with_prefix(f"Found {len(png_files)} PNG files in {sample_folder_dir}, skipping sampling.")
            return sample_folder_dir
    elif accelerator.process_index == 0:
        os.makedirs(sample_folder_dir, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = True
    assert torch.cuda.is_available(), "Sampling requires at least one GPU."
    torch.set_grad_enabled(False)

    device = accelerator.device
    rank = accelerator.local_process_index
    seed = train_config["train"]["global_seed"] * accelerator.num_processes + accelerator.process_index
    torch.manual_seed(seed)

    downsample_ratio = train_config["vae"].get("downsample_ratio", 16)
    latent_size = train_config["data"]["image_size"] // downsample_ratio

    model = load_checkpoint(model, ckpt_path, rank=rank)
    model.eval().to(device)

    transport = create_transport(
        train_config["transport"]["path_type"],
        train_config["transport"]["prediction"],
        train_config["transport"]["loss_weight"],
        train_config["transport"]["train_eps"],
        train_config["transport"]["sample_eps"],
        use_cosine_loss=train_config["transport"].get("use_cosine_loss", False),
        use_lognorm=train_config["transport"].get("use_lognorm", False),
    )
    sampler = Sampler(transport)

    cheap_sg_kwargs = train_config["bestofn_cheap_self_guidance"]
    refine_sg_kwargs = train_config["self-guidance"]
    cheap_self_conditioning = cheap_sg_kwargs.get("self_conditioning", True)

    common_ode_kwargs = dict(
        sampling_method=scfg["sampling_method"],
        num_steps=scfg["num_sampling_steps"],
        atol=scfg["atol"],
        rtol=scfg["rtol"],
        reverse=scfg["reverse"],
        timestep_shift=timestep_shift,
    )
    sample_fn_cheap = sampler.sample_ode(
        self_conditioning=cheap_self_conditioning, sg_kwargs=cheap_sg_kwargs, **common_ode_kwargs
    )
    sample_fn_refine = sampler.sample_ode(
        self_conditioning=True, sg_kwargs=refine_sg_kwargs, **common_ode_kwargs
    )

    vae = VA_VAE(f"tokenizer/configs/{train_config['vae']['model_name']}.yaml")
    dataset = ImgLatentDataset(
        data_dir=train_config["data"]["data_path"],
        latent_norm=train_config["data"].get("latent_norm", False),
        latent_multiplier=train_config["data"].get("latent_multiplier", 0.18215),
    )
    latent_mean, latent_std = dataset.get_latent_stats()
    latent_multiplier = train_config["data"].get("latent_multiplier", 0.18215)
    latent_mean = latent_mean.clone().detach().to(device)
    latent_std = latent_std.clone().detach().to(device)

    using_cfg = cfg_scale > 1.0
    _nfe_base_fn = model.forward_with_cfg if using_cfg else model.forward
    nfe_counter = ModelCallCounter(_nfe_base_fn)
    nfe_logged = [False]

    accelerator.wait_for_everyone()
    n = scfg["per_proc_batch_size"]
    global_batch_size = n * accelerator.num_processes
    total_samples = int(math.ceil(scfg["fid_num"] / global_batch_size) * global_batch_size)
    samples_needed_this_gpu = total_samples // accelerator.num_processes
    iterations = samples_needed_this_gpu // n

    valid_num_samples = len(
        [
            f
            for f in os.listdir(sample_folder_dir)
            if f.endswith(".png") and os.path.getsize(os.path.join(sample_folder_dir, f)) > 0
        ]
    )
    done_iterations = (valid_num_samples // accelerator.num_processes) // n
    pbar = range(done_iterations, iterations)
    pbar = tqdm(pbar, total=iterations - done_iterations) if rank == 0 else pbar
    total = done_iterations * global_batch_size

    for _ in pbar:
        y = torch.randint(0, train_config["data"]["num_classes"], (n,), device=device)
        if using_cfg:
            y_in = torch.cat([y, torch.tensor([1000] * n, device=device)], 0)
            model_kwargs = dict(
                y=y_in,
                cfg_scale=cfg_scale,
                cfg_interval=True,
                cfg_interval_start=cfg_interval_start,
            )
        else:
            model_kwargs = dict(y=y)

        candidate_images = []
        candidate_zs = []
        cheap_nfe = 0
        for _ in range(N):
            z = torch.randn(n, model.in_channels, latent_size, latent_size, device=device)
            z_in = torch.cat([z, z], 0) if using_cfg else z
            nfe_counter.reset()
            cheap_latents = sample_fn_cheap(z_in, nfe_counter, **model_kwargs)[-1]
            cheap_nfe = nfe_counter.count
            if using_cfg:
                cheap_latents, _ = cheap_latents.chunk(2, dim=0)
            cheap_latents = (cheap_latents * latent_std) / latent_multiplier + latent_mean
            candidate_images.append(vae.decode_to_images(cheap_latents))
            candidate_zs.append(z)

        best_idx = verifier_model.select_best_batch_index(candidate_images)
        z_winner = candidate_zs[best_idx]

        z_winner_in = torch.cat([z_winner, z_winner], 0) if using_cfg else z_winner
        nfe_counter.reset()
        refined_latents = sample_fn_refine(z_winner_in, nfe_counter, **model_kwargs)[-1]
        if accelerator.process_index == 0 and not nfe_logged[0]:
            print_with_prefix(
                f"NFE cheap={cheap_nfe} x {N} + refine={nfe_counter.count} "
                f"(total={cheap_nfe * N + nfe_counter.count})"
            )
            nfe_logged[0] = True
        if using_cfg:
            refined_latents, _ = refined_latents.chunk(2, dim=0)
        refined_latents = (refined_latents * latent_std) / latent_multiplier + latent_mean
        samples = vae.decode_to_images(refined_latents)

        verifier_model.update_stats(list(samples))

        for j, sample in enumerate(samples):
            index = j * accelerator.num_processes + accelerator.process_index + total
            out_path = os.path.join(sample_folder_dir, f"{index:06d}.png")
            if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                continue
            Image.fromarray(sample).save(out_path)
        total += global_batch_size
        accelerator.wait_for_everyone()

    return sample_folder_dir


def parse_args():
    parser = argparse.ArgumentParser(description="SRC Inference and FID Evaluation")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--ckpt_path", type=str, default=None, help="Override checkpoint path")
    parser.add_argument("--K", type=int, default=None, help="Override SRC scout depth K (scout_num_steps)")
    parser.add_argument("--R", type=int, default=None, help="Override SRC refinement rounds R (scout_rounds)")
    parser.add_argument("--scout_dt", type=float, default=None, help="Override fixed scout step size delta")
    parser.add_argument("--cfg_scale", type=float, default=None, help="Override CFG scale")
    parser.add_argument("--num_steps", type=int, default=None, help="Override main Euler steps T")
    parser.add_argument("--fid_num", type=int, default=None, help="Override number of samples to generate")
    parser.add_argument("--verifier", type=str, default=None, choices=["naive", "fid"], help="Override verifier")
    parser.add_argument("--n_candidates", type=int, default=None, help="Override Best-of-N candidate count")
    parser.add_argument("--bestofn_mode", type=str, default=None, choices=["standard", "then_refine"])
    parser.add_argument("--out_dir", type=str, default=None, help="Override output sample directory")
    parser.add_argument("--run_tag", type=str, default=None, help="Optional suffix tag for output directory")
    parser.add_argument("--demo", action="store_true", default=False, help="Generate a 2x4 demo image grid")
    parser.add_argument("--out_image_name", type=str, default="demo_samples.png")
    parser.add_argument("--just_eval", action="store_true", default=False, help="Skip sampling and compute FID")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    accelerator = Accelerator()
    train_config = load_config(args.config)

    if args.ckpt_path is not None:
        train_config["ckpt_path"] = args.ckpt_path
    if args.cfg_scale is not None:
        train_config["sample"]["cfg_scale"] = args.cfg_scale
    if args.num_steps is not None:
        train_config["sample"]["num_sampling_steps"] = args.num_steps
    if args.fid_num is not None:
        train_config["sample"]["fid_num"] = args.fid_num
    if args.verifier is not None:
        train_config["sample"]["verifier_model"] = args.verifier
    if args.n_candidates is not None:
        train_config["sample"]["N_candidates"] = args.n_candidates
    if args.bestofn_mode is not None:
        train_config["sample"]["bestofn_mode"] = None if args.bestofn_mode == "standard" else args.bestofn_mode
    if args.run_tag is not None:
        train_config["sample"]["run_tag"] = args.run_tag

    if "self-guidance" in train_config:
        sg = train_config["self-guidance"]
        if args.K is not None:
            sg["scout_num_steps"] = args.K
        if args.R is not None:
            sg["scout_rounds"] = args.R
        if args.scout_dt is not None:
            sg["scout_dt"] = args.scout_dt

    assert "ckpt_path" in train_config and train_config["ckpt_path"], "ckpt_path must be specified"
    ckpt_dir = train_config["ckpt_path"]

    downsample_ratio = train_config["vae"].get("downsample_ratio", 16)
    latent_size = train_config["data"]["image_size"] // downsample_ratio
    model = build_model(train_config, latent_size)

    bestofn_mode = train_config.get("sample", {}).get("bestofn_mode", None)
    if bestofn_mode == "then_refine" and not args.demo:
        sample_folder_dir = do_sample_bestofn_then_refine(
            train_config,
            accelerator,
            ckpt_path=ckpt_dir,
            model=model,
            out_dir_override=args.out_dir,
            just_eval=args.just_eval,
        )
    else:
        sample_folder_dir = do_sample(
            train_config,
            accelerator,
            ckpt_path=ckpt_dir,
            model=model,
            demo_sample_mode=args.demo,
            out_image_name=args.out_image_name,
            out_dir_override=args.out_dir,
            just_eval=args.just_eval,
        )

    if not args.demo and accelerator.process_index == 0:
        from tools.calculate_fid import calculate_fid_given_paths

        print_with_prefix(f"Calculating reference FID with {train_config['sample']['fid_num']} samples...")
        fid_ref = train_config["data"]["fid_reference_file"]
        fid = calculate_fid_given_paths(
            [fid_ref, sample_folder_dir],
            batch_size=50,
            dims=2048,
            device="cuda",
            num_workers=8,
            sp_len=train_config["sample"]["fid_num"],
        )
        print_with_prefix("fid=", fid)
        with open(os.path.join(sample_folder_dir, "fid.txt"), "w") as f:
            f.write(str(fid))
