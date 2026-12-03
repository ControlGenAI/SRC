"""
Training script for Scout-Refine-Correct (SRC) on LightningDiT + VA-VAE.

Supports all three stages of the SRC training recipe:
  Stage 1: Vanilla self-conditioning (`transport.training_loss: self_guidance`)
  Stage 2: A0 self-correction warm-up (`transport.training_loss: selfcond_evolution`)
  Stage 3: Full SRC K-step scout + ReNoiseCorrect (`transport.training_loss: soar_sg_v8_fixed`)
"""

import argparse
import json
import logging
import os
from collections import OrderedDict
from copy import deepcopy
from glob import glob
from time import time

import numpy as np
import torch
import torch.backends.cuda
import torch.backends.cudnn
import torch.distributed as dist
import yaml
from accelerate import Accelerator
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from datasets.img_latent_dataset import ImgLatentDataset
from models.lightningdit import LightningDiT_models
from tokenizer.vavae import VA_VAE
from transport import Sampler, create_transport


@torch.no_grad()
def sample_demo_grid(
    ema,
    transport,
    train_config,
    latent_size,
    latent_mean,
    latent_std,
    vae,
    device,
    fixed_seed=None,
):
    """Generate a 2x4 demo image grid using the EMA model for TensorBoard logging."""
    sg_kwargs = dict(train_config.get("self-guidance", {}))
    cfg_scale = train_config["sample"]["cfg_scale"]
    cfg_interval_start = train_config["sample"].get("cfg_interval_start", 0.0)
    timestep_shift = train_config["sample"].get("timestep_shift", 0.0)
    latent_multiplier = train_config["data"].get("latent_multiplier", 0.18215)

    sampler = Sampler(transport)
    use_self_conditioning = "self-guidance" in train_config
    sample_fn = sampler.sample_ode(
        sampling_method=train_config["sample"]["sampling_method"],
        num_steps=train_config["sample"]["num_sampling_steps"],
        atol=train_config["sample"]["atol"],
        rtol=train_config["sample"]["rtol"],
        reverse=train_config["sample"]["reverse"],
        timestep_shift=timestep_shift,
        self_conditioning=use_self_conditioning,
        sg_kwargs=sg_kwargs,
    )

    ema.eval()
    if fixed_seed is not None:
        torch.manual_seed(fixed_seed)

    images = []
    for label in [975, 3, 207, 387, 388, 88, 979, 279]:
        z = torch.randn(1, ema.in_channels, latent_size, latent_size, device=device)
        y = torch.tensor([label], device=device)
        z = torch.cat([z, z], 0)
        y_null = torch.tensor([1000], device=device)
        y = torch.cat([y, y_null], 0)
        model_kwargs = dict(
            y=y,
            cfg_scale=cfg_scale,
            cfg_interval=True,
            cfg_interval_start=cfg_interval_start,
        )
        sampled_latents = sample_fn(z, ema.forward_with_cfg, **model_kwargs)[-1]
        final_latents = sampled_latents[:1]
        final_latents = (final_latents * latent_std) / latent_multiplier + latent_mean
        image_tensor = vae.model.decode(final_latents.cuda())
        image_np = torch.clamp(127.5 * image_tensor + 128.0, 0, 255)
        image_np = image_np.permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()
        images.append(image_np[0])

    all_images = np.stack(images)
    h, w = all_images.shape[1:3]
    grid = np.zeros((2 * h, 4 * w, 3), dtype=np.uint8)
    for idx, image in enumerate(all_images):
        row, col = divmod(idx, 4)
        grid[row * h : (row + 1) * h, col * w : (col + 1) * w] = image
    return torch.from_numpy(grid).permute(2, 0, 1)


def do_train(train_config, accelerator):
    """Train a LightningDiT-SelfGuide model with the configured SRC stage."""
    device = accelerator.device
    rank = accelerator.local_process_index

    exp_name = train_config["train"].get("exp_name")
    if exp_name is None:
        experiment_index = len(glob(f"{train_config['train']['output_dir']}/*"))
        model_string_name = train_config["model"]["model_type"].replace("/", "-")
        exp_name = f"{experiment_index:03d}-{model_string_name}"

    experiment_dir = os.path.join(train_config["train"]["output_dir"], exp_name)
    checkpoint_dir = os.path.join(experiment_dir, "checkpoints")

    if accelerator.is_main_process:
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")
        tb_dir = os.path.join("tensorboard_logs", exp_name)
        os.makedirs(tb_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=tb_dir)
        writer.add_text("training_config", json.dumps(train_config, indent=4), global_step=0)
    else:
        logger = None
        writer = None

    downsample_ratio = train_config["vae"].get("downsample_ratio", 16)
    assert train_config["data"]["image_size"] % downsample_ratio == 0
    latent_size = train_config["data"]["image_size"] // downsample_ratio

    model = LightningDiT_models[train_config["model"]["model_type"]](
        input_size=latent_size,
        num_classes=train_config["data"]["num_classes"],
        use_qknorm=train_config["model"].get("use_qknorm", False),
        use_swiglu=train_config["model"].get("use_swiglu", False),
        use_rope=train_config["model"].get("use_rope", False),
        use_rmsnorm=train_config["model"].get("use_rmsnorm", False),
        wo_shift=train_config["model"].get("wo_shift", False),
        in_channels=train_config["model"].get("in_chans", 32),
        use_checkpoint=train_config["model"].get("use_checkpoint", False),
        trainable_pos_embed=train_config["model"].get("trainable_pos_embed", False),
        adapt_rope_ft=train_config["model"].get("adapt_rope_ft", False),
        separate_s_embedder=train_config["model"].get("separate_s_embedder", False),
        e_s_init_std=train_config["model"].get("e_s_init_std", 0.0),
        add_offset_to_s=train_config["model"].get("add_offset_to_s", False),
        drop_null_s_tokens=train_config["model"].get("drop_null_s_tokens", False),
    )

    ema = deepcopy(model).to(device)
    requires_grad(ema, False)

    model = DDP(model.to(device), device_ids=[rank])
    transport = create_transport(
        train_config["transport"]["path_type"],
        train_config["transport"]["prediction"],
        train_config["transport"]["loss_weight"],
        train_config["transport"]["train_eps"],
        train_config["transport"]["sample_eps"],
        use_cosine_loss=train_config["transport"].get("use_cosine_loss", False),
        use_lognorm=train_config["transport"].get("use_lognorm", False),
        shift_lg=train_config["transport"].get("shift_lg", False),
        lognorm_mean=train_config["transport"].get("lognorm_mean", 0.0),
    )

    training_loss_type = train_config["transport"].get("training_loss", "self_guidance")
    sg_kwargs = train_config.get("self-guidance", {})
    loss_fn = transport.get_loss_func(training_loss_type, sg_kwargs=sg_kwargs)

    if accelerator.is_main_process:
        logger.info(
            f"LightningDiT Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M"
        )
        logger.info(
            f"Optimizer: AdamW lr={train_config['optimizer']['lr']} "
            f"beta2={train_config['optimizer'].get('beta2', 0.999)}"
        )
        logger.info(f"Training loss: {training_loss_type}")

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=train_config["optimizer"]["lr"],
        weight_decay=train_config["optimizer"].get("weight_decay", 0.0),
        betas=(0.9, train_config["optimizer"].get("beta2", 0.999)),
    )

    dataset = ImgLatentDataset(
        data_dir=train_config["data"]["data_path"],
        latent_norm=train_config["data"].get("latent_norm", False),
        latent_multiplier=train_config["data"].get("latent_multiplier", 0.18215),
    )
    batch_size_per_gpu = int(
        np.rint(train_config["train"]["global_batch_size"] / accelerator.num_processes)
    )
    if accelerator.is_main_process:
        logger.info(f"Dataset contains {len(dataset):,} images ({train_config['data']['data_path']})")
        logger.info(f"Batch size per GPU: {batch_size_per_gpu}")

    loader = DataLoader(
        dataset,
        batch_size=batch_size_per_gpu,
        shuffle=True,
        num_workers=train_config["data"]["num_workers"],
        pin_memory=True,
        drop_last=True,
    )

    latent_mean, latent_std = dataset.get_latent_stats()
    latent_mean = latent_mean.clone().detach().to(device)
    latent_std = latent_std.clone().detach().to(device)

    sample_every = train_config["train"].get("sample_every", 0)
    vae = None
    if sample_every and sample_every > 0 and accelerator.is_main_process:
        vae = VA_VAE(f"tokenizer/configs/{train_config['vae']['model_name']}.yaml")

    update_ema(ema, model.module, decay=0)
    model.train()
    ema.eval()

    train_steps = 0
    resume = train_config["train"].get("resume", False)
    if resume:
        ckpt_path = train_config.get("ckpt_path", None)
        if ckpt_path and os.path.exists(ckpt_path):
            checkpoint = torch.load(ckpt_path, map_location=lambda storage, loc: storage)
            model.load_state_dict(checkpoint["model"])
            ema.load_state_dict(checkpoint["ema"])
            train_steps = int(os.path.basename(ckpt_path).split(".")[0])
            if accelerator.is_main_process:
                logger.info(f"Resuming training from checkpoint: {ckpt_path} (step {train_steps})")
        else:
            checkpoint_files = sorted(glob(f"{checkpoint_dir}/*.pt"))
            if checkpoint_files:
                latest = checkpoint_files[-1]
                checkpoint = torch.load(latest, map_location=lambda storage, loc: storage)
                model.load_state_dict(checkpoint["model"])
                ema.load_state_dict(checkpoint["ema"])
                train_steps = int(os.path.basename(latest).split(".")[0])
                if accelerator.is_main_process:
                    logger.info(f"Resuming from latest checkpoint: {latest} (step {train_steps})")
            elif accelerator.is_main_process:
                logger.info("No checkpoint found. Starting training from scratch.")

    if "resume_from_dit_ckpt" in train_config["train"] and train_config["train"]["resume_from_dit_ckpt"]:
        dit_ckpt = torch.load(
            train_config["train"]["resume_from_dit_ckpt"],
            map_location=lambda storage, loc: storage,
        )
        model.module.init_weights_from_LDiT(dit_ckpt["model"])
        update_ema(ema, model.module, decay=0)
        if accelerator.is_main_process:
            logger.info(f"Initialized from base LightningDiT checkpoint: {train_config['train']['resume_from_dit_ckpt']}")

    model, opt, loader = accelerator.prepare(model, opt, loader)

    log_steps = 0
    running_loss = 0.0
    start_time = time()
    log_every = train_config["train"].get("log_every", 100)
    ckpt_every = train_config["train"].get("ckpt_every", 10000)
    max_steps = train_config["train"]["max_steps"]

    while train_steps < max_steps:
        for x, y in loader:
            x = x.to(device, dtype=torch.float32) if accelerator.mixed_precision == "no" else x.to(device)
            y = y.to(device)
            model_kwargs = dict(y=y)

            loss_dict = loss_fn(model, x, model_kwargs)
            if "cos_loss" in loss_dict:
                mse_loss = loss_dict["loss"].mean()
                loss = loss_dict["cos_loss"].mean() + mse_loss
            else:
                mse_loss = loss_dict["loss"].mean()
                loss = mse_loss

            opt.zero_grad()
            accelerator.backward(loss)
            if "max_grad_norm" in train_config["optimizer"]:
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(
                        model.parameters(), train_config["optimizer"]["max_grad_norm"]
                    )
            opt.step()
            update_ema(ema, model.module)

            running_loss += mse_loss.item()
            log_steps += 1
            train_steps += 1

            if train_steps % log_every == 0:
                torch.cuda.synchronize()
                end_time = time()
                steps_per_sec = log_steps / (end_time - start_time)
                avg_loss = torch.tensor(running_loss / log_steps, device=device)
                dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM)
                avg_loss = avg_loss.item() / dist.get_world_size()

                if accelerator.is_main_process:
                    logger.info(
                        f"(step={train_steps:07d}) Train Loss: {avg_loss:.4f}, "
                        f"Steps/Sec: {steps_per_sec:.2f}"
                    )
                    writer.add_scalar("Loss/train", avg_loss, train_steps)
                    for key in ("loss_scout", "loss_main", "loss_fm", "loss_ns"):
                        if key in loss_dict:
                            writer.add_scalar(f"Loss/{key}", float(loss_dict[key].item()), train_steps)
                    if "cos_loss" in loss_dict:
                        writer.add_scalar(
                            "Loss/cos_loss", float(loss_dict["cos_loss"].mean().item()), train_steps
                        )

                running_loss = 0.0
                log_steps = 0
                start_time = time()

            if train_steps % ckpt_every == 0 and train_steps > 0:
                if accelerator.is_main_process:
                    checkpoint = {
                        "model": model.module.state_dict(),
                        "ema": ema.state_dict(),
                        "opt": opt.state_dict(),
                        "config": train_config,
                    }
                    checkpoint_path = os.path.join(checkpoint_dir, f"{train_steps:07d}.pt")
                    torch.save(checkpoint, checkpoint_path)
                    logger.info(f"Saved checkpoint to {checkpoint_path}")
                dist.barrier()

            if sample_every and sample_every > 0 and train_steps % sample_every == 0 and train_steps > 0:
                if accelerator.is_main_process and vae is not None:
                    try:
                        grid = sample_demo_grid(
                            ema,
                            transport,
                            train_config,
                            latent_size,
                            latent_mean,
                            latent_std,
                            vae,
                            device,
                            fixed_seed=0,
                        )
                        writer.add_image("Samples/demo_grid", grid, train_steps)
                        logger.info(f"Logged demo grid to TensorBoard at step {train_steps}")
                    except Exception as exc:
                        logger.warning(f"Demo grid sampling failed at step {train_steps}: {exc}")
                    finally:
                        ema.eval()
                dist.barrier()

            if train_steps >= max_steps:
                break

    if accelerator.is_main_process:
        logger.info("Done!")
    return accelerator


@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())
    for name, param in model_params.items():
        name = name.replace("module.", "")
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    for p in model.parameters():
        p.requires_grad = flag


def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def create_logger(logging_dir):
    if dist.get_rank() == 0:
        logging.basicConfig(
            level=logging.INFO,
            format="[\033[34m%(asctime)s\033[0m] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(os.path.join(logging_dir, "log.txt")),
            ],
        )
        return logging.getLogger(__name__)
    logger = logging.getLogger(__name__)
    logger.addHandler(logging.NullHandler())
    return logger


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Scout-Refine-Correct (SRC) on LightningDiT")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML training config")
    args = parser.parse_args()

    accelerator = Accelerator()
    train_config = load_config(args.config)
    do_train(train_config, accelerator)
