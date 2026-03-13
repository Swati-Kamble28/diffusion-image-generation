import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from diffusion.noise_schedule import get_beta_schedule
from diffusion.ddpm import DDPM, DiffusionConfig
from diffusion.sampler import build_sampler
from models.unet import SimpleUNet
from torchvision import utils


def plot_schedules(timesteps: int, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    schedules = ["linear", "quadratic", "cosine"]

    for name in schedules:
        betas = get_beta_schedule(name, timesteps).cpu().numpy()
        plt.figure(figsize=(8, 4))
        plt.plot(betas)
        plt.title(f"Beta Schedule: {name}")
        plt.xlabel("Timestep")
        plt.ylabel("Beta")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"beta_schedule_{name}.png"))
        plt.close()


def sample_with_schedules(checkpoint: str, image_size: int, out_dir: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(checkpoint, map_location=device)
    base_channels = ckpt.get("config", {}).get("base_channels", 64)

    model = SimpleUNet(image_channels=3, base_channels=base_channels, channel_mults=[1, 2, 4]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    for schedule in ["linear", "quadratic", "cosine"]:
        diffusion = DDPM(DiffusionConfig(timesteps=1000, schedule=schedule, device=device))
        sampler = build_sampler("ddim", diffusion, sampling_steps=50)
        images = sampler.sample(model, image_size=image_size, batch_size=16, channels=3)
        images = (images.clamp(-1, 1) + 1) / 2
        utils.save_image(images, os.path.join(out_dir, f"generated_schedule_{schedule}.png"), nrow=4)


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    plot_schedules(args.timesteps, args.out_dir)
    if args.checkpoint and os.path.exists(args.checkpoint):
        sample_with_schedules(args.checkpoint, args.image_size, args.out_dir)
        print(f"Saved schedule plots and generated images in {args.out_dir}")
    else:
        print(f"Saved schedule plots in {args.out_dir}. No valid checkpoint provided for image generation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare noise schedules")
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--out_dir", type=str, default="outputs/noise_experiment")
    args = parser.parse_args()
    main(args)
