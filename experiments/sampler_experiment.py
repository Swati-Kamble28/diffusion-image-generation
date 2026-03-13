import argparse
import os
import sys
from pathlib import Path

import torch
from torchvision import utils

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from diffusion.ddpm import DDPM, DiffusionConfig
from diffusion.sampler import build_sampler
from models.unet import SimpleUNet


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = torch.load(args.checkpoint, map_location=device)
    base_channels = checkpoint.get("config", {}).get("base_channels", 64)
    model = SimpleUNet(image_channels=3, base_channels=base_channels, channel_mults=[1, 2, 4]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    diffusion = DDPM(DiffusionConfig(timesteps=args.timesteps, schedule=args.schedule, device=device))

    for sampler_name in ["ddpm", "ddim", "fast"]:
        sampler = build_sampler(sampler_name, diffusion, sampling_steps=args.sampling_steps)
        images = sampler.sample(model, image_size=args.image_size, batch_size=args.num_images, channels=3)
        images = (images.clamp(-1, 1) + 1) / 2
        utils.save_image(images, os.path.join(args.out_dir, f"sampler_{sampler_name}.png"), nrow=4)
        print(f"Saved sampler results for {sampler_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare sampler outputs")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--schedule", type=str, default="cosine", choices=["linear", "quadratic", "cosine"])
    parser.add_argument("--sampling_steps", type=int, default=50)
    parser.add_argument("--num_images", type=int, default=16)
    parser.add_argument("--out_dir", type=str, default="outputs/sampler_experiment")
    args = parser.parse_args()
    main(args)
