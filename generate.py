import argparse
import os
from pathlib import Path

import torch
from torchvision import utils

from diffusion.ddpm import DDPM, DiffusionConfig
from diffusion.sampler import build_sampler
from models.unet import SimpleUNet


def save_grid(images, out_path: str, nrow: int = 4):
    images = (images.clamp(-1, 1) + 1) / 2
    utils.save_image(images, out_path, nrow=nrow)


def generate_ddpm(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    diffusion = DDPM(DiffusionConfig(timesteps=args.timesteps, schedule=args.schedule, device=device))
    sampler = build_sampler(args.sampler, diffusion, sampling_steps=args.sampling_steps)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    base_channels = checkpoint.get("config", {}).get("base_channels", 64)
    model = SimpleUNet(image_channels=3, base_channels=base_channels, channel_mults=[1, 2, 4]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    os.makedirs(args.out_dir, exist_ok=True)
    samples = sampler.sample(model, image_size=args.image_size, batch_size=args.num_images, channels=3)
    out_path = os.path.join(args.out_dir, f"generated_{args.sampler}.png")
    save_grid(samples.cpu(), out_path, nrow=max(1, int(args.num_images ** 0.5)))
    print(f"Saved generated samples to {out_path}")


def generate_stable_diffusion(args):
    from diffusers import (
        StableDiffusionPipeline,
        DDIMScheduler,
        EulerDiscreteScheduler,
        DPMSolverMultistepScheduler,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(args.sd_model, torch_dtype=dtype)

    schedulers = {
        "ddim": DDIMScheduler.from_config(pipe.scheduler.config),
        "euler": EulerDiscreteScheduler.from_config(pipe.scheduler.config),
        "dpmpp": DPMSolverMultistepScheduler.from_config(pipe.scheduler.config),
    }

    if args.sd_scheduler.lower() not in schedulers:
        raise ValueError("sd_scheduler must be one of: ddim, euler, dpmpp")

    pipe.scheduler = schedulers[args.sd_scheduler.lower()]
    pipe = pipe.to(device)

    os.makedirs(args.out_dir, exist_ok=True)
    for idx in range(args.num_images):
        image = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
        ).images[0]
        file_path = os.path.join(args.out_dir, f"sd_{args.sd_scheduler}_{idx + 1}.png")
        image.save(file_path)
        print(f"Saved: {file_path}")


def main(args):
    if args.mode == "ddpm":
        generate_ddpm(args)
    elif args.mode == "stable-diffusion":
        generate_stable_diffusion(args)
    else:
        raise ValueError("mode must be ddpm or stable-diffusion")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate images using DDPM or Stable Diffusion")
    parser.add_argument("--mode", type=str, default="ddpm", choices=["ddpm", "stable-diffusion"])

    parser.add_argument("--checkpoint", type=str, default="outputs/ddpm_run/best_model.pt")
    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--schedule", type=str, default="cosine", choices=["linear", "quadratic", "cosine"])
    parser.add_argument("--sampler", type=str, default="ddpm", choices=["ddpm", "ddim", "fast"])
    parser.add_argument("--sampling_steps", type=int, default=50)
    parser.add_argument("--num_images", type=int, default=16)

    parser.add_argument("--prompt", type=str, default="A futuristic robot city")
    parser.add_argument("--negative_prompt", type=str, default="blurry, distorted, low quality")
    parser.add_argument("--sd_model", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--sd_scheduler", type=str, default="ddim", choices=["ddim", "euler", "dpmpp"])
    parser.add_argument("--num_inference_steps", type=int, default=30)
    parser.add_argument("--guidance_scale", type=float, default=7.5)

    parser.add_argument("--out_dir", type=str, default="outputs/generated")
    args = parser.parse_args()
    main(args)
