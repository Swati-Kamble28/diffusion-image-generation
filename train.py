import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils
from tqdm import tqdm

from diffusion.ddpm import DDPM, DiffusionConfig
from models.unet import SimpleUNet


class ImageFolderDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir: str, image_size: int):
        self.dataset = datasets.ImageFolder(
            root=str(Path(data_dir).parent),
            transform=transforms.Compose(
                [
                    transforms.Resize((image_size, image_size)),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                ]
            ),
        )

        target_folder = Path(data_dir).name
        filtered_indices = [i for i, (_, y) in enumerate(self.dataset.samples) if self.dataset.classes[y] == target_folder]
        self.indices = filtered_indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        image, _ = self.dataset[self.indices[idx]]
        return image


def get_dataloader(args):
    transform = transforms.Compose(
        [
            transforms.Resize((args.image_size, args.image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    if args.dataset == "cifar10":
        dataset = datasets.CIFAR10(root="data", train=True, download=True, transform=transform)
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)

    if args.dataset == "folder":
        dataset = ImageFolderDataset(args.data_dir, args.image_size)
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)

    raise ValueError("dataset must be one of: cifar10, folder")


def save_image_grid(images, path, nrow=4):
    images = (images.clamp(-1, 1) + 1) / 2
    utils.save_image(images, path, nrow=nrow)


def train(args):
    os.makedirs(args.save_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataloader = get_dataloader(args)
    model = SimpleUNet(image_channels=3, base_channels=args.base_channels, channel_mults=[1, 2, 4]).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    diffusion = DDPM(DiffusionConfig(timesteps=args.timesteps, schedule=args.schedule, device=device))

    best_loss = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        progress = tqdm(dataloader, desc=f"Epoch {epoch}/{args.epochs}")

        for batch in progress:
            images = batch[0] if isinstance(batch, (list, tuple)) else batch
            images = images.to(device)

            t = diffusion.sample_timesteps(images.shape[0])
            noise = torch.randn_like(images)
            x_t = diffusion.q_sample(images, t, noise)
            predicted_noise = model(x_t, t)
            loss = F.mse_loss(predicted_noise, noise)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = epoch_loss / max(len(dataloader), 1)
        history.append({"epoch": epoch, "loss": avg_loss})
        print(f"Epoch {epoch}: avg_loss={avg_loss:.6f}")

        if epoch % args.sample_every == 0 or epoch == args.epochs:
            with torch.no_grad():
                samples = diffusion.sample(model, image_size=args.image_size, batch_size=min(16, args.batch_size), channels=3)
                save_image_grid(samples.cpu(), os.path.join(args.save_dir, f"samples_epoch_{epoch}.png"))

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "loss": avg_loss,
            "config": vars(args),
        }
        torch.save(checkpoint, os.path.join(args.save_dir, "last_model.pt"))

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(checkpoint, os.path.join(args.save_dir, "best_model.pt"))

    with open(os.path.join(args.save_dir, "training_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"Training complete. Best loss: {best_loss:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a DDPM model")
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "folder"])
    parser.add_argument("--data_dir", type=str, default="data/my_images")
    parser.add_argument("--save_dir", type=str, default="outputs/ddpm_run")
    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--schedule", type=str, default="cosine", choices=["linear", "quadratic", "cosine"])
    parser.add_argument("--sample_every", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--base_channels", type=int, default=64)
    args = parser.parse_args()
    train(args)
