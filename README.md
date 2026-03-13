Diffusion-Based Image Generation with DDPM and Stable Diffusion

This project implements diffusion-based generative models for image synthesis using PyTorch.
It includes a custom implementation of Denoising Diffusion Probabilistic Models (DDPM) and optional Stable Diffusion inference using Hugging Face Diffusers.

The goal of this project is to explore how noise scheduling, U-Net architectures, and sampling strategies influence image generation quality and efficiency.

Key Features

Custom DDPM pipeline implemented from scratch in PyTorch

Lightweight time-conditioned U-Net architecture

Configurable noise schedules (linear, cosine, quadratic)

Multiple sampling strategies (DDPM, DDIM, fast sampler)

Experiment scripts to compare noise schedules and samplers

Optional Stable Diffusion inference using Hugging Face Diffusers

Modular project structure for experimentation and research

Project Structure
diffusion-image-generation
│
├── data/                     # Datasets or custom images
│
├── diffusion/
│   ├── ddpm.py               # Diffusion forward and reverse processes
│   ├── noise_schedule.py     # Beta schedule implementations
│   └── sampler.py            # DDPM / DDIM / fast samplers
│
├── experiments/
│   ├── noise_experiment.py   # Noise schedule comparison
│   └── sampler_experiment.py # Sampler comparison
│
├── models/
│   └── unet.py               # Time-conditioned U-Net architecture
│
├── outputs/                  # Generated images and checkpoints
│
├── train.py                  # Training script
├── generate.py               # Image generation script
├── requirements.txt
└── README.md
What This Project Demonstrates

This project demonstrates key concepts behind modern generative AI systems:

Forward diffusion process (gradual noise injection)

Reverse denoising process using neural networks

Implementation of beta noise schedules

Design of time-conditioned U-Net architectures

Comparison of different samplers for image generation

Integration of Stable Diffusion for text-to-image generation

Installation

Clone the repository and install dependencies.

git clone https://github.com/Swati-Kamble28/diffusion-image-generation.git
cd diffusion-image-generation

Create a virtual environment:

python -m venv .venv

Activate environment:

Windows

.venv\Scripts\activate

Mac / Linux

source .venv/bin/activate

Install dependencies:

pip install -r requirements.txt
Training a DDPM Model (CIFAR-10)
python train.py \
  --dataset cifar10 \
  --image_size 32 \
  --epochs 10 \
  --batch_size 64 \
  --timesteps 1000 \
  --schedule cosine \
  --save_dir outputs/ddpm_cifar10

The training script will:

download the CIFAR-10 dataset

train the diffusion model

save checkpoints and generated samples

Example outputs:

outputs/ddpm_cifar10
├── best_model.pt
├── last_model.pt
├── samples_epoch_1.png
├── samples_epoch_2.png
└── training_history.json
Train on Custom Image Dataset

Place images inside:

data/my_images/

Run:

python train.py \
  --dataset folder \
  --data_dir data/my_images \
  --image_size 64 \
  --epochs 20 \
  --batch_size 16 \
  --timesteps 1000 \
  --schedule linear \
  --save_dir outputs/ddpm_custom
Generate Images from a Trained Model
python generate.py \
  --mode ddpm \
  --checkpoint outputs/ddpm_cifar10/best_model.pt \
  --image_size 32 \
  --timesteps 1000 \
  --schedule cosine \
  --sampler ddim \
  --num_images 16 \
  --out_dir outputs/generated

Generated images will be saved to:

outputs/generated
Stable Diffusion Text-to-Image Generation

You can also generate images using a pretrained Stable Diffusion model.

python generate.py \
  --mode stable-diffusion \
  --prompt "A futuristic robot inspector in an industrial plant, cinematic lighting" \
  --sd_model runwayml/stable-diffusion-v1-5 \
  --sd_scheduler ddim \
  --num_inference_steps 30 \
  --guidance_scale 7.5 \
  --out_dir outputs/stable_diffusion
Running Experiments
Noise Schedule Comparison
python experiments/noise_experiment.py \
  --checkpoint outputs/ddpm_cifar10/best_model.pt \
  --image_size 32
Sampler Comparison
python experiments/sampler_experiment.py \
  --checkpoint outputs/ddpm_cifar10/best_model.pt \
  --image_size 32 \
  --schedule cosine

These experiments allow evaluation of:

generation quality

sampling speed

noise schedule behavior

Example Results

Generated images using DDIM sampling after training on CIFAR-10.

outputs/generated/generated_ddim.png
