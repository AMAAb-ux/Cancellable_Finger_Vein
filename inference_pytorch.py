#!/usr/bin/env python3
"""
CycleGAN (baseline) and Encrypt-Decrpyt GAN (noise-domain adversarial + perceptual reconstruction)
===============================================================================================

This single-file PyTorch script provides two training modes:
  1) cycle  : Standard CycleGAN between domain A and domain B.
  2) encrypt: Encoder G(x,k)->z that looks like noise; Decoder F(z,k)->x'.

CUDA device: defaults to 'cuda:5' if available, otherwise best fallback.

Folder structures
-----------------
CycleGAN mode requires two unaligned folders:
  --dataA  /path/to/domainA_images
  --dataB  /path/to/domainB_images

Encrypt mode requires one folder of source images ("X" = finger images):
  --dataX  /path/to/finger_images

Examples
--------
# Train CycleGAN for 100 epochs on 256px images
python cycle_and_encryption_gan_pytorch.py \
  --mode cycle --dataA /data/A --dataB /data/B --epochs 100 --out runs/cycle

# Train Encrypt-Decrypt GAN (noise adversarial + VGG) for 50 epochs
python cycle_and_encryption_gan_pytorch.py \
  --mode encrypt --dataX /data/fingers --epochs 50 --out runs/encrypt

Notes
-----
- Images are normalized to [-1, 1].
- VGG perceptual loss is used in encrypt mode; if VGG weights are not
  available offline, set --no_vgg.
- Keys are injected by channel concatenation: [image, key].
- The code is written to be clear and hackable rather than micro-optimized.

"""

import os
import math
import random
import argparse
from glob import glob

from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from torchvision.utils import save_image, make_grid
from torchvision.models import vgg19, VGG19_Weights

from tqdm.auto import tqdm

# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------

def pick_device(pref="cuda:5"):
    if torch.cuda.is_available():
        # If user asked for a specific index like 'cuda:5', try it first
        if pref and pref.startswith("cuda:"):
            idx = int(pref.split(":")[1])
            if idx < torch.cuda.device_count():
                return torch.device(pref)
        # Fallback to cuda:0
        return torch.device("cuda:0")
    return torch.device("cpu")


def set_seed(s=1337):
    random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def denorm(x):
    """[-1,1] -> [0,1] for saving."""
    return (x * 0.5 + 0.5).clamp(0, 1)


# ------------------------------------------------------------
# Datasets
# ------------------------------------------------------------
class ImageFolderDataset(Dataset):
    """Single-folder dataset: returns images from a directory."""
    def __init__(self, root, size=256, augment=True):
        exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff", "*.webp"]
        files = []
        for e in exts:
            files.extend(glob(os.path.join(root, "**", e), recursive=True))
        if not files:
            raise FileNotFoundError(f"No images found in {root}")
        self.files = sorted(files)
        tfms = []
        if augment:
            tfms += [T.RandomHorizontalFlip(p=0.5)]
        tfms += [T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
                 T.ToTensor(),
                 T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])]
        self.t = T.Compose(tfms)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        path = self.files[i]
        img = Image.open(path).convert('RGB')
        return self.t(img)


class UnalignedImageDataset(Dataset):
    """Two-folder unaligned dataset for CycleGAN."""
    def __init__(self, rootA, rootB, size=256):
        self.dsA = ImageFolderDataset(rootA, size=size, augment=True)
        self.dsB = ImageFolderDataset(rootB, size=size, augment=True)

    def __len__(self):
        # length is max of the two; we will random-sample the other
        return max(len(self.dsA), len(self.dsB))

    def __getitem__(self, i):
        a = self.dsA[i % len(self.dsA)]
        j = random.randint(0, len(self.dsB) - 1)
        b = self.dsB[j]
        return a, b


# ------------------------------------------------------------
# Models
# ------------------------------------------------------------
class ResnetBlock(nn.Module):
    def __init__(self, dim, norm_layer=nn.InstanceNorm2d):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, bias=False),
            norm_layer(dim),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, bias=False),
            norm_layer(dim),
        )

    def forward(self, x):
        return x + self.block(x)


class ResnetGenerator(nn.Module):
    """CycleGAN-style ResNet generator; configurable input channels."""
    def __init__(self, in_c=3, out_c=3, n_blocks=9, ngf=64, norm_layer=nn.InstanceNorm2d):
        super().__init__()
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_c, ngf, kernel_size=7, bias=False),
            norm_layer(ngf),
            nn.ReLU(inplace=True),
        ]
        # downsample
        n_down = 2
        mult = 1
        for i in range(n_down):
            model += [
                nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1, bias=False),
                norm_layer(ngf * mult * 2),
                nn.ReLU(inplace=True),
            ]
            mult *= 2
        # residual blocks
        for _ in range(n_blocks):
            model += [ResnetBlock(ngf * mult, norm_layer)]
        # upsample
        for i in range(n_down):
            model += [
                nn.ConvTranspose2d(ngf * mult, ngf * (mult // 2), kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
                norm_layer(ngf * (mult // 2)),
                nn.ReLU(inplace=True),
            ]
            mult //= 2
        model += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, out_c, kernel_size=7), nn.Tanh()]
        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)


class PatchDiscriminator(nn.Module):
    def __init__(self, in_c=3, ndf=64, n_layers=3, norm_layer=nn.InstanceNorm2d):
        super().__init__()
        kw = 4
        padw = 1
        seq = [
            nn.Conv2d(in_c, ndf, kw, 2, padw),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            seq += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kw, 2, padw, bias=False),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, inplace=True)
            ]
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        seq += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kw, 1, padw, bias=False),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        seq += [nn.Conv2d(ndf * nf_mult, 1, kw, 1, padw)]  # no sigmoid (use BCEWithLogits/MSE)
        self.model = nn.Sequential(*seq)

    def forward(self, x):
        return self.model(x)


# ------------------------------------------------------------
# Loss helpers
# ------------------------------------------------------------
class GANLoss(nn.Module):
    """LSGAN by default (MSE)."""
    def __init__(self, gan_mode="lsgan"):
        super().__init__()
        if gan_mode == "lsgan":
            self.loss = nn.MSELoss()
            self.target_real = 1.0
            self.target_fake = 0.0
        elif gan_mode == "vanilla":
            self.loss = nn.BCEWithLogitsLoss()
            self.target_real = 1.0
            self.target_fake = 0.0
        else:
            raise ValueError("Unsupported gan_mode")

    def get_target(self, pred, is_real):
        t = self.target_real if is_real else self.target_fake
        return torch.full_like(pred, t)

    def forward(self, pred, is_real):
        target = self.get_target(pred, is_real)
        return self.loss(pred, target)


class VGGPerceptual(nn.Module):
    def __init__(self, resize=False):
        super().__init__()
        try:
            vgg = vgg19(weights=VGG19_Weights.DEFAULT)
        except Exception:
            vgg = vgg19(pretrained=True)  # fallback for older torchvision
        features = list(vgg.features.children())
        # up to relu3_3 (approx. index 16)
        self.slice = nn.Sequential(*features[:17]).eval()
        for p in self.slice.parameters():
            p.requires_grad = False
        self.resize = resize
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x, y):
        # inputs expected in [0,1] RGB
        if self.resize:
            x = F.interpolate(x, mode='bilinear', size=(224, 224), align_corners=False)
            y = F.interpolate(y, mode='bilinear', size=(224, 224), align_corners=False)
        x_n = (x - self.mean) / self.std
        y_n = (y - self.mean) / self.std
        fx = self.slice(x_n)
        fy = self.slice(y_n)
        return F.l1_loss(fx, fy)


# ------------------------------------------------------------
# Core: CycleGAN training
# ------------------------------------------------------------

def train_cyclegan(args, device):
    print("[CycleGAN] building data...")
    ds = UnalignedImageDataset(args.dataA, args.dataB, size=args.size)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)

    print("[CycleGAN] building models...")
    G_AB = ResnetGenerator(in_c=3, out_c=3, n_blocks=9).to(device)
    G_BA = ResnetGenerator(in_c=3, out_c=3, n_blocks=9).to(device)
    D_A = PatchDiscriminator(in_c=3).to(device)
    D_B = PatchDiscriminator(in_c=3).to(device)

    opt_G = torch.optim.Adam(list(G_AB.parameters()) + list(G_BA.parameters()), lr=args.lr, betas=(0.5, 0.999))
    opt_D_A = torch.optim.Adam(D_A.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_D_B = torch.optim.Adam(D_B.parameters(), lr=args.lr, betas=(0.5, 0.999))

    gan_loss = GANLoss("lsgan").to(device)
    l1 = nn.L1Loss()

    os.makedirs(args.out, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        pbar = tqdm(dl, desc=f"[CycleGAN] epoch {epoch}/{args.epochs}")
        for a, b in pbar:
            a = a.to(device, non_blocking=True)
            b = b.to(device, non_blocking=True)

            # ------------------
            # Train G (AB, BA)
            # ------------------
            opt_G.zero_grad()
            fake_b = G_AB(a)
            rec_a = G_BA(fake_b)
            fake_a = G_BA(b)
            rec_b = G_AB(fake_a)

            # adversarial
            pred_fake_b = D_B(fake_b)
            pred_fake_a = D_A(fake_a)
            loss_g_adv = gan_loss(pred_fake_b, True) + gan_loss(pred_fake_a, True)

            # cycle consistency
            loss_cycle = l1(rec_a, a) * args.lambda_cycle + l1(rec_b, b) * args.lambda_cycle

            # identity loss (optional)
            id_a = G_BA(a)
            id_b = G_AB(b)
            loss_id = (l1(id_a, a) + l1(id_b, b)) * args.lambda_id

            loss_G = loss_g_adv + loss_cycle + loss_id
            loss_G.backward()
            opt_G.step()

            # ------------------
            # Train D_A
            # ------------------
            opt_D_A.zero_grad()
            loss_D_A = (gan_loss(D_A(a), True) + gan_loss(D_A(fake_a.detach()), False)) * 0.5
            loss_D_A.backward()
            opt_D_A.step()

            # ------------------
            # Train D_B
            # ------------------
            opt_D_B.zero_grad()
            loss_D_B = (gan_loss(D_B(b), True) + gan_loss(D_B(fake_b.detach()), False)) * 0.5
            loss_D_B.backward()
            opt_D_B.step()

            pbar.set_postfix({
                'G': f"{loss_G.item():.3f}",
                'D_A': f"{loss_D_A.item():.3f}",
                'D_B': f"{loss_D_B.item():.3f}"
            })

        # save sample grid
        with torch.no_grad():
            a_s, b_s = next(iter(dl))
            a_s = a_s.to(device)[:4]
            b_s = b_s.to(device)[:4]
            fb = G_AB(a_s)
            fa = G_BA(b_s)
            grid = make_grid(torch.cat([denorm(a_s), denorm(fb), denorm(b_s), denorm(fa)], dim=0), nrow=4)
            save_image(grid, os.path.join(args.out, f"epoch_{epoch:04d}_samples.png"))
        if args.preview:
            import matplotlib.pyplot as plt
            plt.figure(figsize=(8,6))
            plt.imshow(grid.permute(1,2,0).detach().cpu().numpy())
            plt.axis('off'); plt.tight_layout(); plt.show()

        # save checkpoints
        torch.save({
            'G_AB': G_AB.state_dict(), 'G_BA': G_BA.state_dict(),
            'D_A': D_A.state_dict(), 'D_B': D_B.state_dict(),
            'opt_G': opt_G.state_dict(), 'opt_D_A': opt_D_A.state_dict(), 'opt_D_B': opt_D_B.state_dict()
        }, os.path.join(args.out, f"epoch_{epoch:04d}.pt"))


# ------------------------------------------------------------
# Core: Encrypt-Decrypt GAN training
# ------------------------------------------------------------

def sample_key_like(x):
    # uniform in [-1, 1]
    return (torch.rand_like(x) * 2.0 - 1.0)


def sample_noise_like(x, kind='gauss'):
    if kind == 'gauss':
        # map standard normal to [-1,1] approximately by tanh
        z = torch.randn_like(x)
        return z.tanh()
    elif kind == 'uniform':
        return torch.rand_like(x) * 2.0 - 1.0
    else:
        raise ValueError('unknown noise kind')


def train_encrypt(args, device):
    print("[Encrypt] building data...")
    ds = ImageFolderDataset(args.dataX, size=args.size, augment=True)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)

    print("[Encrypt] building models...")
    # Generators accept 6-channel input: [image(3) || key(3)]
    G = ResnetGenerator(in_c=6, out_c=3, n_blocks=9).to(device)   # encoder -> noise-like z
    Fdec = ResnetGenerator(in_c=6, out_c=3, n_blocks=9).to(device)  # decoder -> reconstruct x
    Dn = PatchDiscriminator(in_c=3).to(device)  # discriminator on noise-domain

    opt_G = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_F = torch.optim.Adam(Fdec.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(Dn.parameters(), lr=args.lr, betas=(0.5, 0.999))

    gan_loss = GANLoss("lsgan").to(device)
    l1 = nn.L1Loss()

    perc = None
    if not args.no_vgg:
        print("Loading VGG19 for perceptual loss (may download weights)...")
        perc = VGGPerceptual(resize=True).to(device)

    os.makedirs(args.out, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        pbar = tqdm(dl, desc=f"[Encrypt] epoch {epoch}/{args.epochs}")
        for x in pbar:
            x = x.to(device, non_blocking=True)
            b = x.size(0)

            # ------------------
            # Train D (noise discriminator)
            # ------------------
            with torch.no_grad():
                k = sample_key_like(x)
                z_fake = G(torch.cat([x, k], dim=1))  # [-1,1]
            n_real = sample_noise_like(x, kind=args.noise_kind)

            opt_D.zero_grad()
            loss_D = (gan_loss(Dn(n_real), True) + gan_loss(Dn(z_fake), False)) * 0.5
            loss_D.backward()
            opt_D.step()

            # ------------------
            # Train G and F together
            # ------------------
            k = sample_key_like(x)
            z = G(torch.cat([x, k], dim=1))
            pred_fake = Dn(z)
            adv_G = gan_loss(pred_fake, True)

            # reconstruction with correct key
            x_hat = Fdec(torch.cat([z, k], dim=1))
            rec_l1 = l1(x_hat, x)
            rec_vgg = torch.tensor(0.0, device=device)
            if perc is not None:
                rec_vgg = perc(denorm(x_hat), denorm(x))

            # mismatch: try wrong key should NOT reconstruct
            k_prime = sample_key_like(x)
            x_wrong = Fdec(torch.cat([z, k_prime], dim=1))
            # Encourage being different from x: maximize L1(x_wrong, x)
            mismatch = l1(x_wrong, x)

            loss_FG = (
                args.lambda_adv * adv_G +
                args.lambda_rec * rec_l1 +
                args.lambda_vgg * rec_vgg -  # minus to maximize dissimilarity term below
                args.lambda_mismatch * mismatch
            )
            opt_G.zero_grad(); opt_F.zero_grad()
            loss_FG.backward()
            opt_G.step(); opt_F.step()

            pbar.set_postfix({
                'D': f"{loss_D.item():.3f}",
                'advG': f"{adv_G.item():.3f}",
                'L1': f"{rec_l1.item():.3f}",
                'VGG': f"{rec_vgg.item():.3f}" if perc is not None else "-",
                'mis-': f"{mismatch.item():.3f}"
            })

        # save sample grid
        with torch.no_grad():
            x_s = next(iter(dl))[:4].to(device)
            k_s = sample_key_like(x_s)
            z_s = G(torch.cat([x_s, k_s], dim=1))
            xh_s = Fdec(torch.cat([z_s, k_s], dim=1))
            grid = make_grid(torch.cat([denorm(x_s), denorm(z_s), denorm(xh_s)], dim=0), nrow=4)
            save_image(grid, os.path.join(args.out, f"epoch_{epoch:04d}_samples.png"))
        if args.preview:
            import matplotlib.pyplot as plt
            plt.figure(figsize=(8,6))
            plt.imshow(grid.permute(1,2,0).detach().cpu().numpy())
            plt.axis('off'); plt.tight_layout(); plt.show()

        # save checkpoints
        torch.save({
            'G': G.state_dict(), 'F': Fdec.state_dict(), 'D': Dn.state_dict(),
            'opt_G': opt_G.state_dict(), 'opt_F': opt_F.state_dict(), 'opt_D': opt_D.state_dict()
        }, os.path.join(args.out, f"epoch_{epoch:04d}.pt"))


# ------------------------------------------------------------
# Inference utilities (encrypt/decrypt folder)
# ------------------------------------------------------------

def pad_to_multiple(x, multiple=4, mode='reflect'):
    """Pad BCHW tensor so H and W are divisible by `multiple`. Returns (x_pad, pad_h, pad_w)."""
    h, w = x.shape[-2:]
    pad_h = (multiple - (h % multiple)) % multiple
    pad_w = (multiple - (w % multiple)) % multiple
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
    return x, pad_h, pad_w

def unpad_hw(x, pad_h, pad_w):
    if pad_h:
        x = x[..., : x.shape[-2] - pad_h, :]
    if pad_w:
        x = x[..., :, : x.shape[-1] - pad_w]
    return x

def infer_encrypt(args, device):
    from torchvision import transforms as T
    from PIL import Image
    os.makedirs(args.enc_out, exist_ok=True)
    os.makedirs(args.dec_out, exist_ok=True)
    if args.save_key:
        if not args.key_out:
            raise SystemExit('--key_out is required when --save_key is used')
        os.makedirs(args.key_out, exist_ok=True)

    # Build models and load weights
    ckpt = torch.load(args.infer_ckpt, map_location=device)
    G = ResnetGenerator(in_c=6, out_c=3, n_blocks=9).to(device)
    Fdec = ResnetGenerator(in_c=6, out_c=3, n_blocks=9).to(device)
    G.load_state_dict(ckpt['G']); Fdec.load_state_dict(ckpt['F'])
    G.eval(); Fdec.eval()

    if args.keep_size:
        tfm = T.Compose([
            T.ToTensor(),
            T.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
        ])
    else:
        tfm = T.Compose([
            T.Resize((args.size, args.size), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
        ])

    exts = ['*.jpg','*.jpeg','*.png','*.bmp','*.tif','*.tiff','*.webp']
    files = []
    for e in exts:
        files.extend(glob(os.path.join(args.in_dir, '**', e), recursive=True))
    if not files:
        raise SystemExit(f'No images found in {args.in_dir}')

    rng = torch.Generator(device=device)
    rng.manual_seed(args.seed)

    for i, path in enumerate(tqdm(files, desc='[Infer] encrypt→decrypt')):
        img = Image.open(path).convert('RGB')
        x = tfm(img).unsqueeze(0).to(device)  # [1,3,H,W]
        # Per-image deterministic key (seed + index)
        torch.manual_seed(args.seed + i)

        if args.keep_size:
            x_pad, ph, pw = pad_to_multiple(x, multiple=4)
            k = sample_key_like(x_pad)
            with torch.no_grad():
                z_pad = G(torch.cat([x_pad, k], dim=1))
                xh_pad = Fdec(torch.cat([z_pad, k], dim=1))
            z = unpad_hw(z_pad, ph, pw)
            xh = unpad_hw(xh_pad, ph, pw)
        else:
            k = sample_key_like(x)
            with torch.no_grad():
                z = G(torch.cat([x, k], dim=1))
                xh = Fdec(torch.cat([z, k], dim=1))

        name = os.path.splitext(os.path.basename(path))[0]
        save_image(denorm(z), os.path.join(args.enc_out, f'{name}.png'))
        save_image(denorm(xh), os.path.join(args.dec_out, f'{name}.png'))
        if args.save_key:
            torch.save(k.cpu(), os.path.join(args.key_out, f'{name}.pt'))

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['cycle', 'encrypt', 'infer'], required=True)
    p.add_argument('--dataA', type=str, help='CycleGAN: path to domain A folder')
    p.add_argument('--dataB', type=str, help='CycleGAN: path to domain B folder')
    p.add_argument('--dataX', type=str, help='Encrypt: path to source images folder (finger images)')
    p.add_argument('--size', type=int, default=256)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--out', type=str, default='runs')
    p.add_argument('--device', type=str, default='cuda:5')
    p.add_argument('--preview', action='store_true')

    # Inference (encrypt) arguments
    p.add_argument('--in_dir', type=str, help='Folder of input images for inference')
    p.add_argument('--enc_out', type=str, help='Output folder for encrypted images')
    p.add_argument('--dec_out', type=str, help='Output folder for decrypted images')
    p.add_argument('--infer_ckpt', type=str, help='Path to checkpoint .pt (e.g., epoch_0001.pt)')
    p.add_argument('--seed', type=int, default=1337, help='Seed for key generation at inference')
    p.add_argument('--keep_size', action='store_true', help='Keep original HxW at inference (pads to / unpads from multiple-of-4)')
    p.add_argument('--save_key', action='store_true', help='Save key tensors alongside outputs')
    p.add_argument('--key_out', type=str, help='Folder to save keys if --save_key is set')

    # Encrypt-mode specific
    p.add_argument('--noise_kind', type=str, default='gauss', choices=['gauss', 'uniform'])
    p.add_argument('--no_vgg', action='store_true')
    p.add_argument('--lambda_adv', type=float, default=1.0)
    p.add_argument('--lambda_rec', type=float, default=10.0)
    p.add_argument('--lambda_vgg', type=float, default=1.0)
    p.add_argument('--lambda_mismatch', type=float, default=0.1)

    # CycleGAN lambdas
    p.add_argument('--lambda_cycle', type=float, default=10.0)
    p.add_argument('--lambda_id', type=float, default=0.5)

    args = p.parse_args()

    set_seed(1337)
    device = pick_device(args.device)
    print(f"Using device: {device} (CUDA count={torch.cuda.device_count()})")

    if args.mode == 'cycle':
        if not args.dataA or not args.dataB:
            raise SystemExit('--dataA and --dataB are required for mode=cycle')
        train_cyclegan(args, device)
    elif args.mode == 'encrypt':
        if not args.dataX:
            raise SystemExit('--dataX is required for mode=encrypt')
        train_encrypt(args, device)
    else:
        # inference: encrypt→decrypt folder
        required = [args.in_dir, args.enc_out, args.dec_out, args.infer_ckpt]
        if any(x is None for x in required):
            raise SystemExit('--in_dir, --enc_out, --dec_out, and --infer_ckpt are required for mode=infer')
        infer_encrypt(args, device)


if __name__ == '__main__':
    main()
