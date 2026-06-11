# Cancellable Finger Vein Recognition via Encrypt-Decrypt GANs

This repository contains the official PyTorch implementation for generating and evaluating cancellable finger vein templates. The project leverages an Encrypt-Decrypt Generative Adversarial Network (GAN) architecture—utilizing noise-domain adversarial training alongside perceptual reconstruction—to secure biometric data while maintaining high matching accuracy.

## Features

* **Encrypt-Decrypt GAN:** An encoder network $G(x, k) \to z$ that transforms finger vein images into noise-like encrypted templates, and a decoder $F(z, k) \to \hat{x}$ for reconstruction.
* **Standard CycleGAN Baseline:** Includes a fully functional CycleGAN implementation for domain-to-domain translation comparisons.
* **Perceptual & Adversarial Optimization:** Utilizes LSGAN/Vanilla adversarial losses combined with VGG-19 perceptual loss and L1 reconstruction metrics.
* **Comprehensive Biometric Evaluation:** Includes an evaluation pipeline to compute False Acceptance Rate (FAR), False Rejection Rate (FRR), Equal Error Rate (EER), and plot ROC curves based on Structural Similarity (SSIM) and correlation scores.

## Repository Structure

```text
├── src/
│   ├── pytorch_finger.py      # Main training script (CycleGAN & Encrypt-Decrypt)
│   ├── inference_pytorch.py   # Inference script for encryption/decryption
│   └── evaluation.py          # Biometric metrics and plotting (EER, ROC)
├── data/                      # Dataset directory (See Data Preparation)
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

## Installation

Clone the repository:

```
git clone [https://github.com/YOUR_USERNAME/cancellable-finger-vein-gan.git](https://github.com/YOUR_USERNAME/cancellable-finger-vein-gan.git)
cd cancellable-finger-vein-gan
```
Install the required dependencies. It is recommended to use a virtual environment or Conda:
```
pip install -r requirements.txt
```

## Data Preparation

Place your finger vein datasets inside the data/ directory.

For Encrypt-Decrypt mode, place all source images in a single folder (e.g., data/finger_dataset/).

For CycleGAN mode, organize images into two unaligned folders (e.g., data/domainA/ and data/domainB/).

## Usage

1. Training
Encrypt-Decrypt GAN Training:
Train the model to generate cancellable templates. This uses the VGG perceptual loss by default.

```
python src/pytorch_finger.py \
  --mode encrypt \
  --dataX data/finger_dataset \
  --epochs 50 \
  --out runs/save_pytorch \
  --device cuda:0
  ```

CycleGAN Training (Baseline):

```
python src/pytorch_finger.py \
  --mode encrypt \
  --dataX data/finger_dataset \
  --epochs 50 \
  --out runs/save_pytorch \
  --device cuda:0
```

2. Inference (Encryption & Decryption)
Generate encrypted templates and reconstruct them using a saved checkpoint.

```
python src/inference_pytorch.py \
  --mode infer \
  --in_dir data/test_images/normal \
  --enc_out runs/encrypted \
  --dec_out runs/decrypted \
  --infer_ckpt runs/save_pytorch/epoch_0050.pt \
  --keep_size \
  --device cuda:0
```

3. Biometric Evaluation
Evaluate the security and matching performance of the encrypted templates. This script calculates the EER and generates PDF/ROC plots.

```
python src/evaluation.py \
  --encrypted_dir runs/encrypted \
  --normal_dir data/test_images/normal \
  --noise_var 0.005 \
  --out_dir runs/results \
  --save_prefix "biometric_eval"
```

## License

This project is licensed under the MIT License. See the LICENSE file for details.

