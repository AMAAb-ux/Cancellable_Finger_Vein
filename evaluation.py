#!/usr/bin/env python3
import os, glob, json, argparse, numpy as np, matplotlib.pyplot as plt
from skimage.io import imread
from skimage.color import rgb2gray
from skimage.metrics import structural_similarity as ssim
from skimage.transform import resize

def to_gray_float(img):
    if img.ndim == 3:
        img = rgb2gray(img)
    img = img.astype(np.float32)
    if img.max() > 1.0:
        img /= 255.0
    return img

def corr2(a, b):
    a = a.astype(np.float32); b = b.astype(np.float32)
    am = a - a.mean(); bm = b - b.mean()
    denom = np.sqrt((am*am).sum() * (bm*bm).sum())
    if denom == 0: return 0.0
    return float((am*bm).sum() / denom)

def add_gaussian_noise(img, var=0.005):
    sigma = float(var) ** 0.5
    noisy = img + np.random.normal(0.0, sigma, img.shape).astype(np.float32)
    return np.clip(noisy, 0.0, 1.0)

def load_images_any(folder):
    patterns = ["*.jpg","*.jpeg","*.png","*.bmp","*.tif","*.tiff",
                "*.JPG","*.JPEG","*.PNG","*.BMP","*.TIF","*.TIFF"]
    paths = []
    for pat in patterns:
        paths.extend(glob.glob(os.path.join(folder, pat)))
    paths = sorted(set(paths))
    imgs = []
    for p in paths:
        try:
            im = imread(p)
            imgs.append((os.path.basename(p), to_gray_float(im)))
        except Exception as e:
            print(f"[WARN] Skipping {p}: {e}")
    return imgs

def ensure_same_shape(ref_img, img):
    if ref_img.shape != img.shape:
        img = resize(img, ref_img.shape, anti_aliasing=True).astype(np.float32)
    return img

def discrete_pdf(values, nbins=100, vmin=0.0, vmax=1.0):
    edges = np.linspace(vmin, vmax, nbins + 1)
    counts, _ = np.histogram(values, bins=edges, range=(vmin, vmax))
    pdf = counts.astype(np.float64)
    s = pdf.sum()
    if s > 0: pdf /= s
    xs = 0.5 * (edges[:-1] + edges[1:])
    return xs, pdf

def metrics_from_pdfs(v, z, xs):
    L = len(v); counter = L // 2
    while counter < L - 1 and v[counter] <= z[counter]:
        counter += 1
    eer = float((v[counter] + z[counter]) / 2.0)
    far = float(z[counter:].sum())
    frr = float(v[:counter].sum())
    th = float(xs[counter])
    return far, frr, eer, th, counter

def roc_from_pdfs(v, z):
    L = len(v)
    sum1 = np.array([v[k:].sum() for k in range(L)], dtype=np.float64)
    sum0 = np.array([z[k:].sum() for k in range(L)], dtype=np.float64)
    auc = float(np.trapz(sum1, sum0))
    return sum0, sum1, auc

def montage_from_list(imgs, cols=5, pad=2):
    if not imgs: return None
    h, w = imgs[0][1].shape
    rows = int(np.ceil(len(imgs) / float(cols))) 
    H = rows * h + (rows - 1) * pad
    W = cols * w + (cols - 1) * pad
    canvas = np.ones((H, W), dtype=np.float32)
    idx = 0
    for r in range(rows):
        for c in range(cols):
            if idx >= len(imgs): break
            y = r * (h + pad); x = c * (w + pad)
            canvas[y:y+h, x:x+w] = imgs[idx][1]; idx += 1
    return canvas

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal_dir", required=False, default=None,
                    help="Folder with normal/original images (optional; used for montage only)")
    ap.add_argument("--encrypted_dir", required=True,
                    help="Folder with encrypted images")
    ap.add_argument("--impostor_path", required=False, default=None,
                    help="Path to impostor encrypted image (e.g., enc_f.jpg). If omitted, tries to guess.")
    ap.add_argument("--noise_var", type=float, default=0.005)
    ap.add_argument("--save_prefix", default="biometric_eval",
                    help="File prefix for saved outputs (filenames start with this)")
    ap.add_argument("--out_dir", default=".",
                    help="Directory to save all outputs (created if missing)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    def out_path(suffix):  # suffix includes extension
        return os.path.join(args.out_dir, f"{args.save_prefix}_{suffix}")

    normal_imgs = load_images_any(args.normal_dir) if args.normal_dir else []
    enc_imgs = load_images_any(args.encrypted_dir)

    print(f"Found {len(normal_imgs)} original images in: {args.normal_dir}")
    print(f"Found {len(enc_imgs)} encrypted images in: {args.encrypted_dir}")
    print(f"Outputs will be saved to: {os.path.abspath(args.out_dir)}")
    if len(enc_imgs) == 0:
        raise RuntimeError("No encrypted images found. Check --encrypted_dir and file extensions.")

    # impostor image
    if args.impostor_path and os.path.exists(args.impostor_path):
        impostor_img = to_gray_float(imread(args.impostor_path))
        print(f"Using impostor: {args.impostor_path}")
    else:
        candidates = []
        for pat in ["enc_f.*","enc_f*.*","*enc_f*.*"]:
            candidates.extend(glob.glob(os.path.join(os.path.dirname(args.encrypted_dir), pat)))
        candidates = [p for p in candidates if os.path.isfile(p)]
        if candidates:
            candidates = sorted(set(candidates))
            print(f"Auto-detected impostor: {candidates[0]}")
            impostor_img = to_gray_float(imread(candidates[0]))
        else:
            print("[WARN] No explicit impostor provided; falling back to first encrypted image.")
            impostor_img = enc_imgs[0][1]

    impostor_img = add_gaussian_noise(impostor_img, args.noise_var)

    # Unauthorized F (impostor vs each encrypted)
    F_corr, F_ssim = [], []
    for name, e in enc_imgs:
        e = ensure_same_shape(impostor_img, e)
        F_corr.append(corr2(impostor_img, e))
        F_ssim.append(ssim(impostor_img, e, data_range=1.0))
    F_corr = np.asarray(F_corr, np.float32)
    F_ssim = np.asarray(F_ssim, np.float32)

    # Authorized T (noisy self vs clean)
    T_corr, T_ssim = [], []
    for name, e in enc_imgs:
        en = add_gaussian_noise(e, args.noise_var)
        T_corr.append(corr2(en, e))
        T_ssim.append(ssim(en, e, data_range=1.0))
    T_corr = np.asarray(T_corr, np.float32)
    T_ssim = np.asarray(T_ssim, np.float32)

    print("=== Correlation stats ===")
    print(f"Authorized mean:   {T_corr.mean():.6f} | var: {T_corr.var():.6f}")
    print(f"Unauthorized mean: {F_corr.mean():.6f} | var: {F_corr.var():.6f}")

    xs_T, v_pdf = discrete_pdf(T_corr, nbins=100, vmin=0.0, vmax=1.0)
    xs_F, z_pdf = discrete_pdf(F_corr, nbins=100, vmin=0.0, vmax=1.0)
    L = min(len(v_pdf), len(z_pdf)); xs = xs_T[:L]; v_pdf=v_pdf[:L]; z_pdf=z_pdf[:L]

    FAR, FRR, EER, thr, idx = metrics_from_pdfs(v_pdf, z_pdf, xs)
    sum0, sum1, auc = roc_from_pdfs(v_pdf, z_pdf)

    # Plots
    m_norm = montage_from_list(normal_imgs, cols=5, pad=2)
    if m_norm is not None:
        plt.figure(); plt.imshow(m_norm, cmap="gray"); plt.axis("off")
        plt.title("Original Images Montage"); plt.savefig(out_path("originals_montage.png"), bbox_inches="tight")
    m_enc = montage_from_list(enc_imgs, cols=5, pad=2)
    if m_enc is not None:
        plt.figure(); plt.imshow(m_enc, cmap="gray"); plt.axis("off")
        plt.title("Encrypted Images Montage"); plt.savefig(out_path("encrypted_montage.png"), bbox_inches="tight")

    plt.figure(); plt.plot(xs, v_pdf, label="Licensed (Authorized)")
    plt.plot(xs, z_pdf, label="Unlicensed (Unauthorized)")
    plt.xlabel("Correlation Scores"); plt.ylabel("Probability Density Function (PDF)")
    plt.title("Correlation Scores for Licensed vs. Unlicensed"); plt.legend(); plt.grid(True, linestyle="--", linewidth=0.5)
    plt.savefig(out_path("pdf.png"), bbox_inches="tight")

    plt.figure(); plt.plot(sum0, sum1)
    plt.xlabel("False Positive Rate (FPR)"); plt.ylabel("True Positive Rate (TPR)")
    plt.title("Receiver Operating Characteristic (ROC)"); plt.grid(True, linestyle="--", linewidth=0.5)
    plt.savefig(out_path("roc.png"), bbox_inches="tight")

    results = {
        "noise_var": float(args.noise_var),
        "authorized_mean_corr": float(T_corr.mean()), "unauthorized_mean_corr": float(F_corr.mean()),
        "authorized_var_corr": float(T_corr.var()), "unauthorized_var_corr": float(F_corr.var()),
        "authorized_mean_ssim": float(T_ssim.mean()), "unauthorized_mean_ssim": float(F_ssim.mean()),
        "FAR": float(FAR), "FRR": float(FRR), "EER": float(EER), "threshold_bin_center": float(thr), "AUC": float(auc),
        "T_corr": T_corr.tolist(), "F_corr": F_corr.tolist(), "T_ssim": T_ssim.tolist(), "F_ssim": F_ssim.tolist()
    }
    with open(out_path("results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved outputs with prefix: {out_path('...')}")

if __name__ == "__main__":
    main()
