import os
import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import mean_squared_error as mse
import lpips
import torch

INTERVAL = 10
INTERP_DIR = r"C:\Users\33635\Desktop\k\k=10\chazhen"
REAL_DIR = r"C:\Users\33635\Desktop\k\k=7\fuse"
def parse_frame_id(filename):
    try:
        base = os.path.splitext(filename)[0]
        if base.startswith('frame_'):
            return int(base.split('_')[1])
        else:
            return int(base)
    except:
        return None

def compute_metrics(img1, img2, lpips_model):
    img1_f = img1.astype(np.float32) / 255.0
    img2_f = img2.astype(np.float32) / 255.0

    ssim_val = ssim(img1, img2, data_range=255)
    psnr_val = psnr(img1, img2, data_range=255)
    mse_val = mse(img1, img2)
    mae_val = np.mean(np.abs(img1 - img2))

    try:
        ms_ssim_val = ssim(img1, img2, multiscale=True, data_range=255)
    except:
        ms_ssim_val = None

    img1_rgb = np.stack([img1_f, img1_f, img1_f], axis=2)
    img2_rgb = np.stack([img2_f, img2_f, img2_f], axis=2)
    img1_t = torch.from_numpy(img1_rgb).permute(2,0,1).unsqueeze(0).float() * 2 - 1
    img2_t = torch.from_numpy(img2_rgb).permute(2,0,1).unsqueeze(0).float() * 2 - 1
    lpips_val = lpips_model(img1_t, img2_t).item()

    return ssim_val, psnr_val, mse_val, mae_val, ms_ssim_val, lpips_val

def main():
    lpips_model = lpips.LPIPS(net='alex')

    interp_files = sorted([f for f in os.listdir(INTERP_DIR) if f.lower().endswith('.png')])
    real_files = sorted([f for f in os.listdir(REAL_DIR) if f.lower().endswith('.png')])

    if len(interp_files) != len(real_files):
        print("Warning: file count mismatch")
        min_len = min(len(interp_files), len(real_files))
        interp_files = interp_files[:min_len]
        real_files = real_files[:min_len]

    results = []

    for fname_interp, fname_real in zip(interp_files, real_files):
        if fname_interp != fname_real:
            print(f"Filename mismatch: {fname_interp} vs {fname_real}, skip")
            continue

        frame_id = parse_frame_id(fname_interp)
        if frame_id is None:
            print(f"Cannot parse frame id: {fname_interp}, skip")
            continue

        if frame_id % INTERVAL == 0:
            continue

        img_interp = cv2.imread(os.path.join(INTERP_DIR, fname_interp), cv2.IMREAD_GRAYSCALE)
        img_real = cv2.imread(os.path.join(REAL_DIR, fname_real), cv2.IMREAD_GRAYSCALE)

        if img_interp is None or img_real is None:
            print(f"Failed to read: {fname_interp} or {fname_real}, skip")
            continue

        if img_interp.shape != img_real.shape:
            print(f"Shape mismatch: {fname_interp} {img_interp.shape} vs {img_real.shape}, skip")
            continue

        ssim_val, psnr_val, mse_val, mae_val, ms_ssim_val, lpips_val = compute_metrics(img_interp, img_real, lpips_model)

        results.append({
            'frame_id': frame_id,
            'SSIM': ssim_val,
            'PSNR': psnr_val,
            'MSE': mse_val,
            'MAE': mae_val,
            'MS-SSIM': ms_ssim_val,
            'LPIPS': lpips_val
        })

        # 使用 .format 避免 f-string 可能的格式问题
        msg = "Frame {:04d} | SSIM={:.4f} | PSNR={:.2f} | MSE={:.2f} | MAE={:.2f} | ".format(
            frame_id, ssim_val, psnr_val, mse_val, mae_val)
        if ms_ssim_val is not None:
            msg += "MS-SSIM={:.4f} | ".format(ms_ssim_val)
        else:
            msg += "MS-SSIM=N/A | "
        msg += "LPIPS={:.4f}".format(lpips_val)
        print(msg)

    if results:
        print("\n========== Summary for interpolated frames ==========")
        for metric in ['SSIM', 'PSNR', 'MSE', 'MAE', 'LPIPS']:
            values = [r[metric] for r in results]
            mean_val = np.mean(values)
            std_val = np.std(values)
            if metric == 'PSNR':
                print(f"{metric}: {mean_val:.2f} +/- {std_val:.2f} dB")
            else:
                print(f"{metric}: {mean_val:.4f} +/- {std_val:.4f}")

        ms_ssim_vals = [r['MS-SSIM'] for r in results if r['MS-SSIM'] is not None]
        if ms_ssim_vals:
            print(f"MS-SSIM: {np.mean(ms_ssim_vals):.4f} +/- {np.std(ms_ssim_vals):.4f}")
        else:
            print("MS-SSIM: N/A")
    else:
        print("No interpolated frames found.")

if __name__ == "__main__":
    main()