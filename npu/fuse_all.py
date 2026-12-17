import os
import cv2
import numpy as np
from ais_bench.infer.interface import InferSession

MODEL_PATH = "/home/HwHiAiUser/DWPCNN/sccnn.om"
IR_PATH = "/home/HwHiAiUser/DWPCNN/video/IR_1.mp4"
VIS_PATH = "/home/HwHiAiUser/DWPCNN/video/VIS_1.mp4"
OUT_DIR = "/home/HwHiAiUser/DWPCNN/chazhen/k=3/chazhen/"
TARGET_SIZE = (256, 256)

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    session = InferSession(0, MODEL_PATH)
    cap_ir = cv2.VideoCapture(IR_PATH)
    cap_vis = cv2.VideoCapture(VIS_PATH)

    frame_count = 0

    while True:
        ret_ir, ir_frame = cap_ir.read()
        ret_vis, vis_frame = cap_vis.read()
        if not ret_ir or not ret_vis:
            break

        vis_rgb = cv2.resize(vis_frame, TARGET_SIZE)
        ir_gray = cv2.resize(cv2.cvtColor(ir_frame, cv2.COLOR_BGR2GRAY), TARGET_SIZE)
        vis_gray = cv2.resize(cv2.cvtColor(vis_frame, cv2.COLOR_BGR2GRAY), TARGET_SIZE)

        ir_norm = ir_gray.astype(np.float32) / 255.0
        vis_norm = vis_gray.astype(np.float32) / 255.0
        ir_in = ir_norm[np.newaxis, np.newaxis, :, :]
        vis_in = vis_norm[np.newaxis, np.newaxis, :, :]
        out_infer = session.infer([ir_in, vis_in])
        fused = np.squeeze(out_infer[0])
        fused = np.clip(fused * 255, 0, 255).astype(np.uint8)

        ycrcb = cv2.cvtColor(vis_rgb, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        y = fused
        rgb_out = cv2.cvtColor(cv2.merge((y, cr, cb)), cv2.COLOR_YCrCb2BGR)

        out_path = os.path.join(OUT_DIR, f"frame_{frame_count:04d}.png")
        cv2.imwrite(out_path, rgb_out)
        print(f"Saved {out_path}")

        frame_count += 1

    cap_ir.release()
    cap_vis.release()
    print(f"All frames processed. Total frames: {frame_count}")

if __name__ == "__main__":
    main()