import os
import time
import cv2
import numpy as np
from ais_bench.infer.interface import InferSession

MODEL_PATH = "/home/HwHiAiUser/DWPCNN/sccnn.om"
IR_PATH = "/home/HwHiAiUser/DWPCNN/video/IR_1.mp4"
VIS_PATH = "/home/HwHiAiUser/DWPCNN/video/VIS_1.mp4"
OUT_DIR = "/home/HwHiAiUser/DWPCNN/chazhen/k=10/chazhen/"
TARGET_SIZE = (256, 256)
INTERVAL = 10

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    session = InferSession(0, MODEL_PATH)
    cap_ir = cv2.VideoCapture(IR_PATH)
    cap_vis = cv2.VideoCapture(VIS_PATH)

    frame_count = 0
    prev_fuse = None
    curr_fuse = None

    key_times = []      
    interp_times = []   

    while True:
        start_time = time.time()

        ret_ir, ir_frame = cap_ir.read()
        ret_vis, vis_frame = cap_vis.read()
        if not ret_ir or not ret_vis:
            break

        vis_rgb = cv2.resize(vis_frame, TARGET_SIZE)
        ir_gray = cv2.resize(cv2.cvtColor(ir_frame, cv2.COLOR_BGR2GRAY), TARGET_SIZE)
        vis_gray = cv2.resize(cv2.cvtColor(vis_frame, cv2.COLOR_BGR2GRAY), TARGET_SIZE)

        if frame_count % INTERVAL == 0:   
            ir_norm = ir_gray.astype(np.float32) / 255.0
            vis_norm = vis_gray.astype(np.float32) / 255.0
            ir_in = ir_norm[np.newaxis, np.newaxis, :, :]
            vis_in = vis_norm[np.newaxis, np.newaxis, :, :]
            out_infer = session.infer([ir_in, vis_in])
            fused = np.squeeze(out_infer[0])
            fused = np.clip(fused * 255, 0, 255).astype(np.uint8)
            prev_fuse = curr_fuse
            curr_fuse = fused
            frame_type = "key"
        else:                            
            if prev_fuse is not None and curr_fuse is not None:
                pos = frame_count % INTERVAL
                weight = 1 - (pos / INTERVAL)
                fused_y = cv2.convertScaleAbs(prev_fuse * weight + curr_fuse * (1 - weight))
            elif curr_fuse is not None:
                fused_y = curr_fuse
            else:
                fused_y = np.zeros(TARGET_SIZE, dtype=np.uint8)
            
            frame_type = "interp"

        
        if frame_type == "key":
           
            ycrcb = cv2.cvtColor(vis_rgb, cv2.COLOR_BGR2YCrCb)
            y, cr, cb = cv2.split(ycrcb)
            y = fused
            rgb_out = cv2.cvtColor(cv2.merge((y, cr, cb)), cv2.COLOR_YCrCb2BGR)
        else:
            
            ycrcb = cv2.cvtColor(vis_rgb, cv2.COLOR_BGR2YCrCb)
            y, cr, cb = cv2.split(ycrcb)
            y = fused_y
            rgb_out = cv2.cvtColor(cv2.merge((y, cr, cb)), cv2.COLOR_YCrCb2BGR)

        out_path = os.path.join(OUT_DIR, f"frame_{frame_count:04d}.png")
        cv2.imwrite(out_path, rgb_out)

        end_time = time.time()
        elapsed_ms = (end_time - start_time) * 1000

        if frame_type == "key":
            key_times.append(elapsed_ms)
        else:
            interp_times.append(elapsed_ms)

        print(f"Frame {frame_count:04d} ({frame_type}) | Time: {elapsed_ms:.2f} ms")

        frame_count += 1

    cap_ir.release()
    cap_vis.release()

  
    if key_times:
        total_key_time = sum(key_times)
        avg_key = total_key_time / len(key_times)
        max_key = max(key_times)
        min_key = min(key_times)
        std_key = np.std(key_times)
    else:
        avg_key = max_key = min_key = std_key = 0

    if interp_times:
        total_interp_time = sum(interp_times)
        avg_interp = total_interp_time / len(interp_times)
        max_interp = max(interp_times)
        min_interp = min(interp_times)
        std_interp = np.std(interp_times)
    else:
        avg_interp = max_interp = min_interp = std_interp = 0

    total_time_ms = sum(key_times) + sum(interp_times)
    total_frames = frame_count
    overall_fps = total_frames / (total_time_ms / 1000)


    if key_times and interp_times:
        wcet_key = max_key
        wcet_interp = max_interp

        worst_case_period_ms = wcet_key + (INTERVAL - 1) * wcet_interp
        worst_case_fps = 1000 / worst_case_period_ms
    else:
        worst_case_fps = 0

    print(f"Total frames processed: {total_frames}")
    print(f"Key frames: {len(key_times)}, Interpolated frames: {len(interp_times)}")
    print(f"Overall FPS: {overall_fps:.2f}")
    print(f"\nKey frames (model inference):")
    print(f"  Average time: {avg_key:.2f} ms")
    print(f"  Max time (WCET_key): {max_key:.2f} ms")
    print(f"  Min time: {min_key:.2f} ms")
    print(f"  Std deviation: {std_key:.2f} ms")
    print(f"\nInterpolated frames (linear interpolation):")
    print(f"  Average time: {avg_interp:.2f} ms")
    print(f"  Max time (WCET_interp): {max_interp:.2f} ms")
    print(f"  Min time: {min_interp:.2f} ms")
    print(f"  Std deviation: {std_interp:.2f} ms")
    print(f"\nWorst-case frame rate (based on WCET):")
    print(f"  Period = {worst_case_period_ms:.2f} ms per {INTERVAL} frames")
    print(f"  Worst-case FPS = {worst_case_fps:.2f}")

if __name__ == "__main__":
    main()