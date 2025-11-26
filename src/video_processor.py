import tensorflow as tf
import cv2
import pandas as pd
import os
from tqdm import tqdm
from .config import SMPL24_JOINT_NAMES

def process_video(video_path, output_excel_path, model, device):
    """Process video to extract 3D joint coordinates and save to Excel."""
    print(f"Processing video: {video_path}")
    # Check if video file exists
    if not os.path.exists(video_path):
        print(f"Video file {video_path} does not exist")
        return None
    
    # Open video file
    cap = cv2.VideoCapture(video_path)
    print(f"Opened video file: {video_path}")
    
    # Get video properties
    video_name = os.path.basename(video_path)
    print(f"Video name: {video_name}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video properties: FPS={fps}, Width={frame_width}, Height={frame_height}, Total Frames={total_frames}")
    
    # Initialize list to store pose data
    data = []
    frame_number = 0
    
    # Process frames with progress bar
    with tqdm(total=total_frames, desc="Processing frames", unit="frame") as pbar:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Reached end of video or failed to read frame")
                break
            
            # Convert frame to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Increment frame counter
            frame_number += 1
            
            # Convert frame to tensor
            image = tf.convert_to_tensor(rgb_frame, dtype=tf.uint8)
            
            # Detect poses using Metrabs model
            with tf.device(device):
                pred = model.detect_poses(image, max_detections=1, skeleton='smpl_24')
            
            # Extract 3D poses
            poses3d = pred['poses3d'].numpy()
            
            # Store pose data
            for pose_idx, pose3d in enumerate(poses3d):
                pose_data = pose3d.flatten()
                row = [frame_number, pose_idx] + pose_data.tolist()
                data.append(row)
            
            # Update progress bar
            pbar.update(1)
    
    # Release video capture
    cap.release()
    cv2.destroyAllWindows()
    
    # Define column names for DataFrame
    columns = ['Frame', 'PersonID']
    for joint in SMPL24_JOINT_NAMES:
        columns.extend([f'{joint}_X', f'{joint}_Y', f'{joint}_Z'])
    
    # Create DataFrame
    df = pd.DataFrame(data, columns=columns)
    
    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(output_excel_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
    
    # Save DataFrame to Excel
    df.to_excel(output_excel_path, index=False)
    print(f"Saved 3D coordinates for {video_name} to {output_excel_path}")
    
    return df, fps

# import tensorflow as tf
# import cv2
# import pandas as pd
# import os
# from tqdm import tqdm
# from .config import SMPL24_JOINT_NAMES
# import re
# import math
# import numpy as np

# CAMERA_TYPE = 'front'  # 'front' or 'back'

# if CAMERA_TYPE == 'front':
#     PHONE_EQ_MM = {
#         "iphone16pro": 23.0,  # TrueDepth ≈23 mm eq (est.)
#         "iphone16":    23.0,  # TrueDepth ≈23 mm eq (est.)
#         "iphone13":    23.0,  # selfie ≈23 mm eq (DXO/3rd-party)
#         "oneplus11":   25.0,
#         "oneplus":     21.0,  # many OnePlus selfie cams ≈21 mm eq
#         "moto":        26.0,  # placeholder (varies by model)
#     }
# else:
#     PHONE_EQ_MM = {
#         "iphone16pro": 24.0,  # main ≈24 mm eq
#         "iphone16":    24.0,  # main ≈24 mm eq
#         "iphone13":    26.0,  # main ≈26 mm eq
#         "oneplus":     24.0,  # many mains ≈24–25 mm eq
#         "moto":        26.0,  # placeholder (varies by model)
#     }

# # If phone not in dict, we’ll use this average:
# DEFAULT_EQ_MM = sum(PHONE_EQ_MM.values()) / len(PHONE_EQ_MM)
# _PHONE_RE = re.compile(r'^(?P<phone>[A-Za-z][A-Za-z0-9\-]*)_', re.IGNORECASE)

# def parse_phone_tag(video_path: str) -> str:
#     """Extract 'iphone16', 'iphone13', 'oneplus', 'moto', ... from 'phone_fps_short.ext'."""
#     stem = os.path.splitext(os.path.basename(video_path))[0]
#     m = _PHONE_RE.match(stem)
#     return m.group("phone").lower() if m else "unknown"

# FF_WIDTH_MM = 36.0  # Full-frame width for 35mm system

# def hfov_from_equiv_width(f_eq_mm: float) -> float:
#     """Horizontal FOV (radians) from 35mm-equivalent focal length, using 36 mm FF width."""
#     return 2.0 * math.atan(FF_WIDTH_MM / (2.0 * f_eq_mm))

# def vfov_from_hfov(hfov_rad: float, W: int, H: int) -> float:
#     """Vertical FOV (radians) implied by HFOV and output aspect W×H (square pixels)."""
#     return 2.0 * math.atan((H / float(W)) * math.tan(hfov_rad / 2.0))

# def fx_fy_from_hv_fov(W: int, H: int, hfov_rad: float, vfov_rad: float):
#     """Compute fx, fy for W×H given HFOV/VFOV."""
#     fx = (W / 2.0) / math.tan(hfov_rad / 2.0)
#     fy = (H / 2.0) / math.tan(vfov_rad / 2.0)
#     return fx, fy

# def build_K_for_size(W: int, H: int, fx: float, fy: float):
#     cx, cy = W / 2.0, H / 2.0
#     return np.array([[fx, 0.0, cx],
#                     [0.0, fy,  cy],
#                     [0.0, 0.0, 1.0]], dtype=np.float32)

# def build_intrinsics_for_video(video_path: str, RESIZE_LONG_EDGE: int | None = None, CAMERA_TYPE: str = 'front'):

#     # Read first frame to get source size
#     cap_tmp = cv2.VideoCapture(video_path)
#     ok, bgr0 = cap_tmp.read()
#     cap_tmp.release()
#     if not ok:
#         raise SystemExit("Could not read first frame to derive size for intrinsics.")
#     H0, W0 = bgr0.shape[:2]

#     # Decide target size you will feed the model (keep your logic)
#     target_W, target_H = W0, H0
#     if RESIZE_LONG_EDGE:
#         long_edge = max(W0, H0)
#         if long_edge > int(RESIZE_LONG_EDGE):
#             s = float(RESIZE_LONG_EDGE) / float(long_edge)
#             target_W, target_H = int(round(W0 * s)), int(round(H0 * s))

#     phone_tag = parse_phone_tag(video_path)
#     # print("Phone tag is:", phone_tag)

#     # Choose the right dictionary and default
#     f_eq = PHONE_EQ_MM.get(phone_tag, DEFAULT_EQ_MM)

#     # ---- Compute FOVs once (landscape geometry) ----
#     hfov = hfov_from_equiv_width(f_eq)                 # radians (from 36mm width)
#     # Use the *landscape* aspect to define VFOV; equivalently you can use the
#     # target aspect — result is the same as long as you keep the mapping below.
#     vfov = vfov_from_hfov(hfov, 16, 9)                 # treat as 16:9 base

#     # ---- Map FOVs to axes depending on orientation ----
#     # If portrait, width corresponds to VFOV and height to HFOV.
#     if target_H > target_W:  # portrait
#         fx = (target_W / 2.0) / math.tan(vfov / 2.0)
#         fy = (target_H / 2.0) / math.tan(hfov / 2.0)
#     else:                    # landscape
#         fx = (target_W / 2.0) / math.tan(hfov / 2.0)
#         fy = (target_H / 2.0) / math.tan(vfov / 2.0)

#     cx, cy = target_W / 2.0, target_H / 2.0
#     K = np.array([[fx, 0.0, cx],
#                     [0.0, fy,  cy],
#                     [0.0, 0.0, 1.0]], dtype=np.float32)
#     K_tf = tf.constant(K, dtype=tf.float32)

#     # print(f"[Intrinsics] {target_W}x{target_H}  hfov={math.degrees(hfov):.2f}°  vfov={math.degrees(vfov):.2f}°")
#     # print("K=\n", K)
#     return K, K_tf


# def process_video(video_path, output_excel_path, model, device):
#     """Process video to extract 3D joint coordinates and save to Excel."""
#     print(f"Processing video: {video_path}")
#     # Check if video file exists
#     if not os.path.exists(video_path):
#         print(f"Video file {video_path} does not exist")
#         return None
    
#     # Open video file
#     cap = cv2.VideoCapture(video_path)
#     print(f"Opened video file: {video_path}")
    
#     # Get video properties
#     video_name = os.path.basename(video_path)
#     print(f"Video name: {video_name}")
#     fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
#     frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#     frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#     total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#     print(f"Video properties: FPS={fps}, Width={frame_width}, Height={frame_height}, Total Frames={total_frames}")
    
#     # Initialize list to store pose data
#     data = []
#     frame_number = 0
    
#     # Process frames with progress bar
#     with tqdm(total=total_frames, desc="Processing frames", unit="frame") as pbar:
#         while cap.isOpened():
#             ret, frame = cap.read()
#             if not ret:
#                 print("Reached end of video or failed to read frame")
#                 break
            
#             # Convert frame to RGB
#             rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
#             # Increment frame counter
#             frame_number += 1
            
#             # Convert frame to tensor
#             image = tf.convert_to_tensor(rgb_frame, dtype=tf.uint8)
            
#             # Check intrinsics:
#             K, K_tf = build_intrinsics_for_video(video_path, RESIZE_LONG_EDGE=None, CAMERA_TYPE='front')
#             f_pix_used = float((K[0,0] + K[1,1]) * 0.5)
#             cx_used    = float(K[0,2]); cy_used = float(K[1,2])
#             # print('F_pix:',f_pix_used)
            
#             # Detect poses using Metrabs model
#             with tf.device(device):
#                 # pred = model.detect_poses(image, max_detections=1, skeleton='smpl_24')
#                 pred = model.detect_poses(image, intrinsic_matrix=K_tf, skeleton='smpl_24')
            
#             # Extract 3D poses
#             poses3d = pred['poses3d'].numpy()
            
#             # Store pose data
#             for pose_idx, pose3d in enumerate(poses3d):
#                 pose_data = pose3d.flatten()
#                 row = [frame_number, pose_idx] + pose_data.tolist()
#                 data.append(row)
            
#             # Update progress bar
#             pbar.update(1)
    
#     # Release video capture
#     cap.release()
#     cv2.destroyAllWindows()
    
#     # Define column names for DataFrame
#     columns = ['Frame', 'PersonID']
#     for joint in SMPL24_JOINT_NAMES:
#         columns.extend([f'{joint}_X', f'{joint}_Y', f'{joint}_Z'])
    
#     # Create DataFrame
#     df = pd.DataFrame(data, columns=columns)
    
#     # Create output directory if it doesn't exist
#     output_dir = os.path.dirname(output_excel_path)
#     if output_dir and not os.path.exists(output_dir):
#         os.makedirs(output_dir)
#         print(f"Created output directory: {output_dir}")
    
#     # Save DataFrame to Excel
#     df.to_excel(output_excel_path, index=False)
#     print(f"Saved 3D coordinates for {video_name} to {output_excel_path}")
    
#     return df, fps