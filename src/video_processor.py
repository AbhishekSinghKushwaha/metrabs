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