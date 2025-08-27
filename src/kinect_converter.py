import pandas as pd
import numpy as np
import os
from .config import JOINT_MAPPING

def convert_to_kinect_format(excel_path, output_csv_path, frame_rate):
    """
    Convert Excel file with SMPL24 joints to Azure Kinect format CSV.
    """
    print(f"Converting Excel file {excel_path} to Azure Kinect CSV format")
    
    # Create output folder if it doesn't exist
    output_folder = os.path.dirname(output_csv_path)
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created output CSV directory: {output_folder}")
    
    # Load the Excel file
    df = pd.read_excel(excel_path)
    print(f"Loaded Excel file: {excel_path}")
    
    # Calculate timestamps based on frame rate
    num_frames = len(df)
    print(f"Number of frames in Excel: {num_frames}")
    timestamps = np.linspace(0, num_frames / frame_rate, num_frames)
    print("Calculated timestamps for frames")
    
    # Initialize list for output data
    output_data = []
    
    # Iterate through each frame
    for frame_idx, row in df.iterrows():
        timestamp = timestamps[frame_idx]
        person_id = row['PersonID']
        
        # Iterate through each joint
        for joint, azure_idx in JOINT_MAPPING.items():
            pos_x = row[f'{joint}_X']
            pos_y = row[f'{joint}_Y']
            pos_z = row[f'{joint}_Z']
            
            # Append joint data to output
            output_data.append({
                'Timestamp': timestamp,
                'BodyID': person_id,
                'Joint_': azure_idx,
                'Position_x_': pos_x,
                'Position_y_': pos_y,
                'Position_z_': pos_z
            })
    
    # Create output DataFrame
    output_df = pd.DataFrame(output_data)
    
    # Save to CSV
    output_df.to_csv(output_csv_path, index=False)
    print(f"Converted data saved to {output_csv_path}")