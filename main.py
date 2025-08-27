import os
from src.model_loader import load_model
from src.aspect_ratio_adjuster import adjust_aspect_ratio
from src.video_processor import process_video
from src.kinect_converter import convert_to_kinect_format
from src.joint_visualizer import visualize_joints_z

def main():
    # Define input and output paths
    video_path = 'C:/Users/akushwaha2024/Desktop/metrabs_model/processed_videos/test/iphone16/60fps_long_new_rotated.mp4'
    print(f"Set input video path: {video_path}")
    parent_dir = os.path.dirname(video_path)
    print(f"Parent directory: {parent_dir}")
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    print(f"Video name: {video_name}")
    excel_output_dir = os.path.join(parent_dir, 'Joints')
    print(f"Excel output directory: {excel_output_dir}")
    excel_path = os.path.join(excel_output_dir, f'{video_name}_3D_coordinates.xlsx')
    print(f"Excel output path: {excel_path}")
    csv_output_dir = os.path.join(excel_output_dir, 'formatted_csv_files')
    print(f"CSV output directory: {csv_output_dir}")
    csv_output_path = os.path.join(csv_output_dir, f'{video_name}_kinect.csv')
    print(f"CSV output path: {csv_output_path}")
    
    # Load Metrabs model
    print("Loading Metrabs model")
    model, device = load_model()
    print("Model and device loaded!")
    
    # Adjust aspect ratio if needed
    temp_video_path = os.path.join(os.path.dirname(video_path), f'{video_name}_rotated.mp4')
    print(f"Temporary video path for rotation: {temp_video_path}")
    adjusted_video_path, _, _, frame_rate = adjust_aspect_ratio(video_path, temp_video_path)
    print(f"Adjusted video path: {adjusted_video_path}, Frame rate: {frame_rate}")
    
    # Process video to extract 3D coordinates
    print("Starting video processing")
    result = process_video(adjusted_video_path, excel_path, model, device)
    
    if result is not None:
        df, fps = result
        print("Video processing completed!")
        # Convert Excel to Kinect format CSV
        print("Starting conversion to Kinect format")
        convert_to_kinect_format(excel_path, csv_output_path, frame_rate=fps)
        print("Kinect format conversion completed")
        visualize_joints_z(excel_path, frame_rate=fps)
    else:
        print("Video processing failed, skipping Kinect conversion")

if __name__ == "__main__":
    main()