import cv2

def adjust_aspect_ratio(video_path, temp_output_path):
    """
    Check and adjust video aspect ratio if width=1920 and height=1080.
    Returns the path to the processed video, adjusted dimensions, and frame rate.
    """
    print(f"Adjusting aspect ratio for video: {video_path}")
    # Open video file
    cap = cv2.VideoCapture(video_path)
    print(f"Opened video file: {video_path}")
    
    # Get video properties
    original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"Original video dimensions: Width={original_width}, Height={original_height}, FPS={fps}")
    
    # Check if rotation is needed (1920x1080)
    needs_rotation = original_width == 1920 and original_height == 1080
    print(f"Rotation needed: {needs_rotation}")
    
    if not needs_rotation:
        # No rotation needed, return original video properties
        print("No rotation required, returning original video path")
        cap.release()
        return video_path, original_width, original_height, fps
    
    # Define new dimensions (swapped width and height)
    new_width, new_height = original_height, original_width
    print(f"New dimensions after rotation: Width={new_width}, Height={new_height}")
    
    # Set up video writer for rotated output
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    print(f"Using fourcc: mp4v for output video")
    out = cv2.VideoWriter(temp_output_path, fourcc, fps, (new_width, new_height))
    print(f"Initialized video writer for: {temp_output_path}")
    
    # Process each frame
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Reached end of video or failed to read frame")
            break
        # Rotate frame 90 degrees clockwise
        rotated_frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        # Write rotated frame to output video
        out.write(rotated_frame)
    
    # Release resources
    cap.release()
    out.release()
    print(f"Saved rotated video to: {temp_output_path}")
    return temp_output_path, new_width, new_height, fps