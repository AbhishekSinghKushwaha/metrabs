# Metrabs 3D Pose Estimation Project

## Overview

This project processes videos to extract 3D human pose coordinates using the Metrabs model, adjusts video aspect ratios if needed, converts the output to Azure Kinect format, and visualizes Z coordinates of specific joints (left/right ankle and foot). The pipeline includes:

- Video preprocessing (aspect ratio adjustment for 1920x1080 videos)

- 3D pose estimation with Metrabs

- Conversion of joint coordinates to Azure Kinect CSV format

- Visualization of unfiltered and filtered Z coordinates of ankle and foot joints

## What You Need

- Python 3.10.16

- A GPU (optional, but makes things faster)

- Enough disk space for the Metrabs model (~1.5 GB) and output files

## How to Set Up

**Get the project:**

Download or clone the project to your computer, then go to the project folder:
`cd metrabs`

**Install required packages from requirements.txt:**

Run `pip install -r requirements.txt` to install dependencies.

## How to Use

**Set the video path:**

- Open main.py and change the video_path to your video’s location. 

- `Example: video_path = 'path/to/your/video.mp4'`

- The script will create output file paths based on the video’s name.


**Run the project:**

Run this command: `python main.py`


## Notes

- The Metrabs model downloads automatically to ~/.keras/models/ the first time you run it.

- Plots and CSV focus on one person (PersonID == 0).

- The smoothed plot uses a Butterworth filter (cutoff 2.0 Hz, order 5).

- Make sure you have enough disk space for videos and outputs.

- A GPU makes processing faster, but CPU works too.


## Troubleshooting

- File not found: Check your video path and ensure the file exists.

- GPU errors: Verify GPU drivers or run on CPU.

- Memory issues: Try a smaller video or use a computer with more memory.

- Missing packages: `Run pip install -r requirements.txt` again.
