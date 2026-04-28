# Monopoly Game Tracking

A computer vision pipeline for tracking and stabilizing Monopoly game pieces (pawns, dice, cards) and detecting game events in video.

---

![annotations preview](docs/images/preview.png)

---

## Features

- **Board Detection & Stabilization**: Automatically detects board corners and generates a top-down perspective view
- **Multi-Object Tracking**: Tracks colored game pieces using HSV color filtering and LAB luminance analysis
- **Event Detection**: Identifies game events (moves, dice rolls, card interactions) from object trajectories
- **Annotated Output**: Renders final video with bounding boxes, labels, and event markers

## Quick Start

1. **Setup**

   ```bash
   source .venv/bin/activate
   cd /Users/michu/PycharmProjects/CV_Project2
   ```

2. **Run the Pipeline**
   - Open `004_pipeline.ipynb` in Jupyter
   - Set `VIDEO_PATH`, `SOURCE_FPS`, and `PROCESS_FPS` in the first cell
   - Execute cells sequentially through all 5 stages (preprocessing → stabilization → detection → events → annotation)

3. **Tune Detection Parameters**
   - Use `utils/VideoEditor.py` for interactive parameter tuning
   - Adjust color ranges, morphological operations, and shape constraints in real-time

## Project Structure

```
004_pipeline.ipynb          # Main processing pipeline
utils/
  ├── VideoEditor.py        # Interactive parameter tuning GUI
  └── VideoProcessors.py    # Processing functions
videos/                      # Input video files
results/
  ├── easy/
  ├── medium/
  └── hard/                  # Outputs organized by difficulty
```

## Pipeline Stages

1. **VideoPreprocessor**: Downsamples input video to processing FPS
2. **BoardStabilizer**: Detects board and applies perspective transformation
3. **ObjectDetector**: Tracks game objects using color and shape analysis
4. **EventDetector**: Classifies game events from object motion
5. **VideoAnnotator**: Renders final annotated video

## Configuration

All object detection parameters are configurable in the first cell of the notebook:

- Color ranges (HSV tuples for each object type)
- Shape constraints (area, height, solidity, extent, aspect ratio)
- Morphological operations (blur, kernel sizes)

## Environment

- Python 3.11 in `.venv/`
- Key dependencies: `opencv-python`, `numpy`, `matplotlib`, `tqdm`
