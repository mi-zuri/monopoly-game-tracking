import cv2
import numpy as np
import os
import sys

from utils.VideoProcessors import VideoProcessors


class VideoEditor:
    def __init__(self, processing_function=None, param_defs=None):
        """
        initializes the player.

        :param processing_function: Function that accepts (frame, **kwargs) and returns a frame.
        :param param_defs: List of dictionaries defining sliders.
                           Format: [{'name': 'val', 'min': 0, 'max': 100, 'default': 50}]
        """
        self.window_name = "Video Processor Player"
        self.video_dir = os.path.join("..", "videos")

        # 1. Select Video
        self.video_path = self._select_video_from_terminal()
        self.cap = cv2.VideoCapture(self.video_path)

        if not self.cap.isOpened():
            print("Error: Could not open video.")
            sys.exit()

        # Video Properties
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.delay = int(1000 / self.fps) if self.fps > 0 else 30

        # Processing Setup
        self.process_func = processing_function if processing_function else self._default_process
        self.param_defs = param_defs if param_defs else []
        self.param_values = {}

        # Player State
        self.is_paused = False
        self.current_frame_pos = 0
        self.loop = True

        # Initialize UI
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        self._create_ui_controls()

    def _default_process(self, frame, **kwargs):
        """Default pass-through function if None is provided."""
        return frame

    def _select_video_from_terminal(self):
        """Lists files in ../videos and asks user to pick one."""
        if not os.path.exists(self.video_dir):
            print(f"Directory '{self.video_dir}' not found. Creating it...")
            os.makedirs(self.video_dir)
            print("Please put video files in the '../videos' folder and restart.")
            sys.exit()

        files = [f for f in os.listdir(self.video_dir) if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]

        if not files:
            print(f"No video files found in {self.video_dir}")
            sys.exit()

        print("\n--- Available Videos ---")
        for idx, f in enumerate(files):
            print(f"[{idx}] {f}")
        print("------------------------")

        while True:
            try:
                selection = int(input("Enter number of video to play: "))
                if 0 <= selection < len(files):
                    return os.path.join(self.video_dir, files[selection])
                print("Invalid number.")
            except ValueError:
                print("Please enter a number.")

    def _create_ui_controls(self):
        """Creates the timeline slider and parameter sliders."""

        # 1. Timeline Slider
        def seek_callback(pos):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
            self.current_frame_pos = pos
            # If paused, update the frame immediately so user sees the seek result
            if self.is_paused:
                self._update_frame()

        cv2.createTrackbar("Time", self.window_name, 0, self.total_frames, seek_callback)

        # 2. Parameter Sliders (Max 8)
        limit = 8
        for i, param in enumerate(self.param_defs):
            if i >= limit:
                print("Warning: Max 8 sliders allowed. Skipping rest.")
                break

            p_name = param['name']
            p_min = param['min']
            p_max = param['max']
            p_def = param['default']

            # Store initial value
            self.param_values[p_name] = p_def

            # Define callback for this specific parameter
            # We use default arg v=p_name to capture the variable in the lambda closure
            def update_param(val, name=p_name):
                self.param_values[name] = val
                if self.is_paused:
                    self._update_frame()

            cv2.createTrackbar(p_name, self.window_name, p_min, p_max, update_param)
            cv2.setTrackbarPos(p_name, self.window_name, p_def)

    def _read_sliders(self):
        """Reads current values from trackbars (redundancy check)."""
        for param in self.param_defs[:8]:
            name = param['name']
            val = cv2.getTrackbarPos(name, self.window_name)
            self.param_values[name] = val

    def _update_frame(self):
        """Reads, processes, and displays a single frame (used for pause/seek updates)."""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame_pos)
        ret, frame = self.cap.read()
        if ret:
            self._display(frame)

    def _display(self, frame):
        """Resizes, stacks, and draws the frame."""
        # Process frame
        self._read_sliders()  # Ensure values are fresh
        processed = self.process_func(frame.copy(), **self.param_values)

        # Ensure processed frame has 3 channels for stacking (if grayscale)
        if len(processed.shape) == 2:
            processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)

        # Resize if too large (optional, keeps side-by-side fitting on screen)
        display_h, display_w = frame.shape[:2]
        max_h = 600
        if display_h > max_h:
            scale = max_h / display_h
            dim = (int(display_w * scale), int(display_h * scale))
            frame = cv2.resize(frame, dim)
            processed = cv2.resize(processed, dim)

        # Stack Side by Side
        combined = np.hstack([frame, processed])

        # UI Overlays
        status = "Paused" if self.is_paused else "Playing"
        cv2.putText(combined, f"Status: {status} | [P] Pause [S] Save [ESC] Quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow(self.window_name, combined)

    def save_video(self):
        """Renders the entire video with current settings to a file."""
        print("Starting save process...")

        # Setup Output
        filename = f"processed_{os.path.basename(self.video_path)}"
        output_path = os.path.join(self.video_dir, filename)

        # Use MJPG codec for simplicity (avi)
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        out = cv2.VideoWriter(output_path, fourcc, self.fps, (self.width, self.height))

        # Save current position to restore later
        original_pos = self.current_frame_pos
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        # Show a loading message on the window
        loading_img = np.zeros((300, 600, 3), dtype=np.uint8)
        cv2.putText(loading_img, "Saving video... Please wait.", (50, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.imshow(self.window_name, loading_img)
        cv2.waitKey(1)

        # Process all frames
        for i in range(self.total_frames):
            ret, frame = self.cap.read()
            if not ret:
                break

            # Apply current parameters
            processed = self.process_func(frame, **self.param_values)

            # Ensure 3 channels for video writer
            if len(processed.shape) == 2:
                processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)

            out.write(processed)

            # Progress indicator in console
            if i % 50 == 0:
                print(f"Saving: {int((i / self.total_frames) * 100)}%")

        out.release()

        # Restore state
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, original_pos)
        print(f"Video saved to: {output_path}")

    def run(self):
        """Main Loop."""
        while self.loop:
            # Handle Inputs
            key = cv2.waitKey(self.delay) & 0xFF

            if key == 27:  # ESC
                break
            elif key == ord('p'):
                self.is_paused = not self.is_paused
            elif key == ord('s'):
                self.is_paused = True  # Pause while saving
                self.save_video()

            # Logic
            if not self.is_paused:
                ret, frame = self.cap.read()
                if not ret:
                    # Loop video or stop
                    self.current_frame_pos = 0
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue

                self.current_frame_pos = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))

                # Update Time Slider (without triggering callback loop ideally)
                cv2.setTrackbarPos("Time", self.window_name, self.current_frame_pos)

                self._display(frame)
            else:
                # If paused, we just listen for keys/slider changes (handled by callbacks)
                pass

        self.cap.release()
        cv2.destroyAllWindows()


# ==========================================
# Example Usage
# ==========================================

# Example Processing Function: Canny Edge Detection
def edge_detection_processor(frame, threshold1=100, threshold2=200, blur=0):
    """
    Example function to be passed to the player.
    Arguments must match names in param_defs.
    """
    # Convert to gray
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Optional Blur
    if blur > 0:
        # Kernel size must be odd
        k_size = (blur * 2) + 1
        gray = cv2.GaussianBlur(gray, (k_size, k_size), 0)

    edges = cv2.Canny(gray, threshold1, threshold2)
    return edges


# Definitions for the sliders
canny_params = [
    {'name': 'threshold1', 'min': 0, 'max': 255, 'default': 50},
    {'name': 'threshold2', 'min': 0, 'max': 255, 'default': 150},
    {'name': 'blur', 'min': 0, 'max': 10, 'default': 0}
]

if __name__ == "__main__":
    # To run with NO processing (None):
    # app = VideoEditor(None, None)

    # To run WITH processing:
    app = VideoEditor(
        processing_function=VideoProcessors.process_hsv,
        param_defs=VideoProcessors.hsv_params,
    )

    app.run()