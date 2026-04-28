import cv2
import numpy as np


class VideoProcessors:
    """
    A collection of static methods to be used with the VideoEditor.
    """

    @staticmethod
    def process_hsv(frame, h_min=0, s_min=0, v_min=0, h_max=179, s_max=255, v_max=255):
        """
        Converts the image to HSV and applies a color mask based on sliders.
        Returns the original image masked (bitwise AND).

        Note: OpenCV Hue range is 0-179. S and V are 0-255.
        """
        # 1. Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 2. Create arrays for range
        lower_bound = np.array([h_min, s_min, v_min])
        upper_bound = np.array([h_max, s_max, v_max])

        # 3. Create Mask
        mask = cv2.inRange(hsv, lower_bound, upper_bound)

        # 4. Apply Mask to original frame (to show the "Selected" colors)
        # Alternatively, we could just return the 'mask' if we want black/white output.
        # But showing the color helps find the "optimal" range better.
        result = cv2.bitwise_and(frame, frame, mask=mask)

        return result

    # Definition of the sliders required for the HSV function
    # Note: We must ensure parameter names match the function arguments above.
    hsv_params = [
        {'name': 'h_min', 'min': 0, 'max': 179, 'default': 0},
        {'name': 's_min', 'min': 0, 'max': 255, 'default': 50},
        {'name': 'v_min', 'min': 0, 'max': 255, 'default': 50},
        {'name': 'h_max', 'min': 0, 'max': 179, 'default': 179},
        {'name': 's_max', 'min': 0, 'max': 255, 'default': 255},
        {'name': 'v_max', 'min': 0, 'max': 255, 'default': 255}
    ]

    @staticmethod
    def process_clahe_lab(frame, clip_limit=3, tile_size=8):
        """
        Applies Contrast Limited Adaptive Histogram Equalization (CLAHE)
        to the L channel in LAB color space to enhance contrast.
        """
        # Ensure parameters are valid (tile_size must be > 0)
        _clip_limit = float(clip_limit)
        _tile_size = max(1, int(tile_size))

        # 1. Convert the frame to LAB color space
        # L: Lightness, A: Green-Red, B: Blue-Yellow
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

        # 2. Extract the L channel (and separate A and B)
        l, a, b = cv2.split(lab)

        # 3. Apply CLAHE to the L channel only
        # clipLimit: Threshold for contrast limiting
        # tileGridSize: Size of grid for histogram equalization
        clahe = cv2.createCLAHE(clipLimit=_clip_limit, tileGridSize=(_tile_size, _tile_size))
        cl = clahe.apply(l)

        # 4. Merge the channels back (Processed L + Original A + Original B)
        limg = cv2.merge((cl, a, b))

        # 5. Convert back to BGR format
        result = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

        return result

    # Definition of the sliders required for the CLAHE LAB function
    clahe_lab_params = [
        {'name': 'clip_limit', 'min': 1, 'max': 10, 'default': 3},
        {'name': 'tile_size', 'min': 1, 'max': 32, 'default': 8}
    ]

    @staticmethod
    def process_object_detector_tuning(frame,
                                       # 1. Normalization
                                       target_bright=110,
                                       # 2. Background Simulation
                                       bg_blur=50,  # Radius for generating fake background
                                       # 3. HSV Filter (Color)
                                       h_min=30, s_min=100, v_min=100,
                                       h_max=45, s_max=255, v_max=255,
                                       # 4. Lab Chroma Diff
                                       chroma_th=10,
                                       # 5. Morphology
                                       open_k=3, dilate_k=5,
                                       # 6. View Mode
                                       view_mode=0):
        """
        Simulates the full object detection pipeline on a single frame.
        Since we cannot pass a history of frames here, we use a 'Blurred' version
        of the current frame as a 'Simulated Background' to tune the Chroma Threshold.
        """

        # --- STEP 1: BRIGHTNESS NORMALIZATION ---
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        current_mean = np.mean(gray)
        if current_mean > 0:
            gain = target_bright / current_mean
            norm_frame = cv2.convertScaleAbs(frame, alpha=gain, beta=0)
        else:
            norm_frame = frame.copy()

        # --- STEP 2: SIMULATE BACKGROUND ---
        # In the real script, this is the 'Median' of 30 frames.
        # Here, we blur the frame heavily to remove details (pieces) but keep the board color.
        k_bg = max(1, int(bg_blur) * 2 + 1)  # Ensure odd
        simulated_bg = cv2.medianBlur(norm_frame, k_bg)

        # --- STEP 3: HSV FILTERING ---
        hsv = cv2.cvtColor(norm_frame, cv2.COLOR_BGR2HSV)
        lower = np.array([h_min, s_min, v_min])
        upper = np.array([h_max, s_max, v_max])
        hsv_mask = cv2.inRange(hsv, lower, upper)

        # --- STEP 4: LAB CHROMA DIFFERENCE ---
        frame_lab = cv2.cvtColor(norm_frame, cv2.COLOR_BGR2LAB)
        bg_lab = cv2.cvtColor(simulated_bg, cv2.COLOR_BGR2LAB)

        _, fa, fb = cv2.split(frame_lab)
        _, ba, bb = cv2.split(bg_lab)

        diff_a = cv2.absdiff(fa, ba)
        diff_b = cv2.absdiff(fb, bb)

        # 'Max' mode combine
        chroma_diff = np.maximum(diff_a, diff_b)
        _, chroma_mask = cv2.threshold(chroma_diff, chroma_th, 255, cv2.THRESH_BINARY)

        # --- STEP 5: COMBINE ---
        # Combine Color Match AND Difference from Background
        combined_mask = cv2.bitwise_and(chroma_mask, hsv_mask)

        # --- STEP 6: MORPHOLOGY ---
        kernel_open = np.ones((open_k, open_k), np.uint8)
        kernel_dilate = np.ones((dilate_k, dilate_k), np.uint8)

        # Remove noise
        opened = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel_open, iterations=1)
        # Make objects solid
        final_mask = cv2.dilate(opened, kernel_dilate, iterations=2)

        # --- STEP 7: VISUALIZATION MODES ---

        if view_mode == 0:  # Final Result (Overlay)
            # Create a Green overlay
            colored_mask = cv2.cvtColor(final_mask, cv2.COLOR_GRAY2BGR)
            colored_mask[final_mask > 0] = [0, 255, 0]  # Green
            # Blend
            result = cv2.addWeighted(norm_frame, 0.7, colored_mask, 0.3, 0)
            return result

        elif view_mode == 1:  # Final Mask (Black/White)
            return cv2.cvtColor(final_mask, cv2.COLOR_GRAY2BGR)

        elif view_mode == 2:  # HSV Mask Only
            return cv2.cvtColor(hsv_mask, cv2.COLOR_GRAY2BGR)

        elif view_mode == 3:  # Chroma Mask Only (Difference)
            return cv2.cvtColor(chroma_mask, cv2.COLOR_GRAY2BGR)

        elif view_mode == 4:  # Simulated Background
            return simulated_bg

        elif view_mode == 5:  # Normalized Input
            return norm_frame

        return norm_frame

    process_object_detector_tuning_params = [
        # Normalization
        {'name': 'target_bright', 'min': 50, 'max': 200, 'default': 110},

        # Background Simulation
        {'name': 'bg_blur', 'min': 1, 'max': 100, 'default': 21},

        # HSV Filter
        {'name': 'h_min', 'min': 0, 'max': 179, 'default': 30},
        {'name': 's_min', 'min': 0, 'max': 255, 'default': 100},
        {'name': 'v_min', 'min': 0, 'max': 255, 'default': 100},
        {'name': 'h_max', 'min': 0, 'max': 179, 'default': 45},
        {'name': 's_max', 'min': 0, 'max': 255, 'default': 255},
        {'name': 'v_max', 'min': 0, 'max': 255, 'default': 255},

        # Chroma Diff
        {'name': 'chroma_th', 'min': 0, 'max': 50, 'default': 10},

        # Morphology
        {'name': 'open_k', 'min': 1, 'max': 10, 'default': 3},
        {'name': 'dilate_k', 'min': 1, 'max': 10, 'default': 5},

        # Debug View
        # 0=Overlay, 1=FinalMask, 2=HSV, 3=Chroma, 4=SimBg, 5=NormInput
        {'name': 'view_mode', 'min': 0, 'max': 5, 'default': 0},
    ]

    @staticmethod
    def process_grayscale_threshold(frame, thresh=127, max_val=255, type_idx=0):
        """
        Converts the image to grayscale and applies a fixed threshold.
        Returns a BGR image of the threshold result.

        type_idx mapping:
        0 = THRESH_BINARY
        1 = THRESH_BINARY_INV
        2 = THRESH_TRUNC
        3 = THRESH_TOZERO
        4 = THRESH_TOZERO_INV
        """
        # 1. Convert to Grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 2. Map slider index to OpenCV constants
        threshold_types = [
            cv2.THRESH_BINARY,  # 0
            cv2.THRESH_BINARY_INV,  # 1
            cv2.THRESH_TRUNC,  # 2
            cv2.THRESH_TOZERO,  # 3
            cv2.THRESH_TOZERO_INV  # 4
        ]

        # Ensure type_idx is an integer and within bounds
        idx = int(type_idx)
        current_type = threshold_types[idx] if 0 <= idx < len(threshold_types) else cv2.THRESH_BINARY

        # 3. Apply Threshold
        _, thresh_img = cv2.threshold(gray, thresh, max_val, current_type)

        # 4. Convert back to BGR for display consistency
        result = cv2.cvtColor(thresh_img, cv2.COLOR_GRAY2BGR)

        return result

    # Definition of the sliders required for the Grayscale Threshold function
    process_grayscale_threshold_params = [
        {'name': 'thresh', 'min': 0, 'max': 255, 'default': 127},
        {'name': 'max_val', 'min': 0, 'max': 255, 'default': 255},
        # 0:Bin, 1:BinInv, 2:Trunc, 3:ToZero, 4:ToZeroInv
        {'name': 'type_idx', 'min': 0, 'max': 4, 'default': 0}
    ]