import cv2
import numpy as np
 
 
def apply_filter(image, ftype):
    """Apply a filter to the image based on the filter type."""
    img = image.copy()
 
    if ftype == "original":
        pass  # No changes
 
    elif ftype == "red_tint":
        # Zero out green and blue channels, keep only red
        img[:, :, 0] = 0  # Blue  = 0
        img[:, :, 1] = 0  # Green = 0
        # Red channel (index 2) remains unchanged
 
    elif ftype == "green_tint":
        # Zero out red and blue channels, keep only green
        img[:, :, 0] = 0  # Blue = 0
        img[:, :, 2] = 0  # Red  = 0
        # Green channel (index 1) remains unchanged
 
    elif ftype == "blue_tint":
        # Zero out red and green channels, keep only blue
        img[:, :, 1] = 0  # Green = 0
        img[:, :, 2] = 0  # Red   = 0
        # Blue channel (index 0) remains unchanged
 
    elif ftype == "sobel":
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Compute Sobel gradients in X and Y directions
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        # Combine gradients using magnitude
        magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        magnitude = np.clip(magnitude, 0, 255).astype(np.uint8)
        img = cv2.cvtColor(magnitude, cv2.COLOR_GRAY2BGR)
 
    elif ftype == "canny":
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        # Apply Canny edge detection with low=100, high=200 thresholds
        edges = cv2.Canny(blurred, 100, 200)
        img = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
 
    elif ftype == "cartoon":
        # Step 1: Convert to grayscale and apply median blur
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.medianBlur(gray, 5)
        # Step 2: Detect edges using adaptive threshold
        edges = cv2.adaptiveThreshold(
            gray_blur, 255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            blockSize=9, C=9
        )
        # Step 3: Smooth colors with bilateral filter (preserves edges)
        color = cv2.bilateralFilter(image, d=9, sigmaColor=300, sigmaSpace=300)
        # Step 4: Combine smoothed color with edge mask
        img = cv2.bitwise_and(color, color, mask=edges)
 
    return img
 
 
def display_overlay(frame, ftype, fps):
    """Draw filter name and FPS on the frame."""
    h, w = frame.shape[:2]
 
    # Semi-transparent banner at top
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 40), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
 
    # Filter name
    label = f"Filter: {ftype.upper().replace('_', ' ')}"
    cv2.putText(frame, label, (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 200), 2)
 
    # FPS counter
    fps_text = f"FPS: {fps:.1f}"
    cv2.putText(frame, fps_text, (w - 120, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 200), 2)
 
    # Controls hint at bottom
    hint = "R=Red  G=Green  B=Blue  S=Sobel  C=Canny  T=Cartoon  O=Original  Q=Quit"
    cv2.rectangle(frame, (0, h - 30), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, hint, (6, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)
 
    return frame
 
 
def main():
    cap = cv2.VideoCapture(0)
 
    if not cap.isOpened():
        print("Error: Cannot open camera.")
        return
 
    # Set resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
 
    ftype = "original"
    prev_time = cv2.getTickCount()
    fps = 0.0
 
    print("=" * 55)
    print("   Real-Time Color Filters & Edge Detection Lab")
    print("=" * 55)
    print("  R  →  Red Tint")
    print("  G  →  Green Tint")
    print("  B  →  Blue Tint")
    print("  S  →  Sobel Edge Detection")
    print("  C  →  Canny Edge Detection")
    print("  T  →  Cartoon Effect")
    print("  O  →  Original (no filter)")
    print("  Q  →  Quit")
    print("=" * 55)
 
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Can't receive frame. Exiting.")
            break
 
        # Calculate FPS
        curr_time = cv2.getTickCount()
        elapsed = (curr_time - prev_time) / cv2.getTickFrequency()
        fps = 1.0 / elapsed if elapsed > 0 else 0.0
        prev_time = curr_time
 
        # Apply selected filter
        output = apply_filter(frame, ftype)
 
        # Draw overlay (label + fps + controls)
        output = display_overlay(output, ftype, fps)
 
        cv2.imshow("Image Filter Lab", output)
 
        # Keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('r'):
            ftype = "red_tint"
            print("Filter: Red Tint")
        elif key == ord('g'):
            ftype = "green_tint"
            print("Filter: Green Tint")
        elif key == ord('b'):
            ftype = "blue_tint"
            print("Filter: Blue Tint")
        elif key == ord('s'):
            ftype = "sobel"
            print("Filter: Sobel Edge Detection")
        elif key == ord('c'):
            ftype = "canny"
            print("Filter: Canny Edge Detection")
        elif key == ord('t'):
            ftype = "cartoon"
            print("Filter: Cartoon Effect")
        elif key == ord('o'):
            ftype = "original"
            print("Filter: Original")
        elif key == ord('q'):
            print("Quitting...")
            break
 
    cap.release()
    cv2.destroyAllWindows()
 
 
if __name__ == "__main__":
    main()
 