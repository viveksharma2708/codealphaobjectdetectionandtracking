import cv2
import time
import os
from ultralytics import YOLO

def main():
    print("Loading YOLO-World model for open-vocabulary detection...")
    
    model_path = "yolov8s-worldv2.pt"
    if not os.path.exists(model_path) or os.path.getsize(model_path) < 20000000:
        print(f"Error: '{model_path}' is missing or still downloading.")
        print("Please wait a minute for the background download to finish, then try again.")
        return

    try:
        model = YOLO(model_path)
        # Define custom classes for YOLO-World (it can detect ANY text prompt)
        custom_classes = [
            "sunglasses", "person", "face", "spectacles", "watch", "shoes",
            "laptop", "cell phone", "bottle", "cup", "chair", "keyboard", 
            "mouse", "monitor", "book", "pen", "bag", "backpack", 
            "car", "motorcycle", "bicycle"
        ]
        model.set_classes(custom_classes)
        print("Successfully loaded YOLO-World model! Ready to detect sunglasses and more.")
    except Exception as e:
        print(f"Critical Error loading YOLO-World: {e}")
        return

    video_source = 0 
    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print(f"Error: Could not open video source {video_source}.")
        return

    print("Starting professional object detection and tracking. Press 'q' to quit.")

    prev_time = time.time()

    while True:
        success, frame = cap.read()
        if not success:
            print("Video stream ended or cannot be read.")
            break

        # Inference and tracking
        # conf=0.25 to ensure even tricky sunglasses are detected
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=0.25, iou=0.5)

        # Plot annotations (boxes, labels, IDs)
        annotated_frame = results[0].plot(line_width=2)

        # Calculate FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time

        # Professional UI overlay
        # Draw top banner for FPS and info
        cv2.rectangle(annotated_frame, (0, 0), (frame.shape[1], 40), (20, 20, 20), -1)
        
        fps_text = f"FPS: {int(fps)}"
        cv2.putText(annotated_frame, fps_text, (15, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 100), 2)
        
        info_text = "Pro Tracker: 'q' to quit | YOLO-World"
        cv2.putText(annotated_frame, info_text, (150, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        cv2.imshow("Professional Object Tracking", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
