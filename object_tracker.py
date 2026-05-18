import cv2
from ultralytics import YOLO

def main():
    # Load the YOLOv8 model (this will automatically download the weights if not present)
    model = YOLO("yolov8s.pt")

    # Open the video capture (0 for default webcam, or provide a video file path string)
    video_source = 0 # You can change this to a file path like 'video.mp4'
    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print(f"Error: Could not open video source {video_source}.")
        return

    print("Starting object detection and tracking. Press 'q' to quit.")

    while True:
        # Read a frame from the video source
        success, frame = cap.read()
        if not success:
            print("Video stream ended or cannot be read.")
            break

        # Run YOLOv8 tracking on the frame, persisting tracks between frames
        # We use the built-in 'bytetrack.yaml' tracker, which is an excellent modern tracker
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=0.45)

        # Visualize the results on the frame
        # results[0].plot() returns the annotated image array with bounding boxes, labels and track IDs
        annotated_frame = results[0].plot()

        # Display the annotated frame
        cv2.imshow("YOLOv8 Object Tracking", annotated_frame)

        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Release the video capture object and close the display window
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
