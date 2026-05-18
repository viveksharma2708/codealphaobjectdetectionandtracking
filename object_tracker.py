import cv2
from ultralytics import YOLO

def main():
    
    model = YOLO("yolov8s.pt")

   
    video_source = 0 
    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print(f"Error: Could not open video source {video_source}.")
        return

    print("Starting object detection and tracking. Press 'q' to quit.")

    while True:
        
        success, frame = cap.read()
        if not success:
            print("Video stream ended or cannot be read.")
            break

       
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=0.45)

        
        annotated_frame = results[0].plot()

       
        cv2.imshow("YOLOv8 Object Tracking", annotated_frame)

        
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

   
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
