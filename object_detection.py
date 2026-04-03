from ultralytics import YOLO
import cv2

# Load YOLOv8 model (downloads automatically first time)
print("Loading YOLO model...")
model = YOLO('yolov8n.pt')

# Run detection on image
print("Detecting objects...")
results = model('road.jpg')

# Show results
for result in results:
    # Save result image with boxes drawn
    result.save(filename='result.jpg')
    
    # Print what was detected
    print("\nObjects detected:")
    for box in result.boxes:
        class_id = int(box.cls)
        confidence = float(box.conf)
        class_name = model.names[class_id]
        print(f"- {class_name}: {confidence:.0%} confidence")

print("\nDone! Check result.jpg for the output image!")