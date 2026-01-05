import cv2
import numpy as np
import supervision as sv
from inference import InferencePipeline

# 1. Initialize Annotators
box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

def my_sink(result, video_frame):
    frame = video_frame.image.copy()
    print(result)
    # 1. DIRECT ACCESS: Grab the Detections object directly
    # In your workflow, this is already a supervision object.
    detections = result.get("predictions")

    # 2. Check if detections exist (to avoid errors on empty frames)
    if detections is not None and len(detections) > 0:
        # Create labels for the bounding boxes
        labels = [
            f"{name} {conf:.2f}"
            for name, conf in zip(detections.data['class_name'], detections.confidence)
        ]

        # Annotate the frame
        frame = box_annotator.annotate(scene=frame, detections=detections)
        frame = label_annotator.annotate(scene=frame, detections=detections, labels=labels)
        
        # Prepare footer text for detection
        best_idx = np.argmax(detections.confidence)
        label = detections.data['class_name'][best_idx]
        conf = detections.confidence[best_idx]
        status_text = f"ALERT: {label.upper()} ({conf:.2%})"
        status_color = (0, 0, 255) # Red for Alert
    else:
        status_text = "SCANNING: NO THREATS"
        status_color = (0, 255, 0) # Green for Safe

    # 3. Create the Metadata Footer
    h, w = frame.shape[:2]
    footer_h = int(h * 0.15)
    footer = np.zeros((footer_h, w, 3), dtype=np.uint8)

    # Draw text in footer
    font_scale = w / 1000
    cv2.putText(footer, status_text, (20, int(footer_h * 0.6)), 
                cv2.FONT_HERSHEY_DUPLEX, font_scale, status_color, 2)

    # 4. Stack and Show
    final_output = cv2.vconcat([frame, footer])
    cv2.imshow("Roboflow Video Monitor", final_output)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        pipeline.stop()

# 5. Start the Pipeline
pipeline = InferencePipeline.init_with_workflow(
    api_key="", 
    workspace_name="shop-5hwoi",
    workflow_id="custom-workflow-9",
    video_reference="NV_104.mp4",
    on_prediction=my_sink
)

pipeline.start()
pipeline.join()
