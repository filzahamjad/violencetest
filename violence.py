#yolo12
import cv2
import numpy as np
import os
from inference_sdk import InferenceHTTPClient

# 1. Initialize Client
CLIENT = InferenceHTTPClient(
    api_url="https://detect.roboflow.com",
    api_key=""
)

image_path = "V_107.mp4_frame0.jpg" 

if not os.path.exists(image_path):
    print(f"Error: {image_path} not found.")
else:
    # 2. Run Workflow (This returns ONLY predictions based on your error)
    result = CLIENT.run_workflow(
        workspace_name="shop-5hwoi",
        workflow_id="custom-workflow-9",
        images={"image": image_path}
    )

    output = result[0]
    # Load the local image since the workflow didn't send one back
    img = cv2.imread(image_path)
    
    if img is not None:
        label_text = "No Detections"
        
        # 3. Manually draw boxes from the 'predictions' key
        if "predictions" in output:
            preds = output["predictions"]
            # Handle nested structure if necessary
            if isinstance(preds, dict) and "predictions" in preds:
                preds = preds["predictions"]
            
            for p in preds:
                x, y, w, h = int(p['x']), int(p['y']), int(p['width']), int(p['height'])
                cls = p['class']
                conf = p['confidence']
                
                # Convert center coordinates to top-left for OpenCV
                x1, y1 = int(x - w/2), int(y - h/2)
                x2, y2 = int(x + w/2), int(y + h/2)

                # Draw the box on the image
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, f"{cls} {conf:.2f}", (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                label_text = f"DETECTED: {cls.upper()} | CONF: {conf:.2%}"

        # 4. CREATE THE FOOTER (Printed under the image)
        height, width = img.shape[:2]
        footer_h = int(height * 0.12)
        footer = np.zeros((footer_h, width, 3), dtype=np.uint8)
        
        font_scale = width / 800
        thickness = max(1, int(font_scale * 2))
        t_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_DUPLEX, font_scale, thickness)[0]
        
        cv2.putText(footer, label_text, ((width - t_size[0]) // 2, (footer_h + t_size[1]) // 2), 
                    cv2.FONT_HERSHEY_DUPLEX, font_scale, (255, 255, 255), thickness)

        # 5. Combine and Show
        final_view = cv2.vconcat([img, footer])
        cv2.imshow("Manual Drawing Mode", final_view)
        cv2.waitKey(0)
        cv2.destroyAllWindows()