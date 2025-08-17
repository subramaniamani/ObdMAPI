from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel
import cv2
import numpy as np
from typing import List
import os
from pathlib import Path

app = FastAPI()

class DetectionResult(BaseModel):
    boxes: List[List[float]]
    labels: List[str]
    scores: List[float]

# Flexible paths that work both in Docker and locally
def get_model_path(filename):
    """Get model file path, checking multiple possible locations"""
    # Docker container path
    docker_path = Path(f"/app/model/{filename}")
    if docker_path.exists():
        return str(docker_path)
    
    # Local relative path
    local_path = Path(__file__).parent.parent / "model" / filename
    if local_path.exists():
        return str(local_path)
    
    # Current directory model folder
    current_model_path = Path("model") / filename
    if current_model_path.exists():
        return str(current_model_path)
    
    # Environment variable override
    model_dir = os.getenv("MODEL_DIR", "./model")
    env_path = Path(model_dir) / filename
    if env_path.exists():
        return str(env_path)
    
    raise FileNotFoundError(f"Could not find {filename} in any expected location")

def get_output_path(filename):
    """Get output file path"""
    # Docker container path
    docker_path = Path(f"/app/outputs/{filename}")
    if docker_path.parent.exists():
        return str(docker_path)
    
    # Local outputs directory (relative to project root)
    local_outputs = Path(__file__).parent.parent / "outputs"
    local_outputs.mkdir(exist_ok=True)
    return str(local_outputs / filename)

# Paths to YOLOv3 files
try:
    weights_path = get_model_path("yolov3.weights")
    cfg_path = get_model_path("yolov3.cfg")
    names_path = get_model_path("coco.names")
    
    print(f"Using model files:")
    print(f"  Weights: {weights_path}")
    print(f"  Config: {cfg_path}")
    print(f"  Names: {names_path}")
    
except FileNotFoundError as e:
    print(f"Error: {e}")
    print("Please ensure your model files are in one of these locations:")
    print("  - ./model/ (relative to project root)")
    print("  - /app/model/ (Docker container)")
    print("  - Set MODEL_DIR environment variable")
    raise

# Load class names
with open(names_path, "r") as f:
    class_names = [line.strip() for line in f.readlines()]

print(f"Loaded {len(class_names)} class names")

# Load YOLOv3 model with OpenCV DNN
try:
    net = cv2.dnn.readNetFromDarknet(cfg_path, weights_path)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    print("YOLOv3 model loaded successfully")
except Exception as e:
    print(f"Error loading YOLOv3 model: {e}")
    raise

# Function to get output layer names
def get_output_layers(net):
    layer_names = net.getLayerNames()
    return [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

@app.get("/")
async def root():
    return {"message": "YOLOv3 Object Detection API", "status": "running"}

@app.post("/predict/", response_model=DetectionResult)
async def predict(file: UploadFile = File(...), use_nms: bool = True, confidence_threshold: float = 0.5, nms_threshold: float = 0.4):
    try:
        # Read and decode the uploaded image
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise ValueError("Could not decode image")
        
        height, width = img.shape[:2]
        print(f"Processing image: {width}x{height}")
        print(f"Using NMS: {use_nms}, Confidence: {confidence_threshold}, NMS threshold: {nms_threshold}")
        
        # Prepare blob and forward pass
        blob = cv2.dnn.blobFromImage(img, 1/255.0, (416, 416), swapRB=True, crop=False)
        net.setInput(blob)
        outputs = net.forward(get_output_layers(net))
        
        boxes = []
        labels = []
        scores = []
        
        if use_nms:
            # Process detections with NMS
            all_boxes = []
            all_confidences = []
            all_class_ids = []
            
            for output in outputs:
                for detection in output:
                    scores_all = detection[5:]
                    class_id = np.argmax(scores_all)
                    confidence = scores_all[class_id]
                    
                    if confidence > confidence_threshold:
                        center_x = int(detection[0] * width)
                        center_y = int(detection[1] * height)
                        w = int(detection[2] * width)
                        h = int(detection[3] * height)
                        
                        x1 = int(center_x - w / 2)
                        y1 = int(center_y - h / 2)
                        
                        all_boxes.append([x1, y1, w, h])  # x, y, width, height format for NMS
                        all_confidences.append(float(confidence))
                        all_class_ids.append(class_id)
            
            # Apply Non-Maximum Suppression
            detection_count = 0
            if len(all_boxes) > 0:
                indices = cv2.dnn.NMSBoxes(all_boxes, all_confidences, confidence_threshold, nms_threshold)
                
                if len(indices) > 0:
                    for i in indices.flatten():
                        x, y, w, h = all_boxes[i]
                        confidence = all_confidences[i]
                        class_id = all_class_ids[i]
                        
                        # Convert back to x1, y1, x2, y2 format
                        boxes.append([x, y, x + w, y + h])
                        labels.append(class_names[class_id])
                        scores.append(confidence)
                        detection_count += 1
                        
                        # Draw box with better colors
                        color = (0, 255, 0)  # Green for bounding box
                        text_color = (255, 255, 255)  # White text
                        
                        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
                        
                        # Create background for text
                        label_text = f"{class_names[class_id]}: {confidence:.2f}"
                        (text_width, text_height), baseline = cv2.getTextSize(
                            label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                        
                        cv2.rectangle(img, (x, y - text_height - baseline), 
                                    (x + text_width, y), color, -1)
                        cv2.putText(img, label_text, (x, y - baseline),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
        else:
            # Process detections without NMS (original behavior)
            detection_count = 0
            for output in outputs:
                for detection in output:
                    scores_all = detection[5:]
                    class_id = np.argmax(scores_all)
                    confidence = scores_all[class_id]
                    
                    if confidence > confidence_threshold:
                        center_x = int(detection[0] * width)
                        center_y = int(detection[1] * height)
                        w = int(detection[2] * width)
                        h = int(detection[3] * height)
                        
                        x1 = int(center_x - w / 2)
                        y1 = int(center_y - h / 2)
                        
                        boxes.append([x1, y1, x1 + w, y1 + h])
                        labels.append(class_names[class_id])
                        scores.append(float(confidence))
                        detection_count += 1
                        
                        # Draw box with better colors
                        color = (0, 255, 0)  # Green for bounding box
                        text_color = (255, 255, 255)  # White text
                        
                        cv2.rectangle(img, (x1, y1), (x1 + w, y1 + h), color, 2)
                        
                        # Create background for text
                        label_text = f"{class_names[class_id]}: {confidence:.2f}"
                        (text_width, text_height), baseline = cv2.getTextSize(
                            label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                        
                        cv2.rectangle(img, (x1, y1 - text_height - baseline), 
                                    (x1 + text_width, y1), color, -1)
                        cv2.putText(img, label_text, (x1, y1 - baseline),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
        
        # Save output image
        output_path = get_output_path("output.jpg")
        cv2.imwrite(output_path, img)
        
        # Save JSON results
        json_output_path = get_output_path("output.json")
        detection_results = {
            "image_info": {
                "width": width,
                "height": height,
                "filename": file.filename,
                "processed_image": output_path
            },
            "detection_params": {
                "confidence_threshold": confidence_threshold,
                "nms_threshold": nms_threshold if use_nms else None,
                "use_nms": use_nms
            },
            "results": {
                "total_detections": detection_count,
                "boxes": boxes,
                "labels": labels,
                "scores": scores
            }
        }
        
        import json
        with open(json_output_path, 'w') as json_file:
            json.dump(detection_results, json_file, indent=2)
        
        print(f"Saved output image to: {output_path}")
        print(f"Saved JSON results to: {json_output_path}")
        print(f"Found {detection_count} objects")
        
        return DetectionResult(boxes=boxes, labels=labels, scores=scores)
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        raise