import cv2
from ultralytics import YOLO
import time
import numpy as np
from collections import defaultdict, deque

# ==============================
# Load YOLOv8 model
# ==============================
model = YOLO("yolov8n.pt")

# ==============================
# Tracking & Smoothing
# ==============================
track_history = defaultdict(lambda: deque(maxlen=10))  # Lưu 10 frames
object_colors = {}
next_color_idx = 0

# Màu cho tracking (BGR)
COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255),
    (255, 255, 0), (255, 0, 255), (0, 255, 255),
    (128, 0, 128), (255, 165, 0), (0, 128, 128)
]

# ==============================
# Helper Functions
# ==============================
def smooth_box(track_history, track_id, box):
    """Làm mượt bounding box"""
    x1, y1, x2, y2 = box
    
    # Thêm vào history
    track_history[track_id].append((x1, y1, x2, y2))
    
    # Average của 5 frames gần nhất
    if len(track_history[track_id]) >= 3:
        recent = list(track_history[track_id])[-5:]
        x1 = int(np.mean([b[0] for b in recent]))
        y1 = int(np.mean([b[1] for b in recent]))
        x2 = int(np.mean([b[2] for b in recent]))
        y2 = int(np.mean([b[3] for b in recent]))
    
    return x1, y1, x2, y2

def get_object_color(track_id, label):
    """Lấy màu cố định cho mỗi object"""
    global next_color_idx
    
    if track_id not in object_colors:
        # Màu theo loại
        if label in ["person"]:
            object_colors[track_id] = (0, 0, 255)  # Đỏ
        elif label in ["car", "truck", "bus"]:
            object_colors[track_id] = (255, 0, 0)  # Xanh dương
        elif label in ["motorcycle", "bicycle"]:
            object_colors[track_id] = (0, 255, 255)  # Vàng
        else:
            object_colors[track_id] = COLORS[next_color_idx % len(COLORS)]
            next_color_idx += 1
    
    return object_colors[track_id]

def check_danger_zone(box, frame_shape):
    """Kiểm tra xem object có trong vùng nguy hiểm không"""
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = box
    
    # Vùng nguy hiểm: 1/3 dưới của khung hình
    danger_zone_y = int(h * 0.66)
    
    # Center của box
    center_y = (y1 + y2) // 2
    
    return center_y > danger_zone_y

def draw_danger_zone(frame):
    """Vẽ vùng nguy hiểm"""
    h, w = frame.shape[:2]
    danger_y = int(h * 0.66)
    
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, danger_y), (w, h), (0, 0, 255), -1)
    cv2.addWeighted(overlay, 0.1, frame, 0.9, 0, frame)
    
    cv2.line(frame, (0, danger_y), (w, danger_y), (0, 0, 255), 2)
    cv2.putText(frame, "DANGER ZONE", (w//2 - 100, danger_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

# ==============================
# Video input
# ==============================
video_path = "data/road1.mp4" 
cap = cv2.VideoCapture(video_path)
# Lấy thông tin video
fps_video = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

prev_time = time.time()

# Stats
frame_count = 0
total_objects = defaultdict(int)

# ==============================
# Main loop
# ==============================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    
    # YOLO inference với TRACKING
    results = model.track(
        frame,
        conf=0.35,      # Confidence threshold
        iou=0.5,        # IoU threshold
        persist=True,   # QUAN TRỌNG: enable tracking
        tracker="bytetrack.yaml"  # Tracker type
    )
    
    annotated_frame = frame.copy()
    
    # Vẽ danger zone
    draw_danger_zone(annotated_frame)
    
    # Counter cho frame này
    current_objects = defaultdict(int)
    danger_count = 0
    
    for result in results:
        boxes = result.boxes
        
        if boxes.id is None:
            continue
        
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            track_id = int(box.id[0]) if box.id is not None else -1
            
            label = model.names[cls_id]
            
            # Smooth bounding box
            if track_id != -1:
                x1, y1, x2, y2 = smooth_box(track_history, track_id, (x1, y1, x2, y2))
            
            # Lấy màu
            color = get_object_color(track_id, label)
            
            # Kiểm tra danger zone
            in_danger = check_danger_zone((x1, y1, x2, y2), frame.shape)
            
            if in_danger:
                danger_count += 1
                # Box dày hơn và đỏ hơn nếu trong danger zone
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            else:
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            # Label với ID
            if track_id != -1:
                text = f"ID:{track_id} {label} {conf:.2f}"
            else:
                text = f"{label} {conf:.2f}"
            
            # Background cho text
            (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated_frame, (x1, y1 - text_h - 10), (x1 + text_w, y1), color, -1)
            
            cv2.putText(
                annotated_frame,
                text,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
            
            # Vẽ trail (đường đi)
            if track_id in track_history and len(track_history[track_id]) > 1:
                points = []
                for box_hist in track_history[track_id]:
                    center_x = (box_hist[0] + box_hist[2]) // 2
                    center_y = (box_hist[1] + box_hist[3]) // 2
                    points.append((center_x, center_y))
                
                # Vẽ đường đi
                for i in range(1, len(points)):
                    cv2.line(annotated_frame, points[i-1], points[i], color, 2)
            
            # Count objects
            current_objects[label] += 1
            total_objects[label] += 1
    
    # ==============================
    # FPS & Stats
    # ==============================
    now = time.time()
    fps = 1 / (now - prev_time + 1e-6)
    prev_time = now
    
    # Panel thông tin
    info_panel_height = 200
    panel = np.zeros((info_panel_height, width, 3), dtype=np.uint8)
    panel[:] = (40, 40, 40)
    
    y_offset = 30
    
    # FPS
    cv2.putText(panel, f"FPS: {int(fps)}", (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    # Frame count
    cv2.putText(panel, f"Frame: {frame_count}", (200, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    y_offset += 40
    
    # Current objects
    cv2.putText(panel, "Current Objects:", (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    y_offset += 30
    for obj_type, count in current_objects.items():
        cv2.putText(panel, f"  {obj_type}: {count}", (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        y_offset += 25
    
    # Danger warning
    if danger_count > 0:
        cv2.putText(panel, f"WARNING: {danger_count} objects in danger zone!",
                    (20, info_panel_height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    # Title
    cv2.putText(panel, "AUTONOMOUS DRIVING - OBJECT DETECTION (YOLOv8)",
                (width//2 - 350, info_panel_height - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    # Combine panel với frame
    final_frame = np.vstack([panel, annotated_frame])
    
    # Show
    cv2.imshow("Object Detection - Enhanced", final_frame)
    
    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

# ==============================
# Summary
# ==============================
print("\n" + "="*50)
print("DETECTION SUMMARY")
print("="*50)
print(f"Total Frames: {frame_count}")
print(f"Total Objects Detected:")
for obj_type, count in total_objects.items():
    print(f"  {obj_type}: {count}")
print("="*50)

cap.release()
cv2.destroyAllWindows()
