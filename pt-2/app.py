from flask import Flask, render_template, Response, jsonify
import cv2
from ultralytics import YOLO
import time

app = Flask(__name__)

model = YOLO("models/best.pt")
model.fuse()

current_detections = []
total_detections = 0
fps = 0

def generate_frames():
    global current_detections, total_detections, fps
    
    camera = cv2.VideoCapture(0)
    prev_time = time.time()
    frame_count = 0
    
    while True:
        success, frame = camera.read()
        if not success:
            break
        
        frame = cv2.flip(frame, 1)
        
        results = model(
            frame, 
            conf=0.25,
            iou=0.45,
            max_det=10,
            verbose=False
        )
        
        boxes = results[0].boxes
        current_detections = []
        
        if len(boxes) > 0:
            for box in boxes:
                cls_id = int(box.cls[0])
                confidence = float(box.conf[0])
                letter = chr(65 + cls_id)
                current_detections.append({
                    "letter": letter,
                    "confidence": round(confidence * 100, 2)
                })
            total_detections += len(boxes)
        
        annotated_frame = results[0].plot()
        
        frame_count += 1
        if frame_count % 30 == 0:
            curr_time = time.time()
            fps = round(30 / (curr_time - prev_time), 1)
            prev_time = curr_time
        
        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    camera.release()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), 
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/metrics')
def metrics():
    return jsonify({
        'detections': current_detections,
        'total': total_detections,
        'fps': fps
    })

if __name__ == '__main__':
    app.run(debug=True, threaded=True, host='0.0.0.0', port=5000)