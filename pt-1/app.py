from flask import Flask, render_template, Response, jsonify
import cv2
import mediapipe as mp
import torch
import torch.nn as nn
import numpy as np
import time

app = Flask(__name__)

class ASLClassifier(nn.Module):
    def __init__(self):
        super(ASLClassifier, self).__init__()
        self.input_layer = nn.Linear(63, 256)
        self.hidden1 = nn.Linear(256, 128)
        self.hidden2 = nn.Linear(128, 64)
        self.output_layer = nn.Linear(64, 10)
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.input_layer(x))
        x = self.dropout(x)
        x = self.relu(self.hidden1(x))
        x = self.dropout(x)
        x = self.relu(self.hidden2(x))
        x = self.dropout(x)
        x = self.output_layer(x)
        return x

model = ASLClassifier()
checkpoint = torch.load('models/asl_final_model.pth', map_location=torch.device('cpu'), weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

labels = ['A', 'E', 'I', 'L', 'O', 'R', 'S', 'T', 'U', 'Y']
current_prediction = {"letter": "None", "confidence": 0.0}
total_predictions = 0
letter_counts = {letter: 0 for letter in labels}

def extract_landmarks(hand_landmarks):
    landmarks = []
    for landmark in hand_landmarks.landmark:
        landmarks.extend([landmark.x, landmark.y, landmark.z])
    return np.array(landmarks, dtype=np.float32)

def generate_frames():
    global current_prediction, total_predictions, letter_counts
    
    camera = cv2.VideoCapture(0)
    
    while True:
        success, frame = camera.read()
        if not success:
            break
        
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, 
                    hand_landmarks, 
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2)
                )
                
                landmarks = extract_landmarks(hand_landmarks)
                landmarks_tensor = torch.FloatTensor(landmarks).unsqueeze(0)
                
                with torch.no_grad():
                    output = model(landmarks_tensor)
                    probabilities = torch.softmax(output, dim=1)
                    confidence, predicted = torch.max(probabilities, 1)
                    
                    predicted_letter = labels[predicted.item()]
                    confidence_score = confidence.item() * 100
                    
                    current_prediction = {
                        "letter": predicted_letter,
                        "confidence": round(confidence_score, 2)
                    }
                    
                    total_predictions += 1
                    letter_counts[predicted_letter] += 1
        else:
            current_prediction = {"letter": "No Hand", "confidence": 0.0}
        
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    
    camera.release()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/metrics')
def metrics():
    most_common = max(letter_counts, key=letter_counts.get) if total_predictions > 0 else "None"
    return jsonify({
        'current': current_prediction,
        'total_predictions': total_predictions,
        'letter_counts': letter_counts,
        'most_common': most_common
    })

if __name__ == '__main__':
    app.run(debug=True, threaded=True)