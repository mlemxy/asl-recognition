# venv\Scripts\activate
# python demo.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
import mediapipe as mp
from sklearn.preprocessing import LabelEncoder
import os

# load my trained model
class ASLGestureNet(nn.Module):
    def __init__(self, input_size=63, hidden_layers=[256, 128, 64], num_classes=10, dropout_rate=0.3):
        super(ASLGestureNet, self).__init__()
        
        self.input_layer = nn.Linear(input_size, hidden_layers[0])
        self.hidden1 = nn.Linear(hidden_layers[0], hidden_layers[1])
        self.dropout1 = nn.Dropout(dropout_rate)
        self.hidden2 = nn.Linear(hidden_layers[1], hidden_layers[2])
        self.dropout2 = nn.Dropout(dropout_rate)
        self.output_layer = nn.Linear(hidden_layers[2], num_classes)
        
    def forward(self, x):
        x = F.relu(self.input_layer(x))
        x = F.relu(self.hidden1(x))
        x = self.dropout1(x)
        x = F.relu(self.hidden2(x))
        x = self.dropout2(x)
        x = self.output_layer(x)
        return x

def load_my_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model_file = "models/asl_final_model.pth"
    if not os.path.exists(model_file):
        print("Model not found! Train it first!")
        return None, None, None
    
    try:
        checkpoint = torch.load(model_file, map_location=device, weights_only=False)
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None, None
    
    model = ASLGestureNet(
        input_size=checkpoint['model_config']['input_size'],
        hidden_layers=checkpoint['model_config']['hidden_layers'],
        num_classes=checkpoint['model_config']['num_classes'],
        dropout_rate=checkpoint['model_config']['dropout_rate']
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    labels = LabelEncoder()
    labels.classes_ = checkpoint['label_encoder_classes']
    
    print("Model loaded.")
    
    return model, labels, device

def webcam_demo():
    model, labels, device = load_my_model()
    
    if model is None:
        return
    
    print("Press 'q' to quit.")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera not working.")
        return
    
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(min_detection_confidence=0.7, max_num_hands=1)
    mp_draw = mp.solutions.drawing_utils
    
    count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        
        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            
            points = []
            for point in hand.landmark:
                points.extend([point.x, point.y, point.z])
            
            if len(points) == 63:
                with torch.no_grad():
                    tensor = torch.tensor([points], dtype=torch.float32).to(device)
                    output = model(tensor)
                    _, pred = torch.max(output, 1)
                    conf = torch.softmax(output, 1).max().item()
                
                letter = labels.classes_[pred.item()]
                count += 1
                
                cv2.putText(frame, f"Letter: {letter}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                cv2.putText(frame, f"Confidence: {conf:.2f}", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        cv2.imshow('ASL Demo', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    webcam_demo()