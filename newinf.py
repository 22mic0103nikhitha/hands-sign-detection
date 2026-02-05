import pickle
import cv2
import mediapipe as mp
import numpy as np
import time
import skfuzzy as fuzz
import skfuzzy.control as ctrl
import os
from collections import deque
# from google import genai

# Load API key securely
# API_KEY = os.getenv("GEMINI_API_KEY")  # Store in environment variable
# if not API_KEY:
#     raise ValueError("Gemini API key not found in environment variables.")

# Initialize Gemini API Client
# client = genai.Client(api_key=API_KEY)

# Load the trained model
model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']
max_length = model_dict['max_length']

# Initialize webcam
cap = cv2.VideoCapture(0)

# MediaPipe Hand Detection
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, min_detection_confidence=0.7)

# Label Mapping for trained letters
labels_dict = {i: chr(65 + i) for i in range(26)}

# Predicted word storage
predicted_word = []
prev_time = time.time()
delay = 2  # Delay (seconds) for letter detection

# ---- Optimized Fuzzy Logic System ----
confidence_level = ctrl.Antecedent(np.arange(0, 1.1, 0.1), 'confidence')
decision_strength = ctrl.Consequent(np.arange(0, 1.1, 0.1), 'decision')

# Define fuzzy membership functions
confidence_level['low'] = fuzz.trimf(confidence_level.universe, [0, 0, 0.4])
confidence_level['medium'] = fuzz.trimf(confidence_level.universe, [0.3, 0.6, 0.8])
confidence_level['high'] = fuzz.trimf(confidence_level.universe, [0.7, 1, 1])

decision_strength['reject'] = fuzz.trimf(decision_strength.universe, [0, 0, 0.4])
decision_strength['maybe'] = fuzz.trimf(decision_strength.universe, [0.3, 0.6, 0.8])
decision_strength['accept'] = fuzz.trimf(decision_strength.universe, [0.7, 1, 1])

# Fuzzy Rules
rule1 = ctrl.Rule(confidence_level['low'], decision_strength['reject'])
rule2 = ctrl.Rule(confidence_level['medium'], decision_strength['maybe'])  
rule3 = ctrl.Rule(confidence_level['high'], decision_strength['accept'])

decision_ctrl = ctrl.ControlSystem([rule1, rule2, rule3])
decision_eval = ctrl.ControlSystemSimulation(decision_ctrl)

# Function to pad/truncate feature vectors
def pad_or_truncate(sample, target_length):
    if len(sample) > target_length:
        return sample[:target_length]  
    else:
        return np.pad(sample, (0, target_length - len(sample)), mode='constant')

# Tracking repeated predictions
repeat_threshold = 15  # Standard threshold
low_confidence_threshold = 30  # Increased threshold for low-confidence cases
recent_predictions = deque(maxlen=repeat_threshold)
low_confidence_counter = 0  # Separate counter for low-confidence predictions

while True:
    ret, frame = cap.read()
    if not ret:
        break

    H, W, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            x_ = [lm.x for lm in hand_landmarks.landmark]
            y_ = [lm.y for lm in hand_landmarks.landmark]

            data_aux = [(lm.x - min(x_), lm.y - min(y_)) for lm in hand_landmarks.landmark]
            data_aux = np.asarray(data_aux).flatten()
            data_aux = pad_or_truncate(data_aux, max_length)

            # Predict letter
            prediction = model.predict([data_aux])
            prediction_index = int(prediction[0])
            predicted_character = labels_dict.get(prediction_index, '?')

            # Get model confidence
            confidence_score = model.predict_proba([data_aux])[0][prediction_index] if hasattr(model, 'predict_proba') else 1

            # Fuzzy logic evaluation
            decision_eval.input['confidence'] = confidence_score
            decision_eval.compute()
            confidence = decision_eval.output['decision']

            # Track repeated predictions
            recent_predictions.append(predicted_character)

            # Count occurrences of the most common letter
            most_common = max(set(recent_predictions), key=recent_predictions.count)
            repeat_count = recent_predictions.count(most_common)

            # Handle low-confidence cases separately
            if confidence_score < 0.5:
                low_confidence_counter += 1
            else:
                low_confidence_counter = 0

            # Debugging Output
            print(f"Letter: {most_common}, Repeat: {repeat_count}, Confidence: {confidence:.2f}, Model Score: {confidence_score:.2f}, Low-Conf Count: {low_confidence_counter}")

            # Letter Acceptance Logic (Optimized)
            if (confidence > 0.7 and confidence_score > 0.7 and (time.time() - prev_time >= delay)) or \
               (confidence > 0.4 and confidence_score > 0.6 and repeat_count >= repeat_threshold) or \
               (low_confidence_counter >= low_confidence_threshold):  # Separate counter for low-confidence letters
                predicted_word.append(most_common)
                prev_time = time.time()
                recent_predictions.clear()  # Reset after accepting a letter
                low_confidence_counter = 0  # Reset low-confidence counter

            word_display = ''.join(predicted_word)

            # Draw bounding box and predicted text
            x1, y1 = max(0, int(min(x_) * W) - 10), max(0, int(min(y_) * H) - 10)
            x2, y2 = min(W, int(max(x_) * W) + 10), min(H, int(max(y_) * H) + 10)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
            cv2.putText(frame, word_display, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3)

    cv2.imshow('ASL Gesture Recognition', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Save final predicted word to file
word = ''.join(predicted_word)
with open("predicted_word.txt", "w") as f:
    f.write(word)

# # Generate a meaningful word from the detected letters
# response = client.models.generate_content(
#     model="gemini-2.0-flash",
#     contents=f"Given the letters '{word}', suggest the most likely English word."
# )

# print("Generated Word:", response.text.strip())

# Cleanup
cap.release()
cv2.destroyAllWindows()
