import pickle
import cv2
import mediapipe as mp
import numpy as np
import time
import skfuzzy as fuzz
import skfuzzy.control as ctrl
import os
import random
from google import genai

# Initialize Gemini API Client
client = genai.Client(api_key="AIzaSyDwi3wBeDiowAEu2Sje76M2kF4ATpcW4lw")

# Load the trained model
model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']
max_length = model_dict['max_length']

# Initialize webcam
cap = cv2.VideoCapture(0)

# MediaPipe Hand Detection
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, min_detection_confidence=0.3)

# Label Mapping for trained letters
labels_dict = {i: chr(65 + i) for i in range(26)}

# Predicted word storage
predicted_word = []
prev_time = time.time()
delay = 2  # Delay (seconds) for letter detection

# ---- Genetic Algorithm for Fuzzy Optimization ----
def fitness_function(params):
    params = sorted(params)  # Ensure a ≤ b ≤ c

    confidence_level = ctrl.Antecedent(np.arange(0, 1.1, 0.1), 'confidence')
    decision_strength = ctrl.Consequent(np.arange(0, 1.1, 0.1), 'decision')

    confidence_level['low'] = fuzz.trimf(confidence_level.universe, [0, params[0], params[1]])
    confidence_level['medium'] = fuzz.trimf(confidence_level.universe, [params[0], params[1], params[2]])
    confidence_level['high'] = fuzz.trimf(confidence_level.universe, [params[1], params[2], 1])

    decision_strength['reject'] = fuzz.trimf(decision_strength.universe, [0, params[0], params[1]])
    decision_strength['accept'] = fuzz.trimf(decision_strength.universe, [params[1], params[2], 1])

    decision_ctrl = ctrl.ControlSystem([
        ctrl.Rule(confidence_level['low'], decision_strength['reject']),
        ctrl.Rule(confidence_level['medium'], decision_strength['reject']),
        ctrl.Rule(confidence_level['high'], decision_strength['accept'])
    ])
    decision_eval = ctrl.ControlSystemSimulation(decision_ctrl)

    # Simulate confidence levels
    decision_eval.input['confidence'] = 0.8
    decision_eval.compute()

    result = decision_eval.output['decision']
    
    if isinstance(result, np.ndarray):  # If it returns an array, get a single value
        return float(result[0])  
    return float(result)  # Ensure scalar return



# Genetic Algorithm Optimization
population_size = 10
generations = 5
population = [np.random.uniform(0, 1, 3) for _ in range(population_size)]

for _ in range(generations):
    fitness_scores = [fitness_function(ind) for ind in population]
    population = sorted(zip(fitness_scores, population), reverse=True)[:population_size]
    new_population = [ind[1] for ind in population]
    for i in range(population_size // 2):
        new_population.append((new_population[i] + new_population[i+1]) / 2)
    population = new_population

best_params = population[0]

# ---- Optimized Fuzzy Logic System ----
confidence_level = ctrl.Antecedent(np.arange(0, 1.1, 0.1), 'confidence')
decision_strength = ctrl.Consequent(np.arange(0, 1.1, 0.1), 'decision')

confidence_level['low'] = fuzz.trimf(confidence_level.universe, [0, best_params[0], best_params[1]])
confidence_level['medium'] = fuzz.trimf(confidence_level.universe, [best_params[0], best_params[1], best_params[2]])
confidence_level['high'] = fuzz.trimf(confidence_level.universe, [best_params[1], best_params[2], 1])

decision_strength['reject'] = fuzz.trimf(decision_strength.universe, [0, best_params[0], best_params[1]])
decision_strength['accept'] = fuzz.trimf(decision_strength.universe, [best_params[1], best_params[2], 1])

rule1 = ctrl.Rule(confidence_level['low'], decision_strength['reject'])
rule2 = ctrl.Rule(confidence_level['medium'], decision_strength['reject'])
rule3 = ctrl.Rule(confidence_level['high'], decision_strength['accept'])

decision_ctrl = ctrl.ControlSystem([rule1, rule2, rule3])
decision_eval = ctrl.ControlSystemSimulation(decision_ctrl)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            x_ = [lm.x for lm in hand_landmarks.landmark]
            y_ = [lm.y for lm in hand_landmarks.landmark]
            data_aux = np.asarray([(lm.x - min(x_), lm.y - min(y_)) for lm in hand_landmarks.landmark]).flatten()

            prediction = model.predict([data_aux])
            prediction_index = int(prediction[0])
            predicted_character = labels_dict.get(prediction_index, '?')

            confidence_score = model.predict_proba([data_aux])[0][prediction_index] if hasattr(model, 'predict_proba') else 1
            print(f"Predicted: {predicted_character}, Confidence: {confidence_score}")

            decision_eval.input['confidence'] = confidence_score
            decision_eval.compute()
            confidence = decision_eval.output['decision']

            if confidence > 0.5 and confidence_score > 0.7 and (time.time() - prev_time >= delay):
                predicted_word.append(predicted_character)
                prev_time = time.time()

            word_display = ''.join(predicted_word)
            cv2.putText(frame, word_display, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3)

    cv2.imshow('ASL Gesture Recognition', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

word = ''.join(predicted_word)
response = client.models.generate_content(model="gemini-2.0-flash", contents=[{"role": "user", "parts": [f"Given the partial letters '{word}', suggest possible English words that match."]}])
print("Generated Word:", response.text.strip())

cap.release()
cv2.destroyAllWindows()
