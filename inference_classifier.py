import pickle
import cv2
import mediapipe as mp
import numpy as np
import time
import google.generativeai as genai


# Load the trained model and expected feature length
model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']
max_length = model_dict['max_length']  # Ensuring correct input shape

# Initialize Google Gemini API

genai.configure(api_key="AIzaSyDwi3wBeDiowAEu2Sje76M2kF4ATpcW4lw")


# Initialize webcam
cap = cv2.VideoCapture(0)

# MediaPipe Hand Detection
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

# Label Mapping (0 → A, 1 → B, ..., 25 → Z)
labels_dict = {i: chr(65 + i) for i in range(26)}

# Predicted word storage
predicted_word = []
prev_time = time.time()
delay = 2  # Time delay (seconds) for stable letter detection

# Function to pad or truncate feature vectors
def pad_or_truncate(sample, target_length):
    if len(sample) > target_length:
        return sample[:target_length]  # Truncate if too long
    else:
        return np.pad(sample, (0, target_length - len(sample)), mode='constant')  # Pad if too short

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

            # Extract hand landmark coordinates
            x_ = [lm.x for lm in hand_landmarks.landmark]
            y_ = [lm.y for lm in hand_landmarks.landmark]

            # Normalize landmark positions
            data_aux = [(lm.x - min(x_), lm.y - min(y_)) for lm in hand_landmarks.landmark]
            data_aux = np.asarray(data_aux).flatten()

            # Ensure input vector is the same length as during training
            data_aux = pad_or_truncate(data_aux, max_length)

            # Predict letter using trained model
            prediction = model.predict([data_aux])
            predicted_character = labels_dict[int(prediction[0])]

            # Add letter to the word after a delay
            if time.time() - prev_time >= delay:
                predicted_word.append(predicted_character)
                prev_time = time.time()

            # Convert predicted list to a word
            word_display = ''.join(predicted_word)

            # Draw bounding box and text
            x1, y1 = int(min(x_) * W) - 10, int(min(y_) * H) - 10
            x2, y2 = int(max(x_) * W) + 10, int(max(y_) * H) + 10
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
            cv2.putText(frame, word_display, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3)

    cv2.imshow('ASL Gesture Recognition', frame)

    # Stop when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Save final predicted word to file
word = word_display
with open("predicted_word.txt", "w") as f:
    f.write(word_display)

# Use Gemini API to suggest a possible word
# response = client.models.generate_content(
#     model="gemini-2.0-flash",
#     contents=f"Given the letters '{word}', suggest the most likely English word."
# )
# response = genai.GenerativeModel("gemini-2.0-flash").generate_content(
#     f"Given the letters '{word}', suggest the most likely English word."
# )

# Print the generated word
# print("Generated Word:", response.text.strip())
print(word)
# Cleanup
cap.release()
cv2.destroyAllWindows()
