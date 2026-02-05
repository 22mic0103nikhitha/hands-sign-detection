import pickle
import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data_dict = pickle.load(open('./data.pickle', 'rb'))

# Convert data to NumPy array (dtype=object to handle variable-length sequences)
data = np.array(data_dict['data'], dtype=object)
labels = np.asarray(data_dict['labels'])

# Print class distribution for debugging
class_counts = Counter(labels)
print("Class distribution:", class_counts)

# Find the maximum feature length
max_length = max(len(sample) for sample in data)
print("Max feature length:", max_length)

# Function to pad or truncate feature vectors to fixed length
def pad_or_truncate(sample, target_length):
    if len(sample) > target_length:
        return sample[:target_length]  # Truncate if too long
    else:
        return np.pad(sample, (0, target_length - len(sample)), mode='constant')  # Pad if too short

# Apply padding/truncation to all data
data_fixed = np.array([pad_or_truncate(sample, max_length) for sample in data])

# Filter out classes with fewer than 2 samples
valid_classes = [cls for cls, count in class_counts.items() if count >= 2]
filtered_indices = [i for i, l in enumerate(labels) if l in valid_classes]
filtered_data = data_fixed[filtered_indices]
filtered_labels = labels[filtered_indices]

print("Filtered class distribution:", Counter(filtered_labels))

# Perform train-test split with stratification
x_train, x_test, y_train, y_test = train_test_split(
    filtered_data, filtered_labels, test_size=0.2, shuffle=True, stratify=filtered_labels
)

# Train the model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(x_train, y_train)

# Predict and evaluate
y_predict = model.predict(x_test)
score = accuracy_score(y_predict, y_test)
print(f'{score * 100:.2f}% of samples were classified correctly!')

# Save the model and max_length to prevent shape mismatch
with open('model.p', 'wb') as f:
    pickle.dump({'model': model, 'valid_classes': valid_classes, 'max_length': max_length}, f)

print("Model saved successfully!")
