import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

# --- 1. Load Data ---
# IMPORTANT: Ensure your CSV file is in the same directory as this script.
DATA_FILE = 'hair_issues_dataset.csv'
try:
    df = pd.read_csv(DATA_FILE)
    print(f"Successfully loaded {DATA_FILE} with {len(df)} rows.")
except FileNotFoundError:
    print(f"Error: {DATA_FILE} not found. Please ensure the file is in the script directory.")
    exit()

# --- 2. Define Features and Target ---
# Features (X): All columns except the target
X = df.drop('Detected_Issue', axis=1)
# Target (y): The issue the model must predict
y = df['Detected_Issue']

# Identify column types
numerical_features = ['Scalp_Moisture', 'Hair_Shine', 'Dandruff_Level']
categorical_features = ['Hair_Type', 'Hair_Thickness']


# --- 3. Preprocessing Pipeline ---

# A. Numeric Transformer: Scales numeric features for KNN distance calculation
numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

# B. Categorical Transformer: Converts text features to numbers
categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# C. Column Transformer: Applies different transformations to different columns
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ],
    remainder='passthrough' # Keep any other columns if they exist
)


# --- 4. Train the Model ---

# A. Encode the Target Variable (y)
# LabelEncoder is used here because KNN requires the target labels to be integers.
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# B. Create the full pipeline: Preprocessing + KNN Classifier
knn_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', KNeighborsClassifier(n_neighbors=5)) # Using K=5 as a standard start
])

# C. Split data for training and testing (optional, but good practice)
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# D. Train the pipeline (which runs preprocessing first, then KNN)
print("\nTraining KNN Model...")
knn_model.fit(X_train, y_train)
print("Training complete.")


# --- 5. Evaluation (Optional) ---
y_pred = knn_model.predict(X_test)
print("\nModel Evaluation:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))


# --- 6. Save Model and Encoder for Flask Backend ---

# The entire pipeline is saved, which includes the scalers and encoders,
# ensuring consistency between training and deployment.
MODEL_FILENAME = 'knn_pipeline.pkl'
ENCODER_FILENAME = 'label_encoder.pkl'

with open(MODEL_FILENAME, 'wb') as file:
    pickle.dump(knn_model, file)

with open(ENCODER_FILENAME, 'wb') as file:
    pickle.dump(label_encoder, file)

print("\n--- SUCCESSFULLY SAVED ---")
print(f"Model Pipeline saved as: {MODEL_FILENAME}")
print(f"Label Encoder saved as: {ENCODER_FILENAME}")

print("\nReady to integrate with Flask backend!")
