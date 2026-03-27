# ==========================================
# STUDENT MARKS PREDICTION USING ML
# ==========================================

# Import required libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# ------------------------------------------
# Step 1: Create Dataset
# ------------------------------------------

data = {
    "Hours": [2, 3, 4, 5, 6, 7, 8, 1, 9, 10],
    "Attendance": [60, 65, 70, 75, 80, 85, 90, 50, 95, 98],
    "Internal": [50, 55, 60, 65, 70, 75, 80, 45, 85, 90],
    "Final": [55, 60, 65, 70, 75, 80, 85, 48, 90, 95]
}

df = pd.DataFrame(data)

# ------------------------------------------
# Step 2: Separate Input (X) and Output (y)
# ------------------------------------------

X = df[["Hours", "Attendance", "Internal"]]
y = df["Final"]

# ------------------------------------------
# Step 3: Split Data into Training & Testing
# ------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------------
# Step 4: Create and Train Model
# ------------------------------------------

model = LinearRegression()
model.fit(X_train, y_train)

# ------------------------------------------
# Step 5: Evaluate Model
# ------------------------------------------

y_pred = model.predict(X_test)

print("\nModel Performance:")
print("Mean Absolute Error:", round(mean_absolute_error(y_test, y_pred), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 2))

# ------------------------------------------
# Step 6: Take User Input for Prediction
# ------------------------------------------

print("\nEnter Student Details")

hours = float(input("Study Hours: "))
attendance = float(input("Attendance Percentage: "))
internal = float(input("Internal Marks: "))

new_student = np.array([[hours, attendance, internal]])

predicted_marks = model.predict(new_student)

print("\nPredicted Final Marks:", round(predicted_marks[0], 2))