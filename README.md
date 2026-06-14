# Student Performance Predictor 🎓

A complete Machine Learning Web Application built with **Python**, **Scikit-learn**, and **Streamlit** to predict student final exam scores and performance categories based on study habits and class attendance.

---

## 📌 Project Overview
The objective of this application is to predict whether a student will achieve the target performance threshold of **75 marks** or above based on their study habits and historical scores.

### Key Features
*   **Synthetic Dataset Generation**: Generates 1,200 unique student records with statistical variances replicating real-world behaviors.
*   **Predictive Model**: Random Forest Regressor trained on academic features ($R^2 \approx 88.5\%$, low MAE & RMSE).
*   **Interactive Explorer**: Filter and analyze student records dynamically.
*   **Interactive Visualizations**: High-fidelity charts including score histograms, attendance distribution, heatmaps, and scatter plots.
*   **Performance Evaluations**: Feature importances and error metrics (MAE, RMSE, $R^2$).
*   **Prediction Portal**: User inputs for Study Hours, Attendance, Assignments, and Previous Scores, with real-time predictions, thresholds, and downloadable prediction histories.

---

## 📂 Project Directory Structure

```text
Student_Performance_Predictor/
│
├── .streamlit/
│   └── config.toml          # Custom dark slate UI styling config
├── app.py                   # Main Streamlit dashboard application
├── train_model.py           # Dataset generator & model training script
├── dataset.csv              # Generated synthetic dataset (1,200 records)
├── model.pkl                # Trained Random Forest Regressor model (Joblib)
├── requirements.txt         # Required Python packages
└── README.md                # Documentation and setup instructions
```

---

## ⚙️ Installation & Setup

Follow these steps to set up and run the application locally:

### 1. Prerequisites
Ensure you have Python 3.11+ installed. The environment configured for this setup uses Miniconda.

### 2. Clone or Copy Workspace
Navigate to the project root directory:
```bash
cd c:/Users/Student/Desktop/Test/Student_Performance_Predictor
```

### 3. Install Dependencies
Install the required packages using pip:
```bash
pip install -r requirements.txt
```

### 4. Train the Model (Optional)
The pre-trained model and dataset are already generated, but you can retrain the model or regenerate the synthetic data using:
```bash
python train_model.py
```

### 5. Launch the Web Application
Start the Streamlit dashboard:
```bash
streamlit run app.py
```

---

## 🖥️ Screen & Page Walkthrough

### 1. 📊 Dashboard Overview
*   **Header Card**: Welcomes users and introduces features.
*   **KPI Blocks**: Side-by-side metric cards displaying:
    *   *Total Student Records* (1,200)
    *   *Average Weekly Study Hours* (~10.5 hrs)
    *   *Average Attendance* (~80.1%)
    *   *Passing Rate* (~63.2% scoring above 75 marks)
*   **Grade Breakdown**: Percentage of students in each category (Excellent, Good, Average, Needs Improvement).

### 2. 🔍 Data Explorer
*   **Interactive Sliders**: Filter students by Study Hours range and Attendance Percentage.
*   **Dynamic Data Frame**: Displays the filtered sub-dataset in an interactive table.
*   **Statistical Table**: Outputs transpose descriptive statistics (Mean, Standard Deviation, Percentiles) for filtered rows.

### 3. 📈 Data Visualizations
*   **Final Score Histogram**: Shows exam marks distribution, highlighting the 75-mark target threshold.
*   **Attendance Distribution**: Shows attendance densities.
*   **Correlation Heatmap**: Highlights relationships between attributes (strongest correlation found between Study Hours/Previous Exam and Final Score).
*   **Study Hours vs Final Score Scatter Plot**: Linear upwards mapping, colored by student attendance percentage.

### 4. ⚙️ Model Performance
*   **Evaluation Metrics Card**: MAE, RMSE, and $R^2$ scores printed on a clean layout.
*   **Feature Importance Chart**: Relative weights of predictor variables (Study Hours and Previous Exam Score hold the highest weights).
*   **Actual vs Predicted Scatter Plot**: Shows predictions plotted against true values along a $45^\circ$ reference line.

### 5. 🔮 Prediction Portal
*   **Input Sliders Form**: Sliders for Study Hours, Attendance %, Assignments Completed, and Previous Exam Score.
*   **Result Cards**: Returns predicted final score out of 100, a YES/NO indicator for passing the 75-mark threshold, and a colored performance category alert:
    *   🟢 **Excellent** (Score > 85)
    *   🔵 **Good** (Score 75 - 85)
    *   🟡 **Average** (Score 60 - 75)
    *   🔴 **Needs Improvement** (Score < 60)
*   **Prediction History Grid**: Logs all predictions conducted during the session.
*   **CSV Downloader**: Export prediction history records directly to a local CSV file.
