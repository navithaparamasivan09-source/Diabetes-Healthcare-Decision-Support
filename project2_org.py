import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import numpy as np

# Load dataset
data = pd.read_excel("C:/Users/Admin/OneDrive/Desktop/FTA/FTA finaldataset.xlsx")

# Streamlit UI Title
st.title('Fitness Tracker Analysis: Heart Rate, Sleep, and Daily Activity Monitoring')

# Display dataset preview
st.subheader('Dataset Preview')
st.write(data.head())

# Time Series Analysis - Moving Average
st.subheader('Heart Rate Time Series Analysis')
data['Time'] = pd.to_datetime(data['Time'], format='%H:%M:%S')

# Calculate the 7-day moving average for heart rate
data['HeartRate_MA'] = data['HeartRate (bpm)'].rolling(window=7).mean()

# Plot heart rate moving average
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(data['Time'], data['HeartRate_MA'], color='red', label='7-Day Moving Average')
ax.set_xlabel('Time')
ax.set_ylabel('Heart Rate (bpm)')
ax.set_title('Heart Rate Fluctuation Over Time')
ax.legend()
ax.grid(True)
st.pyplot(fig)

# Categorizing Age Groups
st.subheader('Age Group Categorization: Healthy vs. Unhealthy')
conditions = [
    (data['Age'] <= 30) & (data['HeartRate (bpm)'] < 100) & (data['SleepDuration (hours)'] >= 7),
    (data['Age'] > 30) & (data['HeartRate (bpm)'] < 85) & (data['SleepDuration (hours)'] >= 6)
]
labels = ['Healthy', 'Unhealthy']
data['Health_Status'] = np.select(conditions, labels, default='Unhealthy')
st.write(data[['Age', 'HeartRate (bpm)', 'SleepDuration (hours)', 'Health_Status']].head(10))

# Classification Model (Decision Tree)
st.subheader('User Classification - Decision Tree')
X = data[['TotalSteps', 'HeartRate (bpm)', 'SleepDuration (hours)', 'StressLevel', 'Hydration (L)']]
y = data['Health_Status']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

st.write('**Accuracy:**', accuracy_score(y_test, y_pred))
st.write('**Precision:**', precision_score(y_test, y_pred, average='weighted'))
st.write('**Recall:**', recall_score(y_test, y_pred, average='weighted'))
st.write('**F1 Score:**', f1_score(y_test, y_pred, average='weighted'))

# Confusion Matrix
st.subheader('Confusion Matrix')
cm = confusion_matrix(y_test, y_pred)
fig_cm, ax_cm = plt.subplots()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm)
st.pyplot(fig_cm)

# Health Recommendations
st.subheader('Health Alerts & Recommendations')
for index, row in data.iterrows():
    if row['Health_Status'] == 'Unhealthy':
        st.write(f"🚨 **User {row['ID']}**: Consider improving sleep, managing stress, and staying hydrated.")
    else:
        st.write(f"✅ **User {row['ID']}**: Keep up the good work maintaining your fitness routine!")

# Add sidebar options
st.sidebar.title('Navigation')
page = st.sidebar.radio('Select a section:', ['Dataset', 'Time Series Analysis', 'Classification', 'Recommendations'])

if page == 'Dataset':
    st.write(data.head())

elif page == 'Time Series Analysis':
    st.pyplot(fig)

elif page == 'Classification':
    st.write('**Accuracy:**', accuracy_score(y_test, y_pred))
    st.write('**Precision:**', precision_score(y_test, y_pred, average='weighted'))
    st.write('**Recall:**', recall_score(y_test, y_pred, average='weighted'))
    st.write('**F1 Score:**', f1_score(y_test, y_pred, average='weighted'))
    st.pyplot(fig_cm)

elif page == 'Recommendations':
    for index, row in data.iterrows():
        if row['Health_Status'] == 'Unhealthy':
            st.write(f"🚨 **User {row['ID']}**: Consider improving sleep, managing stress, and staying hydrated.")
        else:
            st.write(f"✅ **User {row['ID']}**: Keep up the good work maintaining your fitness routine!")
