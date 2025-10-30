import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt


df = pd.read_excel("C:/Users/user/Desktop/SY 2025-2026/Artificial Intelligence/fitness_dataset.xlsx")
df['sleep_hours'] = df['sleep_hours'].fillna(df['sleep_hours'].median())
df['bmi'] = df['weight_kg'] / ((df['height_cm'] / 100) ** 2)
df['smokes'] = df['smokes'].astype(str).str.lower().isin(['yes', '1', 'true'])


def rule_based_ai1(row):
 
    if (
        row['activity_index'] > 3 and
        row['sleep_hours'] >= 6 and
        row['nutrition_quality'] > 5 and
        not row['smokes']
    ):
        return 1
    else:
        return 0

def rule_based_ai2(row):
   
    conditions = [
        row['activity_index'] >= 3.5,
        row['nutrition_quality'] >= 6,
        row['sleep_hours'] >= 6.5,
        55 <= row['heart_rate'] <= 75,
        110 <= row['blood_pressure'] <= 125,
        not row['smokes'],
        18.5 <= row['bmi'] <= 25
    ]
    return 1 if sum(conditions) >= 4 else 0


df['pred_ai1'] = df.apply(rule_based_ai1, axis=1)
df['pred_ai2'] = df.apply(rule_based_ai2, axis=1)


y_true = df['is_fit']

def evaluate_model(y_true, y_pred):
   
    return {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1 Score': f1_score(y_true, y_pred, zero_division=0)
    }


metrics_ai1 = evaluate_model(y_true, df['pred_ai1'])
metrics_ai2 = evaluate_model(y_true, df['pred_ai2'])

metrics_df = pd.DataFrame([metrics_ai1, metrics_ai2],
                          index=['AI 1 (Simple)', 'AI 2 (Advanced)'])

print(metrics_df)


metrics_df.loc['AI 1 (Simple)'].plot(
    kind='bar',
    figsize=(8, 5),
    ylim=(0, 1),
    grid=True
)
plt.ylabel("Score")
plt.show()

metrics_df.loc['AI 2 (Advanced)'].plot(
    kind='bar',
    figsize=(8, 5),
    ylim=(0, 1),
    grid=True
)
plt.ylabel("Score")
plt.show()



