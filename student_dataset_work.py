import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix,accuracy_score
import seaborn as sns


df = pd.read_csv("student_dataset_500.csv")

fatures =  [
    'Studyhours',
    'Attendance',
    'PastScore',
    'Internet',
    'Sleephours'
]


X = df[fatures]
y = df['Passed']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

print(classification_report(y_test,y_pred))

conf_matrix = confusion_matrix(y_test,y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(conf_matrix,annot=True,fmt="d",cmap="Blues",
            xticklabels=['Fail','Pass'],yticklabels=['Fail','Pass']
            )
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()


new_student = pd.DataFrame(
    [[6, 85, 75, 1, 7]],
    columns=fatures
)

new_student_scaled = scaler.transform(new_student)

prediction = model.predict(new_student_scaled)

if prediction[0] == 1:
    print("\nStudent is predicted to PASS")
else:
    print("\nStudent is predicted to FAIL")

plt.show()