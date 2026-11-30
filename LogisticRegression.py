import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import(
    accuracy_score,precision_score,recall_score,f1_score,
    confusion_matrix,classification_report,roc_curve,roc_auc_score,ConfusionMatrixDisplay
)
np.random.seed(75)
n_stud = 150
cg = np.round((np.random.uniform(5.0,10.0,n_stud)),2)
iq = np.random.randint(70,170,n_stud)
ap = np.random.randint(30,100,n_stud)
te = np.random.randint(30,100,n_stud)
cm = np.random.randint(30,100,n_stud)
plac_form = (cg*5)+(iq*0.5)+(ap*0.5)+(te*0.5)+(cm*0.5)+np.random.normal(0,10,n_stud)
placed = (plac_form>np.median(plac_form)).astype(int)
df = pd.DataFrame({
    'CGPA':cg,
    'IQ':iq,
    'Aptitude':ap,
    'Technical':te,
    'Communication':cm,
    'Placed':placed
})
X = df.drop('Placed',axis=1)
y = df['Placed']
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=68)
model = LogisticRegression(max_iter=1000)
model.fit(X_train,y_train)
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:,1]
acc = accuracy_score(y_test,y_pred)
pre = precision_score(y_test,y_pred)
rec = recall_score(y_test,y_pred)
f1 = f1_score(y_test,y_pred)
cm = confusion_matrix(y_test,y_pred)
display = ConfusionMatrixDisplay(
    confusion_matrix = cm,
    display_labels = ['Not Placed','Placed']
)
display.plot(cmap='Blues')
plt.show()
fpr,tpr,threshold = roc_curve(y_test,y_pred_proba)
auc_score = roc_auc_score(y_test,y_pred_proba)
plt.figure(figsize=(8,6))
plt.plot(fpr,tpr,lw=2,color='red',label=f"ROC Curve (AUC Score : {auc_score:.2f}")
plt.plot([0,1],[0,1],linestyle='--',lw=2)
plt.xlim([0.0,1.0])
plt.ylim([0.0,1.05])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Roc Curve")
plt.legend(loc='lower right')
plt.grid(True)
plt.show()
new_stud = 5
ncg = np.round((np.random.uniform(5.0,10.0,new_stud)),2)
niq = np.random.randint(70,170,new_stud)
nap = np.random.randint(30,100,new_stud)
nte = np.random.randint(30,100,new_stud)
ncm = np.random.randint(30,100,new_stud)
newd = pd.DataFrame({
    'CGPA':ncg,
    'IQ':niq,
    'Aptitude':nap,
    'Technical':nte,
    'Communication':ncm
})
new_pred = model.predict(newd)
new_pred_proba = model.predict_proba(newd)[:,1]
res = newd.copy()
res['Placed']=['Yep' if p==1 else 'Nah' for p in new_pred]
res['Placement Probability'] = np.round(new_pred_proba,2)
res