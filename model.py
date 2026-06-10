# #Cognetix Internship Project : 3 (Foundation level)

# #Titanic Survival Prediction


# #step : 1 importing the libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder , StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report
import joblib


#step :2 load dataset

df=pd.read_csv('train.csv')
print(df.head(),"\n")
print("*"*20)

#shape of data row and columns
print(df.shape,"\n")
print("*"*20)

#dtypes of data
print(df.dtypes,"\n")
print("*"*20)


#missing values
missing=df.isnull().sum()
print("*"*20)
print(missing[missing>0],'\n')


#step 3 : EDA

#survival distribution bar graph

plt.figure(figsize=(7,5))
sns.countplot(x='Survived',data=df,palette='Set2',hue='Survived',legend=False)
plt.title('survival distribution chart')
plt.xlabel('survived ')
plt.ylabel('number of passengers')
plt.tight_layout()
plt.savefig('survival_distribution.png')
plt.show()


#survival by gender

plt.figure(figsize=(7,5))
sns.countplot(x='Sex',hue='Survived',data=df,palette='coolwarm')
plt.title('survival by gender')
plt.xlabel('gender')
plt.ylabel('number of passengers')
plt.legend(title='Survived',labels=['did not survived','survived'])
plt.tight_layout()
plt.savefig("survival_by_gender.png")
plt.show()

#survival by passenger class

plt.figure(figsize=(7,5))
sns.countplot(x='Pclass',hue='Survived',data=df,palette='Set1')
plt.title('survival by passenger class')
plt.xlabel('passenger class')
plt.ylabel('number of passenger')
plt.legend(title='Survived' , labels=['did not survived (0)','survived (1)'])
plt.tight_layout()
plt.savefig('survival_by_class.png')
plt.show()

#survival by age group

plt.figure(figsize=(8,5))
#its require to divide age group into chunks like child , teen,adult 
df_temp = df.copy()
df_temp['AgeGroup']=pd.cut(df_temp['Age'],bins=[0,12,18,35,60,100],labels=['child','teen','young adult','adult','senior'])
sns.countplot(x='AgeGroup',hue='Survived',data=df_temp,palette='pastel')
plt.title('survival by age group')
plt.xlabel('age group')
plt.ylabel('number of passengers')
plt.legend(title='Survived', labels=['Did Not Survive (0)', 'Survived (1)'])
plt.tight_layout()
plt.savefig('survival_by_age.png')
plt.show()

#correlation heatmap

#we need numerical values of sex we need to convert it into 1 or 0 for correlation analysis
df_corr=df.copy()
df_corr['sex_num']=df_corr['Sex'].map({'male':0,'female':1})
numeric_cols=['Survived','Pclass','sex_num','Age','SibSp','Parch','Fare']
corr_matric=df_corr[numeric_cols].corr()

sns.heatmap(
    corr_matric,
    annot=True,
    fmt='.2f',
    cmap='RdYlGn',
    linewidths=0.5,
    vmin=-1,
    vmax=1,
    square=True
)
plt.title('correlation heatmap')
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('correlation_heatmap1.png')
plt.show()

#step -4 data preproccessing

#fill age with median 

data=df.copy()
median_age=data['Age'].median()
data['Age']=data['Age'].fillna(median_age)

#fill embarked with mode 

data['Embarked']=data['Embarked'].fillna(data['Embarked'].mode()[0])


#create one family size by adding sibsp and parch

data['Familysize']=data['SibSp']+data['Parch']+1

#now will create alone feature

data['isAlone']=np.where(data['Familysize']==1,1,0)


#dropping unnecessary columns
data = data.drop(columns=['PassengerId','Name','Ticket','Cabin'])

#step - 5 encoding columns

le=LabelEncoder()
data['Sex']= le.fit_transform(data['Sex'])
data['Embarked']=le.fit_transform(data['Embarked'])


# step - 6 feature selection

feature_cols=['Pclass','Sex','Age','SibSp','Parch','Fare','Embarked','Familysize','isAlone']
X=data[feature_cols]
y=data['Survived']

#step - 7 train test spilt

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

#step - 8 feature scaling

scaler=StandardScaler()

X_train_sc=scaler.fit_transform(X_train)
X_test_sc=scaler.transform(X_test)
joblib.dump(scaler,"scaler.pkl")


#step - 9 model prediction

#logistic regression

lr_model=LogisticRegression(max_iter=1000,random_state=42)
lr_model.fit(X_train_sc,y_train)
lr_pred=lr_model.predict(X_test_sc)

#decision tree

dt_model=DecisionTreeClassifier(max_depth=5,min_samples_split=10,min_samples_leaf=5,random_state=42)
dt_model.fit(X_train_sc,y_train)
dt_pred=dt_model.predict(X_test_sc)


#random forest classification

rf_model= RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_leaf=2,
    min_samples_split=5,
    max_features='sqrt',
    n_jobs=-1,
    random_state=42
)
rf_model.fit(X_train_sc,y_train)
rf_pred=rf_model.predict(X_test_sc)

#step - 10 model evaluation

def evaluate_model(name,y_true,y_pred):
    acc=accuracy_score(y_true,y_pred)
    prec=precision_score(y_true,y_pred,zero_division=0)
    recall=recall_score(y_true,y_pred,zero_division=0)
    f1=f1_score(y_true,y_pred,zero_division=0)
    cm=confusion_matrix(y_true,y_pred)
    cr=classification_report(y_true,y_pred,target_names=['died (0)','survived (1)'])


    print(f"\n{'-'*30}")
    print("Model : ",name)
    print('-'*30)
    print(f"Accuracy : {acc*100:.2f}%")
    print(f"Precision : {prec:.4f}")
    print(f"Recall : {recall:.4f}")
    print(f"F1 score : {f1:.4f}")
    print(f"\n confusion matrix :\n{cm}")
    print(f"\n classification report :\n{cr}")

    return{
        'name': name,
        'accuracy': acc,
        'precision': prec,
        'recall':recall,
        'f1':f1,
        'confusion_matrix':cm,
    }

results=[]


#calling of evaulation function for each model
lr_result=evaluate_model("logistic regression",y_test,lr_pred)
results.append(lr_result)
dt_result=evaluate_model("decision tree",y_test,dt_pred)
results.append(dt_result)
rf_result=evaluate_model("random forest",y_test,rf_pred)
results.append(rf_result)

#step - 11 model comparison graph

results_df=pd.DataFrame(results)    
comparison_df=results_df[['name','accuracy','precision','recall','f1']]
comparison_df = comparison_df.rename(columns={
    'name':'Model',
    'accuracy':'Accuracy',
    'precision':'Precision',
    'recall':'Recall',
    'f1':'F1 score'
})
comparison_df=comparison_df.set_index('Model')
ax=comparison_df.plot(kind='bar',figsize=(12,6),rot=0)
plt.title('model performance comparison')
plt.xlabel('model')
plt.ylabel('score(0 to 1)')
 #setting limit of y -axis
plt.ylim(0,1.10)
plt.legend()
plt.grid(axis='y',linestyle='--',alpha=0.5)

# Add values on top of bars.
# ax.containers contains all bar groups.
# bar_label writes score values above bars.
for container in ax.containers:
    ax.bar_label(container, fmt='%.3f')

plt.tight_layout()
plt.savefig('model_comparison.png')
plt.show()
plt.close()

#step - 12 selecting best model

best_model_info=max(results,key=lambda r:r['f1'])
print(f"\n{'-'*60}")
print(f"best model name : {best_model_info['name']}")
print(f"accuracy : {best_model_info['accuracy']:.4f}")
print(f"precision : {best_model_info['precision']:.4f}")
print(f"Recall : {best_model_info['recall']:.4f}")
print(f"f1 score : {best_model_info['f1']:.4f}")

if best_model_info['name']=='logistic regression':
    best_model=lr_model
elif best_model_info['name']=='decision tree':
    best_model=dt_model

else:
    best_model=rf_model

#step - 13 feature importance (random forest)

importances=rf_model.feature_importances_

importance_df=pd.DataFrame({
    'feature': feature_cols,
    'importance':importances
})
importance_df=importance_df.sort_values(by='importance',ascending=False)
plt.figure(figsize=(10,6))
sns.barplot(x='importance',y='feature',data=importance_df,palette='viridis',hue='feature',legend=False)
plt.title('feature importance (random forest)')
plt.xlabel('importance score')
plt.ylabel('feature')
plt.tight_layout()
plt.savefig('feature_importance.png')
plt.show()

#step - 14 save the best model
joblib.dump(best_model,'best_titanic_model.pkl')
print("model is saved")
print('project completed successfully')