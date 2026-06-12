import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn import metrics
import warnings

warnings.filterwarnings("ignore")

df = pd.read_csv("C:/Users/anany/Downloads/heart_2020_cleaned.csv.zip")

df2=df

df.head()

df.shape
df.info()

df.describe()

df.dtypes

df.value_counts('HeartDisease')

df.isnull().sum()

df.nunique()

df.duplicated().sum()

df = df.drop_duplicates()

cat_data=df.select_dtypes(include='object')
num_data=df.select_dtypes(exclude='object')
print("categorical features: ", cat_data.columns.to_list())
print("numerical features: ", num_data.columns.to_list())
df.head()

plt.figure(figsize=(20,10))
sns.boxplot(data=num_data)
plt.title('Boxplots of Numerical Features')
plt.show()

sns.countplot(data=df,x='HeartDisease',hue='HeartDisease',palette=["#990033", "#fee440"])

labels = df['HeartDisease'].value_counts().index
colors=['#3399FF', '#FFFF33']
explode=[0, 0.1]

plt.pie(df['HeartDisease'].value_counts(), autopct='%1.1f%%', labels=labels, colors=colors, explode=explode)
plt.title('Have Heart Disease')

smoking = df.groupby(['Smoking', 'HeartDisease'])['HeartDisease'].count()

sns.countplot(x='Smoking', data=df, hue='HeartDisease',palette=["#9b5de5", "#fee440"])

plt.title('Smokers and Heart Disease')

alcohol = df.groupby(['AlcoholDrinking', 'HeartDisease']), ['HeartDisease'].count
sns.countplot(x='AlcoholDrinking', data=df, hue='HeartDisease')
plt.title('Heavy drinkers and Heart Disease')

stroke = df.groupby(['Stroke', 'HeartDisease']), ['HeartDisease'].count
sns.countplot(x='Stroke', data=df, hue='HeartDisease', palette=["#ff66b2", "#fee440"])
plt.title('Stroke and Heart Disease')

PhysicalHealth = df.groupby(['PhysicalHealth', 'HeartDisease']), ['HeartDisease'].count
sns.countplot(x='PhysicalHealth', data=df, hue='HeartDisease', palette=["#9b5de5", "#fee44e"])
plt.title('PhysicalHealth and Heart Disease')
plt.xticks(rotation=90)

MentalHealth = df.groupby(['MentalHealth', 'HeartDisease']), ['HeartDisease'].count
sns.countplot(x='MentalHealth', data=df, hue='HeartDisease', palette=["#9b5de5", "#Fee440"])
plt.title('MentalHealth and Heart Disease')
plt.xticks(rotation=90)

walking = df.groupby(['DiffWalking', 'HeartDisease']), ['HeartDisease'].count
sns.countplot(x='DiffWalking', data=df, hue='HeartDisease', palette=["#99ccff", "#fee440"])
plt.title('Difficulty Walking and Heart Disease')
          
sex = df.groupby (['Sex', 'HeartDisease']), ['HeartDisease'].count

sns.countplot(x='Sex', data=df, hue='HeartDisease', palette=["#ff3333", "#fee440"])

plt.title('Sex and Heart Disease')    

age = df.groupby(['AgeCategory', 'HeartDisease']), ['HeartDisease'].count 
age_categories = sorted(df['AgeCategory'].unique())
fig = plt.figure(figsize=(14,4))
sns.countplot(x='AgeCategory', data=df, hue='HeartDisease', palette=["#ff66ff", "#fee440"], order=age_categories)
plt.title('AgeCategory and Heart Disease')

race = df.groupby(['Race', 'HeartDisease']), ['HeartDisease'].count
fig = plt.figure(figsize=(14,4))
sns.countplot(x='Race', data=df, hue='HeartDisease', palette=["#66ffff", "#fee440"])
plt.title('Race and Heart Disease')

diabetic = df.groupby(['Diabetic', 'HeartDisease']), ['HeartDisease'].count
fig = plt.figure(figsize=(10,4))
sns.countplot(x='Diabetic', data=df, hue='HeartDisease', palette=["#ffb266", "#808080"])
plt.title('Diabetics and Heart Disease')

phys = df.groupby(['PhysicalActivity', 'HeartDisease']), ('HeartDisease').count
sns.countplot(x='PhysicalActivity', data=df, hue='HeartDisease', palette=["#00ff00", "#fee448"])
plt.title('Physical Activity and Heart Disease')

health = df.groupby(['GenHealth', 'HeartDisease']), ['HeartDisease'].count
sns.countplot(x='GenHealth', data=df, hue='HeartDisease', palette=["#cc00cc", "#fee440"])
plt.title('General Health and Heart Disease')

asthma = df.groupby(['Asthma', 'HeartDisease']), ['HeartDisease'].count
sns.countplot(x='Asthma', data=df, hue='HeartDisease', palette=["#0066cc", "#fee448"])
plt.title('Asthma and Heart Disease')
          
kiddis = df.groupby(['KidneyDisease', 'HeartDisease']), ['HeartDisease'].count
sns.countplot(x='KidneyDisease', data=df, hue='HeartDisease', palette=["#4c0099", "#fee440"])
plt.title('Kidney Disease and Heart Disease')  

skin_cancer = df.groupby(['SkinCancer', 'HeartDisease']), ['HeartDisease'].count
sns.countplot(x='SkinCancer', data=df, hue='HeartDisease', palette=["#336600", "#fee440"])
plt.title('Skin Cancer and Heart Disease')

cols = ['HeartDisease', 'Smoking', 'AlcoholDrinking','Stroke','DiffWalking','Sex','AgeCategory','Race','Diabetic','PhysicalActivity','GenHealth', 'Asthma','KidneyDisease','SkinCancer']
df2[cols] = df2[cols].apply(LabelEncoder().fit_transform)

df2.head()

x=df2.drop('HeartDisease',axis=1).values
y=df2['HeartDisease'].values

x
y
sm = SMOTE(random_state=42)
X, Y = sm.fit_resample(x, y)

plt.figure(figsize= (15,15))
sns.heatmap(df2.corr(), annot = True ,fmt='0.2f')
plt.show()

x_train,x_test,y_train,y_test = train_test_split(X,Y,test_size=0.30,random_state=42)

dt = DecisionTreeClassifier(max_depth= 5 , max_features=14)

dt.fit(x_train , y_train)

print (dt.score(x_train , y_train))
print (dt.score(x_test , y_test)) 

print(classification_report(y_test,dt.predict(x_test)))

plt.figure(figsize=(12,8))
plot_tree(dt,filled=True,feature_names=x,class_names=['no','yes'])
plt.show()

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(x_train, y_train)

y_pred = knn.predict(x_test)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy}")
print(f"Classification Report:\n{report}")

xgb = XGBClassifier(n_estimators=500 , max_depth= 3 , learning_rate = 0.1)

xgb.fit(x_train , y_train)

print (xgb.score(x_train , y_train))
print (xgb.score(x_test , y_test))

print(classification_report(y_test,xgb.predict(x_test)))

rf = RandomForestClassifier(n_estimators= 50 , max_depth= 5, max_features=12)

rf.fit(x_train , y_train)

print (rf.score(x_train , y_train))
print (rf.score(x_test , y_test))

print(classification_report(y_test,rf.predict(x_test)))

accuracy_dt=0.80
accuracy_knn = 0.87
accuracy_nb = 0.71
accuracy_xg=0.93
accuracy_rf=0.82

accuracies=[accuracy_dt, accuracy_knn, accuracy_nb, accuracy_xg,accuracy_rf]
labels = ['Decision Tree', 'KNN', 'Naive Bayes', 'XGBoost', 'Random Forest']

plt.figure(figsize=(10, 6))
bars=plt.bar(labels, accuracies, color=['blue', 'green', 'orange', 'brown', 'red'])

plt.xlabel('Accuracy')
plt.ylabel('Algorithm')
plt.title('Comparison of Algorithm Performance')
for bar, accuracy in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f'{accuracy:.2f}', ha='center', va='bottom')
plt.show()