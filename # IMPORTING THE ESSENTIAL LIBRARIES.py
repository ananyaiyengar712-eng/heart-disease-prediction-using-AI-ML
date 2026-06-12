# IMPORTING THE ESSENTIAL LIBRARIES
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

# READING THE .CSV FILE
df = pd.read_csv('heart_2020_cleaned.csv')
# Data from heart_2020_cleaned.csv file has been loaded to the dataframe named df

df2 = df

# OVERVIEW OF THE DATA
df.head()
# head() method returns the headers (default 5 rows) and a specified number of rows, starting from top.

df.shape
# shape property returns tuple containing the shape of the dataframe.

df.info()
# info() method provides more information about the dataset.
# From the above info in heart_2020_cleaned.csv dataset there are no null values and all the columns contain object and float values.

df.describe()
# describe() method returns the description of the data in the dataframe i.e., statistical information for each column.

df.dtypes
# dtypes provides the data type of the column.

df.value_counts('HeartDisease')
# The value_counts method in Pandas provides the counts of unique values in a specified column.
# It will give you the counts of each unique value in the 'HeartDisease' column in the DataFrame df.

df.isnull().sum()
# The isnull().sum() method in Pandas is used to get the count of missing values (NaNs) in each column of a DataFrame.

df.nunique()
# The nunique method in Pandas returns the number of unique values in each column of a DataFrame.

df.duplicated().sum()
# The duplicated method in Pandas identifies duplicate rows in a DataFrame. When combined with the sum method,
# it will count the number of duplicate rows.

df = df.drop_duplicates()
# The drop_duplicates method in Pandas is used to remove duplicate rows from a DataFrame.

cat_data = df.select_dtypes(include='object')
num_data = df.select_dtypes(exclude='object')
print("Categorical features: ", cat_data.columns.to_list())
print("Numerical features: ", num_data.columns.to_list())
# select_dtypes method in Pandas is used to separate the categorical and numerical features of the DataFrame df.

df.head()

plt.figure(figsize=(20,10))
sns.boxplot(data=num_data)
plt.title('Boxplots of Numerical Features')
plt.show()

# INTERPRETATION
# If the boxplot shows outliers on the higher end of a feature (BMI), it might indicate individuals with unusually high readings
# compared to the majority of the population in the dataset. These outliers could be data entry errors.
# Similarly, outliers on the lower end (SleepTime) might represent individuals with unusually low values relative to the set.

# EXPLORATORY DATA ANALYSIS
sns.countplot(data=df, x='HeartDisease', hue='HeartDisease', palette=["#990033", "#fee440"])
# The count plot will show the count of occurrences for each category in the 'HeartDisease' column,
# with different colors for each category as specified by the palette.

labels = df['HeartDisease'].value_counts().index
colors=["#3999FF", "#FFFFFF"]
explode=[0, 0.1]
plt.pie(df['HeartDisease'].value_counts(), autopct='%1.1f%%', labels=labels, colors=colors, explode=explode)
plt.title('Have Heart Disease')
# This pie chart will show the proportion of individuals with and without heart disease,
# using different colors and an exploded slice to highlight the second category.

smoking = df.groupby(['Smoking', 'HeartDisease'])['HeartDisease'].count()
sns.countplot(x='Smoking', data=df, hue='HeartDisease', palette=["#9b5de5", "#fee440"])
plt.title('Smokers and Heart Disease')
# The resulting plot will show the counts of smokers and non-smokers,
# differentiated by whether they have heart disease,
# allowing you to observe the relationship between smoking status and heart disease.

alcohol = df.groupby(['AlcoholDrinking', 'HeartDisease'])['HeartDisease'].count()
sns.countplot(x='AlcoholDrinking', data=df, hue='HeartDisease')
plt.title('Heavy drinkers and Heart Disease')
# This plot will show the counts of heavy drinkers and non-drinkers,
# differentiated by whether they have heart disease,
# allowing you to observe any potential relationship between alcohol consumption and heart disease.

stroke = df.groupby(['Stroke', 'HeartDisease'])['HeartDisease'].count()
sns.countplot(x='Stroke', data=df, hue='HeartDisease', palette=["#ff66b2", "#fee440"])
plt.title('Stroke and Heart Disease')
# This plot will show the counts of individuals with and without a history of stroke,
# differentiated by whether they have heart disease,
# allowing you to observe any potential relationship between stroke and heart disease.

PhysicalHealth = df.groupby(['PhysicalHealth', 'HeartDisease'])['HeartDisease'].count()
sns.countplot(x='PhysicalHealth', data=df, hue='HeartDisease', palette=["#9b5de5", "#fee440"])
plt.title('PhysicalHealth and Heart Disease')
plt.xticks(rotation=90)
# This plot will show the counts of individuals with different physical health statuses,
# differentiated by whether they have heart disease,
# allowing you to observe any potential relationship between physical health and heart disease.

MentalHealth = df.groupby(['MentalHealth', 'HeartDisease'])['HeartDisease'].count()

sns.countplot(x='MentalHealth', data=df, hue='HeartDisease', palette=["#9b5de5", "#fee440"])
plt.title('MentalHealth and Heart Disease')

plt.xticks(rotation=90)
# This plot will show the counts of individuals with different mental health statuses,              





# differentiated by whether they have heart disease,
# allowing you to observe any potential relationship between mental health and heart disease.

































# This plot will show the counts of individuals with different mental health statuses,
# differentiated by whether they have heart disease,
# allowing you to observe any potential relationship between mental health and heart disease



# The sns.countplot function creates a count plot, which is a bar plot that shows the counts of observations in each categorical bin using bars.
# The x parameter specifies the categorical variable to plot on the x-axis,    






# the data parameter specifies the DataFrame to use, and the hue parameter specifies a categorical variable to color the bars by.
# The palette parameter specifies the color palette to use for the bars.




# The plt.title function sets the title of the plot, and the plt.xticks function rotates the x-axis tick labels by 90 degrees for better readability.