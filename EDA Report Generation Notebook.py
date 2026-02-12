import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = sns.load_dataset('titanic')
df['family_size'] = df['sibsp'] + df['parch'] + 1
df['age'] = df['age'].fillna(df['age'].median())

df['family_size'] = df['sibsp'] + df['parch'] + 1

df['is_alone'] = np.where(df['family_size'] == 1, 1, 0)

sns.set_theme(style="whitegrid", palette="muted")
fig = plt.figure(figsize=(20, 15))
plt.subplots_adjust(hspace=0.4, wspace=0.3)

plt.subplot(3, 4, 1)
sns.histplot(df['age'], kde=True, color='blue')
plt.title('Age Distribution')

plt.subplot(3, 4, 2)
sns.countplot(data=df, x='survived', hue='sex')
plt.title('Survival Count by Sex')

plt.subplot(3, 4, 3)

numeric_df = df.select_dtypes(include=['number'])
plt.figure(figsize=(8, 6))
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
plt.show()

plt.subplot(3, 4, 4)
sns.boxplot(x=df['fare'], color='salmon')
plt.title('Fare Outliers')

plt.subplot(3, 4, 5)
sns.pointplot(data=df, x='pclass', y='survived', hue='sex')
plt.title('Survival: Class vs Sex')

plt.subplot(3, 4, 6)
sns.scatterplot(data=df, x='age', y='fare', hue='survived', alpha=0.5)
plt.title('Age vs Fare')

plt.subplot(3, 4, 7)
sns.kdeplot(data=df, x='family_size', fill=True, color='green')
plt.title('Family Size Distribution')

plt.subplot(3, 4, 8)
sns.violinplot(data=df, x='pclass', y='fare', inner="quart")
plt.title('Fare Variance by Class')

plt.subplot(3, 4, 9)
sns.barplot(data=df, x='embarked', y='survived', palette='viridis')
plt.title('Survival by Port')

plt.subplot(3, 4, 10)
sns.barplot(data=df, x='is_alone', y='survived')
plt.title('Survival: Alone vs Family')

plt.subplot(3, 4, 11)
sns.boxplot(data=df, x='pclass', y='age')
plt.title('Age Groups per Class')

plt.tight_layout()
plt.show()

Q1 = df['fare'].quantile(0.25)
Q3 = df['fare'].quantile(0.75)
IQR = Q3 - Q1
outliers = df[df['fare'] > (Q3 + 1.5 * IQR)].shape[0]

print(f"--- EDA Summary ---")
print(f"Total Outliers detected in Fare: {outliers}")
print(f"Highest Correlation with Survival: {numeric_df.corr()['survived'].sort_values(ascending=False).index[1]}")