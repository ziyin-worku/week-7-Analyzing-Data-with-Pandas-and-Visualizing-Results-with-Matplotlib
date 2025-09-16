# ----------------------------------------
# Assignment: Data Analysis and Visualization with Pandas & Matplotlib
# ----------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ----------------------------------------
# Task 1: Load and Explore the Dataset
# ----------------------------------------

# Load dataset (Iris dataset from sklearn)
try:
    iris = load_iris(as_frame=True)
    df = iris.frame
    print("Dataset loaded successfully!\n")
except FileNotFoundError:
    print("Error: Dataset file not found.")
except Exception as e:
    print("An error occurred while loading dataset:", e)

# Display first few rows
print("First 5 rows of the dataset:")
print(df.head())

# Check dataset info
print("\nDataset Info:")
print(df.info())

# Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Clean data (drop missing values if any)
df = df.dropna()

# ----------------------------------------
# Task 2: Basic Data Analysis
# ----------------------------------------

# Basic statistics
print("\nStatistical Summary:")
print(df.describe())

# Group by species (target) and compute mean
grouped = df.groupby("target").mean()
print("\nMean values grouped by species:")
print(grouped)

# Observation example
max_petal_species = grouped['petal length (cm)'].idxmax()
print(
    f"\nObservation: Species {max_petal_species} has the highest average petal length.")

# ----------------------------------------
# Task 3: Data Visualization
# ----------------------------------------

# Set Seaborn style
sns.set(style="whitegrid")

# 1. Line Chart: Average petal length per species
plt.figure(figsize=(8, 5))
grouped['petal length (cm)'].plot(kind='line', marker='o')
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.xticks(ticks=range(len(grouped.index)), labels=grouped.index)
plt.show()

# 2. Bar Chart: Average sepal width per species
plt.figure(figsize=(8, 5))
grouped['sepal width (cm)'].plot(kind='bar', color='skyblue')
plt.title("Average Sepal Width per Species")
plt.xlabel("Species")
plt.ylabel("Sepal Width (cm)")
plt.show()

# 3. Histogram: Distribution of petal length
plt.figure(figsize=(8, 5))
plt.hist(df['petal length (cm)'], bins=20,
         color='lightgreen', edgecolor='black')
plt.title("Distribution of Petal Length")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot: Sepal length vs Petal length
plt.figure(figsize=(8, 5))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)',
                hue='target', data=df, palette="deep")
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
