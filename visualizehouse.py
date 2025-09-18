# plot_price_per_sqft.py
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def plot_price_distribution(csv_path="train.csv"):
    # Load the training data
    df = pd.read_csv(csv_path)

    # Compute price per square foot of living area
    df["price_per_sqft"] = df["SalePrice"] / df["GrLivArea"]

    # Histogram
    plt.figure(figsize=(6,4))
    sns.histplot(df["price_per_sqft"], kde=True)
    plt.title("Distribution of Price per Sq Ft (Living Area)")
    plt.show()

    # Boxplot by Roof Material
    plt.figure(figsize=(10,5))
    sns.boxplot(data=df, x="RoofMatl", y="price_per_sqft")
    plt.title("Price per Sq Ft by Roof Material")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_price_distribution()
    
    
#pool areas
#exterior
#roof
#garage
#porch
#kitchen
#bathroom
#basement
#lot slope/shape/contour
#year
#area stuff? zoning neighborhood quality etc