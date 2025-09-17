import seaborn as sns
import matplotlib.pyplot as plt

# Example numeric feature we might have (adjust to your actual column names)
# If you don't have roof square footage, you could create one by approximation
# e.g., RoofArea = LotArea * RoofCoverageRatio (if you can define it).
# For demo let's assume you have: 'RoofMatl', 'RoofStyle', 'GrLivArea', 'SalePrice'



# Price per square foot of living area
df["price_per_sqft"] = df["SalePrice"] / df["GrLivArea"]
plt.figure(figsize=(6,4))
sns.histplot(df["price_per_sqft"], kde=True)
plt.title("Distribution of Price per Sq Ft (Living Area)")
plt.show()

plt.figure(figsize=(10,5))
sns.boxplot(data=df, x="RoofMatl", y="price_per_sqft")
plt.title("price_per_sqft distribution by Roof Material")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

