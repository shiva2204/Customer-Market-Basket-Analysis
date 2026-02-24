import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

# 1. Create Mock Transaction Data
data = {
    'TransactionID': [1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5],
    'Item': ['Milk', 'Bread', 'Eggs', 'Milk', 'Bread', 'Milk', 'Cereal', 'Eggs', 'Bread', 'Eggs', 'Milk', 'Bread']
}
df = pd.DataFrame(data)

# 2. Reshape data (One-Hot Encoding)
# We need a matrix where rows are transactions and columns are items
basket = (df.groupby(['TransactionID', 'Item'])['Item']
          .count().unstack().reset_index().fillna(0)
          .set_index('TransactionID'))

# Convert counts to 1 (True) or 0 (False)
def encode_units(x):
    return 1 if x >= 1 else 0

basket_sets = basket.applymap(encode_units)

# 3. Apply Apriori Algorithm
# Find items bought together at least 20% of the time
frequent_itemsets = apriori(basket_sets, min_support=0.2, use_colnames=True)

# 4. Generate Rules
# Find rules with at least 70% confidence
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)

print("--- Product Association Rules ---")
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head())
