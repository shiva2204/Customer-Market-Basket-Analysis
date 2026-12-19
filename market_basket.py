"""Discover product associations in a small transaction table."""
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

SAMPLE = pd.DataFrame({
    "TransactionID": [1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5],
    "Item": ["Milk", "Bread", "Eggs", "Milk", "Bread", "Milk",
             "Cereal", "Eggs", "Bread", "Eggs", "Milk", "Bread"],
})
COLUMNS = ["antecedents", "consequents", "support", "confidence", "lift"]


def find_rules(transactions, min_support=0.2, min_confidence=0.7, min_lift=1.0):
    """Count a product once per basket and apply three inclusive thresholds."""
    if not 0 < min_support <= 1 or not 0 <= min_confidence <= 1 or not min_lift >= 0:
        raise ValueError("Check support (0, 1], confidence [0, 1] and nonnegative lift.")
    if not {"TransactionID", "Item"}.issubset(transactions.columns):
        raise ValueError("Expected TransactionID and Item columns.")
    items = transactions[["TransactionID", "Item"]].copy()
    if items.isna().any().any():
        raise ValueError("TransactionID and Item must be present on every row.")
    for column in items:
        items[column] = items[column].astype(str).str.strip()
        if items[column].eq("").any():
            raise ValueError("Blank transaction IDs and product names are invalid.")
    empty = pd.DataFrame(columns=COLUMNS)
    if items.empty:
        return empty
    baskets = pd.crosstab(items["TransactionID"], items["Item"]).gt(0)
    frequent = apriori(baskets, min_support=min_support, use_colnames=True)
    if not frequent["itemsets"].map(len).ge(2).any():
        return empty
    rules = association_rules(frequent, num_itemsets=len(baskets),
                              metric="confidence", min_threshold=min_confidence)
    result = rules.loc[rules["lift"] >= min_lift, COLUMNS].copy()
    for col in ("antecedents", "consequents"):
        result[col] = result[col].map(lambda products: ", ".join(sorted(products)))
    return result.sort_values(["lift", "confidence", "antecedents", "consequents"],
                              ascending=[False, False, True, True], ignore_index=True)


if __name__ == "__main__":
    print(find_rules(SAMPLE).to_string(index=False, float_format="{:.3f}".format))
