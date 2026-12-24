# Market Basket Analysis

[![Tests](https://github.com/shiva2204/Customer-Market-Basket-Analysis/actions/workflows/tests.yml/badge.svg)](https://github.com/shiva2204/Customer-Market-Basket-Analysis/actions/workflows/tests.yml)

Which products appear together in a transaction? This small Python example uses Apriori to explore five fictional baskets. Run it without downloading retail data.

## Run the example

Use Python 3.12. On macOS you may need `python3` for the first Python command.

```sh
git clone https://github.com/shiva2204/Customer-Market-Basket-Analysis.git
cd Customer-Market-Basket-Analysis
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python market_basket.py
python -m unittest -v
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead of `source`.

## Read a result

The sample includes the rule **Cereal → Eggs**. One basket contains cereal, three contain eggs and one contains both.

| Metric | Result | Calculation |
| --- | ---: | --- |
| Support | 20% | 1 of 5 baskets contains both |
| Confidence | 100% | 1 of 1 cereal baskets also contains eggs |
| Lift | 1.667 | Confidence divided by the overall egg frequency of 60% |

The default filters require support of at least 20%, confidence of at least 70% and lift of at least 1. A single cereal purchase explains the perfect confidence here. This tiny example cannot establish a reliable shopping pattern.

## Try a different table

```python
import pandas as pd
from market_basket import find_rules

items = pd.DataFrame({
    "TransactionID": [1, 1, 2, 2, 3],
    "Item": ["Tea", "Lemon", "Tea", "Lemon", "Coffee"],
})
print(find_rules(items, min_support=0.3, min_confidence=0.8, min_lift=1.1))
```

Use one product per row. Repeating the same product in a transaction counts once. Missing IDs or item names raise a validation error. If no pair meets the thresholds, the result is an empty table with the same five output columns.

Start with a small table. The transaction-by-product matrix and number of possible itemsets can grow quickly. For bug reports, include a tiny synthetic example and your thresholds.

[Issues](https://github.com/shiva2204/Customer-Market-Basket-Analysis/issues) · [MIT license](LICENSE)
