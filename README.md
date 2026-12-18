# Frequent Itemset Mining Using the Apriori Algorithm

**Mohamed Marzougue | Wright State University | Introductory Data Mining | Spring 2025**

## Overview
This academic project applies Apriori using Python and mlxtend to discover frequent itemsets and association rules in synthetic transactional data. It explores rule strength and computational limitations relevant to market basket analysis.

## Dataset
[T10I4D100K — FIMI repository](http://fimi.uantwerpen.be/data/T10I4D100K.dat): 100,000 transactions and 870 unique items.

## Methodology
1. Download and parse transactions.
2. One-hot encode transactions with TransactionEncoder.
3. Apply Apriori with minimum support of 0.01.
4. Generate association rules with minimum confidence of 0.30 and rank by lift.
5. Visualize the six most frequent itemsets and support versus confidence.
6. Measure Apriori execution time.

## Reported results
| Metric | Value |
|---|---:|
| Frequent itemsets | 385 |
| Association rules | 13 |
| Maximum lift | 48.603461 |
| Apriori runtime | 193.06 seconds |

The rule `{825, 39} → {704}` achieved support of 1.035%, confidence of 87.19%, and lift of 48.60. This is an association in synthetic data, not evidence of causation or real customer behavior. Runtime was measured on an Intel i7-1255U with 16 GB RAM running Windows 11.

## Project files
- [Academic report](Data_Mining_Project.pdf)
- `apriori_analysis.py` — reconstructed Python script from the report, if included.

## Running the analysis
If the Python script is included, install the dependencies and run:

```bash
python -m pip install pandas matplotlib mlxtend requests
python apriori_analysis.py
```

Internet access to the FIMI dataset is required. Runtime and compatibility may vary by environment.

## Limitations and future work
The report documents one threshold configuration and one runtime measurement. Dense transaction encoding can consume substantial memory. Future work could compare thresholds, sparse encoding, FP-Growth, Eclat, and real retail datasets. The report describes a lift filter of at least 1, although its printed source code only sorts by lift; all reported rules meet the threshold.

## References
- [FIMI repository](http://fimi.uantwerpen.be/)
- [mlxtend Apriori documentation](https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/apriori/)
- [mlxtend association rules documentation](https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/association_rules/)
