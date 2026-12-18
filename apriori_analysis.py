"""Reconstructed from the academic report, with explicit lift filtering and download checks."""
import time
import pandas as pd
import matplotlib.pyplot as plt
import requests
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

url = 'http://fimi.uantwerpen.be/data/T10I4D100K.dat'
response = requests.get(url, timeout=120)
response.raise_for_status()
transactions = [line.split() for line in response.text.splitlines() if line.strip()]
print('Total Transactions Loaded:', len(transactions))
print('First four transactions:', transactions[:4])
te = TransactionEncoder()
df_binary = pd.DataFrame(te.fit_transform(transactions), columns=te.columns_)
print('Number of unique items:', len(df_binary.columns))
start_time = time.perf_counter()
frequent_itemsets = apriori(df_binary, min_support=0.01, use_colnames=True)
print('Apriori runtime:', time.perf_counter() - start_time)
print('Number of frequent itemsets:', len(frequent_itemsets))
top_itemsets = frequent_itemsets.nlargest(6, 'support')
print(top_itemsets[['itemsets', 'support']])
results = association_rules(frequent_itemsets, metric='confidence', min_threshold=0.3)
results = results.loc[results['lift'] >= 1.0].sort_values('lift', ascending=False)
print('Number of association rules:', len(results))
print(results[['antecedents', 'consequents', 'support', 'confidence', 'lift']])
top_itemsets.plot(kind='barh', x='itemsets', y='support')
plt.xlabel('Support')
plt.ylabel('Itemsets')
plt.title('Top 6 Frequent Itemsets by Support')
plt.tight_layout()
plt.show()
plt.scatter(results['support'], results['confidence'])
plt.xlabel('Support')
plt.ylabel('Confidence')
plt.title('Support vs. Confidence')
for i, label in enumerate(results.index):
    plt.annotate(label, (results['support'].iloc[i], results['confidence'].iloc[i]))
plt.show()
