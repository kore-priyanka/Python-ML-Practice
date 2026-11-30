
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# Step 1: Create the transactional dataset
transactions = [
    ['Milk', 'Bread', 'Butter'],
    ['Bread', 'Butter'],
    ['Milk', 'Bread'],
    ['Milk', 'Butter'],
    ['Milk', 'Bread', 'Butter']
]

# Step 2: Convert transactions into a Boolean DataFrame
te = TransactionEncoder()

encoded_data = te.fit(transactions).transform(transactions)

df = pd.DataFrame(
    encoded_data,
    columns=te.columns_
)

print("Transactional Dataset:")
print(df)

# Step 3: Find frequent itemsets
frequent_itemsets = apriori(
    df,
    min_support=0.4,
    use_colnames=True
)

print("\nFrequent Itemsets:")
print(frequent_itemsets)

# Step 4: Generate association rules
rules = association_rules(
    frequent_itemsets,
    metric="confidence",
    min_threshold=0.6
)

# Step 5: Display important measures
rules = rules[
    ['antecedents', 'consequents',
     'support', 'confidence', 'lift']
]

print("\nAssociation Rules:")
print(rules.to_string(index=False))
