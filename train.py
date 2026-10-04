from ucimlrepo import fetch_ucirepo

banknotes = fetch_ucirepo(id=267)

X = banknotes.data.features

y = banknotes.data.targets

print(X.head())
print()
print(y.head())

print("\nDataset shape: ", X.shape)
print("\nClass counts: ", y.value_counts())
