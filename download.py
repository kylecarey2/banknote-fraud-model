from pathlib import Path
from ucimlrepo import fetch_ucirepo


# make path
Path("data").mkdir(exist_ok=True)

banknotes = fetch_ucirepo(id=267)

X = banknotes.data.features
y = banknotes.data.targets["class"]

data = X.copy()
data["class"] = y

data.to_csv("data/banknote_authentication.csv", index=False)

print(f"Saved {len(data)} rows to data/banknote_authentication.csv")
