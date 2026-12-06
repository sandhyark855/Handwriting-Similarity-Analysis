
import pandas as pd

base = "dataset/processed/"

train = set(pd.read_csv(base + "train.csv")["writer_id"])
val = set(pd.read_csv(base + "val.csv")["writer_id"])
test = set(pd.read_csv(base + "test.csv")["writer_id"])

print("Training writers:", len(train))
print("Validation writers:", len(val))
print("Testing writers:", len(test))

print("\nTrain-Val overlap:", len(train & val))
print("Train-Test overlap:", len(train & test))
print("Val-Test overlap:", len(val & test))

assert train.isdisjoint(val)
assert train.isdisjoint(test)
assert val.isdisjoint(test)

print("\nSUCCESS: No writer overlap!")
