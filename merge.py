import pandas as pd

normal_df = pd.read_csv('C:\\Users\\Hamed\\Documents\\python\\projects\\ML\\normal_traffic_flow.csv')
synflood_df = pd.read_csv('C:\\Users\\Hamed\\Documents\\python\\projects\\ML\\synflood_traffic_flow.csv')

# print(normal_df.head())
# print(synflood_df.head())

normal_df["label"] = 0
synflood_df["label"] = 1

dataset = pd.concat([normal_df, synflood_df], ignore_index=True)

dataset = dataset.sample(frac=1, random_state=42).reset_index(drop=True)

dataset.to_csv("C:\\Users\\Hamed\\Documents\\python\\projects\\ML\\final_dataset.csv", index=False)

print(dataset.head())


