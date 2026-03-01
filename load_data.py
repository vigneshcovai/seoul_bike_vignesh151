from ucimlrepo import fetch_ucirepo
import pandas as pd 
def load_dataset():
    dataset = fetch_ucirepo(id=560)
    df = pd.concat([dataset.data, dataset.target], axis=1)
    df.rename(columns={"Rented Bike Count": "target"}, inplace=True)
    return df