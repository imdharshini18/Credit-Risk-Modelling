import pandas as pd
import numpy as np

def preprocess_data(df):  #used in both files app.py and credit_risk_modelling.ipynb

    df = df.copy()
    df = df.drop(columns=["Unnamed: 0"], errors="ignore") #unwanted index - probs not required in apptest
    
    # Encode Sex
    df['Sex'] = df['Sex'].map({'male':1, 'female':0})

    # Missing flags
    df["Saving_missing"] = df["Saving accounts"].isna().astype(int)
    df["Checking_missing"] = df["Checking account"].isna().astype(int)

    # Fill missing
    df["Saving accounts"]=df["Saving accounts"].fillna("Unknown")
    df["Checking account"]=df["Checking account"].fillna("Unknown")

    # Ordinal encoding
    saving_map = {'Unknown': 0,"little": 1, "moderate": 2, "quite rich": 3, "rich": 4}
    checking_map = {'Unknown': 0,"little": 1, "moderate": 2, "rich": 3}

    df["Saving_accounts_ord"] = df["Saving accounts"].map(saving_map)
    df["Checking_accounts_ord"] = df["Checking account"].map(checking_map)

    # One-hot encoding
    df = pd.get_dummies(
        df,
        columns=["Housing", "Purpose"],
        drop_first=True
    )
    # Log transform
    df["Credit_amount_log"] = np.log(df["Credit amount"])

    # Drop raw columns
    df.drop(
        columns=["Saving accounts", "Checking account", "Credit amount"],
        inplace=True
    )
   
   #convert true false to int 

    dummy_cols = df.select_dtypes(include='bool').columns
    df[dummy_cols] = df[dummy_cols].astype(int)

    return df
