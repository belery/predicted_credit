import pandas as pd
import numpy as np

def dataset_loader(path, if_train):
    """
    Loads the dataset from the given path.
    """
    df = pd.read_csv(path)
    if if_train:
        df = df.iloc[2000:]
    else:
        df = df.head(2000)
    df = df.dropna()
    df = df.drop(columns=['id'])
    df['gender_encoded'] = df['gender'].astype('category').cat.codes
    df = df.drop(columns=['gender'])
    df['marital_encoded'] = df['marital_status'].astype('category').cat.codes
    df = df.drop(columns=['marital_status'])
    df['education_encoded'] = df['education_level'].astype('category').cat.codes
    df = df.drop(columns=['education_level'])
    df['employment_encoded'] = df['employment_status'].astype('category').cat.codes
    df = df.drop(columns=['employment_status'])
    df = pd.get_dummies(df, columns=['loan_purpose'], prefix='loan_purpose')
    df['grade_subgrade_encoded'] = df['grade_subgrade'].astype('category').cat.codes
    df = df.drop(columns=['grade_subgrade'])
    if 'loan_paid_back' in df.columns:
        target = df['loan_paid_back']
        data = df.drop(columns=['loan_paid_back'])
    else:
        target = None
        data = df
    return data, target

if __name__ == '__main__':
    df, target= dataset_loader('playground-series-s5e11/train.csv')
    print(target.nunique())