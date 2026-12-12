# The ACIC 2016 challenge dataset
#
# Sources:
# [1] Dorie, Vincent, et al. "Automated versus do-it-yourself methods for causal inference: Lessons learned
# from a data analysis competition." (2019): 43-68.
# [2] https://github.com/BiomedSciAI/causallib/tree/master/causallib/datasets/data/acic_challenge_2016
#
# The challenge includes 10 different datasets.

import os
import urllib.request
from typing import Tuple

import numpy as np
import pandas as pd

from .base import ATE_Dataset, CATE_Dataset, EvalDatasetCatalog

X_CSV_URL = (
    "https://raw.githubusercontent.com/BiomedSciAI/causallib/master/causallib/datasets/data/acic_challenge_2016/x.csv"
)

ZY_CSV_URL = (
    lambda i: f"https://raw.githubusercontent.com/BiomedSciAI/causallib/master/causallib/datasets/data/acic_challenge_2016/zymu_{i}.csv"
)


class ACIC2016Dataset(EvalDatasetCatalog):
    def __init__(self, test_ratio: float = 0.1, seed: int = 42, n_tables: int = 10, data_dir: str = "./acic2016_data"):
        super().__init__(n_tables, name="ACIC2016")
        self.test_ratio = test_ratio
        self.data_dir = data_dir
        
        # 1. Ensure all 10 datasets and covariates are downloaded locally
        self._download_datasets()

        # 2. Load covariates from local cache and preprocess once
        x_path = os.path.join(self.data_dir, "x.csv")
        self.x_data = pd.read_csv(x_path)
        self._preprocess_x_data()

        self.rngs = [np.random.default_rng(seed + i) for i in range(n_tables)]
        self.datasets = [self._get_data(i) for i in range(n_tables)]

    def _download_datasets(self):
        """Downloads x.csv and all 10 zymu_*.csv files to data_dir if they don't exist."""
        os.makedirs(self.data_dir, exist_ok=True)

        # Download covariates
        x_path = os.path.join(self.data_dir, "x.csv")
        if not os.path.exists(x_path):
            print(f"Downloading x.csv to {x_path}...")
            urllib.request.urlretrieve(X_CSV_URL, x_path)

        # Download all 10 simulation files, regardless of n_tables
        for i in range(1, 11):
            zymu_path = os.path.join(self.data_dir, f"zymu_{i}.csv")
            if not os.path.exists(zymu_path):
                print(f"Downloading zymu_{i}.csv to {zymu_path}...")
                urllib.request.urlretrieve(ZY_CSV_URL(i), zymu_path)

    def _preprocess_x_data(self):
        """Preprocesses the covariates (categorical encoding) once for all datasets."""
        self.x_data.columns = [f"x_{i+1}" for i in range(self.x_data.shape[1])]

        # Handle categorical variables
        categorical_columns = ["x_2", "x_21", "x_24"]
        numerical_columns = [col for col in self.x_data.columns if col not in categorical_columns]
        
        self.x_data["x_2_numeric"] = self.x_data["x_2"].astype("category").cat.codes
        self.x_data["x_21_numeric"] = self.x_data["x_21"].astype("category").cat.codes
        self.x_data["x_24_numeric"] = self.x_data["x_24"].astype("category").cat.codes
        
        numerical_columns = numerical_columns + ["x_2_numeric", "x_21_numeric", "x_24_numeric"]
        self.x_data = self.x_data.loc[:, numerical_columns]

    def _get_data(self, idx: int) -> Tuple[CATE_Dataset, ATE_Dataset]:
        """Loads and processes a single dataset split from local cache."""
        
        # Load specific simulation data from local folder
        sim_data_path = os.path.join(self.data_dir, f"zymu_{idx + 1}.csv")
        sim_data = pd.read_csv(sim_data_path)

        sim_data.columns = ["z", "y0", "y1", "mu0", "mu1"]

        # Convert to tensors/arrays
        covariates = self.x_data.values.astype(np.float32)  # Covariates with encoded categorical variables
        treatments = sim_data["z"].values.astype(np.float32)  # Treatment

        y1 = sim_data["y1"].values.astype(np.float32)  # Potential outcomes under treatment
        y0 = sim_data["y0"].values.astype(np.float32)  # Potential outcomes under control
        outcomes = np.where(treatments == 1, y1, y0)

        mu0 = sim_data["mu0"].values.astype(np.float32)
        mu1 = sim_data["mu1"].values.astype(np.float32)
        cate = mu1 - mu0
        ate = cate.mean().item()

        # Split the dataset into train and test sets
        indices = self.rngs[idx].permutation(covariates.shape[0])
        split_idx = int(len(indices) * (1 - self.test_ratio))
        train_indices = indices[:split_idx]
        test_indices = indices[split_idx:]
        
        cate_dataset = CATE_Dataset(
            X_train=covariates[train_indices],
            t_train=treatments[train_indices],
            y_train=outcomes[train_indices],
            X_test=covariates[test_indices],
            true_cate=cate[test_indices],
        )
        ate_dataset = ATE_Dataset(
            X=covariates,
            t=treatments,
            y=outcomes,
            true_ate=ate,
        )

        return cate_dataset, ate_dataset

    def __getitem__(self, index) -> Tuple[CATE_Dataset, ATE_Dataset]:
        return self.datasets[index]
