Spotify Hit Song Classification Project

GitHub Repository: https://github.com/Lonid-C/Spotify-Hit-Song-Classify/tree/main

=============================================================================
Project Structure Description
=============================================================================

The project workspace is organized into the following directories:

1. code/
   Contains all source code for the project, divided into three main stages:

   - EDA/ (Exploratory Data Analysis)
     - code/: Contains the Jupyter Notebook for data analysis and preprocessing.
       * data_eda.ipynb: Performs data cleaning, visualization, and feature engineering.
     - output/: Stores outputs generated during the EDA process.

   - Model_baseline/
     - code/: Contains the baseline model implementation.
       * comprehensive_modeling.py: Script for running comprehensive baseline models.
     - output/: Stores results and logs from the baseline models.

   - Advanced_model/
     - code/: Contains advanced machine learning models and ensemble methods.
       * RandomF.py: Random Forest model implementation.
       * SVM.py: Support Vector Machine model implementation.
       * XGboost.py: XGBoost model implementation.
       * ensemble modeling1.py: First ensemble modeling script.
       * ensemble modeling2.py: Second ensemble modeling script.
     - output/: Stores results, model artifacts, and logs (e.g., catboost_info) from advanced models.

2. Data/
   Contains the datasets used in the project.

   - raw_data/
     * archive/: Folder containing the original datasets split by decades (dataset-of-60s.csv, etc.).
     * raw_data.csv: The combined raw dataset.
   
   - processed_data/
     * processed_data.csv: The cleaned and preprocessed dataset ready for model training.

3. README.txt
   This file, explaining the project structure and providing the repository link.
