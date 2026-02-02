Solar Flare Prediction

A machine learning project aimed at predicting solar flares using historical datasets and classification models. Solar flares are intense bursts of radiation from the sun that can impact Earth's technology and space weather.[1][2]

Features
- Analyzes solar activity data like magnetograms and UV emissions.[2]
- Employs algorithms such as SVM, k-NN, or random forests for flare class prediction (e.g., B, C, M, X classes).[2][3]
- Supports data preprocessing, visualization, and model evaluation.

Dataset
Uses public solar flare datasets, potentially from UCI Machine Learning Repository or NASA sources like SHARP (Space-weather HMI Active Region Patches).[1][4]
- Features include magnetic flux, neutral lines, flare history, and time differentials.[2]
- Targets: Predict flare occurrence or class within 24 hours.[2]

Installation
1. Clone the repository: `git clone https://github.com/dhruv-png/Solar_Flare_Prediction.git`
2. Install dependencies: `pip install -r requirements.txt` (assumes standard ML libs like scikit-learn, pandas, numpy).
3. Download dataset (e.g., flare.data1 or flare.data2 from UCI).[1][3]

Usage
- Run data cleaning and exploration: `python data_preprocess.py`
- Train models: `python train_model.py`
- Generate predictions: `python predict.py`
Example notebook workflows often include visualization of results and feature importance.[1][5]

Models
Common approaches in similar projects:
| Model | Strengths | Use Case |
|-------|-----------|----------|
| k-NN | High accuracy (>0.9 TSS), simple [2] | Flare class prediction |
| SVM | Robust to noise | Binary/multi-class flares |
| Neural Networks | Handles sequences (LSTM/GRU) [6] | Time-series forecasting |
| XGBoost/Random Trees | Feature importance [2][3] | Multi-output (C/M/X counts) |

Results
Expect true skill statistic (TSS) around 0.6-0.9 depending on data and tuning; outperforms baselines.[2]
Previous flare history and magnetic features are top predictors.[2]

Contributing
Fork the repo, create a branch, and submit a PR. Focus on model improvements or new datasets.

License
MIT License (or check repository for specifics).

Citations:
[1] ddalton-swe/flare-prediction-project https://github.com/ddalton-swe/flare-prediction-project
[2] Solar Flare Prediction Model with Three Machine-learning Algorithms using Ultraviolet Brightening and Vector Magnetograms https://ui.adsabs.harvard.edu/abs/2017ApJ...835..156N/abstract
[3] doguilmak/Predicting-Solar-Flares https://github.com/doguilmak/Predicting-Solar-Flares
[4] Machine-Learning-as-a-Service for Solar Flare Prediction https://web.njit.edu/~wangj/MLaaS/
[5] Full-disk Solar Flare Prediction with Deep Learning https://github.com/chetrajpandey/fulldisk-spatial-analytics
[6] GitHub - akash-r34/Solar-flare-prediction-using-machine-learning: A machine learning project leveraging LSTM, GRU, and Bidirectional LSTM + GRU models for accurate prediction of solar flare peak current per second (c/s) and energy magnitude, with comprehensive hyperparameter tuning for optimal performance https://github.com/akash-r34/Solar-flare-prediction-using-machine-learning
[7] Pratikdomadiya/Deep-learning-towards-Solar-flare-prediction https://github.com/Pratikdomadiya/Deep-learning-towards-Solar-flare-prediction
[8] Solar Flare Forecast - A Comparative Analysis of Machine ... https://github.com/juliabringewald/Solar-Flare-Forecast
[9] solar-flare · GitHub Topics https://github.com/topics/solar-flare?o=desc&s=stars
[10] Solar Flare Forecast: A Comparative Analysis of Machine Learning ... https://arxiv.org/html/2505.03385v1
