# ☀️ Solar Storm Impact on Earth’s Power Grids

Solar Storm Impact on Earth’s Power Grids is a **machine learning–based analytical project** that studies how solar flare and space weather activity can affect Earth’s electrical power infrastructure. The system uses historical solar storm parameters to predict potential power grid disruptions using multiple supervised learning algorithms.

---

## Overview

This project implements an end-to-end **machine learning pipeline** to analyze the relationship between solar storms and power grid stability. Space weather attributes such as solar flare intensity, geomagnetic activity, and solar wind parameters are preprocessed, transformed into numerical features, and evaluated using various classification models.

The focus of the project is on **model comparison**, **performance evaluation**, and understanding how machine learning can assist in **space weather risk assessment**.

---

## Key Features

- Predicts power grid disruption levels from solar storm data  
- Implements and compares multiple ML classification models  
- End-to-end data preprocessing and feature normalization  
- Performance evaluation using accuracy metrics  
- Identifies the best-performing algorithm for the dataset  
- Modular and extensible notebook-based workflow  

---

## Dataset

📊 **Dataset Used:**  
Solar Storm Impact on Earth’s Power Grids  
🔗 https://www.kaggle.com/datasets/souvikrana17/solar-storm-impact-on-earths-power-grids

### Dataset Description

The dataset is a **simulated but realistic space weather dataset** designed to model how solar storm activity may impact Earth’s power grids. It contains **1,000 records**, each representing a solar storm event with associated physical parameters and an outcome label describing grid impact severity.

### Key Attributes

- **Solar Flare Class** – C, M, or X class solar flares  
- **Flare Intensity** – Numerical measure of energy released  
- **Geomagnetic Index (Kp)** – Indicates storm severity  
- **Solar Wind Speed** – Speed of charged particles toward Earth  
- **Solar Wind Density** – Plasma density measurements  
- **Flare Duration** – Length of the solar storm event  
- **Power Grid Disruption** – Target label  
  - `0` → No disruption  
  - `1` → Moderate disruption  
  - `2` → Severe disruption  

This dataset enables experimentation with real-world inspired scientific data while remaining suitable for academic and ML practice purposes.

---

## Tech Stack

- Python  
- scikit-learn for machine learning models  
- Pandas & NumPy for data preprocessing  
- Matplotlib / Seaborn for data visualization  
- Jupyter Notebook for experimentation and analysis  

---

## Machine Learning Models Used

- K-Nearest Neighbors (KNN)  
- Random Forest Classifier  
- Support Vector Machine (SVM)  
- Logistic Regression  
- Naive Bayes  

🏆 **Best Performing Model:**  
- **KNN achieved the highest accuracy of 91%**

---

## System Architecture

1. Solar storm data is loaded from the Kaggle dataset  
2. Data cleaning, encoding, and normalization are applied  
3. Dataset is split into training and testing sets  
4. Multiple ML models are trained independently  
5. Model performance is evaluated and compared  
6. The best-performing classifier is selected  

<p align="center">
  <img src="https://github.com/user-attachments/assets/2b9cc0e8-e467-4574-ae0a-530645658c53" width="400" />
</p>


---

## Usage

The project can be executed in a Jupyter Notebook or Python environment. Users can train different models, tune hyperparameters, visualize results, and analyze how solar storm characteristics influence predicted power grid disruption levels.

---

## Example Use Cases

- Space weather impact analysis  
- Power grid risk assessment research  
- Academic demonstrations of ML model comparison  
- Early-warning system research for infrastructure protection  
- Machine learning experimentation with scientific datasets  

---

## Future Enhancements

- Integrate time-series deep learning models (LSTM, GRU)  
- Real-time solar data ingestion from NASA / NOAA APIs  
- Risk probability scoring instead of discrete classes  
- Interactive visualization dashboard  
- Integration with smart grid monitoring systems  

---

## Project Type

**Academic / Personal Project**  
Built to demonstrate practical understanding of **machine learning algorithms**, **model evaluation**, and **scientific data analysis**.

---

## Author

**Ishika Singha**  
B.Tech CSE (AI & ML)

---

## Acknowledgements

- Kaggle Dataset by *Souvik Rana*  
- NASA & NOAA (domain inspiration)  
- scikit-learn  
- Open-source data science community  
