# LiDAR-Only Drone Altitude Estimation (GPS-Supervised)
_Predict altitude above ground from LiDAR point clouds; GPS provides labels. No IMU required._


## Table of Contents
- [Overview](#overview)
- [Key Features](#key-features)
- [Repository Structure](#repository-structure)
- [Data](#data)
- [Installation & Environment](#installation--environment)
- [Areas for Further Research](#areas-for-further-research)

## Overview
**Goal:** Estimate drone altitude using LiDAR geometry and supervised regression.  
**Approach:** Clean scan → RANSAC ground plane → compact features → tree-based regressor → evaluate vs GPS.  
**Why it matters:** Works without IMU; fast, interpretable, and robust.


## Key Features
- RANSAC ground-plane fitting (`z = a x + b y + c`)
- Strong altitude proxy: distance from sensor origin to plane
- Compact feature set (plane params, residuals, z-distribution, density)
- Baseline model: RandomForest (LightGBM optional)
- Metrics: MAE / RMSE; time-series predictions


## Repository Structure
├── final_project_dted.tif
├── main.ipynb
├── functions.py
├── mapping.py
├── requirements.txt
└── README.md


## Data 

### Core Dataset (LiDAR and GPS data)
* The core data set comes from the MUN-RFL dataset located at https://mun-frl-vil-dataset.readthedocs.io/en/latest/index.html# 
* The core data set is labelled as 'quarryq' on the MUN-RFL website, and downloads as 'flight_dataset2.bag'
* The download link for the core data set is: https://drive.google.com/file/d/1_pN_kRbYmPEgHbCybr3uG9bV7LMtG_HC/view?usp=drive_link

### DTED Data
1. Open the https://earthexplorer.usgs.gov webpage.
2. Toward the bottom of the search options on the left side of the webpage, click on "Circle", then enter the mean lat/long values from the GPS data derived from the '/fix' topic in the website fields titled "Center Latitude" and "Center Longitude" Latitude: 47.480326, Longitude: -53.008661
3. Enter '189' in the "Radius" field, with the default value of 'meters' and click 'Apply'.
4. Now a red circle will appear over satellite data of an old quarry.
5. Toward the top of the search menu on the left side of the screen, click on the "Data Sets" tab.
6. Look in the accordion menue (with stacked '+' signs), and open the 'Digital Elevation' option.
7. Look for the '+ SRTM' option and expand it.
8. Click the checkbox next to 'SRTM 1 Arc-Second Global'
9. Toward the bottom of the menu, click the 'Results' button.
10. Look for the download option, which is a green downward pointing arrow, and click it.
11. Three grey 'Download' buttons will appear, click the one labelled 'DTED 1 Arc-second (24.78 MiB)'.
12. Select your desired download location, the migrate the file to your working directory. For this project, the file must be named 'final_project_dted.tif'

## Installation & Environment
* This project was completed using python 3.12.3
* See requirements.txt file for list of packages
* The main.ipynb notebook contains a code block which uses 'gdown' and cell magic to download the 'flight_dataset2.bag' file to the project working directory.
* The repo contains a copy of the DTED data

## Areas for Further Research
* Adding data from an inertial measurement unit (IMU) would likely improve accuracy. 
* Feature engineering a time-based (lag) predictor, as the current state of a drone is often related to a past state.
* Create interaction features
    * LiDAR-DTED difference 
* Advanced hyperparameter tuning
    * Bayesian Optimization: uses the results of previous trials to determine the set of hyperparameters to try next.
* Try Gradient Boost Machines, which can be more accurate than random forest for tabular data
* Try a neural network; even a simple NN with a few dense layers might capture the non-linear relationships better than random forest. 
