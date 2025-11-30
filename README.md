Hi! My name is Kairu Liu and I am a second year engineering student at the university of Toronto. Below is
a simple guide on how to run my code. This file should contain 4 .py files and 2 datasets (.csv file)
(and probably a few plots of my data aswell as joblib files to store my ML parameters). 

The 4 files are as follows: 
egg_price_predictor_NN.py (NN implementation - depreciated)
egg_price_predictor_3models.py (worked, tested dataset_extended on 3 models)
predict_future.py (failed)
egg_price_predictor_linear.py (linear regression model which performed the best)
dataset_extended.csv (extended dataset with data from 1985 - 2025 used to train models)
dataset.csv (original dataset I used from original files)

egg_price_predictor_NN contains a deep learning implementation using neural networks which yielded an extremely low accuracy.  However, I believe this code to be a decent implementation and that the dataset I trained it on was poor. Either way, this method would not have been as efficient as the other implementations and was soon scrapped. 

egg_price_predictor_3models.py contains 3 seperate implementations of ML models on my dataset (dataset_extended.csv) which  were Linear Regression, Random Forest, aswell as XGBoost. Out of the 3 models, Linear Regression performed the best, as such I created a seperate file egg_price_predictor_linear.py which serves as the main script for training my final egg price prediction model. 

That being said, I spent quite a bit of time developing predict_future.py because it was a method which I thought
could be used to predict the price of eggs in 5 to 10 years from now, however there is a technical component which
I missed, I kept it in case there may be some usability in the code. The goal was to train my model on sp500 data,
and then use future sp500 data (which is more predictable than any of the other training parameters), to predict
the future prices of eggs. However this methodology did not work, because for a model to predict the future it requires, all of the original input parameters. 

After training and validating the linear regression model, I did a feature input analysis, which I then used in our recommendation. 

Here is the citation for an additional sp500 data I used to train my model: https://www.macrotrends.net/2324/sp-500-historical-chart-data 

That's about it. I hope you enjoy going through it! 
