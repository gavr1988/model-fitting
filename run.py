#Overfit is when there is high variance - tells you every single detail of the training data - very zig zaggy
#Underfit is when there is high bias - tells you nothing about the training data - very straight line - it is unrealistic
#Optimal is when there is balance - finds the sweet spot - generalises well to unseen data - not too zig zaggy and not too straight line
#The goal of this is to show what is going on behind the scenes of underfit, overfit and optimal models and how to find the sweet spot for your model


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression #model for underfit
from sklearn.tree import DecisionTreeRegressor #model for overfit
from sklearn.metrics import mean_squared_error

np.random.seed (42)

temperatures = np.sort (np.random.uniform (10, 35, 100)) #generate 100 random days worth of data to train our model on
revenue = 100 + 10 * temperatures - 0.2 * (temperatures ** 2) + np.random.normal (0,5,100) #generate revenue data based on temperature with some noise

df = pd.DataFrame ({'Temperature': temperatures, 'Revenue': revenue}) #create a dataframe with the temperature and revenue data
# determining the features and target variable (X and Y)
x = df[['Temperature']] # feature variable

y = df['Revenue'] # target variable

x_temp, x_test, y_temp, y_test = train_test_split (x, y, test_size = 0.2, random_state = 42) #split the data into training (80%) and testing sets this will help us to evaluate the model performance on unseen data whilst leaving some data for training the model (20%)

x_train, x_val, y_train, y_val = train_test_split (x_temp, y_temp, test_size = 0.25, random_state = 42) #split the training data into training (60%) and validation sets (20%) this will help us to evaluate the model performance on unseen data whilst leaving some data for training the model (60%)

#underfit model is the simple linear regression model prediction
model_underfit = LinearRegression ()
#training the data
model_underfit.fit (x_train, y_train)
#predicting the revenue outcome 
pred_underfit_val = model_underfit.predict (x_val)

#Overfit model is the simple linear regression model prediction
model_overfit = DecisionTreeRegressor (max_depth = None, random_state = 42)
#training the data
model_overfit.fit (x_train, y_train)
#predicting the revenue outcome 
pred_overfit_val = model_overfit.predict (x_val)

#Optimal model is the simple linear regression model prediction
model_optimal = DecisionTreeRegressor (max_depth = 3, random_state = 42)
#training the data
model_optimal.fit (x_train, y_train)
#predicting the revenue outcome 
pred_optimal_val = model_optimal.predict (x_val)

#Now to check the performances of models by looking at the root mean square error 
# RMSE= root mean squared error - this tells us how far off our revenue predictions are from the actual values
# #the lower the rmse the better the model is performing
rmse_under = np.sqrt (mean_squared_error (y_val, pred_underfit_val))
rmse_over = np.sqrt (mean_squared_error (y_val, pred_overfit_val))
rmse_opt = np.sqrt (mean_squared_error (y_val, pred_optimal_val))

#Print Model 1
print (f"Model 1: The Underfit Model:  {rmse_under:.2f}")
print (f"Model 2: The Overfit Model:  {rmse_over:.2f}")
print (f"Model 3: The Optimal Model:  {rmse_opt:.2f}")

#final predictions on the test set to see how well the models generalise to unseen data
final_preds = model_optimal.predict (x_test)
final_rmse = np.sqrt (mean_squared_error (y_test, final_preds))
print (f"Final RMSE:  {final_rmse:.2f}")

#when would we need to use this
#come up with questions
#concept of underfitting and overfitting and optimal fitting is important to understand when building machine learning models. It helps in selecting the right model complexity and avoiding issues that can arise from using models that are too simple or too complex.

#questions for Jubril:
#x values is what we change so what we are trying to predict the outcome of
#y values is what we measure so what we are trying to predict!

#the underfit model - far to simple to capture the pattern in the data - so nothing can be drawn from it?
#the overfit model - far too complex to see any pattern int he data - so nothing can be drawn from it as its too hard to interpre
#the optima model - its the one closest to the rms (so therefore the actual data) - so we can draw conclusions from it e.g. it gets hotter - people buy more ice cream - so we can use this to predict future revenue based on temperature

#not entirely sure why we are doing that revenue calculation

# why do we split the data twice? - we split the data twice to create a training set, a validation set, and a test set. The training set is used to train the model, the validation set is used to tune the model and select the best hyperparameters, and the test set is used to evaluate the final model's performance on unseen data. This helps to prevent overfitting and ensures that the model generalizes well to new data.



