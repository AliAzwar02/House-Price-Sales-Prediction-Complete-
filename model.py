#!/usr/bin/env python
# coding: utf-8

# In[2]:


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
import joblib


# In[4]:


df=pd.read_csv('Data_updated.csv')


# In[16]:


X=df.drop(columns=['Price_house'])
y=df['Price_house']
X_train, X_test, y_train, y_test=train_test_split(X,y,test_size=20,random_state=42)


# In[24]:


knn=KNeighborsRegressor(n_neighbors=3)
knn.fit(X_train,y_train)
y_pred=knn.predict(X_test)

mae=mean_absolute_error(y_test,y_pred)
print(f"Mean Absolute Error (MAE): {mae}")
mse=mean_squared_error(y_test,y_pred)
print(f"Mean Square Error (MSE): {mse}")
rmse=np.sqrt(mse)
print(f"Root Mean Square Error (RMSE): {mae}")
r2=r2_score(y_test,y_pred)
print(f"R-squared (R²): {r2}")
mape = mean_absolute_percentage_error(y_test, y_pred)
print(f"Mean Absolute Percentage Error (MAPE): {mape}")


# In[25]:


joblib.dump(knn,'knn_model.pkl')


# In[26]:


model=joblib.load('knn_model.pkl')

