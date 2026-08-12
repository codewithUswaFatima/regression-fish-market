


import matplotlib.pyplot as plt
import seaborn as sns 
color = sns.color_palette()
import numpy as np
import pandas as pd



data = pd.read_csv("fish_market.csv")
data.head()





data.head(30)




data.tail()




data.shape





data.tail(30)





data.sample()




data.head(5)  





data.info()




data.describe()





data.isnull().sum()




numeric_cols = data.select_dtypes(include=[np.number])
non_numeric_cols = data.select_dtypes(exclude=[np.number])




numeric_cols.fillna(numeric_cols.mean(), inplace=True)   




data = pd.concat([numeric_cols, non_numeric_cols], axis=1)





missing_values = data.isnull().sum()
print(missing_values)




data.shape




data.isnull().sum()





data.dropna(inplace=True)





missing_values = data.isnull().sum()
print(missing_values)




data.shape





data.shape




data.drop_duplicates(inplace=True)
data.shape





data.describe()





0.25-1.5*0.5





0.75 + 1.5 * 0.5





numeric_cols = data.select_dtypes(include=[np.number])



Q1 = numeric_cols.quantile(0.25)
Q3 = numeric_cols.quantile(0.75)
IQR = Q3 - Q1





data_cleaned = data[~((numeric_cols < (Q1 - 1.5 * IQR)) | (numeric_cols > (Q3 + 1.5 * IQR))).any(axis=1)]





plt.figure(figsize=(20, 6))





plt.figure(figsize=(20, 6))
plt.subplot(1, 2, 1) 
numeric_cols.boxplot()
plt.title("Before Outlier Removal")
  
plt.tight_layout()   





plt.figure(figsize=(20, 6))


plt.subplot(1, 2, 2)
data_cleaned.select_dtypes(include=[np.number]).boxplot()
plt.title("After Outlier Removal")

plt.tight_layout()
plt.show()




data_cleaned.shape





data_cleaned.head()





from sklearn.preprocessing import MinMaxScaler




numeric_cols = data.select_dtypes(include=[np.number])
non_numeric_cols = data.select_dtypes(exclude=[np.number])




scaler = MinMaxScaler()
scaled_numeric_data = scaler.fit_transform(numeric_cols)





scaled_numeric_df = pd.DataFrame(scaled_numeric_data, columns=numeric_cols.columns)





scaled_data = pd.concat([scaled_numeric_df, non_numeric_cols.reset_index(drop=True)], axis=1)





print(scaled_data.shape)
print()
print('*' * 60)
scaled_data.head()




from sklearn.preprocessing import StandardScaler





categorical_cols = data.select_dtypes(include=['object']).columns




data_dummies = pd.get_dummies(data, columns=categorical_cols, drop_first=True)





numeric_cols = data_dummies.select_dtypes(include=['number'])





scaler = StandardScaler()
scaled_numeric_data = scaler.fit_transform(numeric_cols)





scaled_numeric_data = pd.DataFrame(scaled_numeric_data, columns=numeric_cols.columns)


# **Final scaled data**

# In[187]:


scaled_data = scaled_numeric_data


# **Show shape and preview**

# In[188]:


print(scaled_data.shape)
print("\n" + "*" * 60)
scaled_data.head()


# # Multiple Linear Regression Workflow

# **Import Required Libraries**

# In[189]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


# **Encode Categorical Variables**

# In[190]:


data = pd.get_dummies(data, drop_first=True)


# **Define the Independent and Dependent Variables**

# In[191]:


data_encoded = pd.get_dummies(data, drop_first=True)


# In[192]:


X = data_encoded.drop('Width', axis=1)  
y = data_encoded['Width']              


# **Split the Data**

# In[193]:


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# **Train the Multiple Linear Regression Model**

# In[194]:


model = LinearRegression()
model.fit(X_train, y_train)


# **Predict and Evaluate**

# In[211]:


y_pred = model.predict(X_test)


mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Squared Error:", mse)
print("R-squared:", r2)


# **Coefficients and Intercept**

# In[196]:


coefficients = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])
print(coefficients)


# **Visualization (Actual vs Predicted)**

# In[197]:


plt.scatter(y_test, y_pred)
plt.xlabel("Actual Performance Index")
plt.ylabel("Predicted Performance Index")
plt.title("Actual vs Predicted")
plt.show()


# **Split the dataset into training and testing sets**

# In[198]:


X_train, X_test, y_train, y_test = train_test_split(X, y, 
                                                    test_size=0.2, 
                                                    random_state=42)


# **Check the shape of the feature matrix**

# In[199]:


X.shape 


# **Train a Linear Regression model**

# In[200]:


regressor = LinearRegression()
regressor.fit(X_train, y_train)


# **View the intercept (bias) of the model**

# In[201]:


regressor.intercept_


# **View the learned coefficients for each feature**

# In[202]:


regressor.coef_


# **Retrieve feature names from the dataset**

# In[203]:


feature_names = X.columns


# **Create a DataFrame of feature names and their corresponding coefficients**

# In[204]:


feature_names = X.columns
model_coefficients = regressor.coef_

coefficients_df = pd.DataFrame(data = model_coefficients, 
                              index = feature_names, 
                              columns = ['Coefficient value'])
print(coefficients_df)


# **Model Prediction and Results Display**

# In[205]:


y_pred = regressor.predict(X_test)


# In[206]:


results = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
print(results)


#  **Evaluation Metrics (MAE, MSE, RMSE)**

# In[207]:


mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print(f'Mean absolute error: {mae:.2f}')
print(f'Mean squared error: {mse:.2f}')
print(f'Root mean squared error: {rmse:.2f}')


# **R² Score (Manual Calculation)**

# In[208]:


actual_minus_predicted = sum((y_test - y_pred)**2)
actual_minus_actual_mean = sum((y_test - y_test.mean())**2)
r2 = 1 - actual_minus_predicted/actual_minus_actual_mean
print('R²:', r2)


# **R² Using Built-in .score() Method**

# In[209]:


regressor.score(X_test, y_test)


# In[210]:


regressor.score(X_train, y_train)


# In[ ]:





# In[ ]:




