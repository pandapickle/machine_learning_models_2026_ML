import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import(
    mean_absolute_error, mean_squared_error, r2_score
)
np.random.seed(56)
area = np.random.randint(500,3000,30)
price = (0.005*(area**2))+(0.2*area)+5+np.random.normal(0,40,len(area))
df = pd.DataFrame({
    'Area':area,
    'Price':price
})
print(df.describe())
print("---Null Values---")
print(df.isnull().sum())
print("---Duplicated Values---")
print(df.duplicated().sum())
plt.figure(figsize=(8,5))
plt.scatter(df['Area'],df['Price'],color="blue",alpha=0.6,label='Actual Data')
plt.xlabel('Area')
plt.ylabel('Price')
plt.title('House Area vs House Price')
plt.legend()
plt.grid(True)
plt.show()
X=df[['Area']]
y=df['Price']
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=45)
plt.figure(figsize=(8,10))
plt.scatter(X_test,y_test,color='black',alpha=0.6,label='True Data')
X_plot = pd.DataFrame(np.linspace(X.min(),X.max(),300),columns=['Area'])
degrees = [2,3,4]
result = []
for degree in degrees:
    model = make_pipeline(PolynomialFeatures(degree=degree),LinearRegression())
    model.fit(X_train,y_train)
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test,y_pred)
    mse = mean_squared_error(y_test,y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test,y_pred)
    result.append({
        'Degree' : degree,
        'MAE':mae,
        'MSE':mse,
        'RMSE':rmse,
        'R2':r2
    })
    y_plot = model.predict(X_plot)
    plt.plot(X_plot,y_plot,alpha=0.4,label=f"{degree}")
plt.title("Comparing Degrees in Polynomial Regression")
plt.xlabel("Area")
plt.ylabel("Price")
plt.legend()
plt.grid(True)
plt.show()
result_df = pd.DataFrame(result)
print(result_df.to_string(index=False))
best_row = result_df.loc[result_df['R2'].idxmax()]
best_degree = int(best_row['Degree'])
best_model = make_pipeline(PolynomialFeatures(degree=best_degree),LinearRegression())
best_model.fit(X_train,y_train)
new_house = pd.DataFrame({
    'Area':[2000]
})
new_pred = best_model.predict(new_house)[0]
print(new_pred)