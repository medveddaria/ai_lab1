import pandas as pd
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv("bigmart_data.csv")

empval = df.isnull()
print(f"\nEmpty values before:\n{empval.sum()}") 

size_percentage = df['Outlet_Size'].value_counts(normalize=True) * 100 #распределение размеров в магазине
print('\n', size_percentage)

Item_Weight_median = df['Item_Weight'].median()
Outlet_Size_mode = df['Outlet_Size'].mode()[0]

df['Item_Weight'] = df['Item_Weight'].fillna(Item_Weight_median)#заполняем пропуски
df['Outlet_Size'] = df['Outlet_Size'].fillna(Outlet_Size_mode)

empval = df.isnull()
print(f"\nEmpty values after:\n{empval.sum()}")

size_percentage = df['Outlet_Size'].value_counts(normalize=True) * 100
print('\n', size_percentage)

scaler = MinMaxScaler()#нормализация данных
number_columns = ['Item_Weight', 'Item_Visibility', 'Item_MRP', 'Item_Outlet_Sales', 'Outlet_Establishment_Year']
df[number_columns] = scaler.fit_transform(df[number_columns])

Item_Weight_median_norm = df['Item_Weight'].median()
print(f'\nItem_Weight_median: {Item_Weight_median}\nItem_Weight_median afte normalization: {Item_Weight_median_norm}\n')

transform_columns = ['Item_Fat_Content', 'Item_Type', 'Outlet_Identifier', 'Outlet_Size', 'Outlet_Location_Type', 'Outlet_Type']
df = pd.get_dummies(df, columns=transform_columns)
print(len(df.columns.tolist()))


df.to_csv("processed_bigmart_data.csv", index=False)
