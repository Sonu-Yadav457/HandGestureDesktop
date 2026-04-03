import pandas as pd

df = pd.read_csv('gesture_data.csv', header=None)
print(df.shape) # Check the shape of the DataFrame to ensure data is loaded correctly
print(df.head()) # Print the first few rows of the DataFrame to verify the data format
print(df[42].value_counts()) # Check the distribution of labels in the dataset to ensure all classes are represented