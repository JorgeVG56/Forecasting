import pandas
import numpy
import matplotlib.pyplot as pyplot
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense


train = pandas.read_csv('Dataset/train.csv')

# Sorted by center_id -> meal_id -> week
# For each center and each meal show the weekly orders
train = train.sort_values(['center_id', 'meal_id', 'week'])

# Traning with total orders by week (ignoring type of meal) in each center
# Each center has 145 weeks * 77 centers
trainCenter = train.groupby(['center_id', 'week'])['num_orders'].sum().reset_index()

# Scale 
scaler = MinMaxScaler()
trainCenter['num_orders_scaled'] = scaler.fit_transform(trainCenter[['num_orders']])

def create_sequences(data, window_size):
    x, y = [], []
    for i in range(len(data) - window_size):
        x.append(data[i : i + window_size])
        y.append(data[i + window_size])
    return numpy.array(x), numpy.array(y)

window_size = 10
x_all, y_all = [], []

for center_id, group in trainCenter.groupby('center_id'):
    group = group.sort_values('week')
    data = group['num_orders_scaled'].values

    x, y = create_sequences(data, window_size)

    x_all.append(x)
    y_all.append(y)

x_all = numpy.concatenate(x_all)
y_all = numpy.concatenate(y_all)

# 80 train / 20 test
split = int(len(x_all) * 0.8)
x_train, x_test = x_all[:split], x_all[split:]
y_train, y_test = y_all[:split], y_all[split:]

x_train = x_train.reshape(x_train.shape[0], window_size, 1)
x_test = x_test.reshape(x_test.shape[0], window_size, 1)

model = Sequential([
    LSTM(64, activation = 'relu', input_shape = (window_size, 1)),
    Dense(1)
])

model.compile(
    optimizer = 'adam',
    loss = 'mse'
)

history = model.fit(
    x_train, y_train,
    epochs = 50,
    batch_size = 32,
    validation_data = (x_test, y_test)
)

center_to_plot = 55
window_size = 10

center_data = trainCenter[trainCenter['center_id'] == center_to_plot].sort_values('week')
real_weeks = center_data['week'].values
real_orders = center_data['num_orders'].values
scaled_data = center_data['num_orders_scaled'].values

predicted_scaled = []

for i in range(window_size, len(scaled_data)):
    window = scaled_data[i - window_size : i].reshape(1, window_size, 1)
    pred = model.predict(window, verbose = 0)[0][0]
    predicted_scaled.append(pred)

predicted_orders = scaler.inverse_transform(
    numpy.array(predicted_scaled).reshape(-1, 1)
).flatten()

predicted_weeks = real_weeks[window_size:]

future_window = scaled_data[-window_size:].tolist()
future_preds = []

for i in range(5):
    x_input = numpy.array(future_window[-window_size:]).reshape(1, window_size, 1)
    pred = model.predict(x_input, verbose = 0)[0][0]
    future_preds.append(pred)
    future_window.append(pred)

future_orders = scaler.inverse_transform(
    numpy.array(future_preds).reshape(-1, 1)
).flatten()

last_week = real_weeks[-1]
future_weeks = numpy.arange(last_week + 1, last_week + 6)

pyplot.figure(figsize = (14, 6))

pyplot.plot(real_weeks, real_orders, 
         label = 'Real orders', 
         color = 'steelblue', 
         linewidth = 1.5)

pyplot.plot(predicted_weeks, predicted_orders, 
         label = 'Predicted orders', 
         color = 'orange', 
         linewidth = 1.5,
         linestyle = '--')

pyplot.plot(future_weeks, future_orders, 
         label = 'Future forecast (5 weeks)', 
         color = 'red', 
         linewidth = 2,
         linestyle = '--')

pyplot.axvline(x = last_week, color = 'gray', linestyle = ':', linewidth = 1.5, label = 'Forecast start')

pyplot.title(f'Center {center_to_plot} — Real vs Predicted Orders')
pyplot.xlabel('Week')
pyplot.ylabel('Total Orders')
pyplot.legend()
pyplot.tight_layout()
pyplot.show()