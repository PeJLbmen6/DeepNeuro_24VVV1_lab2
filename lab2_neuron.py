# -*- coding: utf-8 -*-
"""
Created on Mon Feb 22 21:30:32 2025

@author: AM4
"""

# Попробуем обучить один нейрон на задачу классификации двух классов

import pandas as pd # библиотека pandas нужна для работы с данными
import matplotlib.pyplot as plt # matplotlib для построения графиков
import numpy as np # numpy для работы с векторами и матрицами

# Считываем данные 
# df = pd.read_csv('https://archive.ics.uci.edu/ml/'
#     'machine-learning-databases/iris/iris.data', header=None)

df = pd.read_csv('data.csv')


# смотрим что в них
print(df.head())

#Задание 2
y = df.iloc[:, 4].values
y = np.where(y == "Iris-setosa", 1, -1)

# три признака вместо двух (столбцы 0, 2, 3)
X = df.iloc[:, [0, 2, 3]].values  # длина чашелистика, длина лепестка, ширина лепестка

# Функция нейрона: w0 + w1*x1 + w2*x2 + w3*x3
def neuron(w, x):
    # w[0] — bias, w[1], w[2], w[3] — веса для трёх признаков
    if (w[1]*x[0] + w[2]*x[1] + w[3]*x[2] + w[0]) >= 0:
        return 1
    else:
        return -1

# Проверка на одном примере (произвольные начальные веса)
w = np.array([0, 0.1, 0.4, -0.2])
print('Ответ нейрона для 1-го примера:', neuron(w, X[0]))

# Обучение
np.random.seed(42)  # для воспроизводимости
w = np.random.random(4)  # теперь 4 элемента: bias + 3 веса
eta = 0.01
w_iter = []  # сохраняем историю весов

for xi, target, j in zip(X, y, range(X.shape[0])):
    predict = neuron(w, xi)
    # обновляем bias
    w[0] += eta * (target - predict)
    # обновляем веса для признаков (w[1], w[2], w[3])
    w[1:] += (eta * (target - predict)) * xi
    # сохраняем каждое 10-е состояние весов
    if j % 10 == 0:
        w_iter.append(w.tolist())

# Подсчёт ошибок на всей выборке
sum_err = 0
for xi, target in zip(X, y):
    predict = neuron(w, xi)
    sum_err += (target - predict) / 2
print("Всего ошибок:", sum_err)
print("Итоговые веса (w0, w1, w2, w3):", w)


# 3D-диаграмма рассеяния двух классов
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

# Красные точки — Iris-setosa (y==1), синие — Iris-versicolor (y==-1)
ax.scatter(X[y==1, 0], X[y==1, 1], X[y==1, 2], color='red', marker='o', label='setosa')
ax.scatter(X[y==-1, 0], X[y==-1, 1], X[y==-1, 2], color='blue', marker='x', label='versicolor')


# Уравнение плоскости: w0 + w1*x + w2*y + w3*z = 0  => z = -(w0 + w1*x + w2*y)/w3
x_vals = np.linspace(X[:,0].min(), X[:,0].max(), 10)
y_vals = np.linspace(X[:,1].min(), X[:,1].max(), 10)
xx, yy = np.meshgrid(x_vals, y_vals)
if abs(w[3]) > 1e-6:  # чтобы не было деления на ноль
    zz = -(w[0] + w[1]*xx + w[2]*yy) / w[3]
    ax.plot_surface(xx, yy, zz, alpha=0.3, color='green', label='разделяющая плоскость')


ax.legend()
plt.show()



