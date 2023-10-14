##############################################################################
import tensorflow as tf
mnist=tf.keras.datasets.mnist
(x_train,y_train),(x_test,y_test)=mnist.load_data()
shape = x_train.shape
x_train = x_train.reshape(shape[0], 28*28)
x_train = x_train.reshape(shape[0], 28*28, 1) #shape = (60,000, 784, 1)

model = tf.keras.Sequential([
  tf.keras.layers.Conv1D(64, 3, input_shape=(28*28, 1), activation='relu'),
  tf.keras.layers.MaxPooling1D(2),
  tf.keras.layers.Conv1D(32, 3, activation='relu'),
  tf.keras.layers.MaxPooling1D(2),
  tf.keras.layers.Flatten(),
  tf.keras.layers.Dense(10, activation='softmax')
])
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.fit(x_train, y_train, epochs=5, batch_size=16)
model.evaluate(x_test, y_test)

##############################################################################
import tensorflow as tf
mnist=tf.keras.datasets.mnist
(x_train,y_train),(x_test,y_test)=mnist.load_data()
shape = x_train.shape #shape = (60,000, 28, 28)

model = tf.keras.Sequential([
  tf.keras.layers.Conv1D(64, 3, input_shape=(28,28), activation='relu'),
  tf.keras.layers.MaxPooling1D(2),
  tf.keras.layers.Conv1D(32, 3, activation='relu'),
  tf.keras.layers.MaxPooling1D(2),
  tf.keras.layers.Flatten(),
  tf.keras.layers.Dense(10, activation='softmax')
])
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.fit(x_train, y_train, epochs=5, batch_size=16)
model.evaluate(x_test, y_test)

##############################################################################
import tensorflow as tf
mnist=tf.keras.datasets.mnist
(x_train,y_train),(x_test,y_test)=mnist.load_data()
shape = x_train.shape
x_train = x_train.reshape(shape[0], 28*28)
x_train = x_train.reshape(shape[0], 28*28, 1)

model = tf.keras.Sequential([
  tf.keras.layers.LSTM(128, activation='relu', return_sequences=True, input_shape=(28*28, 1)), #1 pixel sequence
  tf.keras.layers.LSTM(64, activation='relu'),
  tf.keras.layers.Flatten(),
  tf.keras.layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.fit(x_train, y_train, epochs=5, batch_size=16)
model.evaluate(x_test, y_test)

##############################################################################
import tensorflow as tf
mnist=tf.keras.datasets.mnist
(x_train,y_train),(x_test,y_test)=mnist.load_data()
shape = x_train.shape

model = tf.keras.Sequential([
  tf.keras.layers.LSTM(128, activation='relu', return_sequences=True, input_shape=(28, 28)),
  tf.keras.layers.LSTM(64, activation='relu'),
  tf.keras.layers.Flatten(),
  tf.keras.layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.fit(x_train, y_train, epochs=5, batch_size=16)
model.evaluate(x_test, y_test)
