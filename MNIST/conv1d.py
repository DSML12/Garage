import tensorflow as tf
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense

mnist=tf.keras.datasets.mnist
(x_train,y_train),(x_test,y_test)=mnist.load_data()
shape = x_train.shape
x_train = x_train.reshape(shape[0], 28*28)

def build_model(input_shape=(28*28, )):
    inputs = tf.keras.Input(shape=input_shape)

    x = Dense(64, activation='relu')(inputs)
    x = Dense(10, activation='softmax')(x)

    model = tf.keras.Model(inputs=inputs, outputs=x)
    return model

model = build_model()
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.fit(x_train, y_train, epochs=5, batch_size=16)
shape = x_test.shape
x_test = x_test.reshape(shape[0], 28*28)
model.evaluate(x_test, y_test)

##############################################################################
#                                  Conv1D                                    #
##############################################################################

import tensorflow as tf
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense

mnist=tf.keras.datasets.mnist
(x_train,y_train),(x_test,y_test)=mnist.load_data()
shape = x_train.shape
x_train = x_train.reshape(shape[0], 28*28)
x_train = x_train.reshape(shape[0], 28*28, 1) #shape = (60,000, 784, 1)

def build_model(input_shape=(28*28, 1)):
    inputs = tf.keras.Input(shape=input_shape)

    x = Conv1D(64, 3, activation='relu')(inputs)
    x = MaxPooling1D(2)(x)
    x = Conv1D(32, 3, activation='relu')(x)
    x = MaxPooling1D(2)(x)
    x = Flatten()(x)
    x = Dense(10, activation='softmax')(x)

    model = tf.keras.Model(inputs=inputs, outputs=x)
    return model

model = build_model()
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.fit(x_train, y_train, epochs=5, batch_size=16)
shape = x_test.shape
x_test = x_test.reshape(shape[0], 28*28)
x_test = x_test.reshape(shape[0], 28*28, 1) #shape = (10,000, 784, 1)
model.evaluate(x_test, y_test)

##############################################################################
#                                  Conv1D                                    #
##############################################################################
import tensorflow as tf
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense

mnist=tf.keras.datasets.mnist
(x_train,y_train),(x_test,y_test)=mnist.load_data()
shape = x_train.shape #shape = (60,000, 28, 28)

def build_model(input_shape=(28, 28)):
    inputs = tf.keras.Input(shape=input_shape)

    x = Conv1D(64, 3, activation='relu')(inputs)
    x = MaxPooling1D(2)(x)
    x = Conv1D(32, 3, activation='relu')(x)
    x = MaxPooling1D(2)(x)
    x = Flatten()(x)
    x = Dense(10, activation='softmax')(x)

    model = tf.keras.Model(inputs=inputs, outputs=x)
    return model

model = build_model()
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.fit(x_train, y_train, epochs=5, batch_size=16)
model.evaluate(x_test, y_test)

##############################################################################
#                                    LSTM                                    #
##############################################################################
import tensorflow as tf
from tensorflow.keras.layers import LSTM, Flatten, Dense

mnist=tf.keras.datasets.mnist
(x_train,y_train),(x_test,y_test)=mnist.load_data()
shape = x_train.shape
x_train = x_train.reshape(shape[0], 28*28)
x_train = x_train.reshape(shape[0], 28*28, 1)

def build_model(input_shape=(28*28, 1)):
    inputs = tf.keras.Input(shape=input_shape)

    x = LSTM(128, activation='relu', return_sequences=True)(inputs)
    x = LSTM(64, activation='relu')(x)
    x = Flatten()(x)
    x = Dense(10, activation='softmax')(x)

    model = tf.keras.Model(inputs=inputs, outputs=x)
    return model

model = build_model()
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.fit(x_train, y_train, epochs=5, batch_size=16)
shape = x_test.shape
x_test = x_test.reshape(shape[0], 28*28)
x_test = x_test.reshape(shape[0], 28*28, 1) #shape = (10,000, 784, 1)
model.evaluate(x_test, y_test)


##############################################################################
#                                    LSTM                                    #
##############################################################################
import tensorflow as tf
from tensorflow.keras.layers import LSTM, Flatten, Dense

mnist=tf.keras.datasets.mnist
(x_train,y_train),(x_test,y_test)=mnist.load_data()
shape = x_train.shape

def build_model(input_shape=(28, 28)):
    inputs = tf.keras.Input(shape=input_shape)

    x = LSTM(128, activation='relu', return_sequences=True)(inputs)
    x = LSTM(64, activation='relu')(x)
    x = Flatten()(x)
    x = Dense(10, activation='softmax')(x)

    model = tf.keras.Model(inputs=inputs, outputs=x)
    return model

model = build_model()
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.fit(x_train, y_train, epochs=5, batch_size=16)
model.evaluate(x_test, y_test)

