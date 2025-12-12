#BradV7.4
import numpy as np
import random
import os
import csv
from mpl_toolkits.basemap import Basemap
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import math
import urllib.request
import json
import re
import io
from google.cloud import storage
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Input, Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt




lat_min = 24.7433195#Coordinates of the US
lat_max = 49.3457868
lon_min = -124.7844079
lon_max = -66.9513812
x_boxes = 10 #Number of boxes i want in each direction
y_boxes = 10
box_width = (lon_max - lon_min) / x_boxes #The size of each box
box_height = (lat_max - lat_min) / y_boxes
#Boxes that are outside of the mainland US but still within the box of cordinates have to be removed so that th AI cant guess there
outside = [[0,0], [1,0], [2,0], [3,0], [4,0],  [5,0], [6,0], [8,0], [9,0], [0,1], [1,1], [2,1], [3,1], [5,1], [6,1], [6,9], [7,8], [7,9], [8,1], [8,8], [8,9], [9,1], [0,1], [8,1], [9,1], [9,2], [9,9], [0,2], [1,2], [2,2], [8,2], [0,3], [8,3],  [9,3], [9,4], [9,5], [9,6]]



storage_client = storage.Client.from_service_account_json('/Users/jamesswinburn/Documents/Documents/Computer_Science/DIA/Coursework/COMP_4105_code/googlecloudbucket.json') #Where the information on accessing the google buket is stored on the computer
bucket_name = 'street_view_api' #Name of the bucket where the photos will be 
bucket = storage_client.bucket(bucket_name)



def latlon_to_grid(lat, lon):
    x = int((lon - lon_min) / box_width) #Convert the longitude to grid coordinates
    y = int((lat - lat_min) / box_height)
    if [x, y] in outside or x < 0 or y < 0 or x >= x_boxes or y >= y_boxes: #Makes sure that the coordinates are within the bounds of the grid
        return None, None  #If there not make the lat and long none so the image can be skipped, dosnt create errors and no potential divide by 0 errors
    return x, y




def preprocess_images(bucket, prefix='streetview_USA/'): #The folders name that contains all the images
    images, labels = [], []
    for blob in bucket.list_blobs(prefix=prefix): #Itterates through the images in the bucket they are called blobs as they stand for Binary large object, it is needed for the google cloud storage api at points so we will be reffering to all the images as blobs for now
        match = re.search(r"(\d+\.\d+)_([-\d]+\.\d+)", blob.name) #Uses Regex to search through the names in the bucket and find coordinates
        if match:
            lat, lon = map(float, match.groups()) 
            grid_x, grid_y = latlon_to_grid(lat, lon) #Converts the coordinates to grid possitions
            if grid_x is not None:
                img_data = blob.download_as_string() #the image data is downloaded as a byte string
                img = Image.open(io.BytesIO(img_data)).resize((224, 224)) #The image is resizes to the size that the bot expects
                images.append(np.array(img) / 255.0) #Converts it to a numpy array
                labels.append(grid_y * x_boxes + grid_x) #Adds the lable to the lables list
    return np.array(images), tf.keras.utils.to_categorical(labels, num_classes=x_boxes*y_boxes)




#Building the AI a convolutional neural network was chosen as it is good for image recognition
def build_model():
    base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet', pooling='avg') #Uses the MobileNetV2 model as the base model it is a lightweight deep neuarl network that is good for image recognition
    #Removes the top output leyer so it can just be used as a feature extractor include top. loads some weights pre-trained on Imagenet so has some orrigional weights, pooling is the average pooling
    base_model.trainable = False  #Stops the weightings from being changed during training to keep the knowlage it has from the IMage net dataset, gave better results
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = base_model(inputs, training=False)
    x = Dense(512, activation='relu')(x) #Adds 512 dense leyers to the model
    x = Dropout(0.2)(x) #Uses a dropout of 0.2 to reduce overfitting
    outputs = Dense(x_boxes*y_boxes, activation='softmax')(x) #makes the final leyer of the model the same number of "neurons" as the number of boxes to chose from so one neuron per box
    model = Model(inputs, outputs)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy']) #Uses adam which is good for deep learning, categorical cross entropy as it is a classification problem and accuracy as the metric to be used
    return model






images, labels = preprocess_images(bucket) #Loads the pre processes the images
model = build_model() #Builds the model to work
model.summary()
early_stopping = EarlyStopping(monitor='val_loss', patience=5, verbose=1, restore_best_weights=True) #Stops the modle early if the validation loss doesnt improve after 5 epochs
model.fit(images, labels, batch_size=64, epochs=25, validation_split=0.2, callbacks=[early_stopping]) #Reduced batch size to stop crashing, change the number epochs

#Saves the model to the file specified on the computer
model_save_path = '/Users/jamesswinburn/Documents/Documents/Computer_Science/DIA/Coursework/AI_bot/Bots/brad/BradV7.4.keras'
model.save(model_save_path)




def plot_history(history, model_name):
    plt.figure(figsize=(14, 7))
    
    #accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.yscale('log')
    plt.legend()
    
    #loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    #Save
    plt.savefig(f'{model_name}_training_validation.png')
    plt.show()

#After model fitting
history = model.fit(images, labels, batch_size=64, epochs=25, validation_split=0.2, callbacks=[early_stopping])

#Plot
plot_history(history, 'BradV7.4')