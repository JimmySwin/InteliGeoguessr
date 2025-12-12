import numpy as np
import tensorflow as tf
from PIL import Image
import sys
import matplotlib.pyplot as plt
from mpl_toolkits.basemap import Basemap
from matplotlib.patches import Polygon

# Model and image paths
MODEL_PATH = '/Users/jamesswinburn/Documents/Documents/Computer_Science/DIA/Coursework/COMP_4105_code/Bots/brad/BradV7.4.keras' #The path to the saved AI Model
IMAGE_PATH = sys.argv[1]  #takes what is put into the command line and makes it the image path



x_boxes = 10 #Set the number of boxes in the x and y possitions
y_boxes = 10
LAT_MIN, LAT_MAX = 24.396308, 49.384472
LON_MIN, LON_MAX = -125.00165, -66.93457 #Set the coordinates of the USA
box_width = (LON_MAX - LON_MIN) / x_boxes #Calculate the box width and heights for the accuracy predictions
box_height = (LAT_MAX - LAT_MIN) / y_boxes
#This next bit is writen so that boxes that are entirely outisde the boarders of the USA arent permitted to be included so we dont get a prediction in the water
outside = [[0,0], [1,0], [2,0], [3,0], [4,0],  [5,0], [6,0], [8,0], [9,0], [0,1], [1,1], [2,1], [3,1], [5,1], [6,1], [6,9], [7,8], [7,9], [8,1], [8,8], [8,9], [9,1], [0,1], [8,1], [9,1], [9,2], [9,9], [0,2], [1,2], [2,2], [8,2], [0,3], [8,3],  [9,3], [9,4], [9,5], [9,6]]

def load_model(path):
    return tf.keras.models.load_model(path) #Loades the model that asked for in the command line

def preprocess_image(image_path, target_size=(224, 224)): #Pre process function, sets up the function to expect 224, 224 size image which is typical for neural networks
    img = Image.open(image_path).resize(target_size) #Opnes up the image and resizes it to the expected size
    img_array = np.array(img) / 255.0 #Machine learning works with numbers not images so converts the image into a number array to send to the bot
    img_array = np.expand_dims(img_array, axis=0) #Turns the 3D array into a 4D one so that the model can be trained, the 1 is the number of images, the 224, 224 is the size of the image.
    return img_array

def predict_coordinates(model, image):
    probabilities = model.predict(image).flatten()#passes the preprocessed image to the model and gets the probabilities of each box. Flatten reshapes the model to a 1D array for easier prosessing
    expected_x, expected_y = 0, 0
    total_probability = 0
    for y in range(y_boxes):
        for x in range(x_boxes): #Itterate over each box
            if [x, y] not in outside: #If the box isnt outsde the US from the box's stated earlier
                index = y * x_boxes + x
                prob = probabilities[index]
                expected_x += x * prob
                expected_y += y * prob
                total_probability += prob
    if total_probability == 0: #If the probability is 0 then it changes it all to none so no errors can be thrown and so no deviding by 0 is done
        return None, None, [] 
    expected_x /= total_probability #Deviding the probability that the image is in each box by the total probability gives the weighted coordinates
    expected_y /= total_probability
    lat = LAT_MIN + (LAT_MAX - LAT_MIN) * (expected_y / y_boxes)
    lon = LON_MIN + (LON_MAX - LON_MIN) * (expected_x / x_boxes) #Calculates the final location to predict from all the weighted coordinates
    return lat, lon, probabilities

def create_plot(lat_p, lon_p, prediction):
    plt.figure(figsize=(24,12)) #initialises matplotlibto create an image
    map = Basemap(projection='mill', llcrnrlon=LON_MIN, llcrnrlat=LAT_MIN, urcrnrlon=LON_MAX, urcrnrlat=LAT_MAX) #Uses Basemap to create a map that starts at the coordinates of the USA
    map.drawmapboundary(fill_color='deepskyblue') #sets the oceans to blue 
    map.drawcountries() #Draws the countrys on
    map.fillcontinents(color='limegreen', lake_color='deepskyblue') #Sets the colour of the land and lakes
    map.drawcoastlines()
    centers = [0 for _ in range(x_boxes*y_boxes)] #Sets the centers for each box so the dot can be drawn
    for i in range(x_boxes):
        for j in range(y_boxes):
            confidence = prediction[j*x_boxes+i] #Locates the conficence score for each box
            x_orig = box_width * i
            y_orig = box_height * j #Calculates the geographical boundaries of each box
            x_offset = box_width * (i+1)
            y_offset = box_height * (j+1)
            lons = [LON_MIN+x_orig, LON_MIN+x_offset, LON_MIN+x_offset, LON_MIN+x_orig] #Creates the corners for each box
            lats = [LAT_MIN+y_orig, LAT_MIN+y_orig, LAT_MIN+y_offset, LAT_MIN+y_offset]
            centers[j*x_boxes+i] = [sum(lats)/4, sum(lons)/4] #Calculates the centre of each box
            x, y = map(lons, lats) #Converts to the map coordinates
            xy = list(zip(x,y))
            poly = Polygon(xy, fill=True, linewidth=2, facecolor='black', alpha=confidence, edgecolor='black') #creates the box's and sets the opaque level to how confidnet the bot is that the image is from there
            plt.gca().add_patch(poly)#Adds the confidence rectangles to the image
    x, y = map(lon_p, lat_p) #Converts the maps long and lat to x and y
    map.plot(x, y, marker='o', color='m', zorder=10, markersize=10)#Adds the point onto the map, o for circle, m for magenta size 10 and order above the other things on the plot
    plt.show() #Show the plot

def main(image_path):
    model = load_model(MODEL_PATH) #Load the image form the path that is given
    image = preprocess_image(image_path) #Call the pre processing function on the image
    lat, lon, prediction = predict_coordinates(model, image) #Predict the coordinates
    print(f"Predicted coordinates: Latitude {lat:.6f}, Longitude {lon:.6f}") #Print the predicted coordinates
    create_plot(lat, lon, prediction) #Show the visualsation

if __name__ == "__main__": #The function to run the whole syatem
    if len(sys.argv) != 2:
        print("Usage: python script_name.py <path_to_image>")
        sys.exit(1)
    main(IMAGE_PATH)
