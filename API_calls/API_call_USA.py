from google.cloud import storage
import requests
import random



storage_client = storage.Client.from_service_account_json('/Users/jamesswinburn/Documents/Documents/Computer_Science/DIA/Coursework/COMP_4105_code/googlecloudbucket.json') #Where the information on accessing the google buket is stored on the computer
bucket_name = 'street_view_api' #Name of the bucket where the photos will be 
bucket = storage_client.bucket(bucket_name)


def generate_random_coordinates(num_images):
    coords = []
    for _ in range(num_images): #Generates a set of random coordinates within the US
        lat = random.uniform(24.396308, 49.384472)  #Latitude for mainland USA
        lon = random.uniform(-125.00165, -66.93457)  #Longitude for mainland USA
        coords.append((lat, lon))
    return coords


def upload_image_to_gcs(image_data, blob_name): #Blobs are Binary large object, it is needed for the google cloud storage api at points so we will be reffering to all the images as blobs for now
    blob = bucket.blob(blob_name)
    blob.upload_from_string(image_data, content_type='image/jpeg') #Uploads the image to GCS (Google cloud storage)
    print(f"Uploaded {blob_name} to GCS")


def check_streetview_metadata(lat, lon, api_key):
    metadata_url = f"https://maps.googleapis.com/maps/api/streetview/metadata?location={lat},{lon}&key={api_key}" #URL for the image
    metadata_response = requests.get(metadata_url) #gets the mettadata for the specified image to see if it is okay
    if metadata_response.status_code == 200: #Responce code 200 means a successfull request was made
        metadata = metadata_response.json() #Checks if status is filled
        return metadata['status'] == 'OK'
    return False




def download_streetview_images(coords, api_key):
    for i, (lat, lon) in enumerate(coords): #itterates over each pair of coordinates and enumirate tracks them by labeling them
        if check_streetview_metadata(lat, lon, api_key): #Function to check if there is any streetview data from this location 
            image_url = f"https://maps.googleapis.com/maps/api/streetview?size=600x400&location={lat},{lon}&key={api_key}" #URL for the image to check
            image_response = requests.get(image_url) #Makes a get request to get the image if there is an image avaliable
            if image_response.status_code == 200: #If successfull
                blob_name = f"test/{i}_{lat}_{lon}.jpg" #Uploads teh imaage to the google cloud storage bucket
                upload_image_to_gcs(image_response.content, blob_name)
        else:
            print(f"No Street View available for coordinates: {lat}, {lon}") #If no street view is avaliable it will print this message



#The script that compleates the process of downloading images from the google cloud storage bucket and uploading them to the bucket
if __name__ == "__main__": #Checks that the main script is being run
    API_KEY = "#API key removed"  #Put the API key here to call API's 
    NUM_IMAGES = 50000  #Look through 50,000 images, change for different numbers, dosnt return 50,000 images as lots get discarded for not having valid street view images
    coords = generate_random_coordinates(NUM_IMAGES) #Generate random coordinates to see if streetview is avaliable and if so get that image
    download_streetview_images(coords, API_KEY) #Downloads the streetview