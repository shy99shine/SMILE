from PIL import Image
import os

def create_white_images(output_path, num_images=10, image_size=(256, 256)):
    os.makedirs(output_path, exist_ok=True)  # Create directory if it doesn't exist
    for i in range(num_images):
        # Create a new white image
        white_image = Image.new('RGB', image_size, (255, 255, 255))
        # Save the image with a unique filename
        file_path = os.path.join(output_path, f'white_image_{i + 1}.jpg')
        white_image.save(file_path)
        print(f'Saved {file_path}')

# Specify the output directory
output_directory = r'/home/labuser1/Desktop/selected_tiles4testing/val/IHC'  # Change this to your desired path
create_white_images(output_directory)