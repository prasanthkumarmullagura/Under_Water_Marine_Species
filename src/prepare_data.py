import os
import glob
import logging
import random
from PIL import Image
from sklearn.model_selection import train_test_split
import shutil

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def setup_directories(base_dir, classes):
    splits = ['train', 'val', 'test']
    for split in splits:
        for cls in classes:
            os.makedirs(os.path.join(base_dir, split, cls), exist_ok=True)

def random_rotation(img, max_angle=30):
    angle = random.uniform(-max_angle, max_angle)
    return img.rotate(angle, expand=False, fillcolor=(0, 0, 0))

def process_data():
    input_dir = r"D:\Major\Marine_Project\data"
    output_dir = r"D:\Major\Marine_Project\dataset"
    target_size = (666, 666) # explicitly resizes to 666x666 as requested by the user
    
    # 1. Discover the 23 dynamic directories
    classes = [d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d))]
    logging.info(f"Discovered {len(classes)} distinct classes in raw folder.")
    
    setup_directories(output_dir, classes)

    for cls in classes:
        logging.info(f"Processing class: {cls}")
        class_folder = os.path.join(input_dir, cls)
        
        # Get all valid image files in this class folder
        all_images = []
        for ext in ['*.[jJ][pP][gG]', '*.[jJ][pP][eE][gG]', '*.[pP][nN][gG]']:
            all_images.extend(glob.glob(os.path.join(class_folder, ext)))
            
        if not all_images:
            logging.warning(f"No images found for class: {cls}! Skipping.")
            continue
            
        # Split logic: 60% train, 10% val, 30% test using scikit-learn
        try:
            # First split 30% test and 70% remainder
            train_val_imgs, test_imgs = train_test_split(all_images, test_size=0.30, random_state=42)
            # The exact math: val is 10 parts of 100, which is 10/70 (~0.1428) of the remainder
            train_imgs, val_imgs = train_test_split(train_val_imgs, test_size=(0.10/0.70), random_state=42)
        except ValueError:
            logging.warning(f"Not enough images to perform perfect split for class: {cls}. Skipping this specific class.")
            continue
            
        splits = {
            'train': train_imgs,
            'val': val_imgs,
            'test': test_imgs
        }
        
        for split_name, filepaths in splits.items():
            for idx, img_path in enumerate(filepaths):
                try:
                    # Open original image
                    with Image.open(img_path) as image:
                        # Convert to RGB to prevent transparency/channel issues during CNN training
                        if image.mode != 'RGB':
                            image = image.convert('RGB')
                            
                        # Apply heavy augmentation ONLY to train set
                        if split_name == 'train' and random.random() > 0.5:
                            image = random_rotation(image, max_angle=45) 
                        
                        # Apply aggressive Resize to exactly 666x666 Geometry
                        image = image.resize(target_size, Image.Resampling.LANCZOS)
                        
                        # Save
                        save_name = f"{cls}_{idx}.jpg"
                        save_path = os.path.join(output_dir, split_name, cls, save_name)
                        image.save(save_path, "JPEG", quality=90)
                except Exception as e:
                    logging.warning(f"Failed to process image {img_path}: {e}")

    logging.info("Deep 666x666 Image Transformation and Splitting pipeline completed successfully.")

if __name__ == "__main__":
    process_data()
