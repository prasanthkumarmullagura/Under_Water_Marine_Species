import os
import glob
from PIL import Image, ImageDraw, ImageFont

def generate_sample_grid():
    base_dir = r"D:\Major\Marine_Project\dataset\train"
    classes = ["corals", "crabs", "dolphins", "eels", "jellyfish", "lobsters"]
    
    # 3x2 grid, each image 200x200
    img_size = 224
    padding = 10
    cols, rows = 3, 2
    grid_w = cols * img_size + (cols + 1) * padding
    grid_h = rows * img_size + (rows + 1) * padding + 40 # extra for text at bottom
    
    # create solid background
    grid_img = Image.new('RGB', (grid_w, grid_h), color=(30, 30, 30))
    draw = ImageDraw.Draw(grid_img)
    
    col_idx = 0
    row_idx = 0
    
    for cls in classes:
        folder = os.path.join(base_dir, cls)
        images = glob.glob(os.path.join(folder, "*.jpg"))
        if len(images) > 0:
            sample_path = images[0]
            try:
                img = Image.open(sample_path)
                img = img.resize((img_size, img_size))
            except Exception:
                img = Image.new('RGB', (img_size, img_size), color=(50, 50, 50))
                
            x = (img_size + padding) * col_idx + padding
            y = (img_size + padding) * row_idx + padding
            
            grid_img.paste(img, (x, y))
            
            # draw text
            draw.text((x + 10, y + img_size - 20), cls.upper(), fill=(255, 255, 255))
            
        col_idx += 1
        if col_idx >= cols:
            col_idx = 0
            row_idx += 1
            
    out_path = r"D:\Major\Marine_Project\class_samples.jpg"
    grid_img.save(out_path)
    print(f"Saved: {out_path}")

if __name__ == "__main__":
    generate_sample_grid()
