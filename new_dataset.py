import os
import json
import random
import cv2
import numpy as np
from skimage.measure import label
from tqdm import tqdm

# ---------------- CONFIGURATION -----------------
ORIG_ROOT = "/home/wicomai/UAV_dataset/combined_uav"           
PANOPTIC_ROOT = "/home/wicomai/UAV_dataset/coco_panoptic_dataset"           

FOLDER_SPLITS = ["train", "val", "test"]         

CLASS_NAMES = [
    "background",
    "class1",
    "class2",
]
NUM_CLASSES = len(CLASS_NAMES)

CATEGORIES = [
    {"id": i, "name": cls, "supercategory": "none"} for i, cls in enumerate(CLASS_NAMES)
]

MAX_INSTANCES_PER_IMAGE = 10  # absolute max
MIN_INSTANCES_PER_IMAGE = 3   # minimum objects per image

random.seed(42)

# ---------------- UTILITIES -----------------
def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def extract_instances(mask):
    instance_mask = np.zeros_like(mask, dtype=np.uint16)
    instance_id = 1
    for class_id in range(1, NUM_CLASSES):
        class_mask = (mask == class_id).astype(np.uint8)
        labeled = label(class_mask)
        for inst in np.unique(labeled):
            if inst == 0:
                continue
            instance_mask[labeled == inst] = instance_id
            instance_id += 1
    return instance_mask

def extract_object_cutout(image, semantic_mask, instance_mask, inst_id):
    ys, xs = np.where(instance_mask == inst_id)
    if ys.size == 0 or xs.size == 0:
        return None
    y_min, y_max = ys.min(), ys.max()
    x_min, x_max = xs.min(), xs.max()
    obj_img = image[y_min:y_max+1, x_min:x_max+1]
    obj_mask = (instance_mask[y_min:y_max+1, x_min:x_max+1] == inst_id).astype(np.uint8) * 255
    class_id = semantic_mask[ys[0], xs[0]]
    return obj_img, obj_mask, class_id

def paste_object(background_img, background_sem_mask, background_inst_mask,
                 obj_img, obj_mask, class_id, new_instance_id):
    H, W = background_img.shape[:2]
    h, w = obj_img.shape[:2]
    if W - w <= 0 or H - h <= 0:
        return background_img, background_sem_mask, background_inst_mask
    x_offset = random.randint(0, W - w)
    y_offset = random.randint(0, H - h)
    mask_bool = obj_mask > 0
    for c in range(3):
        background_img[y_offset:y_offset+h, x_offset:x_offset+w, c][mask_bool] = obj_img[:, :, c][mask_bool]
    background_sem_mask[y_offset:y_offset+h, x_offset:x_offset+w][mask_bool] = class_id
    background_inst_mask[y_offset:y_offset+h, x_offset:x_offset+w][mask_bool] = new_instance_id
    return background_img, background_sem_mask, background_inst_mask

def create_panoptic_coco_json(panoptic_dir, categories, images_info, annotations_info):
    json_obj = {
        "images": images_info,
        "annotations": annotations_info,
        "categories": categories
    }
    output_path = os.path.join(panoptic_dir, "annotations_panoptic.json")
    with open(output_path, "w") as f:
        json.dump(json_obj, f)
    print(f"Saved COCO panoptic JSON annotations at: {output_path}")

# ---------------- PASS 1: BUILD GLOBAL OBJECT POOL -----------------
def build_global_object_pool():
    print("Collecting object cutouts from dataset...")
    global_pool = []
    for split in FOLDER_SPLITS:
        orig_label_dir = os.path.join(ORIG_ROOT, "labels", split)
        for root, dirs, files in os.walk(orig_label_dir):
            for file in files:
                if not file.endswith(".png"):
                    continue
                mask_path = os.path.join(root, file)
                semantic_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if semantic_mask is None:
                    continue
                base_name = os.path.splitext(file)[0].replace("_mask", "")

                # find original image
                found_img_path = None
                for cls_name in os.listdir(os.path.join(ORIG_ROOT, "input", split)):
                    for mod in ["infrared", "visible"]:
                        candidate_jpg = os.path.join(ORIG_ROOT, "input", split, cls_name, mod, base_name + ".jpg")
                        candidate_png = os.path.join(ORIG_ROOT, "input", split, cls_name, mod, base_name + ".png")
                        if os.path.exists(candidate_jpg):
                            found_img_path = candidate_jpg
                            break
                        elif os.path.exists(candidate_png):
                            found_img_path = candidate_png
                            break
                    if found_img_path:
                        break
                if not found_img_path:
                    continue

                original_img = cv2.imread(found_img_path)
                if original_img is None:
                    continue

                instance_mask = extract_instances(semantic_mask)
                for inst_id in np.unique(instance_mask):
                    if inst_id == 0:
                        continue
                    cutout = extract_object_cutout(original_img, semantic_mask, instance_mask, inst_id)
                    if cutout:
                        global_pool.append(cutout)
    print(f"Total objects collected: {len(global_pool)}")
    return global_pool

# ---------------- PASS 2: CREATE NEW COMPOSITE DATASET -----------------
def create_panoptic_dataset(global_pool):
    images_info = []
    annotations_info = []

    for split in FOLDER_SPLITS:
        target_img_dir = os.path.join(PANOPTIC_ROOT, "input", split)
        target_label_img_dir = os.path.join(PANOPTIC_ROOT, "panoptic_labels", split, "images")
        ensure_dir(target_img_dir)
        ensure_dir(target_label_img_dir)

        orig_input_dir = os.path.join(ORIG_ROOT, "input", split)
        # we'll just use original backgrounds (could also use blank backgrounds)
        for cls_name in os.listdir(orig_input_dir):
            for mod in ["infrared", "visible"]:
                mod_dir = os.path.join(orig_input_dir, cls_name, mod)
                if not os.path.isdir(mod_dir):
                    continue
                for img_name in os.listdir(mod_dir):
                    img_path = os.path.join(mod_dir, img_name)
                    base_name = os.path.splitext(img_name)[0]
                    bg_img = cv2.imread(img_path)
                    if bg_img is None:
                        continue

                    H, W = bg_img.shape[:2]
                    sem_mask = np.zeros((H, W), dtype=np.uint8)
                    inst_mask = np.zeros((H, W), dtype=np.uint16)

                    num_objects = random.randint(MIN_INSTANCES_PER_IMAGE, MAX_INSTANCES_PER_IMAGE)
                    paste_objects = random.sample(global_pool, min(num_objects, len(global_pool)))

                    new_instance_id = 1
                    for obj_img, obj_mask, cls_id in paste_objects:
                        bg_img, sem_mask, inst_mask = paste_object(
                            bg_img, sem_mask, inst_mask,
                            obj_img, obj_mask, cls_id, new_instance_id
                        )
                        new_instance_id += 1

                    out_img_path = os.path.join(target_img_dir, base_name + ".png")
                    out_sem_path = os.path.join(target_label_img_dir, base_name + "_sem.png")
                    out_inst_path = os.path.join(target_label_img_dir, base_name + "_inst.png")

                    cv2.imwrite(out_img_path, bg_img)
                    cv2.imwrite(out_sem_path, sem_mask)
                    cv2.imwrite(out_inst_path, inst_mask)

                    segments_info = []
                    for inst_id in np.unique(inst_mask):
                        if inst_id == 0:
                            continue
                        cat_id = int(sem_mask[inst_mask == inst_id][0])
                        segments_info.append({
                            "id": int(inst_id),
                            "category_id": cat_id,
                            "area": int(np.sum(inst_mask == inst_id)),
                            "iscrowd": 0
                        })

                    images_info.append({
                        "id": base_name,
                        "file_name": base_name + ".png",
                        "height": H,
                        "width": W,
                    })
                    annotations_info.append({
                        "image_id": base_name,
                        "file_name": base_name + "_panoptic.png",
                        "segments_info": segments_info
                    })

    create_panoptic_coco_json(PANOPTIC_ROOT, CATEGORIES, images_info, annotations_info)
    print("Panoptic dataset creation complete!")

# ---------------- MAIN -----------------
if __name__ == "__main__":
    pool = build_global_object_pool()
    create_panoptic_dataset(pool)
