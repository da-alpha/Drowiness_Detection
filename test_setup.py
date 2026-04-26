import os
train_path = 'data/train'
for class_name in os.listdir(train_path):
    class_dir = os.path.join(train_path, class_name)
    if os.path.isdir(class_dir):
        print(f"{class_name}: {len(os.listdir(class_dir))} images")