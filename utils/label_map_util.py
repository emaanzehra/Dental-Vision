"""Label map utility functions for TensorFlow Object Detection."""

def load_labelmap(label_map_path):
    """Load label map from a pbtxt file."""
    label_map = {}
    try:
        with open(label_map_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                line = line.strip()
                if line.startswith('id:'):
                    current_id = int(line.split(':')[1])
                elif line.startswith('name:'):
                    name = line.split("'")[1] if "'" in line else line.split('"')[1]
                    label_map[current_id] = name
    except Exception as e:
        print(f"Warning: Could not load label map: {e}")
    return label_map


def convert_label_map_to_categories(label_map, max_num_classes=None, use_display_name=True):
    """Convert label map to category list."""
    categories = []
    for key, value in label_map.items():
        cat = {'id': key, 'name': value, 'display_name': value}
        categories.append(cat)
    return categories


def create_category_index(categories):
    """Create category index from categories list."""
    category_index = {}
    for cat in categories:
        category_index[cat['id']] = cat
    return category_index
