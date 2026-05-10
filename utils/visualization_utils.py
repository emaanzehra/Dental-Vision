"""Visualization utilities for object detection."""

import numpy as np
import cv2


def visualize_boxes_and_labels_on_image_array(image, boxes, classes, scores, category_index,
                                              min_score_thresh=0.5, use_normalized_coordinates=True,
                                              line_thickness=8):
    """Draw boxes and labels on image."""
    if not isinstance(image, np.ndarray):
        raise TypeError('image must be a numpy array')
    
    image_pil = image.copy()
    height, width = image.shape[:2]
    
    for i in range(len(boxes)):
        if scores[i] > min_score_thresh:
            box = boxes[i]
            
            if use_normalized_coordinates:
                ymin, xmin, ymax, xmax = box
                (left, right, top, bottom) = (xmin * width, xmax * width,
                                             ymin * height, ymax * height)
            else:
                (left, right, top, bottom) = box
            
            left, right, top, bottom = int(left), int(right), int(top), int(bottom)
            
            # Draw rectangle
            cv2.rectangle(image_pil, (left, top), (right, bottom), (0, 255, 0), line_thickness)
            
            # Add label
            if int(classes[i]) in category_index:
                class_name = category_index[int(classes[i])]['name']
                display_str = '{}: {}%'.format(class_name, int(100*scores[i]))
                cv2.putText(image_pil, display_str, (left, top - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    return image_pil
