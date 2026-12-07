"""
Class list read from a configuration file, for datasets other than Mr Potato Head (strategy A, 3 December 2026).

classes.py and labels.py keep the Mr Potato Head classes unchanged, so its results stay reproducible.
This module gives the same labelling functions for any list of labels: they are copies of the functions
in labels.py, with the class list passed as a parameter instead of read from classes.py.
To be merged with classes.py and labels.py later, with a regression check on both datasets.
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .labels import load_annotation

BACKGROUND_LABEL = "background"


def load_class_names(labels_path):
    """Class names from a labels file (one label per line), with background first (index 0)."""
    labels = Path(labels_path).read_text().split()
    assert BACKGROUND_LABEL not in labels, "background is added here, it must not be in the labels file"
    assert len(labels) == len(set(labels)), "duplicate labels in the labels file"
    return [BACKGROUND_LABEL] + labels


def check_annotation(image_path, json_path, class_names):
    """Same checks as labels.check_annotation: both files exist, same size, every label in class_names."""
    image_path, json_path = Path(image_path), Path(json_path)
    assert image_path.exists(), f"Missing image: {image_path}"
    assert json_path.exists(), f"Missing annotation: {json_path}"

    annotation = load_annotation(json_path)
    with Image.open(image_path) as img:
        assert (img.width, img.height) == (annotation["imageWidth"], annotation["imageHeight"]), \
            f"Image/annotation size mismatch in {json_path.stem}"

    annotated = {shape["label"] for shape in annotation["shapes"]}
    unknown = annotated - set(class_names)
    assert not unknown, f"Unknown labels in {json_path.stem}: {unknown}"
    return annotated


def rasterize_annotation(json_path, use_labels, target_size, class_names):
    """
    Same as labels.rasterize_annotation, with the class list as a parameter.
    Each pixel holds a class index (0 = background, not annotated) or the ignore id len(class_names)
    (polygons whose label is not in use_labels). Polygons are drawn from largest to smallest,
    so a part on top of another always wins, whatever the order in the JSON file.
    """
    ignore_id = len(class_names)
    annotation = load_annotation(json_path)

    pixel_map = np.zeros((annotation["imageHeight"], annotation["imageWidth"]), dtype=np.uint8)
    shapes = sorted(annotation["shapes"], key=lambda s: Polygon(s["points"]).area, reverse=True)

    for shape in shapes:
        assert shape.get("shape_type", "polygon") == "polygon", f"Non-polygon shape in {Path(json_path).stem}"
        label = shape["label"]
        value = class_names.index(label) if label in use_labels else ignore_id
        points = np.round(np.array(shape["points"])).astype(np.int32)
        cv2.fillPoly(pixel_map, [points], int(value))

    return cv2.resize(pixel_map, target_size, interpolation=cv2.INTER_NEAREST)


def patch_label_grid(pixel_map, patch_size, min_coverage, ignore_id):
    """
    Same as labels.patch_label_grid, with the ignore id as a parameter.
    - class label : the most frequent class is not background and covers >= min_coverage of the patch
    - background  : the patch is 100% unannotated
    - ignored     : everything else (mixed boundary patches, ignored polygons)
    Returns the label grid (h_patches, w_patches) and the per-class pixel fractions.
    """
    H, W = pixel_map.shape
    h_p, w_p = H // patch_size, W // patch_size
    blocks = (pixel_map[:h_p * patch_size, :w_p * patch_size]
              .reshape(h_p, patch_size, w_p, patch_size)
              .transpose(0, 2, 1, 3)
              .reshape(h_p, w_p, -1))

    fractions = np.stack([(blocks == i).mean(axis=-1) for i in range(ignore_id + 1)], axis=-1)
    majority = fractions.argmax(axis=-1)
    majority_fraction = fractions.max(axis=-1)

    labels = np.full((h_p, w_p), ignore_id, dtype=np.int32)
    labels[fractions[..., 0] == 1.0] = 0
    is_class = (majority != 0) & (majority != ignore_id) & (majority_fraction >= min_coverage)
    labels[is_class] = majority[is_class]
    return labels, fractions



def confusion_matrix(gt_labels, pred_labels, n_classes, ignore_id):
    """
    Same as metrics.confusion_matrix, with the number of classes and the ignore id as parameters.
    (n_classes, n_classes) patch counts of one frame: rows = ground truth, columns = prediction.
    Ignored ground-truth patches (ignore_id) are skipped.
    """
    valid = gt_labels != ignore_id
    codes = n_classes * gt_labels[valid] + pred_labels[valid]
    return np.bincount(codes, minlength=n_classes ** 2).reshape(n_classes, n_classes)