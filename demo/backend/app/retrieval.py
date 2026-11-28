"""
Retrieval functions of src/my_labeling.py, ported unchanged.

my_labeling.py imports matplotlib and holds the interactive menu, so the API does not import it.
The logic below is a line-by-line copy (ranking, scores and tie order included);
tests/test_api.py checks it against the originals whenever matplotlib is installed.
Here ``images`` is a list of catalogue ids: the functions only zip it with the predictions.
"""
from __future__ import annotations


def retrieval_by_color(images, color_preds, query_colors, color_percentages=None, return_scores=False):
    query_colors = [c.lower() for c in (query_colors if isinstance(query_colors, list) else [query_colors])]
    result = []
    for i, (img, labels) in enumerate(zip(images, color_preds)):
        labels_lower = [c.lower() for c in labels]
        match_indices = [j for j, c in enumerate(labels_lower) if c in query_colors]
        if match_indices:
            if color_percentages:
                match_score = sum(color_percentages[i][j] for j in match_indices)
            else:
                match_score = 1
            result.append((img, match_score))
    result.sort(key=lambda x: x[1], reverse=True)
    return result if return_scores else [img for img, _ in result]


def retrieval_by_shape(images, shape_preds, query_shape, shape_votes=None, return_scores=False):
    result = []
    for i, (img, label) in enumerate(zip(images, shape_preds)):
        if label == query_shape:
            score = shape_votes[i] if shape_votes else 1
            result.append((img, score))
    result.sort(key=lambda x: x[1], reverse=True)
    return result if return_scores else [img for img, _ in result]


def retrieval_combined(images, shape_preds, color_preds, query_shape, query_colors,
                       shape_votes=None, color_percentages=None, return_scores=False):
    query_colors = [c.lower() for c in (query_colors if isinstance(query_colors, list) else [query_colors])]
    result = []
    for i, (img, shape_label, color_labels) in enumerate(zip(images, shape_preds, color_preds)):
        if shape_label != query_shape:
            continue
        color_labels_lower = [c.lower() for c in color_labels]
        match_indices = [j for j, c in enumerate(color_labels_lower) if c in query_colors]
        if not match_indices:
            continue
        shape_score = shape_votes[i] if shape_votes else 1
        if color_percentages:
            color_score = sum(color_percentages[i][j] for j in match_indices)
        else:
            color_score = 1
        combined_score = (shape_score + color_score) / 2
        result.append((img, combined_score))
    result.sort(key=lambda x: x[1], reverse=True)
    return result if return_scores else [img for img, _ in result]
