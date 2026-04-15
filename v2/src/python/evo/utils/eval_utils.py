def iou(lst1: list, lst2: list):
    intersection = set(lst1).intersection(lst2)
    return len(intersection) / (len(lst1) + len(lst2) - len(intersection))
