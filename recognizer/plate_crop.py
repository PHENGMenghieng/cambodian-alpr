def number_region(plate):
    """plate: cropped plate image (numpy array, HxW or HxWx3).
    Returns the part that holds the registration number (like 2BG-4068).

    Wide plate (two columns): Khmer + province on the left, number on the right.
    Tall plate (three rows):  Khmer on top, number in the middle, English name below.
    The tools and the pipeline both use this one function, so they always agree.
    """
    h, w = plate.shape[:2]
    if w / h >= 2.2:
        return plate[int(h * 0.05):int(h * 0.95), int(w * 0.38):]
    return plate[int(h * 0.28):int(h * 0.88)]