"""قارئ الخلية حسب اللغة: خلية رمادية -> أفضل 3 مرشحين [(حرف, score)]."""
from .reader import classify, extract_letter
from .similar_letters import refine


def latin(cell):
    mask = extract_letter(cell)
    return refine(mask, classify(mask))


def get(lang):
    if lang == "ar":
        from .arabic import read_cell
        return read_cell
    return latin
