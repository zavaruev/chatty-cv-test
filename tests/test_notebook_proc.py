import cv2
import numpy as np

from chattylib import notebook_proc as nb


def test_normalize_text_symbols():
    assert nb.normalize_text("7 × 8 = 54") == "7*8=54"
    assert nb.normalize_text("9÷3=3") == "9:3=3"
    assert nb.normalize_text("7 − 2 = 5") == "7-2=5"
    assert nb.normalize_text("7 – 2 = 5") == "7-2=5"
    assert nb.normalize_text("3 x 4 = 12") == "3*4=12"
    assert nb.normalize_text("3 · 4 = 12") == "3*4=12"


def test_parse_correct_addition():
    t, ok = nb.parse_and_check("30+40=70")
    assert t == "30+40=70" and ok == 1


def test_parse_wrong_answer():
    t, ok = nb.parse_and_check("7*8=54")
    assert t == "7*8=54" and ok == 0


def test_parse_division_is_integer():
    assert nb.parse_and_check("56:8=7")[1] == 1
    assert nb.parse_and_check("56:8=8")[1] == 0


def test_parse_no_equals_or_garbage():
    assert nb.parse_and_check("1+2")[1] == 0
    assert nb.parse_and_check("abc")[1] == 0
    assert nb.parse_and_check("1+2=x")[1] == 0
    assert nb.parse_and_check("__import__=1")[1] == 0


def test_ink_mask_keeps_strokes_drops_paper():
    img = np.full((200, 300, 3), 255, np.uint8)
    cv2.line(img, (20, 100), (280, 100), (200, 80, 20), 3)   # dark blue pen (BGR)
    m = nb.ink_mask(img)
    assert m[100, 150] > 0
    assert m[10, 10] == 0


def test_ink_mask_removes_vertical_margin_rule():
    img = np.full((400, 400, 3), 250, np.uint8)
    cv2.line(img, (300, 0), (300, 399), (150, 150, 220), 2)   # long red rule
    m = nb.ink_mask(img)
    assert (m[:, 298:303] > 0).sum() < 20


def test_segment_lines_three_rows():
    m = np.zeros((320, 260), np.uint8)
    for y in [50, 150, 250]:
        cv2.putText(m, "12+34=46", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 255, 3)
    lines = nb.segment_lines(m)
    assert len(lines) == 3
    assert lines[0][0] < lines[1][0] < lines[2][0]


def test_segment_lines_empty():
    assert nb.segment_lines(np.zeros((100, 100), np.uint8)) == []


def test_deskew_recovers_rotation():
    m = np.zeros((300, 400), np.uint8)
    cv2.putText(m, "8*7=56", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 255, 3)
    M = cv2.getRotationMatrix2D((200, 150), 6.0, 1.0)
    rot = cv2.warpAffine(m, M, (400, 300))
    a = nb.deskew(rot)
    assert abs(a + 6.0) < 2.0


def test_prepare_sheet_end_to_end():
    img = np.full((480, 640, 3), 250, np.uint8)
    for y in [100, 200, 300]:
        cv2.putText(img, "3+4=7", (60, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (180, 60, 20), 3)
    dimg, mask, lines = nb.prepare_sheet(img)
    assert dimg.shape == img.shape and mask.shape == img.shape[:2]
    assert len(lines) == 3
