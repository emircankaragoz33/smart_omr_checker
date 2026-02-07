import argparse
from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

# Page and layout constants (mm)
PAGE_WIDTH_MM = 210
PAGE_HEIGHT_MM = 297

BUBBLE_DIAMETER_MM = 6
BUBBLE_RADIUS_MM = BUBBLE_DIAMETER_MM / 2
BUBBLE_SPACING_MM = 3
QUESTION_GAP_MM = 5
ROW_HEIGHT_MM = BUBBLE_DIAMETER_MM + QUESTION_GAP_MM

COMPACT30_BUBBLE_DIAMETER_MM = 3.5
COMPACT30_BUBBLE_RADIUS_MM = COMPACT30_BUBBLE_DIAMETER_MM / 2
COMPACT30_BUBBLE_SPACING_MM = 1.0
COMPACT30_QUESTION_GAP_MM = 2.0
COMPACT30_ROW_HEIGHT_MM = COMPACT30_BUBBLE_DIAMETER_MM + COMPACT30_QUESTION_GAP_MM
COMPACT30_COLUMN_GAP_MM = 3.0

MARKER_SIZE_MM = 10
MARKER_OFFSET_MM = 5

CONTENT_MARGIN_MM = MARKER_OFFSET_MM + MARKER_SIZE_MM
DEFAULT_COLUMN_COUNT = 4
DEFAULT_QUESTION_COUNT = 80
CHOICE_LABELS = ["A", "B", "C", "D", "E"]

# New template (main.py) layout constants (mm)
TOP_PADDING_MM = 8
BOTTOM_PADDING_MM = 10

STUDENT_BOX_PADDING_MM = 6
GAP_AFTER_STUDENT_BOX_MM = 8
GRID_TOP_EXTRA_GAP_MM = 4

# Student ID bubble sizing (matches main.py)
ID_BUBBLE_DIAMETER_MM = 3.8
ID_DIGIT_SPACING_MM = 1.2

# Answer grid centering (matches main.py)
COLUMN_GAP_MM = 4

# Student ID grid is present in the template but answer reading does not depend on it.

PX_PER_MM = 10  # warp target resolution (about 254 DPI)


@dataclass
class OMRResult:
    student_id_digit: Optional[str]
    school_code_digit: Optional[str]
    booklet_type: Optional[str]
    answers: List[str]


def order_points(points: np.ndarray) -> np.ndarray:
    points = np.array(points, dtype="float32")
    s = points.sum(axis=1)
    diff = np.diff(points, axis=1)

    top_left = points[np.argmin(s)]
    bottom_right = points[np.argmax(s)]
    top_right = points[np.argmin(diff)]
    bottom_left = points[np.argmax(diff)]

    return np.array([top_left, top_right, bottom_right, bottom_left], dtype="float32")


def find_marker_centers(image: np.ndarray) -> List[Tuple[float, float]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_area = image.shape[0] * image.shape[1]
    min_area = image_area * 0.0005

    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) != 4:
            continue

        x, y, w, h = cv2.boundingRect(approx)
        ratio = w / float(h)
        if ratio < 0.8 or ratio > 1.2:
            continue

        extent = area / float(w * h)
        if extent < 0.7:
            continue

        center = (x + w / 2, y + h / 2)
        candidates.append((area, center))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [center for _, center in candidates[:4]]


def _find_square_centers(
    image: np.ndarray,
    min_area_ratio: float,
    max_count: int = 4,
) -> List[Tuple[float, float]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_area = image.shape[0] * image.shape[1]
    min_area = image_area * float(min_area_ratio)

    candidates: List[Tuple[float, Tuple[float, float]]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) != 4:
            continue

        x, y, w, h = cv2.boundingRect(approx)
        ratio = w / float(h)
        if ratio < 0.8 or ratio > 1.2:
            continue

        extent = area / float(w * h)
        if extent < 0.7:
            continue

        center = (x + w / 2, y + h / 2)
        candidates.append((area, center))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [center for _, center in candidates[:max_count]]


def _dst_points_mm_for_layout(layout: str, question_count: int, column_count: int) -> np.ndarray:
    if layout == "compact30":
        # Derived from main.py's compact30 placement:
        # Note: main.py uses PDF coordinates (origin bottom-left). OpenCV uses image coordinates
        # (origin top-left). We'll compute everything in mm-from-bottom first, then convert Y
        # to mm-from-top for the final dst points.
        content_top_from_bottom_mm = PAGE_HEIGHT_MM - (
            MARKER_OFFSET_MM + MARKER_SIZE_MM + TOP_PADDING_MM
        )
        grid_left_mm = CONTENT_MARGIN_MM
        bubble_strip_width_mm = 5 * COMPACT30_BUBBLE_DIAMETER_MM + 4 * COMPACT30_BUBBLE_SPACING_MM
        grid_total_width_mm = (
            column_count * bubble_strip_width_mm
            + (column_count - 1) * COMPACT30_COLUMN_GAP_MM
        )
        rows_required = int(math.ceil(question_count / float(column_count)))
        bubble_area_left_mm = grid_left_mm
        bubble_area_right_mm = grid_left_mm + grid_total_width_mm
        bubble_area_top_from_bottom_mm = content_top_from_bottom_mm
        bubble_area_bottom_from_bottom_mm = (
            bubble_area_top_from_bottom_mm
            - (rows_required - 1) * COMPACT30_ROW_HEIGHT_MM
            - COMPACT30_BUBBLE_DIAMETER_MM
        )

        anchor_square_size_mm = 6.0
        anchor_gap_mm = 2.0

        def y_from_bottom_to_top(y_from_bottom: float) -> float:
            return PAGE_HEIGHT_MM - y_from_bottom

        top_square_center_y_from_bottom = (
            bubble_area_top_from_bottom_mm + anchor_gap_mm + anchor_square_size_mm / 2
        )
        bottom_square_center_y_from_bottom = (
            bubble_area_bottom_from_bottom_mm - anchor_square_size_mm - anchor_gap_mm + anchor_square_size_mm / 2
        )

        tl = (
            bubble_area_left_mm - anchor_square_size_mm - anchor_gap_mm + anchor_square_size_mm / 2,
            y_from_bottom_to_top(top_square_center_y_from_bottom),
        )
        tr = (
            bubble_area_right_mm + anchor_gap_mm + anchor_square_size_mm / 2,
            y_from_bottom_to_top(top_square_center_y_from_bottom),
        )
        br = (
            bubble_area_right_mm + anchor_gap_mm + anchor_square_size_mm / 2,
            y_from_bottom_to_top(bottom_square_center_y_from_bottom),
        )
        bl = (
            bubble_area_left_mm - anchor_square_size_mm - anchor_gap_mm + anchor_square_size_mm / 2,
            y_from_bottom_to_top(bottom_square_center_y_from_bottom),
        )

        return np.array([tl, tr, br, bl], dtype="float32")

    return np.array(
        [
            [MARKER_OFFSET_MM + MARKER_SIZE_MM / 2, MARKER_OFFSET_MM + MARKER_SIZE_MM / 2],
            [
                PAGE_WIDTH_MM - MARKER_OFFSET_MM - MARKER_SIZE_MM / 2,
                MARKER_OFFSET_MM + MARKER_SIZE_MM / 2,
            ],
            [
                PAGE_WIDTH_MM - MARKER_OFFSET_MM - MARKER_SIZE_MM / 2,
                PAGE_HEIGHT_MM - MARKER_OFFSET_MM - MARKER_SIZE_MM / 2,
            ],
            [
                MARKER_OFFSET_MM + MARKER_SIZE_MM / 2,
                PAGE_HEIGHT_MM - MARKER_OFFSET_MM - MARKER_SIZE_MM / 2,
            ],
        ],
        dtype="float32",
    )


def warp_to_a4(
    image: np.ndarray,
    layout: str = "full",
    question_count: int = DEFAULT_QUESTION_COUNT,
    columns: int = DEFAULT_COLUMN_COUNT,
) -> Tuple[np.ndarray, np.ndarray]:
    # Primary: A4 corner markers (legacy, most robust if present)
    centers = find_marker_centers(image)
    if len(centers) >= 4:
        src_points = order_points(np.array(centers))
    else:
        # Fallback: use the 4 anchor squares around the bubble area (compact30)
        if layout != "compact30":
            raise ValueError("4 marker bulunamadı. Daha yüksek çözünürlükte tarayın.")

        anchor_centers = _find_square_centers(image, min_area_ratio=0.0002, max_count=4)
        if len(anchor_centers) < 4:
            raise ValueError("4 marker bulunamadı. Daha yüksek çözünürlükte tarayın.")
        src_points = order_points(np.array(anchor_centers))

    dst_points_mm = _dst_points_mm_for_layout(layout, question_count=question_count, column_count=columns)
    dst_points = dst_points_mm * PX_PER_MM

    output_size = (int(PAGE_WIDTH_MM * PX_PER_MM), int(PAGE_HEIGHT_MM * PX_PER_MM))
    matrix = cv2.getPerspectiveTransform(src_points, dst_points)
    warped = cv2.warpPerspective(image, matrix, output_size)

    return warped, matrix


def bubble_score(thresh: np.ndarray, center: Tuple[float, float], radius_mm: float) -> float:
    """Return a [0..1] fill score for a bubble using a circular mask.

    thresh is expected to be binary where filled pixels are 255 (we use THRESH_BINARY_INV).
    """

    # Use an inner mask to avoid counting the bubble outline as "filled".
    outer_radius_px = max(3, int(radius_mm * PX_PER_MM * 0.80))
    radius_px = max(2, int(outer_radius_px * 0.55))
    cx, cy = int(round(center[0])), int(round(center[1]))
    x0 = max(cx - radius_px, 0)
    y0 = max(cy - radius_px, 0)
    x1 = min(cx + radius_px + 1, thresh.shape[1])
    y1 = min(cy + radius_px + 1, thresh.shape[0])

    roi = thresh[y0:y1, x0:x1]
    if roi.size == 0:
        return 0.0

    mask = np.zeros(roi.shape, dtype=np.uint8)
    cv2.circle(
        mask,
        (min(radius_px, roi.shape[1] - 1), min(radius_px, roi.shape[0] - 1)),
        radius_px,
        255,
        -1,
    )
    masked = cv2.bitwise_and(roi, roi, mask=mask)
    denom = float(np.count_nonzero(mask))
    if denom <= 0:
        return 0.0
    return float(np.count_nonzero(masked)) / denom


def bubble_score_gray(gray: np.ndarray, center: Tuple[float, float], radius_mm: float) -> float:
    """Return a [0..1] fill score using grayscale intensities.

    Higher score means "more filled".
    We compare mean intensity inside the bubble (inner circle) with a surrounding ring
    to estimate background. This avoids counting the bubble outline as filled.
    """

    outer_r_px = max(4, int(radius_mm * PX_PER_MM * 0.95))
    inner_r_px = max(2, int(outer_r_px * 0.55))
    bg_inner_px = max(inner_r_px + 1, int(outer_r_px * 1.05))
    bg_outer_px = max(bg_inner_px + 1, int(outer_r_px * 1.55))

    cx, cy = int(round(center[0])), int(round(center[1]))
    x0 = max(cx - bg_outer_px, 0)
    y0 = max(cy - bg_outer_px, 0)
    x1 = min(cx + bg_outer_px + 1, gray.shape[1])
    y1 = min(cy + bg_outer_px + 1, gray.shape[0])

    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return 0.0

    rel_cx = cx - x0
    rel_cy = cy - y0

    inner_mask = np.zeros(roi.shape, dtype=np.uint8)
    cv2.circle(inner_mask, (rel_cx, rel_cy), inner_r_px, 255, -1)

    outer_mask = np.zeros(roi.shape, dtype=np.uint8)
    cv2.circle(outer_mask, (rel_cx, rel_cy), bg_outer_px, 255, -1)
    ring_mask = outer_mask.copy()
    cv2.circle(ring_mask, (rel_cx, rel_cy), bg_inner_px, 0, -1)

    inner_vals = roi[inner_mask > 0]
    ring_vals = roi[ring_mask > 0]
    if inner_vals.size == 0 or ring_vals.size == 0:
        return 0.0

    inner_mean = float(np.mean(inner_vals))
    bg_mean = float(np.mean(ring_vals))
    if bg_mean <= 1.0:
        return 0.0

    # Filled bubbles are darker than background.
    score = (bg_mean - inner_mean) / bg_mean
    return float(np.clip(score, 0.0, 1.0))


def _layout_values(layout: str) -> Tuple[float, float, float, float, float]:
    if layout == "compact30":
        return (
            COMPACT30_BUBBLE_DIAMETER_MM,
            COMPACT30_BUBBLE_RADIUS_MM,
            COMPACT30_BUBBLE_SPACING_MM,
            COMPACT30_ROW_HEIGHT_MM,
            COMPACT30_COLUMN_GAP_MM,
        )
    return (
        BUBBLE_DIAMETER_MM,
        BUBBLE_RADIUS_MM,
        BUBBLE_SPACING_MM,
        ROW_HEIGHT_MM,
        COLUMN_GAP_MM,
    )


def detect_answers(
    thresh: np.ndarray,
    question_count: int,
    column_count: int,
    layout: str = "full",
    gray: Optional[np.ndarray] = None,
) -> OMRResult:
    content_width_mm = PAGE_WIDTH_MM - 2 * CONTENT_MARGIN_MM
    bubble_diameter_mm, bubble_radius_mm, bubble_spacing_mm, row_height_mm, column_gap_mm = _layout_values(layout)
    bubble_strip_width_mm = 5 * bubble_diameter_mm + 4 * bubble_spacing_mm

    rows_required = int(math.ceil(question_count / float(column_count)))

    if layout == "compact30":
        # Match main.py compact30 placement: top-left anchored to content area
        content_top_from_bottom_mm = PAGE_HEIGHT_MM - (
            MARKER_OFFSET_MM + MARKER_SIZE_MM + TOP_PADDING_MM
        )
        grid_left_mm = CONTENT_MARGIN_MM
        grid_top_from_bottom_mm = content_top_from_bottom_mm
    else:
        content_top_from_bottom_mm = PAGE_HEIGHT_MM - (
            MARKER_OFFSET_MM + MARKER_SIZE_MM + TOP_PADDING_MM
        )

        id_row_stride_mm = ID_BUBBLE_DIAMETER_MM + ID_DIGIT_SPACING_MM
        student_box_height_mm = (
            STUDENT_BOX_PADDING_MM
            + 6
            + 10 * id_row_stride_mm
            + STUDENT_BOX_PADDING_MM
        )
        student_box_bottom_from_bottom_mm = content_top_from_bottom_mm - student_box_height_mm

        grid_top_from_bottom_mm = (
            student_box_bottom_from_bottom_mm - GAP_AFTER_STUDENT_BOX_MM - GRID_TOP_EXTRA_GAP_MM
        )

        grid_total_width_mm = column_count * bubble_strip_width_mm + (column_count - 1) * column_gap_mm
        grid_left_mm = CONTENT_MARGIN_MM + (content_width_mm - grid_total_width_mm) / 2

    # We can add student id / booklet parsing later. Keep placeholders for now.
    student_digit = None
    school_digit = None
    booklet_type = None

    if layout == "compact30":
        filled_threshold = 0.10
        ambiguity_ratio = 0.85
    else:
        filled_threshold = 0.18
        ambiguity_ratio = 0.88

    x_shift_mm = 0.0
    if layout == "compact30":
        pitch_mm = bubble_diameter_mm + bubble_spacing_mm
        candidate_shifts = [-1.0, 0.0, 1.0]

        def shift_quality(shift: float) -> float:
            quality = 0.0
            sample_questions = min(question_count, 25)
            sample_rows_required = int(math.ceil(sample_questions / float(column_count)))
            for col in range(column_count):
                col_start_mm = grid_left_mm + col * (bubble_strip_width_mm + column_gap_mm)
                for row in range(sample_rows_required):
                    question_number = col * sample_rows_required + row + 1
                    if question_number > sample_questions:
                        continue
                    row_top_from_bottom_mm = grid_top_from_bottom_mm - row * row_height_mm
                    bubble_center_from_bottom_mm = row_top_from_bottom_mm - bubble_radius_mm
                    bubble_center_y_mm = PAGE_HEIGHT_MM - bubble_center_from_bottom_mm

                    scores: List[float] = []
                    for choice_index in range(len(CHOICE_LABELS)):
                        center_x_mm = (
                            col_start_mm
                            + choice_index * pitch_mm
                            + bubble_radius_mm
                            + shift
                        )
                        center_px = (center_x_mm * PX_PER_MM, bubble_center_y_mm * PX_PER_MM)
                        if gray is not None:
                            scores.append(bubble_score_gray(gray, center_px, bubble_radius_mm))
                        else:
                            scores.append(bubble_score(thresh, center_px, bubble_radius_mm))
                    scores_sorted = sorted(scores, reverse=True)
                    if len(scores_sorted) >= 2:
                        quality += max(0.0, scores_sorted[0] - scores_sorted[1])
            return quality

        qualities = [(shift_quality(s), s) for s in candidate_shifts]
        qualities.sort(reverse=True, key=lambda item: item[0])
        x_shift_mm = qualities[0][1]

    answers: List[str] = []
    for col in range(column_count):
        col_start_mm = grid_left_mm + col * (bubble_strip_width_mm + column_gap_mm)
        for row in range(rows_required):
            question_number = col * rows_required + row + 1
            if question_number > question_count:
                continue
            row_top_from_bottom_mm = grid_top_from_bottom_mm - row * row_height_mm
            bubble_center_from_bottom_mm = row_top_from_bottom_mm - bubble_radius_mm
            bubble_center_y_mm = PAGE_HEIGHT_MM - bubble_center_from_bottom_mm

            scores = []
            for choice_index in range(len(CHOICE_LABELS)):
                center_x_mm = (
                    col_start_mm
                    + choice_index * (bubble_diameter_mm + bubble_spacing_mm)
                    + bubble_radius_mm
                    + x_shift_mm
                )
                center_px = (center_x_mm * PX_PER_MM, bubble_center_y_mm * PX_PER_MM)
                if layout == "compact30" and gray is not None:
                    scores.append(bubble_score_gray(gray, center_px, bubble_radius_mm))
                else:
                    scores.append(bubble_score(thresh, center_px, bubble_radius_mm))

            best_idx = int(np.argmax(scores))
            best_score = scores[best_idx]
            scores_sorted = sorted(scores, reverse=True)
            second_score = scores_sorted[1] if len(scores_sorted) > 1 else 0.0

            if best_score < filled_threshold:
                answers.append("-")
            elif second_score > best_score * ambiguity_ratio:
                answers.append("?")
            else:
                answers.append(CHOICE_LABELS[best_idx])

    return OMRResult(
        student_id_digit=student_digit,
        school_code_digit=school_digit,
        booklet_type=booklet_type,
        answers=answers,
    )


def scan_omr(
    image_path: str,
    debug: bool = False,
    question_count: int = DEFAULT_QUESTION_COUNT,
    columns: int = DEFAULT_COLUMN_COUNT,
    layout: str = "full",
) -> OMRResult:
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Görüntü bulunamadı: {image_path}")

    warped, _ = warp_to_a4(image, layout=layout, question_count=question_count, columns=columns)
    warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(warped_gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    if layout == "compact30":
        kernel = np.ones((3, 3), np.uint8)
        thresh = cv2.erode(thresh, kernel, iterations=1)

    if debug:
        cv2.imwrite("warp.png", warped)
        cv2.imwrite("thresh.png", thresh)

    return detect_answers(
        thresh,
        question_count=question_count,
        column_count=columns,
        layout=layout,
        gray=warped_gray,
    )


def format_answers(answers: List[str]) -> str:
    lines = []
    for i in range(0, len(answers), 20):
        chunk = answers[i : i + 20]
        lines.append(
            " ".join(f"{i + idx + 1:02d}:{ans}" for idx, ans in enumerate(chunk))
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="OMR form tarama")
    parser.add_argument("image", help="Tarama görüntüsü (png/jpg/tiff)")
    parser.add_argument("--debug", action="store_true", help="Ara çıktıları kaydet")
    parser.add_argument("--questions", type=int, default=DEFAULT_QUESTION_COUNT)
    parser.add_argument("--columns", type=int, default=DEFAULT_COLUMN_COUNT)
    parser.add_argument("--layout", choices=["full", "compact30"], default="full")
    args = parser.parse_args()

    result = scan_omr(
        args.image,
        debug=args.debug,
        question_count=args.questions,
        columns=args.columns,
        layout=args.layout,
    )
    print("Student ID:", result.student_id_digit)
    print("School Code:", result.school_code_digit)
    print("Booklet Type:", result.booklet_type)
    print("\nAnswers:")
    print(format_answers(result.answers))


if __name__ == "__main__":
    main()
