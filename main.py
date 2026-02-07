import math
import argparse

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

PAGE_WIDTH, PAGE_HEIGHT = A4

# Core question sizing (mm -> points)
QUESTION_COUNT = 80
QUESTION_COLUMNS = 4
CHOICE_LABELS = ["A", "B", "C", "D", "E"]

BUBBLE_DIAMETER = 6 * mm
BUBBLE_RADIUS = BUBBLE_DIAMETER / 2
BUBBLE_SPACING = 3 * mm
QUESTION_GAP = 5 * mm
ROW_HEIGHT = BUBBLE_DIAMETER + QUESTION_GAP
BUBBLE_LINE_WIDTH = 1.2 * mm

# Student ID bubbles (scaled down to fit 12 digits)
STUDENT_ID_DIGITS = 12
ID_BUBBLE_DIAMETER = 3.8 * mm
ID_BUBBLE_RADIUS = ID_BUBBLE_DIAMETER / 2
ID_BUBBLE_SPACING = 2 * mm
ID_DIGIT_SPACING = 1.2 * mm
ID_SECTION_PADDING = 4 * mm

# Misc layout measurements
MARKER_SIZE = 10 * mm
MARKER_OFFSET = 5 * mm
TOP_PADDING = 8 * mm
BOTTOM_PADDING = 10 * mm
CONTENT_MARGIN = MARKER_OFFSET + MARKER_SIZE  # 15 mm
CONTENT_LEFT = CONTENT_MARGIN
CONTENT_RIGHT = CONTENT_MARGIN
STUDENT_BOX_PADDING = 6 * mm
GAP_AFTER_STUDENT_BOX = 8 * mm
ANSWER_BOX_PADDING = 6 * mm
COLUMN_GAP = 4 * mm

BOOKLET_LABEL = "Kitapçık"
BOOKLET_TYPES = ["A", "B", "C", "D"]


def _layout_compact30() -> dict[str, float]:
    bubble_diameter = 3.5 * mm
    bubble_spacing = 1.0 * mm
    question_gap = 2.0 * mm
    column_gap = 3.0 * mm
    return {
        "bubble_diameter": bubble_diameter,
        "bubble_radius": bubble_diameter / 2,
        "bubble_spacing": bubble_spacing,
        "question_gap": question_gap,
        "row_height": bubble_diameter + question_gap,
        "column_gap": column_gap,
    }


def mm_to_points(value_mm: float) -> float:
    """Helper when we need quick conversions."""
    return value_mm * mm


def draw_marker(pdf: canvas.Canvas, x: float, y: float) -> None:
    pdf.setFillColor(colors.black)
    pdf.rect(x, y, MARKER_SIZE, MARKER_SIZE, stroke=0, fill=1)


def draw_bubble(pdf: canvas.Canvas, cx: float, cy: float, radius: float) -> None:
    pdf.circle(cx, cy, radius, stroke=1, fill=0)


def draw_small_bubble_row(
    pdf: canvas.Canvas,
    labels: list[str],
    start_x: float,
    center_y: float,
    diameter: float,
    spacing: float,
    font_size: int = 8,
) -> None:
    radius = diameter / 2
    pdf.setFont("Helvetica", font_size)
    for idx, label in enumerate(labels):
        cx = start_x + idx * (diameter + spacing) + radius
        draw_bubble(pdf, cx, center_y, radius)
        pdf.drawCentredString(cx, center_y - radius - 1.5 * mm, label)


def draw_student_id_grid(
    pdf: canvas.Canvas,
    origin_x: float,
    origin_y: float,
    available_height: float,
) -> None:
    pdf.setFont("Helvetica-Bold", 11)
    pdf.drawString(origin_x, origin_y, "Öğrenci Numarası")

    header_gap = 6 * mm
    grid_top = origin_y - header_gap
    row_stride = ID_BUBBLE_DIAMETER + ID_DIGIT_SPACING
    col_stride = ID_BUBBLE_DIAMETER + ID_BUBBLE_SPACING
    required_height = 10 * row_stride
    if required_height > available_height:
        raise ValueError("Öğrenci numarası alanı için yeterli yükseklik yok.")

    pdf.setFont("Helvetica", 7)
    for col in range(STUDENT_ID_DIGITS):
        col_x = origin_x + ID_SECTION_PADDING + col * col_stride
        pdf.drawCentredString(col_x + ID_BUBBLE_RADIUS, grid_top + 2 * mm, f"{col + 1:02d}")
        for digit in range(10):
            cy = grid_top - (digit + 0.5) * row_stride
            draw_bubble(pdf, col_x + ID_BUBBLE_RADIUS, cy, ID_BUBBLE_RADIUS)
            pdf.drawCentredString(
                col_x + ID_BUBBLE_RADIUS,
                cy - ID_BUBBLE_RADIUS - 1 * mm,
                str(digit),
            )


def generate_omr(
    output_path: str = "omr_sheet.pdf",
    question_count: int = QUESTION_COUNT,
    layout: str = "full",
) -> None:
    rows_required = math.ceil(question_count / QUESTION_COLUMNS)
    pdf = canvas.Canvas(output_path, pagesize=A4)
    pdf.setStrokeColor(colors.black)
    pdf.setFillColor(colors.black)
    pdf.setLineWidth(BUBBLE_LINE_WIDTH)

    if layout != "compact30":
        # Detection markers
        draw_marker(pdf, MARKER_OFFSET, MARKER_OFFSET)
        draw_marker(pdf, PAGE_WIDTH - MARKER_OFFSET - MARKER_SIZE, MARKER_OFFSET)
        draw_marker(pdf, MARKER_OFFSET, PAGE_HEIGHT - MARKER_OFFSET - MARKER_SIZE)
        draw_marker(
            pdf,
            PAGE_WIDTH - MARKER_OFFSET - MARKER_SIZE,
            PAGE_HEIGHT - MARKER_OFFSET - MARKER_SIZE,
        )

    content_width = PAGE_WIDTH - CONTENT_LEFT - CONTENT_RIGHT
    content_top = PAGE_HEIGHT - (MARKER_OFFSET + MARKER_SIZE + TOP_PADDING)
    content_bottom = MARKER_OFFSET + MARKER_SIZE + BOTTOM_PADDING

    pdf.setLineWidth(1)

    if layout == "compact30":
        layout_values = _layout_compact30()
        bubble_diameter = layout_values["bubble_diameter"]
        bubble_radius = layout_values["bubble_radius"]
        bubble_spacing = layout_values["bubble_spacing"]
        row_height = layout_values["row_height"]
        column_gap = layout_values["column_gap"]

        pdf.setLineWidth(0.35 * mm)

        bubble_strip_width = len(CHOICE_LABELS) * bubble_diameter + (len(CHOICE_LABELS) - 1) * bubble_spacing
        grid_total_width = QUESTION_COLUMNS * bubble_strip_width + (QUESTION_COLUMNS - 1) * column_gap
        grid_left = CONTENT_LEFT

        grid_height_needed = rows_required * row_height
        grid_top = content_top
        grid_bottom = grid_top - grid_height_needed

        if grid_bottom < content_bottom:
            raise ValueError("Compact şablon için yeterli dikey alan kalmadı.")

        pdf.setFont("Helvetica", 7)
        header_y = grid_top + 2 * mm
        for col in range(QUESTION_COLUMNS):
            col_start_x = grid_left + col * (bubble_strip_width + column_gap)
            for idx, label in enumerate(CHOICE_LABELS):
                cx = col_start_x + idx * (bubble_diameter + bubble_spacing) + bubble_radius
                pdf.drawCentredString(cx, header_y, label)

        pdf.setFont("Helvetica", 5)
        for col in range(QUESTION_COLUMNS):
            col_start_x = grid_left + col * (bubble_strip_width + column_gap)
            for row in range(rows_required):
                question_number = col * rows_required + row + 1
                if question_number > question_count:
                    continue
                row_top = grid_top - row * row_height
                bubble_center_y = row_top - bubble_radius
                number_x = col_start_x - 0.8 * mm
                number_y = bubble_center_y - 1.2 * mm
                pdf.drawRightString(number_x, number_y, f"{question_number:02d}")
                for choice_index in range(len(CHOICE_LABELS)):
                    cx = (
                        col_start_x
                        + choice_index * (bubble_diameter + bubble_spacing)
                        + bubble_radius
                    )
                    draw_bubble(pdf, cx, bubble_center_y, bubble_radius)

        bubble_area_left = grid_left
        bubble_area_right = grid_left + grid_total_width
        bubble_area_top = grid_top
        bubble_area_bottom = grid_top - (rows_required - 1) * row_height - bubble_diameter

        pdf.setFillColor(colors.black)
        anchor_square_size = 6 * mm
        anchor_gap = 2 * mm

        pdf.rect(
            bubble_area_left - anchor_square_size - anchor_gap,
            bubble_area_top + anchor_gap,
            anchor_square_size,
            anchor_square_size,
            stroke=0,
            fill=1,
        )
        pdf.rect(
            bubble_area_right + anchor_gap,
            bubble_area_top + anchor_gap,
            anchor_square_size,
            anchor_square_size,
            stroke=0,
            fill=1,
        )
        pdf.rect(
            bubble_area_left - anchor_square_size - anchor_gap,
            bubble_area_bottom - anchor_square_size - anchor_gap,
            anchor_square_size,
            anchor_square_size,
            stroke=0,
            fill=1,
        )
        pdf.rect(
            bubble_area_right + anchor_gap,
            bubble_area_bottom - anchor_square_size - anchor_gap,
            anchor_square_size,
            anchor_square_size,
            stroke=0,
            fill=1,
        )

        pdf.showPage()
        pdf.save()
        return

    # Student box
    id_row_stride = ID_BUBBLE_DIAMETER + ID_DIGIT_SPACING
    student_box_height = (
        STUDENT_BOX_PADDING
        + 6 * mm
        + 10 * id_row_stride
        + STUDENT_BOX_PADDING
    )

    student_box_top = content_top
    student_box_bottom = student_box_top - student_box_height
    pdf.roundRect(
        CONTENT_LEFT,
        student_box_bottom,
        content_width,
        student_box_height,
        6 * mm,
        stroke=1,
        fill=0,
    )

    col_stride = ID_BUBBLE_DIAMETER + ID_BUBBLE_SPACING
    id_grid_width = STUDENT_ID_DIGITS * col_stride - ID_BUBBLE_SPACING + 2 * ID_SECTION_PADDING
    if id_grid_width > content_width - 2 * STUDENT_BOX_PADDING:
        raise ValueError("Öğrenci numarası alanı için yatay yer yok.")

    id_origin_x = CONTENT_LEFT + (content_width - id_grid_width) / 2
    id_origin_y = student_box_top - STUDENT_BOX_PADDING
    available_height = student_box_height - 2 * STUDENT_BOX_PADDING
    draw_student_id_grid(pdf, id_origin_x, id_origin_y, available_height)

    # Booklet type bubbles (under student id)
    booklet_y = student_box_bottom + 6 * mm
    pdf.setFont("Helvetica", 10)
    pdf.drawString(CONTENT_LEFT + STUDENT_BOX_PADDING, booklet_y, BOOKLET_LABEL + ":")
    booklet_start_x = CONTENT_LEFT + STUDENT_BOX_PADDING + 30 * mm
    draw_small_bubble_row(
        pdf,
        BOOKLET_TYPES,
        booklet_start_x,
        booklet_y + 2 * mm,
        ID_BUBBLE_DIAMETER,
        ID_BUBBLE_SPACING,
    )

    # Answer box boundaries
    grid_header_top = student_box_bottom - GAP_AFTER_STUDENT_BOX
    grid_top = grid_header_top - 4 * mm
    grid_height_needed = rows_required * ROW_HEIGHT
    grid_bottom = grid_top - grid_height_needed
    if grid_bottom < content_bottom:
        raise ValueError("80 soru için yeterli dikey alan kalmadı.")

    answer_box_bottom = grid_bottom - ANSWER_BOX_PADDING
    pdf.roundRect(
        CONTENT_LEFT,
        answer_box_bottom,
        content_width,
        grid_header_top - answer_box_bottom + ANSWER_BOX_PADDING,
        6 * mm,
        stroke=1,
        fill=0,
    )

    bubble_strip_width = len(CHOICE_LABELS) * BUBBLE_DIAMETER + (len(CHOICE_LABELS) - 1) * BUBBLE_SPACING
    grid_total_width = QUESTION_COLUMNS * bubble_strip_width + (QUESTION_COLUMNS - 1) * COLUMN_GAP
    if grid_total_width > content_width:
        raise ValueError("Sütunlar sayfaya sığmadı.")
    grid_left = CONTENT_LEFT + (content_width - grid_total_width) / 2

    pdf.setFont("Helvetica-Bold", 11)
    pdf.drawCentredString(PAGE_WIDTH / 2, grid_header_top + 2 * mm, "Cevap Anahtarı")
    pdf.setFont("Helvetica", 8)
    header_y = grid_top + 2 * mm
    for col in range(QUESTION_COLUMNS):
        col_start_x = grid_left + col * (bubble_strip_width + COLUMN_GAP)
        for idx, label in enumerate(CHOICE_LABELS):
            cx = col_start_x + idx * (BUBBLE_DIAMETER + BUBBLE_SPACING) + BUBBLE_RADIUS
            pdf.drawCentredString(cx, header_y, label)

    # Questions grid
    pdf.setFont("Helvetica", 6)
    for col in range(QUESTION_COLUMNS):
        col_start_x = grid_left + col * (bubble_strip_width + COLUMN_GAP)
        for row in range(rows_required):
            question_number = col * rows_required + row + 1
            if question_number > question_count:
                continue
            row_top = grid_top - row * ROW_HEIGHT
            number_x = col_start_x - 1 * mm
            number_y = row_top - BUBBLE_RADIUS + 1 * mm
            pdf.drawRightString(number_x, number_y, f"{question_number:02d}")

            bubble_center_y = row_top - BUBBLE_RADIUS
            for choice_index in range(len(CHOICE_LABELS)):
                cx = (
                    col_start_x
                    + choice_index * (BUBBLE_DIAMETER + BUBBLE_SPACING)
                    + BUBBLE_RADIUS
                )
                draw_bubble(pdf, cx, bubble_center_y, BUBBLE_RADIUS)

    pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OMR Şablon Oluşturucu")
    parser.add_argument("--questions", type=int, default=30, help="Soru sayısı (varsayılan: 30)")
    parser.add_argument("--layout", choices=["full", "compact30"], default="compact30", help="Şablon tipi")
    parser.add_argument("--out", type=str, default="omr_sheet.pdf", help="Çıktı dosyası")
    args = parser.parse_args()
    
    generate_omr(output_path=args.out, question_count=args.questions, layout=args.layout)
    print(f"Şablon oluşturuldu: {args.out} ({args.questions} soru, {args.layout} layout)")
