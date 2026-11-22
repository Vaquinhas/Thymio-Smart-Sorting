"""make_markers.py — gera um PDF A4 com os marcadores ArUco do projeto, prontos a imprimir.

Usa o mesmo dicionário e os mesmos IDs do vision.py, para os dois nunca ficarem dessincronizados:
    0–3  cantos da arena (calibração)
    10   Thymio (a seta indica a frente do robô)
    20   zona dos cubos
    21   zona dos cilindros

Utilização:
    python make_markers.py                 # marcadores de 8 cm → markers.pdf
    python make_markers.py --size 7 -o m.pdf

IMPORTANTE: imprimir a 100% / "tamanho real" (não "ajustar à página").
Confirmar com uma régua a linha de verificação de 5 cm no fundo de cada página.
"""

import argparse

import cv2
from PIL import Image, ImageDraw, ImageFont

from vision import ARUCO_DICT, CORNER_IDS, ROBOT_ID, ZONE_IDS

DPI = 300
A4_CM = (21.0, 29.7)
MARGIN_CM = 0.5      # borda branca à volta de cada marcador (necessária para a deteção)
COLS, ROWS = 2, 2


def cm(v):
    return int(round(v / 2.54 * DPI))


def font(size_px):
    for name in ("DejaVuSans.ttf", "Arial.ttf", "arial.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size_px)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size_px)
    except TypeError:          # Pillow antigo
        return ImageFont.load_default()


def marker_list():
    labels = {0: "canto sup. esq.", 1: "canto sup. dir.", 2: "canto inf. dir.", 3: "canto inf. esq."}
    items = [(i, f"ID {i} — {labels[i]}") for i in CORNER_IDS]
    items.append((ROBOT_ID, f"ID {ROBOT_ID} — Thymio (seta = frente)"))
    names = {"cube": "zona dos cubos", "cylinder": "zona dos cilindros"}
    items += [(mid, f"ID {mid} — {names[k]}") for k, mid in ZONE_IDS.items()]
    return items


def make_pages(size_cm):
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    page_w, page_h = cm(A4_CM[0]), cm(A4_CM[1])
    side = cm(size_cm)
    cell_w = page_w // COLS
    cell_h = cm(size_cm + 2 * MARGIN_CM + 2.0)   # marcador + borda + espaço para texto e seta
    if cell_w < side + 2 * cm(MARGIN_CM) or cell_h * ROWS > page_h - cm(3):
        raise SystemExit(f"Marcadores de {size_cm} cm não cabem {COLS}×{ROWS} numa A4. Usem --size menor.")

    label_font, small_font = font(cm(0.45)), font(cm(0.35))
    items = marker_list()
    per_page = COLS * ROWS
    pages = []

    for start in range(0, len(items), per_page):
        page = Image.new("L", (page_w, page_h), 255)
        draw = ImageDraw.Draw(page)
        top = cm(1.0)

        for k, (mid, label) in enumerate(items[start:start + per_page]):
            col, row = k % COLS, k // COLS
            cx = col * cell_w + cell_w // 2
            y0 = top + row * cell_h + cm(0.8)       # espaço para a seta
            x0 = cx - side // 2

            img = cv2.aruco.generateImageMarker(dictionary, mid, side)
            page.paste(Image.fromarray(img), (x0, y0))

            # Contorno fino de corte, fora da zona branca obrigatória.
            m = cm(MARGIN_CM)
            draw.rectangle([x0 - m, y0 - m, x0 + side + m, y0 + side + m], outline=180, width=2)

            if mid == ROBOT_ID:
                ay = y0 - m - cm(0.15)
                draw.polygon([(cx, ay - cm(0.5)), (cx - cm(0.3), ay), (cx + cm(0.3), ay)], fill=0)

            draw.text((cx, y0 + side + m + cm(0.3)), label, fill=0, font=label_font, anchor="mt")

        # Linha de verificação de escala.
        ly = page_h - cm(1.5)
        lx = cm(1.5)
        draw.line([(lx, ly), (lx + cm(5), ly)], fill=0, width=4)
        for x in (lx, lx + cm(5)):
            draw.line([(x, ly - cm(0.2)), (x, ly + cm(0.2))], fill=0, width=4)
        draw.text((lx + cm(5.4), ly), f"tem de medir 5 cm  ·  marcadores de {size_cm:g} cm  ·  imprimir a 100%",
                  fill=0, font=small_font, anchor="lm")

        pages.append(page)
    return pages


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Gera o PDF com os marcadores ArUco")
    ap.add_argument("--size", type=float, default=8.0, help="lado do marcador em cm (por omissão 8)")
    ap.add_argument("-o", "--output", default="markers.pdf")
    args = ap.parse_args()

    pages = make_pages(args.size)
    pages[0].save(args.output, save_all=True, append_images=pages[1:], resolution=DPI)
    print(f"{args.output}: {len(marker_list())} marcadores em {len(pages)} página(s), {args.size:g} cm cada.")
