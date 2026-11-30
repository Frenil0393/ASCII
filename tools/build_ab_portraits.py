import os
import json
import math
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np

SCRATCH_AB = r'C:\Users\HP\.gemini\antigravity\brain\5176e632-e439-42d6-aecb-2a8dee46c12c\scratch\ab_v3'
OUT_DIR = r'd:\Work\Other\Living-ASCII-Portrait\portraits'
os.makedirs(OUT_DIR, exist_ok=True)

COLS = 220
ROWS = 92
W, H = 1024, 576
CW = W / COLS
CH = H / ROWS

R_HAIR = 1
R_FACE = 2
R_EYE_L = 3
R_EYE_R = 4
R_BINDI = 5
R_HAND = 6
R_BODY = 7

RAMP = " .,:;-~=+*!?#%@08&$"


def point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def dist_to_poly_edges(x, y, poly):
    min_d = 1e9
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-9:
            d = math.hypot(x - x1, y - y1)
        else:
            t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / l2))
            d = math.hypot(x - (x1 + t * dx), y - (y1 + t * dy))
        if d < min_d:
            min_d = d
    return min_d


def eye_local_coords(x, y, eye):
    if not eye:
        return None
    dx = x - eye['cx']
    dy = y - eye['cy']
    ct, st = math.cos(eye['tilt']), math.sin(eye['tilt'])
    rx_p = dx * ct + dy * st
    ry_p = -dx * st + dy * ct
    u = rx_p / eye['rx']
    v = ry_p / eye['ry']
    if abs(u) >= 1.0:
        return None
    max_v = (1.0 - u * u) ** 0.70
    if abs(v) <= max_v:
        return (u, v / (max_v + 1e-6), max_v)
    return None


PORTRAITS = [
    {
        'id': 'ab-1',
        'src': os.path.join(SCRATCH_AB, 'ab1_clean.png'),
        'out': os.path.join(OUT_DIR, 'ab-1.js'),
        'faceCenter': [425, 232],
        'hairCx': 420,
        'crownY': 85,
        'eyeMeta': {
            'left': {'cx': 360.0, 'cy': 232.0, 'rx': 12.0, 'ry': 7.0},
            'right': {'cx': 412.0, 'cy': 210.0, 'rx': 12.0, 'ry': 7.0},
        },
        'eyesL': [],  # Eyes softly closed in photo; keep eyelids in R_FACE
        'eyesR': [],
        'facePolys': [[(365, 130), (435, 132), (485, 165), (508, 225), (518, 285), (558, 335), (495, 425), (438, 338), (378, 305), (340, 260), (328, 195), (338, 150)]],
        'handPolys': [[(305, 405), (330, 445), (308, 576), (235, 576), (262, 465)]],
        'bodyPolys': [[(328, 385), (445, 445), (595, 335), (675, 348), (728, 435), (755, 576), (295, 576), (308, 435)]],
    },
    {
        'id': 'ab-2',
        'src': os.path.join(SCRATCH_AB, 'ab2_clean.png'),
        'out': os.path.join(OUT_DIR, 'ab-2.js'),
        'faceCenter': [565, 240],
        'hairCx': 562,
        'crownY': 90,
        'eyeMeta': {
            'left': {'cx': 539.0, 'cy': 224.0, 'rx': 14.0, 'ry': 8.0},
            'right': {'cx': 609.0, 'cy': 238.0, 'rx': 14.0, 'ry': 8.0},
        },
        'eyesL': [{'cx': 539.0, 'cy': 224.0, 'rx': 14.0, 'ry': 8.0, 'tilt': 0.08}],
        'eyesR': [{'cx': 609.0, 'cy': 238.0, 'rx': 14.0, 'ry': 8.0, 'tilt': 0.08}],
        'facePolys': [[(535, 136), (595, 138), (634, 180), (650, 238), (625, 305), (602, 355), (515, 355), (506, 305), (478, 245), (484, 198), (512, 150)]],
        'handPolys': [],
        'bodyPolys': [[(392, 368), (515, 350), (685, 355), (722, 475), (725, 576), (260, 576), (298, 465), (365, 405)]],
    },
    {
        'id': 'ab-3',
        'src': os.path.join(SCRATCH_AB, 'ab3_clean.png'),
        'out': os.path.join(OUT_DIR, 'ab-3.js'),
        'faceCenter': [512, 215],
        'hairCx': 508,
        'crownY': 60,
        'eyeMeta': {
            'left': {'cx': 349.0, 'cy': 276.0, 'rx': 11.0, 'ry': 6.5},
            'right': {'cx': 656.0, 'cy': 183.0, 'rx': 12.5, 'ry': 6.5},
        },
        'eyesL': [
            {'cx': 349.0, 'cy': 276.0, 'rx': 11.0, 'ry': 6.5, 'tilt': 0.12},
            {'cx': 594.0, 'cy': 191.0, 'rx': 13.0, 'ry': 6.5, 'tilt': -0.06},
        ],
        'eyesR': [
            {'cx': 413.0, 'cy': 289.0, 'rx': 11.5, 'ry': 6.5, 'tilt': 0.12},
            {'cx': 656.0, 'cy': 183.0, 'rx': 12.5, 'ry': 6.5, 'tilt': -0.06},
        ],
        'facePolys': [
            [(362, 200), (415, 202), (446, 238), (448, 288), (428, 338), (422, 385), (345, 382), (332, 325), (298, 280), (318, 228)],
            [(572, 148), (645, 142), (692, 160), (738, 200), (726, 242), (692, 250), (656, 295), (656, 365), (576, 362), (566, 292), (542, 235), (546, 175)],
        ],
        'handPolys': [[(136, 396), (210, 398), (206, 468), (134, 464)]],
        'bodyPolys': [
            [(205, 395), (465, 378), (512, 576), (125, 576), (155, 462)],
            [(472, 325), (735, 312), (855, 388), (892, 576), (485, 576)],
        ],
    },
    {
        'id': 'ab-4',
        'src': os.path.join(SCRATCH_AB, 'ab4_clean.png'),
        'out': os.path.join(OUT_DIR, 'ab-4.js'),
        'faceCenter': [478, 215],
        'hairCx': 480,
        'crownY': 85,
        'eyeMeta': {
            'left': {'cx': 445.0, 'cy': 224.0, 'rx': 14.0, 'ry': 8.0},
            'right': {'cx': 504.0, 'cy': 204.0, 'rx': 14.0, 'ry': 8.0},
        },
        'eyesL': [{'cx': 445.0, 'cy': 224.0, 'rx': 14.0, 'ry': 8.0, 'tilt': -0.15}],
        'eyesR': [{'cx': 504.0, 'cy': 204.0, 'rx': 14.0, 'ry': 8.0, 'tilt': -0.15}],
        'facePolys': [[(438, 132), (502, 132), (542, 175), (552, 232), (572, 305), (492, 318), (475, 285), (432, 265), (415, 215), (418, 165)]],
        'handPolys': [
            [(402, 315), (442, 325), (425, 576), (355, 576), (372, 425)],
            [(648, 330), (695, 345), (712, 485), (692, 576), (665, 576), (672, 445)],
        ],
        'bodyPolys': [[(455, 300), (578, 292), (668, 335), (692, 576), (418, 576), (435, 385)]],
    },
    {
        'id': 'ab-5',
        'src': os.path.join(SCRATCH_AB, 'ab5_clean.png'),
        'out': os.path.join(OUT_DIR, 'ab-5.js'),
        'faceCenter': [458, 225],
        'hairCx': 445,
        'crownY': 75,
        'hairBlack': 26.0,
        'hairGain': 1.20,
        'hairGamma': 0.95,
        'faceBlack': 38.0,
        'faceGain': 1.52,
        'faceGamma': 1.15,
        'bodyBlack': 20.0,
        'bodyGain': 1.12,
        'bodyGamma': 0.92,
        'faceSat': 1.55,
        'warmTint': (1.09, 1.01, 0.89),
        'eyeMeta': {
            'left': {'cx': 418.0, 'cy': 247.0, 'rx': 17.5, 'ry': 10.0},
            'right': {'cx': 496.0, 'cy': 197.0, 'rx': 17.5, 'ry': 10.0},
        },
        'eyesL': [{'cx': 418.0, 'cy': 247.0, 'rx': 17.5, 'ry': 10.0, 'tilt': -0.28}],
        'eyesR': [{'cx': 496.0, 'cy': 197.0, 'rx': 17.5, 'ry': 10.0, 'tilt': -0.28}],
        'facePolys': [[(375, 128), (455, 112), (512, 155), (545, 218), (545, 288), (558, 365), (488, 395), (450, 335), (392, 305), (358, 245), (358, 178)]],
        'handPolys': [],
        'bodyPolys': [[(292, 368), (468, 382), (595, 325), (692, 375), (722, 576), (262, 576)]],
    },
    {
        'id': 'ab-6',
        'src': os.path.join(SCRATCH_AB, 'ab6_clean.png'),
        'out': os.path.join(OUT_DIR, 'ab-6.js'),
        'faceCenter': [502, 212],
        'hairCx': 512,
        'crownY': 48,
        'eyeMeta': {
            'left': {'cx': 463.0, 'cy': 216.0, 'rx': 14.0, 'ry': 8.5},
            'right': {'cx': 532.0, 'cy': 203.0, 'rx': 14.5, 'ry': 8.5},
        },
        'eyesL': [{'cx': 463.0, 'cy': 216.0, 'rx': 14.0, 'ry': 8.5, 'tilt': -0.10}],
        'eyesR': [{'cx': 532.0, 'cy': 203.0, 'rx': 14.5, 'ry': 8.5, 'tilt': -0.10}],
        'facePolys': [[(455, 92), (538, 95), (592, 145), (608, 215), (582, 275), (582, 345), (498, 345), (498, 278), (448, 245), (432, 185), (438, 128)]],
        'handPolys': [[(698, 358), (750, 380), (795, 576), (728, 576), (702, 445)]],
        'bodyPolys': [[(385, 365), (682, 348), (715, 576), (262, 576), (322, 442)]],
    },
]

try:
    font = ImageFont.truetype('C:/Windows/Fonts/consola.ttf', int(720 / ROWS * 1.08))
except Exception:
    font = ImageFont.load_default()
sx_p, sy_p = 1280 / COLS, 720 / ROWS

for cfg in PORTRAITS:
    rgb_img = Image.open(cfg['src']).convert('RGB')
    img = rgb_img.convert('L')
    smooth = img.filter(ImageFilter.GaussianBlur(radius=1.5))
    raw_arr = np.array(img, dtype=float)
    sm_arr = np.array(smooth, dtype=float)
    rgb_arr = np.array(rgb_img, dtype=float)

    prev = Image.new('RGB', (1280, 720), (0, 0, 0))
    pdraw = ImageDraw.Draw(prev)
    mask_img = rgb_img.copy()
    mdraw = ImageDraw.Draw(mask_img)

    cells = []
    region_counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0}
    hair_cx = cfg['hairCx']
    crown_y = cfg['crownY']

    for r in range(ROWS):
        y0, y1 = int(r * CH), max(int(r * CH) + 1, int((r + 1) * CH))
        cy = (r + 0.5) * CH
        for c in range(COLS):
            x0, x1 = int(c * CW), max(int(c * CW) + 1, int((c + 1) * CW))
            cx = (c + 0.5) * CW

            val_sm = sm_arr[y0:y1, x0:x1].mean()
            val_raw = raw_arr[y0:y1, x0:x1].mean()
            val_p90 = np.percentile(raw_arr[y0:y1, x0:x1], 90)
            raw_v = 0.50 * val_sm + 0.35 * val_raw + 0.15 * val_p90

            # Skip pure black background early unless inside eye socket
            el = None
            for ed in cfg['eyesL']:
                res = eye_local_coords(cx, cy, ed)
                if res is not None:
                    el = res
                    break
            er = None
            if el is None:
                for ed in cfg['eyesR']:
                    res = eye_local_coords(cx, cy, ed)
                    if res is not None:
                        er = res
                        break

            region = R_HAIR
            extra = {}

            if el is not None:
                region = R_EYE_L
                extra = {'u': round(el[0], 3), 'v': round(el[1], 3), 'mv': round(el[2], 3)}
            elif er is not None:
                region = R_EYE_R
                extra = {'u': round(er[0], 3), 'v': round(er[1], 3), 'mv': round(er[2], 3)}
            elif any(point_in_poly(cx, cy, p) for p in cfg['handPolys']):
                region = R_HAND
            elif any(point_in_poly(cx, cy, p) for p in cfg['facePolys']):
                region = R_FACE
            elif any(point_in_poly(cx, cy, p) for p in cfg['bodyPolys']):
                region = R_BODY
            else:
                region = R_HAIR

            if region == R_HAIR:
                if raw_v < 3.0 and val_p90 < 9.0:
                    v = 0.0
                else:
                    h_blk = cfg.get('hairBlack', 1.0)
                    h_gain = cfg.get('hairGain', 2.05)
                    h_gam = cfg.get('hairGamma', 0.70)
                    v = max(16.0 if h_blk <= 1.0 else 8.0, (raw_v - h_blk) * h_gain)
                    v = min(255.0, (v / 255.0) ** h_gam * 255.0)
                threshold = 10.0
            elif region in (R_EYE_L, R_EYE_R):
                f_blk = cfg.get('faceBlack', 4.0) * 0.65 if 'faceBlack' in cfg else 4.0
                f_gain = cfg.get('faceGain', 1.54)
                v = min(255.0, max(0.0, (raw_v - f_blk) * f_gain))
                threshold = -1.0
            elif region == R_BODY:
                if raw_v < 3.0 and val_p90 < 8.0:
                    v = 0.0
                else:
                    # Gently lift dark skirts/navy outfits so fabric folds stay visible on #000
                    b_blk = cfg.get('bodyBlack', 2.0)
                    b_gain = cfg.get('bodyGain', 1.45)
                    b_gam = cfg.get('bodyGamma', 0.80)
                    v = max(14.0 if b_blk <= 2.0 else 8.0, (raw_v - b_blk) * b_gain)
                    v = min(255.0, (v / 255.0) ** b_gam * 255.0)
                threshold = 10.0
            else:
                f_blk = cfg.get('faceBlack', 4.0)
                f_gain = cfg.get('faceGain', 1.35)
                f_gam = cfg.get('faceGamma', 1.0)
                v = max(0.0, (raw_v - f_blk) * f_gain)
                v = min(255.0, (v / 255.0) ** f_gam * 255.0)
                threshold = 11.0

            if v < threshold:
                continue

            hw = 0.0
            hs = 0
            hz = 0
            if region == R_HAIR:
                d_face = min((dist_to_poly_edges(cx, cy, p) for p in cfg['facePolys']), default=40.0)
                w_dist = min(1.0, d_face / 75.0)
                w_vert = min(1.0, max(0.0, (cy - crown_y) / 240.0))
                hw = max(0.08, min(1.0, 0.25 * w_dist + 0.75 * (w_dist ** 0.65) * (0.38 + 0.62 * w_vert)))
                if cy > crown_y + 240:
                    hw = min(1.0, hw * 1.15)
                if cy < crown_y + 70 and abs(cx - hair_cx) < 120:
                    hz = 0
                    hs = int((cx - (hair_cx - 120)) / 28) % 8
                elif cx <= hair_cx:
                    hz = 3 if cy > crown_y + 240 else 1
                    wave_shift = math.sin(cy * 0.014) * 28.0
                    hs = int(((cx + wave_shift) - (hair_cx - 220)) / 28.0) % 10
                else:
                    hz = 4 if cy > crown_y + 240 else 2
                    wave_shift = math.sin(cy * 0.016 + 1.2) * 20.0
                    hs = (10 + int(((cx - hair_cx) + wave_shift) / 28.0)) % 16

                outer_c = max(0, c - 2) if cx < hair_cx else min(COLS - 1, c + 2)
                ox0, ox1 = int(outer_c * CW), int((outer_c + 1) * CW)
                extra['edge'] = 1 if sm_arr[y0:y1, ox0:ox1].mean() < 8.0 and cy > crown_y + 15 else 0

            idx = 0 if v < 10 else min(len(RAMP) - 1, max(1, int((v / 255.0) ** 0.90 * (len(RAMP) - 1))))
            lum = int(min(255, 0 if v < 10 else (50 + v * 0.82)))

            cell_rgb = rgb_arr[y0:y1, x0:x1].mean(axis=(0, 1))
            if 'warmTint' in cfg and region in (R_FACE, R_EYE_L, R_EYE_R, R_HAND):
                cell_rgb = cell_rgb * np.array(cfg['warmTint'], dtype=float)
            mean_c = float(cell_rgb.mean())
            face_sat = cfg.get('faceSat', 1.24)
            sat_boost = 1.38 if region == R_BODY else (face_sat if region in (R_FACE, R_HAND, R_EYE_L, R_EYE_R) else 1.15)
            boosted = mean_c + (cell_rgb - mean_c) * sat_boost
            if region == R_HAIR and float(cell_rgb.max()) < 24.0:
                boosted = np.array([115.0, 125.0, 145.0])
            boosted = np.clip(boosted, 0.0, 255.0)
            b_lum = max(float(0.299 * boosted[0] + 0.587 * boosted[1] + 0.114 * boosted[2]), 1.0)
            scale_c = lum / b_lum
            if max(boosted) * scale_c > 255.0:
                scale_c = 255.0 / max(float(boosted.max()), 1.0)
            r_col = int(np.clip(boosted[0] * scale_c, 0, 255))
            g_col = int(np.clip(boosted[1] * scale_c, 0, 255))
            b_col = int(np.clip(boosted[2] * scale_c, 0, 255))

            if region in (R_EYE_L, R_EYE_R):
                u_int = int(round(extra['u'] * 100))
                v_int = int(round(extra['v'] * 100))
            else:
                u_int = extra.get('edge', 0)
                v_int = 0

            cells.append([c, r, idx, lum, region, int(round(hw * 100)), hs, hz, u_int, v_int, r_col, g_col, b_col])
            region_counts[region] += 1

            if idx > 0:
                pdraw.text((c * sx_p, r * sy_p), RAMP[idx], fill=(r_col, g_col, b_col), font=font)

            colors = {
                R_HAIR: (40, 140, 255) if hz in (0, 1, 2) else (0, 220, 220),
                R_FACE: (255, 200, 80),
                R_EYE_L: (80, 255, 110),
                R_EYE_R: (80, 255, 110),
                R_BINDI: (255, 40, 80),
                R_HAND: (230, 110, 255),
                R_BODY: (170, 170, 170),
            }
            if idx > 0 or region in (R_EYE_L, R_EYE_R):
                mdraw.rectangle([x0, y0, x0 + 3, y0 + 4], fill=colors[region])

    prev.save(os.path.join(SCRATCH_AB, f"ascii_{cfg['id']}.png"))
    mask_img.save(os.path.join(SCRATCH_AB, f"mask_{cfg['id']}.png"))

    payload = {
        'cols': COLS,
        'rows': ROWS,
        'srcW': W,
        'srcH': H,
        'ramp': RAMP,
        'faceCenter': [cfg['faceCenter'][0] / W, cfg['faceCenter'][1] / H],
        'eyes': {
            'left': {
                'cx': cfg['eyeMeta']['left']['cx'] / W,
                'cy': cfg['eyeMeta']['left']['cy'] / H,
                'rx': cfg['eyeMeta']['left']['rx'] / W,
                'ry': cfg['eyeMeta']['left']['ry'] / H,
            },
            'right': {
                'cx': cfg['eyeMeta']['right']['cx'] / W,
                'cy': cfg['eyeMeta']['right']['cy'] / H,
                'rx': cfg['eyeMeta']['right']['rx'] / W,
                'ry': cfg['eyeMeta']['right']['ry'] / H,
            },
        },
        'cells': cells,
    }

    with open(cfg['out'], 'w', encoding='utf-8') as f:
        f.write(f"// Auto-generated colorful ASCII portrait ({cfg['id']}, 220x92 grid)\n")
        f.write('window.PORTRAIT_DATA = ')
        json.dump(payload, f, separators=(',', ':'))
        f.write(';\n')

    print(cfg['id'], 'cells:', len(cells), 'regions:', region_counts, 'sizeKB:', round(os.path.getsize(cfg['out']) / 1024, 1))
