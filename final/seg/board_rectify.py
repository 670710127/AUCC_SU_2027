# -*- coding: utf-8 -*-
"""
board_rectify.py  —  ขั้น "Rectify ทั้งบอร์ด" (homography) ของ AUCC Track 1  (ขั้นก่อน segmentation)

ภาพบอร์ดที่ถ่ายเฉียง -> หา 4 มุมของบอร์ด -> homography H (3x3) -> warpPerspective -> ภาพบอร์ดหน้าตรง
หลังแก้แล้ว เส้นแบ่งช่องตั้งตรง โน้ตทุกใบสเกลใกล้กัน ทำให้หาช่อง (column_assign.py) และตัดโน้ตง่ายขึ้น

วิธีหา 4 มุม (method="auto" ลองตามลำดับ ใช้ตัวแรกที่ผ่านการตรวจ):
  1. manual  มุมที่ให้มาเอง: --corners หรือ COCO จาก Roboflow (class "board" วาด polygon 4 มุม)
             --coco <ไฟล์ _annotations.coco.json> หรือวางไฟล์นั้นไว้ในโฟลเดอร์ภาพ (หาเอง)
  2. frame   ขอบกรอบไวท์บอร์ด: contour สี่เหลี่ยมใหญ่ที่สุด (>= 25% ของภาพ) ที่มุมทั้ง 4 อยู่ในภาพ
  3. lines   ไวท์บอร์ดล้นภาพ (เห็นมุมไม่ครบ): ใช้เส้นยาวบนบอร์ด = เส้นแบ่งช่องแนวตั้ง + ขอบบน/ล่าง/เส้นใต้หัวข้อแนวนอน
             เส้นตั้งซ้ายสุด/ขวาสุด x เส้นนอนบนสุด/ล่างสุด -> จุดตัด 4 จุด (ไม่มีเส้นนอนพอ -> ใช้ขอบบน/ล่างของภาพ)
  4. none    หาไม่ได้/ผลผิดรูป -> คืนภาพเดิม (H = identity) ระบบส่วนอื่นทำงานต่อได้ตามปกติ

ขอบเขตภาพผล (extent):
  quad  = ตัดเฉพาะในกรอบ 4 มุม (ค่าเริ่มต้นของ manual/frame — มุมคือมุมบอร์ดจริง)
  image = เก็บทั้งภาพหลังบิด (ค่าเริ่มต้นของ lines — 4 มุมเป็นแค่เส้นอ้างอิง ช่องขวาสุดอาจอยู่นอกกรอบ)

ใช้แบบ import:
    from board_rectify import rectify_board, warp_points
    rgb_flat, info = rectify_board(rgb)                 # info["H"], info["H_inv"], info["method"], info["corners"]
    pts_orig = warp_points(pts_flat, info["H_inv"])     # แปลงพิกัดจากภาพแก้แล้วกลับไปภาพต้นฉบับ

ใช้จาก command line:
    python board_rectify.py --images ภาพ.jpg|โฟลเดอร์ [--out rectify_out] [--method auto|frame|lines|manual]
                            [--corners "x,y x,y x,y x,y" | --coco _annotations.coco.json]
                            [--extent auto|quad|image] [--debug]
    python board_rectify.py --images ../../data/test_real/images --selftest 5   # ทดสอบด้วยมุมกล้องเฉียงจำลอง

ผลต่อภาพ: <out>/<ชื่อ>_rectified.jpg, <ชื่อ>_rectify.json (H, มุม, วิธี), <ชื่อ>_debug.jpg (ถ้า --debug)
"""
import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np

# ============================== ค่าตั้งต้น (แก้ได้) ==============================
WORK_SIDE = 1000            # ย่อภาพให้ด้านยาวเท่านี้ก่อนหามุม (เร็วขึ้น) แล้วขยายพิกัดกลับ
FRAME_MIN_AREA = 0.25       # frame: พื้นที่กรอบบอร์ดขั้นต่ำ (สัดส่วนของภาพ)
FRAME_BORDER_TOL = 0.008    # frame: มุมที่ชิดขอบภาพกว่านี้ (สัดส่วนด้าน) = กรอบโดนตัด ไม่ใช่มุมจริง
LINE_MAX_TILT = 20          # lines: เส้นเอียงจากแนวตั้ง/แนวนอนได้ไม่เกิน (องศา)
V_MIN_LEN = 0.22            # lines: ความยาวรวมขั้นต่ำของเส้นตั้ง (x ความสูงภาพ) — ยาวกว่าขอบโน้ต
H_MIN_LEN = 0.30            # lines: ความยาวรวมขั้นต่ำของเส้นนอน (x ความกว้างภาพ)
LINE_ANG_TOL = 3.0          # lines: segment ในกลุ่มเดียวกันต้องทิศต่างจากค่ากลางไม่เกิน (องศา)
LINE_FIT_TOL = 0.006        # lines: ปลาย segment ห่างจากเส้นที่ fit ได้ไม่เกิน (x ด้านยาวภาพ)
LINE_COVERAGE = 0.5         # lines: ความยาว segment รวม / ช่วงที่เส้นครอบคลุม ขั้นต่ำ (เส้นจริงต่อเนื่อง)
LINE_GROUP_TOL = 6.0         # lines: เส้นที่ทิศต่างจากค่ากลางของเส้นทั้งหมดเกินนี้ (องศา) ถูกตัด
MIN_SPREAD = 0.30           # lines: เส้นซ้าย-ขวา / บน-ล่าง ต้องห่างกันอย่างน้อย (สัดส่วนของภาพ)
NOTE_PAD = 0.012            # ขยาย mask โน้ต (ถ้าส่ง note_polygons มา) ก่อนลบออกจากการหาเส้น
ANGLE_RANGE = (55, 125)     # ตรวจผล: มุมภายในของกรอบ 4 มุม (องศา)
MAX_SIDE_RATIO = 2.2        # ตรวจผล: ด้านตรงข้ามยาวต่างกันได้ไม่เกินกี่เท่า
MAX_CANVAS = 3.0            # extent=image: ภาพผลใหญ่ได้ไม่เกินกี่เท่าของด้านยาวภาพเดิม
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# ==================================================================================


# ------------------------------------------------------------------ เรขาคณิต
def order_corners(pts):
    """เรียง 4 จุดเป็น TL, TR, BR, BL"""
    p = np.asarray(pts, np.float64).reshape(4, 2)
    c = p.mean(0)
    ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
    p = p[np.argsort(ang)]                       # เรียงตามมุมรอบจุดศูนย์กลาง (ทวนเข็มในพิกัดภาพ = ตามเข็มบนจอ)
    k = int(np.argmin(p.sum(1)))                 # TL = x+y น้อยสุด
    return np.roll(p, -k, axis=0)


def interior_angles(q):
    out = []
    for i in range(4):
        a, b, c = q[i - 1], q[i], q[(i + 1) % 4]
        v1, v2 = a - b, c - b
        cosv = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        out.append(math.degrees(math.acos(np.clip(cosv, -1, 1))))
    return out


def quad_ok(q):
    """กรอบ 4 มุมสมเหตุสมผลไหม (นูน, มุมไม่บิดมาก, ด้านตรงข้ามยาวใกล้กัน)"""
    q = np.asarray(q, np.float64)
    if not cv2.isContourConvex(q.astype(np.float32).reshape(-1, 1, 2)):
        return False, "not_convex"
    angs = interior_angles(q)
    if min(angs) < ANGLE_RANGE[0] or max(angs) > ANGLE_RANGE[1]:
        return False, f"angle {min(angs):.0f}-{max(angs):.0f}"
    s = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    if max(s[0], s[2]) / max(min(s[0], s[2]), 1) > MAX_SIDE_RATIO or \
       max(s[1], s[3]) / max(min(s[1], s[3]), 1) > MAX_SIDE_RATIO:
        return False, "side_ratio"
    return True, "ok"


def warp_points(pts, H):
    """แปลงพิกัดจุด (N,2) ด้วย homography H"""
    p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    if len(p) == 0:
        return np.zeros((0, 2))
    return cv2.perspectiveTransform(p, np.asarray(H, np.float64)).reshape(-1, 2)


def homography_from_quad(q, W, H, extent="quad"):
    """4 มุม (TL,TR,BR,BL) -> H ที่ทำให้กรอบเป็นสี่เหลี่ยมผืนผ้า + ขนาดภาพผล"""
    q = np.asarray(q, np.float64)
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    dst = np.float64([[0, 0], [w, 0], [w, h], [0, h]])
    Hm = cv2.getPerspectiveTransform(q.astype(np.float32), dst.astype(np.float32)).astype(np.float64)
    if extent == "image":
        img_c = warp_points([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], Hm)
        x0, y0 = img_c.min(0)
        x1, y1 = img_c.max(0)
        if (x1 - x0) <= MAX_CANVAS * max(W, H) and (y1 - y0) <= MAX_CANVAS * max(W, H):
            T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
            return T @ Hm, (int(math.ceil(x1 - x0)), int(math.ceil(y1 - y0)))
    return Hm, (int(round(w)), int(round(h)))


def _line_intersect(l1, l2):
    """เส้นแบบ homogeneous (a,b,c) -> จุดตัด"""
    p = np.cross(l1, l2)
    if abs(p[2]) < 1e-9:
        return None
    return p[:2] / p[2]


def _hline(p, q):
    return np.cross([p[0], p[1], 1.0], [q[0], q[1], 1.0])


# ------------------------------------------------------------------ วิธีที่ 2: กรอบไวท์บอร์ด
def find_frame_quad(rgb):
    """contour สี่เหลี่ยมใหญ่สุดที่มุมไม่ชิดขอบภาพ (พิกัดภาพเต็ม) หรือ None"""
    H, W = rgb.shape[:2]
    s = WORK_SIDE / max(H, W)
    small = cv2.resize(rgb, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb.copy()
    s = small.shape[1] / W
    h, w = small.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)

    masks = []
    edges = cv2.dilate(cv2.Canny(gray, 40, 120), np.ones((3, 3), np.uint8))
    masks.append(("edges", edges, cv2.RETR_LIST))
    # พื้นไวท์บอร์ด = สว่าง สีจืด (โน้ตสีสด ถูกเติมด้วย close)
    v_thr = max(120, int(np.percentile(hsv[..., 2], 40)))
    white = ((hsv[..., 1] < 60) & (hsv[..., 2] >= v_thr)).astype(np.uint8) * 255
    k = max(15, int(0.06 * max(h, w))) | 1
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    masks.append(("white", white, cv2.RETR_EXTERNAL))

    tol = FRAME_BORDER_TOL * max(h, w)
    best = None
    for name, m, mode in masks:
        cnts, _ = cv2.findContours(m, mode, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:15]:
            area = cv2.contourArea(c)
            if area < FRAME_MIN_AREA * h * w:
                break
            hull = cv2.convexHull(c)
            peri = cv2.arcLength(hull, True)
            approx = None
            for eps in (0.01, 0.02, 0.03, 0.04, 0.05):
                a = cv2.approxPolyDP(hull, eps * peri, True)
                if len(a) == 4:
                    approx = a.reshape(4, 2).astype(np.float64)
                    break
            if approx is None:
                continue
            if (approx[:, 0] < tol).any() or (approx[:, 0] > w - 1 - tol).any() or \
               (approx[:, 1] < tol).any() or (approx[:, 1] > h - 1 - tol).any():
                continue                                    # กรอบโดนขอบภาพตัด = ไม่ใช่มุมจริง
            q = order_corners(approx) / s
            ok, _ = quad_ok(q)
            if ok and (best is None or area > best[0]):
                best = (area, q, name)
            break                                           # ต่อ mask เอาเฉพาะ contour ใหญ่สุดที่เป็น 4 เหลี่ยม
    return (best[1], best[2]) if best else (None, None)


# ------------------------------------------------------------------ วิธีที่ 3: เส้นบนบอร์ด
def _note_mask(shape, note_polygons, scale):
    m = np.zeros(shape[:2], np.uint8)
    if note_polygons:
        for p in note_polygons:
            if p is None or len(p) < 3:
                continue
            cv2.fillPoly(m, [np.round(np.asarray(p, np.float64) * scale).astype(np.int32)], 255)
        k = max(3, int(NOTE_PAD * max(shape[:2]))) | 1
        m = cv2.dilate(m, np.ones((k, k), np.uint8))
    return m


def _cluster_lines(segs, axis, tol, min_len, line_tol):
    """รวม segment ที่อยู่แนวเดียวกัน -> [(line_homog, total_len, pos, pts)]
    axis=0: เส้นตั้ง (จัดกลุ่มตาม x ที่กลางภาพ) | axis=1: เส้นนอน (ตาม y)"""
    if not segs:
        return []
    items = []
    for x1, y1, x2, y2, pos in segs:
        items.append((pos, x1, y1, x2, y2, math.hypot(x2 - x1, y2 - y1)))
    items.sort()
    groups, cur = [], [items[0]]
    for it in items[1:]:
        if it[0] - cur[-1][0] <= tol:
            cur.append(it)
        else:
            groups.append(cur)
            cur = [it]
    groups.append(cur)
    out = []
    for g in groups:
        if sum(it[5] for it in g) < min_len:
            continue
        # เก็บเฉพาะ segment ที่ทิศใกล้มุมกลางของกลุ่ม แล้วตัด segment ที่ห่างจากเส้นที่ fit (ขอบโน้ตเรียงกันแต่ไม่ตรงแนว)
        ang = np.array([math.degrees(math.atan2(it[4] - it[2], it[3] - it[1])) % 180 for it in g])
        g = [it for it, a in zip(g, ang) if abs(a - np.median(ang)) <= LINE_ANG_TOL]
        for _ in range(2):
            if not g:
                break
            pts = np.float32([[it[1], it[2]] for it in g] + [[it[3], it[4]] for it in g])
            vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            line = _hline((x0, y0), (x0 + vx, y0 + vy))
            nrm = math.hypot(line[0], line[1])
            d = lambda x, y: abs(line[0] * x + line[1] * y + line[2]) / nrm
            g = [it for it in g if max(d(it[1], it[2]), d(it[3], it[4])) <= line_tol]
        if not g:
            continue
        pts = np.float32([[it[1], it[2]] for it in g] + [[it[3], it[4]] for it in g])
        L = sum(it[5] for it in g)
        span = float(np.ptp(pts[:, 1 - axis]))                # ช่วงที่เส้นครอบคลุมตามแนวเส้น
        if span < min_len or L < LINE_COVERAGE * span:
            continue
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        line = _hline((x0, y0), (x0 + vx, y0 + vy))
        out.append((line, L, float(np.mean([it[0] for it in g])), pts))
    return out


def find_board_lines(rgb, note_polygons=None):
    """เส้นยาวแนวตั้ง/แนวนอนบนบอร์ด (พิกัดภาพเต็ม) -> (verticals, horizontals) แต่ละตัว = (line, len, pos)"""
    H, W = rgb.shape[:2]
    s = min(1.0, WORK_SIDE / max(H, W))
    small = cv2.resize(rgb, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
    h, w = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    # เส้นหมึกบาง/ขอบกรอบ: black-hat (มืดกว่ารอบข้าง) + Canny รวมกัน
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    _, bh = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ed = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    m = cv2.bitwise_or(bh, ed)
    nm = _note_mask(small.shape, note_polygons, s)
    m[nm > 0] = 0

    segs = cv2.HoughLinesP(m, 1, np.pi / 360, threshold=60, minLineLength=int(0.06 * min(h, w)),
                           maxLineGap=int(0.02 * max(h, w)))
    vs, hs = [], []
    if segs is not None:
        for x1, y1, x2, y2 in segs.reshape(-1, 4).astype(np.float64):
            ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180
            if abs(ang - 90) <= LINE_MAX_TILT:              # ตั้ง
                xm = x1 + (x2 - x1) * ((h / 2 - y1) / (y2 - y1)) if y2 != y1 else x1
                vs.append((x1 / s, y1 / s, x2 / s, y2 / s, xm / s))
            elif ang <= LINE_MAX_TILT or ang >= 180 - LINE_MAX_TILT:   # นอน
                ym = y1 + (y2 - y1) * ((w / 2 - x1) / (x2 - x1)) if x2 != x1 else y1
                hs.append((x1 / s, y1 / s, x2 / s, y2 / s, ym / s))
    V = _consistent(_cluster_lines(vs, 0, 0.015 * W, V_MIN_LEN * H, LINE_FIT_TOL * max(H, W)))
    Hl = _consistent(_cluster_lines(hs, 1, 0.015 * H, H_MIN_LEN * W, LINE_FIT_TOL * max(H, W)))
    return V, Hl


def _line_angle(line):
    a, b, _ = line
    return math.degrees(math.atan2(-a, b)) % 180


def _consistent(lines):
    """ตัดเส้นที่ทิศต่างจากค่ากลาง (ถ่วงความยาว) ของกลุ่มเกิน LINE_GROUP_TOL เช่น ขอบโปสเตอร์/ขอบโน้ตเอียง
    (perspective ทำให้เส้นแบ่งลู่ต่างกันได้บ้าง จึงไม่ตั้งค่าแคบเกินไป)"""
    if len(lines) < 3:
        return lines
    ang = np.array([_line_angle(l[0]) for l in lines])
    w = np.array([l[1] for l in lines])
    order = np.argsort(ang)
    cw = np.cumsum(w[order])
    med = ang[order][np.searchsorted(cw, cw[-1] / 2)]
    return [l for l, a in zip(lines, ang) if abs(a - med) <= LINE_GROUP_TOL]


def find_line_quad(rgb, note_polygons=None):
    """เส้นตั้งซ้าย/ขวาสุด x เส้นนอนบน/ล่างสุด -> 4 มุม (TL,TR,BR,BL) หรือ None"""
    H, W = rgb.shape[:2]
    V, Hl = find_board_lines(rgb, note_polygons)
    if len(V) < 2:
        return None, "lines<2v", (V, Hl)
    V.sort(key=lambda t: t[2])
    left, right = V[0], V[-1]
    if right[2] - left[2] < MIN_SPREAD * W:
        return None, "lines_narrow", (V, Hl)
    Hl.sort(key=lambda t: t[2])
    if len(Hl) >= 2 and Hl[-1][2] - Hl[0][2] >= MIN_SPREAD * H:
        top, bot, sub = Hl[0][0], Hl[-1][0], "lines"
    else:                                                   # เส้นนอนไม่พอ: แก้เฉพาะการลู่ของเส้นตั้ง
        top, bot, sub = _hline((0, 0), (W, 0)), _hline((0, H), (W, H)), "lines_v"
    pts = [_line_intersect(top, left[0]), _line_intersect(top, right[0]),
           _line_intersect(bot, right[0]), _line_intersect(bot, left[0])]
    if any(p is None for p in pts):
        return None, "lines_parallel", (V, Hl)
    return np.float64(pts), sub, (V, Hl)


# ------------------------------------------------------------------ manual
BOARD_LABELS = {"board", "board_corners", "board_corner", "whiteboard", "kanban_board"}   # ชื่อ class มุมบอร์ด
COCO_NAME = "_annotations.coco.json"          # ชื่อไฟล์ที่ Roboflow export (COCO / COCO Segmentation)
RF_SUFFIX = re.compile(r"_(?:jpe?g|png|bmp|webp)\.rf\.[A-Za-z0-9]+$", re.I)   # ..._png.rf.ab12cd -> ชื่อเดิม


def _img_key(name):
    """ชื่อไฟล์ -> key สำหรับจับคู่ภาพ (ตัดนามสกุล + ส่วนที่ Roboflow เติมท้าย)"""
    return RF_SUFFIX.sub("", Path(str(name)).stem).lower()


def _poly_to_quad(pts):
    """polygon (N จุด) -> 4 มุม: 4 จุดใช้ตรง ๆ, มากกว่านั้นลดรูปด้วย approxPolyDP, ไม่ได้ 4 จุดใช้ minAreaRect"""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    if len(pts) == 4:
        return order_corners(pts)
    if len(pts) < 4:
        return None
    hull = cv2.convexHull(pts.astype(np.float32))
    peri = cv2.arcLength(hull, True)
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08):
        a = cv2.approxPolyDP(hull, eps * peri, True)
        if len(a) == 4:
            return order_corners(a.reshape(4, 2))
    return order_corners(cv2.boxPoints(cv2.minAreaRect(hull)))


def load_coco_corners(coco_path, labels=BOARD_LABELS):
    """อ่าน COCO ที่ export จาก Roboflow -> {key ชื่อภาพ: (4 มุม, ขนาดภาพใน COCO (w,h), ชนิด label)}
    รองรับ label class "board" แบบ polygon (Instance/Polygon tool — คลิก 4 มุม), keypoints 4 จุด
    หรือ bounding box (ได้แค่สี่เหลี่ยมตั้งตรง ไม่แก้ perspective — ใช้ polygon ดีกว่า)"""
    d = json.loads(Path(coco_path).read_text(encoding="utf-8"))
    cats = {c["id"] for c in d.get("categories", []) if str(c.get("name", "")).strip().lower() in labels}
    if not cats:
        return {}
    imgs = {im["id"]: im for im in d.get("images", [])}
    out = {}
    for an in d.get("annotations", []):
        if an.get("category_id") not in cats or an.get("image_id") not in imgs:
            continue
        im = imgs[an["image_id"]]
        q, kind = None, None
        seg = an.get("segmentation")
        if isinstance(seg, str):                               # บาง export เก็บเป็นข้อความ "[[x, y, ...]]"
            try:
                seg = json.loads(seg)
            except Exception:
                seg = None
        if isinstance(seg, list) and seg and isinstance(seg[0], list):
            biggest = max(seg, key=len)
            if len(biggest) >= 8:
                q, kind = _poly_to_quad(biggest), "polygon"
        if q is None and an.get("keypoints") and len(an["keypoints"]) >= 12:
            kp = np.float64(an["keypoints"]).reshape(-1, 3)
            kp = kp[kp[:, 2] > 0][:, :2]
            if len(kp) == 4:
                q, kind = order_corners(kp), "keypoints"
        if q is None and an.get("bbox"):
            x, y, w, h = an["bbox"]
            q, kind = order_corners([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]), "bbox"
        if q is None:
            continue
        rec = (q, (im.get("width"), im.get("height")), kind)
        names = {im.get("file_name", "")}
        if isinstance(im.get("extra"), dict) and im["extra"].get("name"):
            names.add(im["extra"]["name"])                     # ชื่อไฟล์เดิมก่อนอัปขึ้น Roboflow
        for n in names:
            if n:
                out[_img_key(n)] = rec
    return out


def coco_corners_for(img_path, rgb_shape, table):
    """หา 4 มุมของภาพนี้จากตาราง COCO แล้วปรับสเกล (เผื่อ Roboflow ย่อภาพตอน export) -> (มุม, ชนิด) หรือ (None, None)"""
    rec = table.get(_img_key(Path(img_path).name))
    if rec is None:
        return None, None
    q, (cw, ch), kind = rec
    H, W = rgb_shape[:2]
    if cw and ch and (cw != W or ch != H):
        q = q * np.array([W / cw, H / ch])
    return q, kind


def find_coco_file(images_arg, coco_arg=None):
    """--coco ที่ระบุ หรือ _annotations.coco.json ในโฟลเดอร์ภาพ (แบบ export ของ Roboflow)"""
    if coco_arg:
        return Path(coco_arg)
    src = Path(images_arg)
    cand = (src if src.is_dir() else src.parent) / COCO_NAME
    return cand if cand.exists() else None


def parse_corners(text):
    nums = [float(v) for v in text.replace(";", " ").replace(",", " ").split()]
    if len(nums) != 8:
        raise ValueError("--corners ต้องมี 4 จุด: 'x,y x,y x,y x,y'")
    return order_corners(np.float64(nums).reshape(4, 2))


# ------------------------------------------------------------------ ตัวหลัก
def find_board_corners(rgb, method="auto", corners=None, note_polygons=None):
    """-> (corners TL,TR,BR,BL หรือ None, method ที่ใช้, หมายเหตุ)"""
    notes = []
    if corners is not None:
        q = order_corners(corners)
        ok, why = quad_ok(q)
        if ok:
            return q, "manual", "ok"
        notes.append(f"manual:{why}")
        if method == "manual":
            return None, "none", ";".join(notes)
    if method in ("auto", "frame"):
        q, src = find_frame_quad(rgb)
        if q is not None:
            return q, "frame", src
        notes.append("frame:not_found")
    if method in ("auto", "lines"):
        q, sub, _ = find_line_quad(rgb, note_polygons)
        if q is not None:
            ok, why = quad_ok(q)
            if ok:
                return q, sub, "ok"
            notes.append(f"{sub}:{why}")
        else:
            notes.append(f"lines:{sub}")
    return None, "none", ";".join(notes)


def rectify_board(rgb, method="auto", corners=None, extent="auto", note_polygons=None):
    """ภาพ RGB -> (ภาพแก้แล้ว, info) ; หาไม่ได้ -> ภาพเดิม + H = identity (method = 'none')"""
    H, W = rgb.shape[:2]
    q, used, note = find_board_corners(rgb, method, corners, note_polygons)
    if q is None:
        I = np.eye(3)
        return rgb.copy(), {"method": "none", "note": note, "corners": None, "H": I.tolist(),
                            "H_inv": I.tolist(), "src_size": [W, H], "out_size": [W, H], "extent": "image"}
    ext = extent if extent != "auto" else ("quad" if used in ("manual", "frame") else "image")
    Hm, (ow, oh) = homography_from_quad(q, W, H, ext)
    out = cv2.warpPerspective(rgb, Hm, (ow, oh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out, {"method": used, "note": note, "corners": np.round(q, 1).tolist(),
                 "corners_out": np.round(warp_points(q, Hm), 1).tolist(),
                 "H": Hm.tolist(), "H_inv": np.linalg.inv(Hm).tolist(),
                 "src_size": [W, H], "out_size": [ow, oh], "extent": ext}


# ------------------------------------------------------------------ วัดผล (ไม่ต้องมี GT มุมบอร์ด)
def divider_tilt(rgb, note_polygons=None):
    """มุมเอียงเฉลี่ยจากแนวตั้งของเส้นแบ่งช่อง (องศา, ถ่วงตามความยาว) — ภาพหน้าตรง ~0"""
    V, _ = find_board_lines(rgb, note_polygons)
    if not V:
        return None, 0
    angs, ws = [], []
    for line, L, _, _ in V:
        a, b, _ = line                                       # a x + b y + c = 0 ; ทิศเส้น = (b, -a)
        angs.append(abs(math.degrees(math.atan2(-a, b)) % 180 - 90))
        ws.append(L)
    return float(np.average(angs, weights=ws)), len(V)


def divider_spread(rgb, note_polygons=None):
    """ความต่างของมุมเอียงระหว่างเส้นแบ่ง (max - min, องศา) — perspective ทำให้เส้นลู่เข้าหากัน ค่าจะมาก"""
    V, _ = find_board_lines(rgb, note_polygons)
    if len(V) < 2:
        return None
    t = []
    for line, _, _, _ in V:
        a, b, _ = line
        t.append(math.degrees(math.atan2(-a, b)) % 180 - 90)
    return float(max(t) - min(t))


def random_camera_homography(W, H, strength, rng):
    """จำลองกล้องเฉียง: เลื่อนมุมภาพเข้าด้านใน (keystone) + หมุนเล็กน้อย"""
    s = strength
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    d = rng.uniform(0, s, 4)
    side = rng.choice(["left", "right", "top", "bottom"])
    dst = src.copy()
    if side == "left":
        dst[0, 1] += d[0] * H; dst[3, 1] -= d[1] * H
    elif side == "right":
        dst[1, 1] += d[0] * H; dst[2, 1] -= d[1] * H
    elif side == "top":
        dst[0, 0] += d[0] * W; dst[1, 0] -= d[1] * W
    else:
        dst[3, 0] += d[0] * W; dst[2, 0] -= d[1] * W
    M = cv2.getPerspectiveTransform(src, dst).astype(np.float64)
    ang = math.radians(rng.uniform(-6, 6))
    c = np.array([W / 2, H / 2])
    R = cv2.getRotationMatrix2D(tuple(c), math.degrees(ang), 1.0)
    return np.vstack([R, [0, 0, 1]]) @ M, side


# ------------------------------------------------------------------ IO
def load_rgb(path):
    data = np.fromfile(str(path), np.uint8)                   # รองรับชื่อไฟล์ภาษาไทยบน Windows
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def imwrite(path, bgr, q=92):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    if ok:
        buf.tofile(str(path))


def draw_debug(rgb, info, lines=None):
    im = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    t = max(2, int(0.003 * max(im.shape[:2])))
    if lines:
        V, Hl = lines
        for col, group in (((255, 120, 0), V), ((0, 160, 255), Hl)):
            for _, _, _, pts in group:
                for i in range(0, len(pts) // 2):
                    cv2.line(im, tuple(map(int, pts[i])), tuple(map(int, pts[i + len(pts) // 2])), col, t)
    if info.get("corners"):
        q = np.int32(np.round(info["corners"]))
        cv2.polylines(im, [q.reshape(-1, 1, 2)], True, (0, 220, 0), t * 2)
        for i, (x, y) in enumerate(q):
            cv2.circle(im, (int(x), int(y)), t * 4, (0, 0, 255) if i == 0 else (0, 220, 0), -1)
    cv2.putText(im, f"method={info['method']}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
    return im


def list_images(src):
    src = Path(src)
    if src.is_dir():
        return sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
    if src.is_file():
        return [src]
    sys.exit(f"ไม่พบ: {src}")


def run_cli(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manual = parse_corners(a.corners) if a.corners else None
    coco = {}
    if manual is None:
        cf = find_coco_file(a.images, a.coco)
        if cf is not None:
            if not cf.exists():
                sys.exit(f"ไม่พบไฟล์ COCO: {cf}")
            coco = load_coco_corners(cf)
            print(f"COCO: {cf}  มีมุมบอร์ด (class {'/'.join(sorted(BOARD_LABELS))}) {len(set(map(id, coco.values())))} ภาพ")
    rows = []
    for p in list_images(a.images):
        rgb = load_rgb(p)
        c, kind = (manual, "cli") if manual is not None else coco_corners_for(p, rgb.shape, coco)
        auto_err, auto_m = None, None
        if a.eval and c is not None:                          # วัดตัวหามุมอัตโนมัติ เทียบกับมุมที่ label ไว้
            qa, auto_m, _ = find_board_corners(rgb, "auto")
            if qa is not None:
                auto_err = round(float(np.mean(np.linalg.norm(qa - order_corners(c), axis=1))
                                       / max(rgb.shape[:2]) * 100), 2)
        if kind == "bbox":
            print(f"  ! {p.name}: label board เป็นกล่อง (bbox) ไม่ใช่ polygon — แก้ perspective ไม่ได้ ควรวาดเป็น polygon 4 มุม")
        flat, info = rectify_board(rgb, a.method, c, a.extent)
        info["corners_source"] = kind if info["method"] == "manual" else None
        imwrite(out / f"{p.stem}_rectified.jpg", cv2.cvtColor(flat, cv2.COLOR_RGB2BGR))
        info["image"] = p.name
        (out / f"{p.stem}_rectify.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
        t0, _ = divider_tilt(rgb)
        t1, _ = divider_tilt(flat)
        if a.debug:
            imwrite(out / f"{p.stem}_debug.jpg", draw_debug(rgb, info, find_board_lines(rgb)))
        rows.append({"image": p.name, "method": info["method"], "note": info["note"],
                     "out_w": info["out_size"][0], "out_h": info["out_size"][1],
                     "divider_tilt_before": None if t0 is None else round(t0, 2),
                     "divider_tilt_after": None if t1 is None else round(t1, 2),
                     "auto_method": auto_m, "auto_corner_err_pct": auto_err})
        print(f"{p.name}: {info['method']:8s} {info['out_size'][0]}x{info['out_size'][1]}  "
              f"เส้นแบ่งเอียง {rows[-1]['divider_tilt_before']}° -> {rows[-1]['divider_tilt_after']}°  {info['note']}"
              + (f"  | auto={auto_m} คลาดจาก label {auto_err}% ของด้านยาว" if a.eval and c is not None else ""))
    _write_csv(out / "rectify_summary.csv", rows)
    print("เสร็จ ->", out.resolve())


def run_selftest(a):
    """บิดภาพด้วยมุมกล้องเฉียงที่รู้ค่า (H_true) แล้วแก้กลับ วัด: เส้นแบ่งเอียง/ลู่ ก่อน-หลัง + ความคลาดของมุม"""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    rows = []
    for p in list_images(a.images):
        rgb = load_rgb(p)
        H, W = rgb.shape[:2]
        q0, m0, _ = find_board_corners(rgb, a.method)        # มุมบนภาพต้นฉบับ (อ้างอิง)
        for k in range(a.selftest):
            Ht, side = random_camera_homography(W, H, a.strength, rng)
            warped = cv2.warpPerspective(rgb, Ht, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            flat, info = rectify_board(warped, a.method, None, a.extent)
            err = None
            if q0 is not None and info["corners"] is not None and m0 == info["method"]:
                back = warp_points(info["corners"], np.linalg.inv(Ht))   # มุมที่หาได้ แปลงกลับไปภาพต้นฉบับ
                err = float(np.mean(np.linalg.norm(back - q0, axis=1)) / max(W, H) * 100)
            r = {"image": p.name, "k": k, "side": side, "method_orig": m0, "method": info["method"],
                 "tilt_orig": divider_tilt(rgb)[0], "tilt_warped": divider_tilt(warped)[0],
                 "tilt_rectified": divider_tilt(flat)[0],
                 "spread_orig": divider_spread(rgb), "spread_warped": divider_spread(warped),
                 "spread_rectified": divider_spread(flat),
                 "corner_err_pct": err}
            rows.append({k_: (round(v, 2) if isinstance(v, float) else v) for k_, v in r.items()})
            if a.debug and k == 0:
                imwrite(out / f"{p.stem}_st{k}_warped.jpg", draw_debug(warped, info, find_board_lines(warped)))
                imwrite(out / f"{p.stem}_st{k}_rectified.jpg", cv2.cvtColor(flat, cv2.COLOR_RGB2BGR))
    _write_csv(out / "selftest.csv", rows)

    def med(key, rs):
        v = [r[key] for r in rs if r[key] is not None]
        return (f"{np.median(v):.2f}", len(v)) if v else ("-", 0)
    print(f"\nselftest {len(rows)} ครั้ง (strength {a.strength}) — ค่ามัธยฐาน:")
    for key in ("tilt_orig", "tilt_warped", "tilt_rectified", "spread_orig", "spread_warped", "spread_rectified",
                "corner_err_pct"):
        v, n = med(key, rows)
        print(f"  {key:18s} {v:>7s}  (n={n})")
    from collections import Counter
    print("  method:", dict(Counter(r["method"] for r in rows)))
    print("ผล ->", (out / "selftest.csv").resolve())


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="AUCC: rectify ภาพบอร์ดทั้งแผ่นด้วย homography")
    ap.add_argument("--images", required=True, help="ไฟล์ภาพ หรือโฟลเดอร์ภาพ")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "rectify_out"))
    ap.add_argument("--method", default="auto", choices=["auto", "frame", "lines", "manual"])
    ap.add_argument("--corners", default=None, help="มุมบอร์ด 4 จุด 'x,y x,y x,y x,y' (ใช้กับทุกภาพ)")
    ap.add_argument("--coco", default=None,
                    help="ไฟล์ _annotations.coco.json จาก Roboflow ที่มี class 'board' (ไม่ใส่ = หาในโฟลเดอร์ภาพเอง)")
    ap.add_argument("--extent", default="auto", choices=["auto", "quad", "image"])
    ap.add_argument("--eval", action="store_true",
                    help="วัดความคลาดของมุมที่หาอัตโนมัติ (frame/lines) เทียบกับมุมที่ label ไว้ใน COCO")
    ap.add_argument("--debug", action="store_true", help="บันทึกภาพแสดงเส้น/มุมที่หาได้")
    ap.add_argument("--selftest", type=int, default=0, help="จำนวนมุมกล้องเฉียงจำลองต่อภาพ (0 = ไม่ทดสอบ)")
    ap.add_argument("--strength", type=float, default=0.12, help="ความเฉียงของ selftest (สัดส่วนที่มุมเลื่อน)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    run_selftest(a) if a.selftest > 0 else run_cli(a)


if __name__ == "__main__":
    main()
