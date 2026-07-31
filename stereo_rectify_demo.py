"""
Interactive Stereo Rectification (ステレオ平行化) educational demo.

Inspired by Kosta Derpanis' "Visualization of the day: Stereo rectification".

Run modes:
  python stereo_rectify_demo.py               # interactive matplotlib GUI
  python stereo_rectify_demo.py --selftest    # headless numeric check, exit 0/1
  python stereo_rectify_demo.py --screenshot  # save screenshot_before/after
                                              # and screenshot_depth.png

The demo builds a small synthetic 3D scene, renders it through two "toed-in"
(converging) pinhole cameras, and lets you slide a rectification parameter
t in [0, 1] that morphs each view from the raw, misaligned image (t=0) to the
fully rectified image (t=1) where corresponding points lie on the same
horizontal scanline.

Code layout:
  --- Geometry helpers ---
  --- Scene ---
  --- Camera ---
  --- Renderer ---
  --- Rectifier ---
  --- State computation (glue) ---
  --- Overlays ---
  --- UI ---
  --- CLI ---

Conventions: camera looks along +z, image x to the right, image y downward
(standard computer-vision convention). Points are column vectors when it
matters; world->camera rotation is R, so X_cam = R @ (X_world - C).
"""

import argparse
import sys

import numpy as np
import cv2


# ----------------------------------------------------------------------------
# --- Geometry helpers ---
# ----------------------------------------------------------------------------
def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def skew(v):
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]], float)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


# ----------------------------------------------------------------------------
# --- Scene ---
# ----------------------------------------------------------------------------
def _cube_faces(center, size, color):
    """Return list of (4x3 verts, color) quads for an axis-aligned cube.

    y is 'down', so a cube resting on the ground has its bottom at larger y.
    """
    cx, cy, cz = center
    h = size / 2.0
    # 8 corners
    signs = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
             (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]
    v = [np.array([cx + sx * h, cy + sy * h, cz + sz * h], float)
         for sx, sy, sz in signs]
    # faces as vertex-index quads (order for a filled polygon)
    idx = [(0, 1, 2, 3),  # front (-z)
           (4, 5, 6, 7),  # back  (+z)
           (0, 1, 5, 4),  # top   (-y)
           (3, 2, 6, 7),  # bottom(+y)
           (1, 2, 6, 5),  # right (+x)
           (0, 3, 7, 4)]  # left  (-x)
    # slightly shade each face so the cube reads as 3D
    shades = [1.0, 0.55, 0.85, 0.5, 0.75, 0.65]
    faces = []
    for (a, b, c, d), sh in zip(idx, shades):
        col = tuple(int(np.clip(ch * sh, 0, 255)) for ch in color)
        faces.append((np.array([v[a], v[b], v[c], v[d]], float), col))
    return v, faces


class Scene:
    """Synthetic 3D scene: checkerboard ground, colored cubes, spheres.

    Primitives are stored generically so the renderer can depth-sort them:
      ('poly', Nx3 verts, (r,g,b))
      ('sphere', center3, radius_m, (r,g,b))
    """

    def __init__(self):
        self.ground = []     # ground-plane quads (verts 4x3, color)
        self.polys = []      # object polys (verts Nx3, color)
        self.spheres = []    # (center3, radius_m, color)
        self.tracked = []    # (point3, color) -- correspondence markers
        self.footprints = []  # ('cube'|'sphere', x, z, size) for the top view
        self._build()

    def _build(self):
        # --- checkerboard ground plane at y = 1.5 (below the cameras) ---
        # Each tile gets a small deterministic color jitter: a perfectly
        # periodic checkerboard aliases 1-D stereo matching (a match one
        # tile-period off looks identical), which no real scene does.
        gy = 1.5
        rng = np.random.default_rng(42)
        x0, x1, step = -4.0, 6.0, 1.0
        z0, z1 = 1.0, 9.0
        xs = np.arange(x0, x1, step)
        zs = np.arange(z0, z1, step)
        for i, xa in enumerate(xs):
            for j, za in enumerate(zs):
                dark = (i + j) % 2 == 0
                base = np.array((60, 60, 70) if dark else (200, 200, 210))
                c = tuple(int(v) for v in
                          np.clip(base + rng.integers(-22, 23, 3), 0, 255))
                quad = np.array([[xa, gy, za],
                                 [xa + step, gy, za],
                                 [xa + step, gy, za + step],
                                 [xa, gy, za + step]], float)
                self.ground.append((quad, c))

        # --- three colored cubes at different depths ---
        # Placed so every front-bottom (ground-contact) corner stays inside
        # both rectified views at t=1 and is not occluded by another object
        # -> all six tracked corners are measurable by the 1-D match.
        cube_specs = [
            ((0.0, gy - 0.4, 4.0), 0.8, (230, 60, 60)),    # red, near
            ((1.5, gy - 0.4, 4.7), 0.8, (60, 200, 90)),    # green, mid
            ((-1.6, gy - 0.4, 6.0), 0.8, (70, 110, 240)),  # blue, far
        ]
        self._cube_verts = []
        for center, size, color in cube_specs:
            verts, faces = _cube_faces(center, size, color)
            self.polys.extend(faces)
            self._cube_verts.append(verts)
            self.footprints.append(("cube", center[0], center[2], size))

        # --- spheres (rendered as depth-scaled filled circles) ---
        # placed clear of the tracked cube-ground contact corners
        self.spheres.append((np.array([0.75, gy - 0.35, 5.4]), 0.35, (245, 220, 40)))
        self.spheres.append((np.array([2.9, gy - 0.35, 6.5]), 0.35, (220, 70, 220)))
        for center, radius, _ in self.spheres:
            self.footprints.append(("sphere", center[0], center[2], radius))

        # --- tracked correspondence points: front-bottom cube corners ---
        # These sit at the cube/ground contact, so a small patch around them
        # contains structure at (nearly) a single depth in both views -- the
        # local appearance matches across the pair, which keeps the 1-D
        # template matching honest AND reliable. (Top corners have the far
        # ground as background: large intra-patch parallax breaks matching.)
        tcolors = [(255, 0, 0), (255, 128, 0), (255, 255, 0),
                   (0, 255, 128), (0, 200, 255), (200, 0, 255)]
        picks = [(0, 3), (0, 2), (1, 3), (1, 2), (2, 3), (2, 2)]
        for (ci, corner), col in zip(picks, tcolors):
            # corner indices 2/3 are the bottom (+y) front (-z) cube corners
            self.tracked.append((self._cube_verts[ci][corner].copy(), col))


# ----------------------------------------------------------------------------
# --- Camera ---
# ----------------------------------------------------------------------------
class StereoRig:
    """Two pinhole cameras with a common intrinsic matrix K.

    Left camera at the origin, right camera at (B, dy, 0). Both are toed-in by
    the convergence angle theta about the y-axis (so their optical axes cross
    in front of the rig). The right camera additionally carries a roll about
    its optical axis to emulate realistic misalignment.
    """

    def __init__(self, width=640, height=480, fx=500.0, fy=500.0):
        self.W, self.H = width, height
        self.K = np.array([[fx, 0, width / 2.0],
                           [0, fy, height / 2.0],
                           [0, 0, 1]], float)
        self.Kinv = np.linalg.inv(self.K)

    def poses(self, theta_deg, baseline, dy, roll_deg):
        """Return (R1, C1, R2, C2): world->camera rotations and centers."""
        th = np.deg2rad(theta_deg)
        rl = np.deg2rad(roll_deg)
        # world->camera rotations (see derivation in header comments):
        # left toes in toward +x, right toes in toward -x.
        R1 = Ry(-th)
        R2 = Rz(rl) @ Ry(th)
        C1 = np.array([0.0, 0.0, 0.0])
        C2 = np.array([baseline, dy, 0.0])
        return R1, C1, R2, C2

    def project(self, R, C, pts):
        """Project world points (Nx3) -> (pixels Nx2, depth N). depth>0 visible."""
        Xc = (R @ (pts.T - C.reshape(3, 1)))  # 3xN
        z = Xc[2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uvw = self.K @ Xc
            px = (uvw[:2] / uvw[2]).T
        return px, z


# ----------------------------------------------------------------------------
# --- Renderer ---
# ----------------------------------------------------------------------------
def render_view(rig, scene, R, C):
    """Painter's-algorithm render of the scene into an RGB uint8 image.

    The ground plane is drawn in a separate first pass: mean-depth sorting
    would otherwise let a ground tile *in front of* an object paint over the
    object's bottom rows (the tile's mean depth is smaller than the face's),
    erasing the object/ground contact line. Nothing standing on the ground
    can be occluded by the ground, so ground-first is correct here.
    """
    img = np.full((rig.H, rig.W, 3), 30, np.uint8)  # dark background

    def draw_poly(px, color):
        pts = np.round(px).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(img, [pts], color, cv2.LINE_AA)
        cv2.polylines(img, [pts], True, (20, 20, 20), 1, cv2.LINE_AA)

    # --- pass 1: ground tiles (far to near among themselves) ---
    gtiles = []
    for verts, color in scene.ground:
        px, z = rig.project(R, C, verts)
        if np.any(z <= 0.05):
            continue
        gtiles.append((float(np.mean(z)), px, color))
    gtiles.sort(key=lambda p: -p[0])
    for _, px, color in gtiles:
        draw_poly(px, color)

    # --- pass 2: objects ---
    prims = []  # (depth, kind, payload)

    # polygons
    for verts, color in scene.polys:
        px, z = rig.project(R, C, verts)
        if np.any(z <= 0.05):
            continue  # skip polys with vertices behind / too close
        prims.append((float(np.mean(z)), "poly", (px, color)))

    # spheres -> depth-scaled circles
    for center, radius, color in scene.spheres:
        px, z = rig.project(R, C, center.reshape(1, 3))
        if z[0] <= 0.05:
            continue
        r_px = rig.K[0, 0] * radius / z[0]
        prims.append((float(z[0]), "sphere", (px[0], r_px, color)))

    # far to near
    prims.sort(key=lambda p: -p[0])

    for _, kind, payload in prims:
        if kind == "poly":
            px, color = payload
            draw_poly(px, color)
        else:
            center_px, r_px, color = payload
            c = (int(round(center_px[0])), int(round(center_px[1])))
            r = max(1, int(round(r_px)))
            cv2.circle(img, c, r, color, -1, cv2.LINE_AA)
            cv2.circle(img, c, r, (20, 20, 20), 1, cv2.LINE_AA)
    return img


# ----------------------------------------------------------------------------
# --- Rectifier ---
# ----------------------------------------------------------------------------
class Rectifier:
    """Fusiello-style analytic rectification with a t in [0,1] morph.

    R_rect has its x-axis along the baseline; y/z are built by Gram-Schmidt
    against the average optical axis. Each camera's target rotation is
    M_i = R_rect @ R_i^T, and H_i(t) = K @ Rodrigues(t * rvec_i) @ K^-1
    interpolates the warp from identity (t=0) to full rectification (t=1).
    """

    def __init__(self, rig, R1, C1, R2, C2):
        self.rig = rig
        self.R1, self.C1, self.R2, self.C2 = R1, C1, R2, C2

        # optical axis of each camera in world coords = 3rd row of R (as a vec)
        z1 = R1[2, :]
        z2 = R2[2, :]
        r1 = unit(C2 - C1)              # new x-axis: baseline direction
        k = unit(z1 + z2)              # average optical axis
        r2 = unit(np.cross(k, r1))      # new y-axis
        r3 = unit(np.cross(r1, r2))     # new z-axis
        self.R_rect = np.vstack([r1, r2, r3])

        self.M1 = self.R_rect @ R1.T
        self.M2 = self.R_rect @ R2.T
        self.rvec1 = cv2.Rodrigues(self.M1)[0]
        self.rvec2 = cv2.Rodrigues(self.M2)[0]

    def H(self, which, t):
        rvec = self.rvec1 if which == 0 else self.rvec2
        M = cv2.Rodrigues(rvec * t)[0]
        return self.rig.K @ M @ self.rig.Kinv

    def eff_R(self, which, t):
        """Effective world->camera rotation of the warped view at time t."""
        rvec = self.rvec1 if which == 0 else self.rvec2
        M = cv2.Rodrigues(rvec * t)[0]
        return M @ (self.R1 if which == 0 else self.R2)

    def P(self, which, t):
        """Effective 3x4 projection matrix of the warped view at time t."""
        R = self.eff_R(which, t)
        C = self.C1 if which == 0 else self.C2
        return self.rig.K @ np.hstack([R, (-R @ C).reshape(3, 1)])

    def fundamental(self, t):
        """F such that x2^T F x1 = 0 for the two warped views at time t."""
        P1 = self.P(0, t)
        P2 = self.P(1, t)
        C1h = np.array([*self.C1, 1.0])
        e2 = P2 @ C1h
        F = skew(e2) @ P2 @ np.linalg.pinv(P1)
        return F


# ----------------------------------------------------------------------------
# --- State computation (glue) ---
# ----------------------------------------------------------------------------
class DemoState:
    """Holds current parameters and produces everything the UI/CLI needs."""

    def __init__(self, rig, scene):
        self.rig = rig
        self.scene = scene
        self.params = dict(t=0.0, theta=8.0, B=0.4, dy=0.08, roll=2.0)

    def compute(self):
        p = self.params
        R1, C1, R2, C2 = self.rig.poses(p["theta"], p["B"], p["dy"], p["roll"])
        rect = Rectifier(self.rig, R1, C1, R2, C2)
        t = p["t"]

        # raw rendered views
        raw_l = render_view(self.rig, self.scene, R1, C1)
        raw_r = render_view(self.rig, self.scene, R2, C2)

        H1 = rect.H(0, t)
        H2 = rect.H(1, t)
        warp_l = cv2.warpPerspective(raw_l, H1, (self.rig.W, self.rig.H))
        warp_r = cv2.warpPerspective(raw_r, H2, (self.rig.W, self.rig.H))
        # validity masks: which warped pixels come from inside the source frame
        white = np.full((self.rig.H, self.rig.W), 255, np.uint8)
        mask_l = cv2.warpPerspective(white, H1, (self.rig.W, self.rig.H))
        mask_r = cv2.warpPerspective(white, H2, (self.rig.W, self.rig.H))

        # tracked correspondences: raw pixel -> warped pixel via H(t)
        pts3 = np.array([p3 for p3, _ in self.scene.tracked])
        cols = [c for _, c in self.scene.tracked]
        pl_raw, zl = self.rig.project(R1, C1, pts3)
        pr_raw, zr = self.rig.project(R2, C2, pts3)

        def warp_pts(px, H):
            hom = np.hstack([px, np.ones((len(px), 1))])
            out = (H @ hom.T).T
            return out[:, :2] / out[:, 2:3]

        pl = warp_pts(pl_raw, H1)
        pr = warp_pts(pr_raw, H2)

        F = rect.fundamental(t)

        # max |dy| over correspondences that are visible in both views
        vis = (zl > 0.05) & (zr > 0.05)
        if np.any(vis):
            max_dy = float(np.max(np.abs(pl[vis, 1] - pr[vis, 1])))
        else:
            max_dy = float("nan")

        return dict(warp_l=warp_l, warp_r=warp_r, pl=pl, pr=pr, cols=cols,
                    vis=vis, F=F, max_dy=max_dy, rect=rect, t=t,
                    mask_l=mask_l, mask_r=mask_r)


# ----------------------------------------------------------------------------
# --- Overlays ---
# ----------------------------------------------------------------------------
def _draw_line_from_coeffs(img, line, color, thickness=1):
    """Draw a*x + b*y + c = 0 clipped to the image."""
    a, b, c = line
    W = img.shape[1]
    if abs(b) > abs(a):  # more horizontal: sample by x
        x0, x1 = 0, W - 1
        y0 = (-c - a * x0) / b
        y1 = (-c - a * x1) / b
        p0, p1 = (x0, y0), (x1, y1)
    else:               # more vertical: sample by y
        Hh = img.shape[0]
        y0, y1 = 0, Hh - 1
        x0 = (-c - b * y0) / a
        x1 = (-c - b * y1) / a
        p0, p1 = (x0, y0), (x1, y1)
    p0 = (int(round(p0[0])), int(round(p0[1])))
    p1 = (int(round(p1[0])), int(round(p1[1])))
    cv2.line(img, p0, p1, color, thickness, cv2.LINE_AA)


def draw_overlay(img, pts, other_pts, F, cols, vis, which,
                 show_epi=True, scanlines=True):
    """Return a copy of img with scanlines, epipolar lines and dot markers.

    which=0 -> left image; epipolar line for a point uses the OTHER view's
    point (l1 = F^T x2). which=1 -> right image (l2 = F x1).
    """
    out = img.copy()
    H, W = out.shape[:2]

    if scanlines:
        for y in range(0, H, 48):
            cv2.line(out, (0, y), (W - 1, y), (90, 90, 90), 1, cv2.LINE_AA)

    for i, col in enumerate(cols):
        if not vis[i]:
            continue
        bgr = col  # we keep RGB throughout; cv2 draws channels as given
        if show_epi:
            xo = np.array([other_pts[i, 0], other_pts[i, 1], 1.0])
            if which == 0:
                line = F.T @ xo   # epipolar line in left image
            else:
                line = F @ xo     # epipolar line in right image
            _draw_line_from_coeffs(out, line, col, 1)
        p = pts[i]
        c = (int(round(p[0])), int(round(p[1])))
        cv2.circle(out, c, 6, col, -1, cv2.LINE_AA)
        cv2.circle(out, c, 6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def make_anaglyph(left, right, scanlines=True):
    """Red-cyan anaglyph: luminance of left -> R, of right -> G and B."""
    gl = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
    gr = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)
    out = np.zeros_like(left)
    out[..., 0] = gl   # R from left
    out[..., 1] = gr   # G from right
    out[..., 2] = gr   # B from right
    if scanlines:
        H, W = out.shape[:2]
        for y in range(0, H, 48):
            cv2.line(out, (0, y), (W - 1, y), (90, 90, 90), 1, cv2.LINE_AA)
    return out


# ----------------------------------------------------------------------------
# --- Depth measurement (click-to-measure) & depth map ---
# ----------------------------------------------------------------------------
PATCH_HALF = 10  # template patch is (2*PATCH_HALF+1)^2 = 21x21 px
Z_MIN = 1.0      # nearest depth considered by the 1-D search (m)
JP_FONTS = ["Meiryo", "Yu Gothic", "MS Gothic", "sans-serif"]  # for JP hint


def _ray_poly(o, d, verts):
    """Ray / convex planar polygon intersection -> ray parameter or None."""
    n = np.cross(verts[1] - verts[0], verts[2] - verts[0])
    nn = np.linalg.norm(n)
    if nn < 1e-12:
        return None
    n = n / nn
    denom = d @ n
    if abs(denom) < 1e-9:
        return None
    tt = ((verts[0] - o) @ n) / denom
    if tt <= 1e-6:
        return None
    p = o + tt * d
    sign = 0
    k = len(verts)
    for i in range(k):
        a, b = verts[i], verts[(i + 1) % k]
        c = np.cross(b - a, p - a) @ n
        if abs(c) < 1e-12:
            continue
        s = 1 if c > 0 else -1
        if sign == 0:
            sign = s
        elif s != sign:
            return None
    return tt


def _ray_sphere(o, d, center, radius):
    """Ray / sphere intersection -> nearest positive ray parameter or None."""
    oc = o - center
    a = d @ d
    b = 2.0 * (d @ oc)
    c = oc @ oc - radius * radius
    disc = b * b - 4 * a * c
    if disc < 0:
        return None
    s = np.sqrt(disc)
    t1 = (-b - s) / (2 * a)
    if t1 > 1e-6:
        return t1
    t2 = (-b + s) / (2 * a)
    return t2 if t2 > 1e-6 else None


def raycast_scene(scene, origin, direction):
    """Nearest ray/scene intersection point in world coords, or None."""
    best = None
    for verts, _ in list(scene.ground) + list(scene.polys):
        tt = _ray_poly(origin, direction, verts)
        if tt is not None and (best is None or tt < best):
            best = tt
    for center, radius, _ in scene.spheres:
        tt = _ray_sphere(origin, direction, center, radius)
        if tt is not None and (best is None or tt < best):
            best = tt
    return None if best is None else origin + best * direction


def measure_depth(rig, scene, rect, r, x, y, B):
    """Honest 1-D stereo depth measurement at warped-left pixel (x, y).

    Takes a 15x15 template around the click in the LEFT warped image and
    template-matches it along the SAME ROWS of the RIGHT warped image only
    (a 1-D horizontal search -- the very thing rectification enables). The
    estimate uses only the two images, never the ground-truth projection.

    Disparity d = x_left - x_right, depth Z_est = fx * B / d (the warp
    H = K R K^-1 preserves K, so at t=1 the rectified intrinsics are still
    K and the formula is exact). Ground truth Z_true comes from casting a
    ray through the clicked pixel of the *effective* (virtually rotated)
    left camera into the 3D scene.

    Returns a dict, or None if the click is too close to the image border.
    """
    h = PATCH_HALF
    gl = cv2.cvtColor(r["warp_l"], cv2.COLOR_RGB2GRAY)
    gr = cv2.cvtColor(r["warp_r"], cv2.COLOR_RGB2GRAY)
    Hh, W = gl.shape
    x, y = int(round(x)), int(round(y))
    if not (h <= x < W - h and h <= y < Hh - h):
        return None

    fx = rig.K[0, 0]
    templ = gl[y - h:y + h + 1, x - h:x + h + 1]
    strip = gr[y - h:y + h + 1, :]        # same rows only -> 1-D search
    res = cv2.matchTemplate(strip, templ, cv2.TM_CCOEFF_NORMED)[0]
    x_r, d, score = None, None, float("nan")
    # physically plausible disparity range: 0 <= d <= fx*B/Z_MIN
    d_max = fx * B / Z_MIN
    jmax = min(len(res) - 1, x - h)                    # d >= 0
    jmin = max(0, int(np.floor(x - h - d_max)))        # d <= d_max
    if jmax >= jmin:
        seg = res[jmin:jmax + 1]
        j = int(np.argmax(seg))
        score = float(seg[j])
        jf = float(j)
        if 0 < j < len(seg) - 1:          # sub-pixel parabola refinement
            den = seg[j - 1] - 2 * seg[j] + seg[j + 1]
            if abs(den) > 1e-9:
                jf = j + 0.5 * (seg[j - 1] - seg[j + 1]) / den
        x_r = jmin + jf + h
        d = x - x_r
    Z_est = fx * B / d if (d is not None and d > 0.5) else None

    # ground truth via ray casting through the effective left camera
    Reff = rect.eff_R(0, r["t"])
    dir_w = Reff.T @ (rig.Kinv @ np.array([x, y, 1.0]))
    p_w = raycast_scene(scene, rect.C1, dir_w)
    Z_true = float((Reff @ (p_w - rect.C1))[2]) if p_w is not None else None

    return dict(x_l=(x, y), x_r=x_r, d=d, score=score,
                Z_est=Z_est, Z_true=Z_true)


def draw_measurement(img_l, img_r, m):
    """Draw the click, 1-D search band, and best match onto the RGB images."""
    h = PATCH_HALF
    x, y = m["x_l"]
    white = (255, 255, 255)
    cv2.rectangle(img_l, (x - h - 1, y - h - 1), (x + h + 1, y + h + 1),
                  white, 1, cv2.LINE_AA)
    cv2.drawMarker(img_l, (x, y), white, cv2.MARKER_CROSS, 13, 1, cv2.LINE_AA)
    # translucent band over the same rows of the right image (search strip)
    y0, y1 = max(0, y - h), min(img_r.shape[0], y + h + 1)
    band = img_r[y0:y1].astype(np.float32)
    img_r[y0:y1] = (0.65 * band + 0.35 * np.array([255, 255, 120])
                    ).astype(np.uint8)
    if m["x_r"] is not None:
        xr = int(round(m["x_r"]))
        cv2.rectangle(img_r, (xr - h - 1, y - h - 1), (xr + h + 1, y + h + 1),
                      white, 1, cv2.LINE_AA)
        cv2.drawMarker(img_r, (xr, y), white, cv2.MARKER_CROSS, 13, 1,
                       cv2.LINE_AA)
        if m["d"] is not None:
            org = (int(np.clip(xr + 12, 2, img_r.shape[1] - 95)),
                   int(max(y - 12, 14)))
            cv2.putText(img_r, "d=%.1fpx" % m["d"], org,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, white, 1, cv2.LINE_AA)


def format_measurement(m, t):
    """Return (readout text, color) for a measurement at rectify level t."""
    if m["Z_est"] is None:
        txt = "no reliable 1-D match (d <= 0 px, score %.2f)" % m["score"]
        col = "crimson"
    else:
        txt = "d = %.1f px  ->  Z_est = %.2f m" % (m["d"], m["Z_est"])
        if m["Z_true"] is not None:
            err = abs(m["Z_est"] - m["Z_true"]) / m["Z_true"] * 100.0
            txt += "  (true %.2f m, err %.1f%%)" % (m["Z_true"], err)
        col = "darkgreen"
    if t < 0.999:
        txt += "   画像が平行化されていません (t<1) — 行探索が失敗します"
        col = "crimson"
    elif m["score"] < 0.6:
        txt += "   [low match confidence]"
        col = "darkorange"
    return txt, col


def compute_depth_map(warp_l, warp_r, fx, B, mask_l=None, mask_r=None):
    """Dense depth map from SGBM disparity on the current warped pair.

    Returns float32 Z in meters, NaN where disparity is invalid. At t=1 the
    rectified pair yields clean depth bands; at t=0 the row-based matcher is
    fed misaligned rows and the result is visibly broken -- which is the
    teaching point. mask_l (uint8) marks warped-left pixels that come from
    inside the source frame; pixels near the warp border are dropped to
    suppress artifacts along the frame edge.
    """
    gl = cv2.cvtColor(warp_l, cv2.COLOR_RGB2GRAY)
    gr = cv2.cvtColor(warp_r, cv2.COLOR_RGB2GRAY)
    num_disp = int(np.ceil(fx * B / 1.2 / 16.0)) * 16   # cover Z >= 1.2 m
    num_disp = int(np.clip(num_disp, 64, 256))
    bs = 9
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=num_disp, blockSize=bs,
        P1=8 * bs * bs, P2=32 * bs * bs, uniquenessRatio=10,
        speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1)
    disp = sgbm.compute(gl, gr).astype(np.float32) / 16.0
    Z = np.full(disp.shape, np.nan, np.float32)
    valid = disp > 0.5
    # drop the featureless dark background (sky): SGBM's smoothness term
    # otherwise propagates frame-border matches across it
    valid &= gl > 40
    k = np.ones((13, 13), np.uint8)
    if mask_l is not None:
        valid &= cv2.erode((mask_l >= 255).astype(np.uint8), k).astype(bool)
    if mask_r is not None:
        # the matched pixel (x - d) must also lie inside the right frame
        er = cv2.erode((mask_r >= 255).astype(np.uint8), k).astype(bool)
        xs = np.arange(disp.shape[1])[None, :] - np.where(valid, disp, 0)
        xs = np.clip(np.round(xs).astype(int), 0, disp.shape[1] - 1)
        valid &= np.take_along_axis(er, xs, axis=1)
    Z[valid] = fx * B / disp[valid]
    return Z


# ----------------------------------------------------------------------------
# --- Rig views (external views of the cameras themselves) ---
# ----------------------------------------------------------------------------
# Both panels show the *virtually rotated* camera orientation at the current t,
# i.e. R_i(t) = Rodrigues(t * rvec_i) @ R_i -- exactly the interpolated
# rotation already applied to the images -- so the user can watch the two
# cameras themselves being "turned" as rectification progresses.

CAM_COLORS = ("tab:blue", "tab:red")   # L, R
CAM_LABELS = ("L", "R")


def draw_top_view(ax, rig, scene, rect, t):
    """Bird's-eye view of the XZ plane (looking down the y axis).

    Shows camera centers, the baseline, each camera's optical axis (arrow)
    and frustum wedge (two edge rays), plus scene-object footprints. At t=0
    the axes toe in and cross near the fixation point; at t=1 both axes are
    parallel and perpendicular to the baseline.
    """
    from matplotlib.patches import Rectangle, Circle

    ax.cla()

    # scene footprints (gray) for depth context
    for kind, x, z, s in scene.footprints:
        if kind == "cube":
            ax.add_patch(Rectangle((x - s / 2, z - s / 2), s, s,
                                   facecolor="0.65", edgecolor="0.4", lw=0.5))
        else:
            ax.add_patch(Circle((x, z), s, facecolor="0.65",
                                edgecolor="0.4", lw=0.5))

    centers = (rect.C1, rect.C2)
    half = (rig.W / 2.0) / rig.K[0, 0]   # tan of horizontal half field of view
    for which, (C, col, lab) in enumerate(zip(centers, CAM_COLORS, CAM_LABELS)):
        R = rect.eff_R(which, t)
        zax = R[2]                        # optical axis direction (world)
        # frustum wedge: the two horizontal edge rays of the field of view
        for sx in (-half, half):
            d = R.T @ unit(np.array([sx, 0.0, 1.0]))
            ax.plot([C[0], C[0] + 4.0 * d[0]], [C[2], C[2] + 4.0 * d[2]],
                    color=col, lw=0.9, alpha=0.45)
        # optical axis arrow
        ax.annotate("", xy=(C[0] + 2.0 * zax[0], C[2] + 2.0 * zax[2]),
                    xytext=(C[0], C[2]),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.6))
        ax.plot(C[0], C[2], "o", color=col, ms=6, zorder=5)
        ax.text(C[0], C[2] - 0.55, lab, color=col, fontsize=9,
                ha="center", va="top", fontweight="bold")

    # baseline segment
    ax.plot([rect.C1[0], rect.C2[0]], [rect.C1[2], rect.C2[2]],
            "k-", lw=1.2, zorder=4)

    ax.set_xlim(-3.0, 4.9)
    ax.set_ylim(-1.1, 6.6)
    ax.set_aspect("equal")
    ax.set_xticks([-2, 0, 2, 4])
    ax.set_yticks([0, 2, 4, 6])
    ax.tick_params(labelsize=7)
    ax.set_title("Top view", fontsize=9)


def draw_front_view(ax, rect, t):
    """Front view of the XY plane (looking at the cameras along -z).

    World x runs to the right and world 'up' (-y) is up on the plot. Shows
    camera centers (the right one sits lower by dy), each camera's up-vector
    arrow (roll tilts the right one at t=0), the baseline, and a dashed line
    through both centers along the rectified common horizontal axis: after
    rectification, image rows run along this line. At t=1 both up-vectors
    are parallel (aligned with the rectified common frame) even though dy
    keeps the centers at different heights.
    """
    from matplotlib.patches import Polygon

    ax.cla()

    C1, C2 = rect.C1, rect.C2
    b = unit(C2 - C1)   # baseline direction = rectified row direction

    def P(w):
        """World point/vector -> front-view plot coords (x right, -y up)."""
        return np.array([w[0], -w[1]])

    # dashed common horizontal axis (extended through both centers)
    e0 = P(C1 - 0.30 * b)
    e1 = P(C2 + 0.30 * b)
    ax.plot([e0[0], e1[0]], [e0[1], e1[1]], "--", color="0.5", lw=1.0)
    ax.text(e1[0] + 0.06, e1[1] - 0.05, "rectified row direction",
            fontsize=6.5, color="0.4", ha="left", va="top")

    # baseline segment (solid, between the centers)
    p1, p2 = P(C1), P(C2)
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], "k-", lw=1.2)

    for which, (C, col, lab) in enumerate(
            zip((C1, C2), CAM_COLORS, CAM_LABELS)):
        R = rect.eff_R(which, t)
        xw = R[0]        # camera x-axis (world)
        upw = -R[1]      # camera up = minus image-y axis (world)
        c2 = P(C)
        # camera body: small rectangle spanned by the camera's own x/up axes,
        # so roll (and the rectifying rotation) visibly tilts it
        w, h = 0.18, 0.12
        corners = [C + sx * (w / 2) * xw + sy * (h / 2) * (-upw)
                   for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        ax.add_patch(Polygon([P(c) for c in corners], closed=True,
                             facecolor="none", edgecolor=col, lw=1.4))
        # up-vector arrow
        u2 = P(upw)
        ax.annotate("", xy=(c2[0] + 0.30 * u2[0], c2[1] + 0.30 * u2[1]),
                    xytext=(c2[0], c2[1]),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.6))
        ax.plot(c2[0], c2[1], "o", color=col, ms=5, zorder=5)
        ax.text(c2[0], c2[1] - 0.11, lab, color=col, fontsize=9,
                ha="center", va="top", fontweight="bold")

    ax.set_xlim(-0.40, 1.40)
    ax.set_ylim(-0.62, 0.58)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([-0.4, 0, 0.4])
    ax.tick_params(labelsize=7)
    ax.set_title("Front view", fontsize=9)


# ----------------------------------------------------------------------------
# --- UI ---
# ----------------------------------------------------------------------------
def run_gui():
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider, Button, CheckButtons

    rig = StereoRig()
    scene = Scene()
    state = DemoState(rig, scene)

    flags = dict(anaglyph=False, epi=True, depth=False)
    measure = {"pt": None}   # last click in warped-left pixel coords

    fig = plt.figure(figsize=(12.5, 9))
    fig.canvas.manager.set_window_title("Stereo Rectification Demo")
    # dominant image panels on top
    ax_l = fig.add_axes([0.04, 0.52, 0.44, 0.44])
    ax_r = fig.add_axes([0.52, 0.52, 0.44, 0.44])
    im_l = ax_l.imshow(np.zeros((rig.H, rig.W, 3), np.uint8))
    im_r = ax_r.imshow(np.zeros((rig.H, rig.W, 3), np.uint8))
    for a in (ax_l, ax_r):
        a.set_xticks([]); a.set_yticks([])
    txt = fig.text(0.5, 0.492, "", ha="center", va="center", fontsize=11,
                   family="monospace")
    # click-to-measure readout (JP-capable font for the t<1 warning)
    txt_meas = fig.text(0.5, 0.462, "", ha="center", va="center", fontsize=10,
                        fontfamily=JP_FONTS)

    # small external "rig view" panels (bottom left)
    ax_top = fig.add_axes([0.04, 0.05, 0.21, 0.37])
    ax_front = fig.add_axes([0.28, 0.05, 0.21, 0.37])

    # depth-map panel occupying the rig-view area when enabled
    ax_depth = fig.add_axes([0.04, 0.05, 0.40, 0.37])
    cmap_depth = plt.get_cmap("turbo").copy()
    cmap_depth.set_bad("black")
    im_depth = ax_depth.imshow(np.full((rig.H, rig.W), np.nan, np.float32),
                               cmap=cmap_depth, vmin=1.0, vmax=8.0)
    ax_depth.set_xticks([]); ax_depth.set_yticks([])
    ax_depth.set_title("Depth map Z (m) — SGBM row matching", fontsize=9)
    ax_cbar = fig.add_axes([0.452, 0.08, 0.012, 0.31])
    cbar = fig.colorbar(im_depth, cax=ax_cbar)
    cbar.ax.tick_params(labelsize=7)
    ax_depth.set_visible(False)
    ax_cbar.set_visible(False)

    # sliders (bottom right)
    def mk_slider(y, label, lo, hi, val):
        ax = fig.add_axes([0.66, y, 0.28, 0.025])
        return Slider(ax, label, lo, hi, valinit=val)

    s_t = mk_slider(0.38, "Rectify t", 0.0, 1.0, state.params["t"])
    s_theta = mk_slider(0.33, "Converg. theta (deg)", 0.0, 15.0, state.params["theta"])
    s_B = mk_slider(0.28, "Baseline B (m)", 0.1, 1.0, state.params["B"])
    s_dy = mk_slider(0.23, "Vert. offset dy (m)", 0.0, 0.2, state.params["dy"])
    s_roll = mk_slider(0.18, "Roll (deg)", 0.0, 5.0, state.params["roll"])

    ax_chk = fig.add_axes([0.56, 0.03, 0.14, 0.13])
    chk = CheckButtons(ax_chk, ["Anaglyph", "Epipolar lines", "Depth map"],
                       [flags["anaglyph"], flags["epi"], flags["depth"]])
    ax_btn = fig.add_axes([0.80, 0.06, 0.12, 0.05])
    btn = Button(ax_btn, "Animate")

    def redraw():
        state.params.update(t=s_t.val, theta=s_theta.val, B=s_B.val,
                            dy=s_dy.val, roll=s_roll.val)
        r = state.compute()
        if flags["anaglyph"]:
            ana = make_anaglyph(r["warp_l"], r["warp_r"])
            im_l.set_data(ana)
            ax_l.set_title("Anaglyph (red = Left, cyan = Right)")
            ax_r.set_visible(False)
            im_r.set_visible(False)
            txt_meas.set_text("")
        else:
            ol = draw_overlay(r["warp_l"], r["pl"], r["pr"], r["F"], r["cols"],
                              r["vis"], 0, flags["epi"])
            orr = draw_overlay(r["warp_r"], r["pr"], r["pl"], r["F"], r["cols"],
                               r["vis"], 1, flags["epi"])
            # click-to-measure: re-run the 1-D match on the current images so
            # the readout updates live as the sliders (esp. t) move
            if measure["pt"] is not None:
                m = measure_depth(rig, scene, r["rect"], r,
                                  measure["pt"][0], measure["pt"][1],
                                  state.params["B"])
                if m is not None:
                    draw_measurement(ol, orr, m)
                    mtxt, mcol = format_measurement(m, r["t"])
                    txt_meas.set_text(mtxt)
                    txt_meas.set_color(mcol)
                else:
                    txt_meas.set_text("click too close to the image border")
                    txt_meas.set_color("crimson")
            else:
                txt_meas.set_text("Click the LEFT image to measure depth"
                                  "  (right-click to clear)")
                txt_meas.set_color("0.4")
            im_l.set_data(ol)
            im_r.set_data(orr)
            ax_l.set_title("Left camera")
            ax_r.set_title("Right camera")
            ax_r.set_visible(True)
            im_r.set_visible(True)
        # bottom-left area: either the rig views or the dense depth map
        if flags["depth"]:
            Z = compute_depth_map(r["warp_l"], r["warp_r"],
                                  rig.K[0, 0], state.params["B"],
                                  mask_l=r["mask_l"], mask_r=r["mask_r"])
            im_depth.set_data(Z)
            ax_top.set_visible(False)
            ax_front.set_visible(False)
            ax_depth.set_visible(True)
            ax_cbar.set_visible(True)
        else:
            ax_depth.set_visible(False)
            ax_cbar.set_visible(False)
            ax_top.set_visible(True)
            ax_front.set_visible(True)
            # rig views follow every parameter change (incl. Animate)
            draw_top_view(ax_top, rig, scene, r["rect"], r["t"])
            draw_front_view(ax_front, r["rect"], r["t"])
        txt.set_text("max |dy| of correspondences: %5.2f px   (t = %.2f)"
                     % (r["max_dy"], state.params["t"]))
        fig.canvas.draw_idle()

    def on_click(event):
        if event.inaxes is not ax_l or flags["anaglyph"]:
            return
        if event.xdata is None or event.ydata is None:
            return
        if event.button == 1:
            measure["pt"] = (event.xdata, event.ydata)
        elif event.button == 3:
            measure["pt"] = None
        else:
            return
        redraw()

    fig.canvas.mpl_connect("button_press_event", on_click)

    def on_slider(_):
        redraw()

    for s in (s_t, s_theta, s_B, s_dy, s_roll):
        s.on_changed(on_slider)

    def on_check(label):
        if label == "Anaglyph":
            flags["anaglyph"] = not flags["anaglyph"]
        elif label == "Epipolar lines":
            flags["epi"] = not flags["epi"]
        elif label == "Depth map":
            flags["depth"] = not flags["depth"]
        redraw()

    chk.on_clicked(on_check)

    def animate(_):
        import time
        steps = 40
        for k in range(steps + 1):
            s_t.set_val(k / steps)   # triggers redraw
            plt.pause(2.0 / steps)

    btn.on_clicked(animate)

    redraw()
    plt.show()


# ----------------------------------------------------------------------------
# --- Headless rendering (screenshots) ---
# ----------------------------------------------------------------------------
def render_figure(state, t, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    state.params["t"] = t
    r = state.compute()
    ol = draw_overlay(r["warp_l"], r["pl"], r["pr"], r["F"], r["cols"],
                      r["vis"], 0, True)
    orr = draw_overlay(r["warp_r"], r["pr"], r["pl"], r["F"], r["cols"],
                       r["vis"], 1, True)

    fig = plt.figure(figsize=(12, 8.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.0, 1.0],
                          hspace=0.15, wspace=0.12)
    a1 = fig.add_subplot(gs[0, 0])
    a2 = fig.add_subplot(gs[0, 1])
    a1.imshow(ol); a1.set_title("Left camera"); a1.set_xticks([]); a1.set_yticks([])
    a2.imshow(orr); a2.set_title("Right camera"); a2.set_xticks([]); a2.set_yticks([])
    a3 = fig.add_subplot(gs[1, 0])
    a4 = fig.add_subplot(gs[1, 1])
    draw_top_view(a3, state.rig, state.scene, r["rect"], t)
    draw_front_view(a4, r["rect"], t)
    fig.suptitle("Stereo rectification  t = %.1f   |   max |dy| = %.2f px"
                 % (t, r["max_dy"]), fontsize=13)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def render_depth_figure(state, path):
    """Headless figure: t=1 measurement + SGBM depth maps at t=0 vs t=1."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rig, scene = state.rig, state.scene
    B = state.params["B"]
    fx = rig.K[0, 0]

    # broken depth map at t=0 for contrast
    state.params["t"] = 0.0
    r0 = state.compute()
    Z0 = compute_depth_map(r0["warp_l"], r0["warp_r"], fx, B,
                           mask_l=r0["mask_l"], mask_r=r0["mask_r"])

    state.params["t"] = 1.0
    r = state.compute()
    Z1 = compute_depth_map(r["warp_l"], r["warp_r"], fx, B,
                           mask_l=r["mask_l"], mask_r=r["mask_r"])

    ol = draw_overlay(r["warp_l"], r["pl"], r["pr"], r["F"], r["cols"],
                      r["vis"], 0, show_epi=False)
    orr = draw_overlay(r["warp_r"], r["pr"], r["pl"], r["F"], r["cols"],
                       r["vis"], 1, show_epi=False)

    # synthesize a click at the first tracked point that measures cleanly
    m = None
    for i in range(len(r["cols"])):
        if not r["vis"][i]:
            continue
        m = measure_depth(rig, scene, r["rect"], r,
                          r["pl"][i, 0], r["pl"][i, 1], B)
        if m is not None and m["Z_est"] is not None:
            break
    if m is not None:
        draw_measurement(ol, orr, m)

    fig = plt.figure(figsize=(12, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0],
                          hspace=0.14, wspace=0.10)
    a1 = fig.add_subplot(gs[0, 0])
    a2 = fig.add_subplot(gs[0, 1])
    a1.imshow(ol); a1.set_title("Left camera (measured point), t = 1")
    a2.imshow(orr); a2.set_title("Right camera (1-D search band + match)")
    cmap = plt.get_cmap("turbo").copy()
    cmap.set_bad("black")
    a3 = fig.add_subplot(gs[1, 0])
    a3.imshow(Z0, cmap=cmap, vmin=1.0, vmax=8.0)
    a3.set_title("Depth map at t = 0 (not rectified): broken")
    a4 = fig.add_subplot(gs[1, 1])
    im = a4.imshow(Z1, cmap=cmap, vmin=1.0, vmax=8.0)
    a4.set_title("Depth map at t = 1 (rectified), Z = fx*B/d")
    fig.colorbar(im, ax=a4, fraction=0.04, pad=0.02, label="Z (m)")
    for a in (a1, a2, a3, a4):
        a.set_xticks([]); a.set_yticks([])
    if m is not None:
        mtxt, mcol = format_measurement(m, 1.0)
        fig.text(0.5, 0.945, mtxt, ha="center", fontsize=11, color=mcol,
                 fontfamily=JP_FONTS)
    fig.suptitle("Depth from disparity (click-to-measure + dense SGBM)",
                 fontsize=13, y=0.99)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# --- CLI ---
# ----------------------------------------------------------------------------
def run_selftest():
    rig = StereoRig()
    scene = Scene()
    state = DemoState(rig, scene)
    rng = np.random.default_rng(0)

    ok = True
    print("Self-test: |y_left - y_right| < 0.5 px at t=1 over random rigs")
    for trial in range(12):
        theta = rng.uniform(0, 15)
        B = rng.uniform(0.1, 1.0)
        dy = rng.uniform(0.0, 0.2)
        roll = rng.uniform(0.0, 5.0)
        state.params.update(t=1.0, theta=theta, B=B, dy=dy, roll=roll)
        r = state.compute()
        max_dy = r["max_dy"]
        passed = np.isfinite(max_dy) and max_dy < 0.5
        ok = ok and passed
        print("  trial %2d  theta=%5.2f B=%.2f dy=%.3f roll=%.2f  "
              "max|dy|=%.4f px  %s"
              % (trial, theta, B, dy, roll, max_dy,
                 "OK" if passed else "FAIL"))

    # --- part 2: click-to-measure depth accuracy at t=1 ---------------------
    # For each tracked correspondence point, run the same honest 1-D template
    # matching used by click-to-measure and require Z_est within 5% of the
    # analytic depth of the tracked 3D point in the rectified camera frame.
    print()
    print("Self-test 2: 1-D template-match depth vs ground truth at t=1 "
          "(tolerance 5%)")
    combos = [dict(theta=8.0, B=0.4, dy=0.08, roll=2.0),
              dict(theta=12.0, B=0.6, dy=0.15, roll=4.0)]
    margin = PATCH_HALF + 2
    tested = 0
    pts3 = np.array([p for p, _ in scene.tracked])
    for combo in combos:
        state.params.update(t=1.0, **combo)
        r = state.compute()
        Reff = r["rect"].eff_R(0, 1.0)
        print("  rig: theta=%.1f B=%.2f dy=%.2f roll=%.1f"
              % (combo["theta"], combo["B"], combo["dy"], combo["roll"]))
        print("    pt   d[px]    Z_est[m]  Z_true[m]  err%   status")
        for i in range(len(scene.tracked)):
            xl, yl = r["pl"][i]
            xr, yr = r["pr"][i]
            inb = (r["vis"][i]
                   and margin <= xl < rig.W - margin
                   and margin <= yl < rig.H - margin
                   and margin <= xr < rig.W - margin
                   and margin <= yr < rig.H - margin)
            if not inb:
                print("    %2d   (skipped: outside image margins)" % i)
                continue
            m = measure_depth(rig, scene, r["rect"], r, xl, yl, combo["B"])
            Z_true = float((Reff @ (pts3[i] - r["rect"].C1))[2])
            if m is None or m["Z_est"] is None:
                print("    %2d   no match  FAIL" % i)
                ok = False
                tested += 1
                continue
            err = abs(m["Z_est"] - Z_true) / Z_true
            passed = err < 0.05
            ok = ok and passed
            tested += 1
            print("    %2d   %6.2f   %7.3f   %7.3f   %4.1f   %s"
                  % (i, m["d"], m["Z_est"], Z_true, err * 100,
                     "OK" if passed else "FAIL"))
    if tested < 6:
        print("  FAIL: too few measurable points (%d)" % tested)
        ok = False

    print()
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def run_screenshot():
    rig = StereoRig()
    scene = Scene()
    state = DemoState(rig, scene)
    render_figure(state, 0.0, "screenshot_before.png")
    render_figure(state, 1.0, "screenshot_after.png")
    render_depth_figure(state, "screenshot_depth.png")
    print("Saved screenshot_before.png, screenshot_after.png "
          "and screenshot_depth.png")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true",
                    help="run headless numeric rectification check, exit 0/1")
    ap.add_argument("--screenshot", action="store_true",
                    help="save screenshot_before/after.png and "
                         "screenshot_depth.png")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(run_selftest())
    if args.screenshot:
        sys.exit(run_screenshot())
    run_gui()


if __name__ == "__main__":
    main()
