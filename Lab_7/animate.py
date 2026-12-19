"""Pygame animation of the simulated flights + live classifier predictions.

Interactive:  python animate.py [--flight 0]
Export GIF :  python animate.py --flight 3 --export flight3.gif   (headless)

Keys: SPACE pause | LEFT/RIGHT change flight | UP/DOWN speed | R restart
      M switch model (linear 12 features  <->  + |phi|,|r|) | ESC quit
"""
import argparse, os, sys
ap = argparse.ArgumentParser()
ap.add_argument("--flight", type=int, default=0)
ap.add_argument("--export", type=str, default=None)
ap.add_argument("--scale", type=float, default=0.6, help="GIF resize factor")
args = ap.parse_args()
if args.export:
    os.environ["SDL_VIDEODRIVER"] = "dummy"

import numpy as np, pandas as pd, pygame

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = ["x", "y", "z", "vx", "vy", "vz", "phi", "theta", "psi", "p", "q", "r"]
df = pd.read_csv(os.path.join(HERE, "trajectories.csv"))
M = {"linear (12 features)": np.load(os.path.join(HERE, "model_base.npz")),
     "linear + |phi|,|r|": np.load(os.path.join(HERE, "model_abs.npz"))}
MODELS = list(M)
NF = int(df.flight_id.max()) + 1
DT = 0.1
W, H = 1100, 720
BLUE, RED, GREY = (70, 140, 255), (235, 80, 80), (120, 120, 130)
BG, PANEL, TXT = (18, 22, 30), (28, 34, 46), (230, 235, 240)

def load(fid):
    d = df[df.flight_id == fid].reset_index(drop=True)
    S = d[STATE].to_numpy()
    psi_u = np.unwrap(S[:, 8])
    probs = {}
    for name, m in M.items():
        X = S if len(m["mu"]) == 12 else np.column_stack([S, np.abs(S[:, 6]), np.abs(S[:, 11])])
        z = ((X - m["mu"]) / m["sd"]) @ m["w"] + float(m["b"])
        probs[name] = 1 / (1 + np.exp(-z))
    return dict(d=d, S=S, psi_u=psi_u, t=d.time.to_numpy(), lab=d.label.to_numpy(), keep=d.keep.to_numpy(), probs=probs)

pygame.init()
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("Quadcopter flight-mode recognition")
font = pygame.font.SysFont("dejavusansmono,consolas,monospace", 15)
big = pygame.font.SysFont("dejavusansmono,consolas,monospace", 22, bold=True)
clock = pygame.time.Clock()

VIEW = pygame.Rect(10, 10, 740, 520)
SCALE = 7.0  # px per metre

def txt(s, pos, f=font, c=TXT):
    screen.blit(f.render(s, True, c), pos)

def draw_drone(cx, cy, psi, phi, spin, color):
    # top-down: heading psi (CCW from +x, screen y is flipped)
    arm = 26
    fwd = np.array([np.cos(psi), -np.sin(psi)])
    side = np.array([-fwd[1], fwd[0]])
    c = np.array([cx, cy])
    tips = []
    for sgn_f, sgn_s in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
        v = (fwd * sgn_f + side * sgn_s) * arm * 0.7071
        tips.append(c + v)
        pygame.draw.line(screen, (200, 200, 210), c, c + v, 4)
    for i, tp in enumerate(tips):
        pygame.draw.circle(screen, (60, 66, 80), tp.astype(int), 12)
        a = spin + i * 0.8
        for k in (0, np.pi / 2):
            d = np.array([np.cos(a + k), np.sin(a + k)]) * 11
            pygame.draw.line(screen, (230, 230, 240), tp - d, tp + d, 2)
    pygame.draw.circle(screen, color, c.astype(int), 9)
    pygame.draw.line(screen, (255, 255, 120), c, c + fwd * 34, 3)       # nose / heading
    # bank indicator: offset a small marker to the side proportional to phi
    pygame.draw.circle(screen, (255, 200, 80), (c + side * np.clip(phi, -0.12, 0.12) * -140).astype(int), 4)

def run(fid, frames_out=None, step_samples=1):
    global SCALE
    F = load(fid)
    mi, speed, paused, t = 0, 1.0, False, 0.0
    spin, exporting = 0.0, frames_out is not None
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT: return None
            if e.type == pygame.KEYDOWN and not exporting:
                if e.key == pygame.K_ESCAPE: return None
                if e.key == pygame.K_SPACE: paused = not paused
                if e.key == pygame.K_r: t = 0.0
                if e.key == pygame.K_m: mi = (mi + 1) % len(MODELS)
                if e.key == pygame.K_UP: speed = min(8, speed * 1.5)
                if e.key == pygame.K_DOWN: speed = max(0.25, speed / 1.5)
                if e.key == pygame.K_RIGHT: return (fid + 1) % NF
                if e.key == pygame.K_LEFT: return (fid - 1) % NF
        tmax = F["t"][-1]
        if exporting: t += DT * step_samples
        elif not paused: t += clock.get_time() / 1000 * speed
        if t > tmax:
            if exporting: return "done"
            t = 0.0
        i = min(int(t / DT), len(F["t"]) - 1)
        S, name = F["S"], MODELS[mi]
        ip = lambda col: np.interp(t, F["t"], col)
        x, y, psi_u, phi = ip(S[:, 0]), ip(S[:, 1]), ip(F["psi_u"]), ip(S[:, 6])
        pr = F["probs"][name][i]
        truth = F["lab"][i]; pred = int(pr >= 0.5)

        screen.fill(BG)
        # ---- world view (camera follows the drone)
        pygame.draw.rect(screen, PANEL, VIEW, border_radius=8)
        screen.set_clip(VIEW)
        gx = 10 * SCALE
        ox, oy = (x * SCALE) % gx, (y * SCALE) % gx
        for k in range(-1, int(VIEW.w / gx) + 2):
            xx = VIEW.centerx - (VIEW.centerx - VIEW.x) // gx * gx + k * gx - ox
            pygame.draw.line(screen, (40, 48, 64), (xx, VIEW.y), (xx, VIEW.bottom))
        for k in range(-1, int(VIEW.h / gx) + 2):
            yy = VIEW.y + k * gx + oy
            pygame.draw.line(screen, (40, 48, 64), (VIEW.x, yy), (VIEW.right, yy))
        to_scr = lambda wx, wy: (VIEW.centerx + (wx - x) * SCALE, VIEW.centery - (wy - y) * SCALE)
        for j in range(1, i + 1):
            c = RED if F["lab"][j] else BLUE
            pygame.draw.line(screen, c, to_scr(S[j - 1, 0], S[j - 1, 1]), to_scr(S[j, 0], S[j, 1]), 3)
        spin += 0.9
        pc = RED if pred else BLUE
        draw_drone(VIEW.centerx, VIEW.centery, psi_u, phi, spin, pc)
        screen.set_clip(None)
        txt(f"Flight {fid}/{NF - 1}", (VIEW.x + 10, VIEW.y + 8), big)
        txt("trail: true mode  |  drone body: predicted mode", (VIEW.x + 10, VIEW.bottom - 24), font, (170, 175, 185))

        # ---- HUD panel
        hx = 765
        pygame.draw.rect(screen, PANEL, (hx, 10, W - hx - 10, 520), border_radius=8)
        txt(f"t = {t:5.1f} / {tmax:.1f} s  x{speed:.2f}", (hx + 12, 20))
        txt("TRUE", (hx + 12, 52)); txt(["STRAIGHT", "GENTLE TURN"][truth] + ("" if F["keep"][i] else " *trans"), (hx + 80, 52), big, RED if truth else BLUE)
        txt("PRED", (hx + 12, 84)); txt(["STRAIGHT", "GENTLE TURN"][pred], (hx + 80, 84), big, RED if pred else BLUE)
        ok = (pred == truth)
        txt("correct" if ok else "WRONG", (hx + 80, 114), font, (110, 220, 130) if ok else (255, 170, 60))
        txt(f"P(turn) = {pr:.2f}", (hx + 12, 140))
        pygame.draw.rect(screen, (50, 56, 70), (hx + 12, 162, 300, 10)); pygame.draw.rect(screen, RED, (hx + 12, 162, int(300 * pr), 10))
        pygame.draw.line(screen, TXT, (hx + 162, 158), (hx + 162, 176), 2)
        txt(f"model [M]: {name}", (hx + 12, 184), font, (170, 175, 185))
        vals = [("z", S[i, 2], "m"), ("vh", np.hypot(S[i, 3], S[i, 4]), "m/s"), ("phi", np.degrees(S[i, 6]), "deg"),
                ("psi", np.degrees(S[i, 8]), "deg"), ("r", S[i, 11], "rad/s")]
        for k, (n_, v_, u_) in enumerate(vals):
            txt(f"{n_:>3} = {v_:8.3f} {u_}", (hx + 12, 212 + 22 * k))
        # phi-r inset: the two-lobed turn pattern vs. straight cluster
        ix, iy, iw, ih = hx + 12, 340, 300, 175
        pygame.draw.rect(screen, (20, 24, 34), (ix, iy, iw, ih))
        pygame.draw.line(screen, GREY, (ix + iw // 2, iy), (ix + iw // 2, iy + ih)); pygame.draw.line(screen, GREY, (ix, iy + ih // 2), (ix + iw, iy + ih // 2))
        mp = lambda ph, rr: (ix + iw / 2 + np.clip(ph, -.12, .12) / .12 * iw / 2 * 0.95, iy + ih / 2 - np.clip(rr, -.25, .25) / .25 * ih / 2 * 0.95)
        for j in range(0, len(F["t"]), 2):
            pygame.draw.circle(screen, RED if F["lab"][j] else BLUE, mp(S[j, 6], S[j, 11]), 1)
        pygame.draw.circle(screen, (255, 255, 255), mp(S[i, 6], S[i, 11]), 6, 2)
        txt("phi (x) vs r (y): lobes = L/R turns", (ix, iy - 18), font, (170, 175, 185))

        # ---- timeline strips (true vs predicted)
        bx, bw = 10, W - 20
        pygame.draw.rect(screen, PANEL, (bx, 540, bw, 170), border_radius=8)
        txt("Timeline", (bx + 10, 546), font, (170, 175, 185))
        pp = F["probs"][name]
        for row, (lbl, arr) in enumerate([("true", F["lab"]), ("pred", (pp >= 0.5).astype(int))]):
            ry = 575 + row * 36
            txt(lbl, (bx + 10, ry + 4))
            n = len(arr)
            for j in range(n):
                x0 = bx + 60 + (bw - 80) * j / n
                c = (RED if arr[j] else BLUE)
                if row == 0 and not F["keep"][j]: c = GREY
                pygame.draw.rect(screen, c, (x0, ry, (bw - 80) / n + 1, 26))
        cx = bx + 60 + (bw - 80) * t / tmax
        pygame.draw.line(screen, (255, 255, 255), (cx, 570), (cx, 650), 2)
        acc = np.mean(((pp >= 0.5).astype(int) == F["lab"])[F["keep"]])
        txt(f"this flight (labelled samples): acc {acc:.3f} | grey = excluded transition | SPACE L/R UP/DN M", (bx + 10, 664), font, (170, 175, 185))
        pygame.display.flip()
        if exporting:
            frames_out.append(pygame.image.tostring(screen, "RGB"))
        else:
            clock.tick(60)

if args.export:
    from PIL import Image
    frames = []
    run(args.flight, frames_out=frames, step_samples=2)
    ims = [Image.frombytes("RGB", (W, H), f).resize((int(W * args.scale), int(H * args.scale)), Image.LANCZOS).quantize(64) for f in frames]
    ims[0].save(args.export, save_all=True, append_images=ims[1:], duration=100, loop=0, optimize=True)
    print("saved", args.export, len(ims), "frames")
else:
    fid = args.flight
    while fid is not None:
        fid = run(fid)
    pygame.quit()
