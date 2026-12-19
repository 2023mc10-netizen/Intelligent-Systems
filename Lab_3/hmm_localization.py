"""
HMM / Bayes-filter grid localization with noisy IR sensors.
Run:  streamlit run hmm_localization.py

Filter:  f_t = alpha * O_t @ T @ f_{t-1}
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import streamlit as st

# ----------------------------------------------------------------------------
# 1. Map  (0 = free, 1 = wall).  Matches the textbook figure (Fig. 15.7):
#    (2,0) is a wall and the wall in row 3 is at column 11.
#    The original spec had (2,0)=0 and a row-3 wall at column 10; set
#    USE_SPEC_MAP = True to use that version instead.
# ----------------------------------------------------------------------------
USE_SPEC_MAP = False

FIGURE_MAP = [
    [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0],
    [1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1],
    [1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0],
    [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0],
]
SPEC_MAP = [
    [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0],
    [1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1],
    [0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0],
    [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0],
]
GRID = np.array(SPEC_MAP if USE_SPEC_MAP else FIGURE_MAP)
ROWS, COLS = GRID.shape
N = ROWS * COLS
K = 400                                   # samples per step
DIRS = [(0, 1), (-1, 0), (0, -1), (1, 0)]  # E, N, W, S


def idx(r, c):
    return r * COLS + c


def rc(i):
    return divmod(int(i), COLS)


def is_free(r, c):
    return 0 <= r < ROWS and 0 <= c < COLS and GRID[r, c] == 0


# ----------------------------------------------------------------------------
# 2. Models
# ----------------------------------------------------------------------------
def true_bits(r, c):
    """[E, N, W, S]: 1 if neighbour is wall / out of bounds."""
    return np.array([0 if is_free(r + dr, c + dc) else 1 for dr, dc in DIRS])


def build_T():
    """T[j, i] = P(X_t = j | X_{t-1} = i): uniform over free neighbours, no staying."""
    T = np.zeros((N, N))
    for r in range(ROWS):
        for c in range(COLS):
            if GRID[r, c]:
                continue
            nbrs = [(r + dr, c + dc) for dr, dc in DIRS if is_free(r + dr, c + dc)]
            for nr, nc in nbrs:
                T[idx(nr, nc), idx(r, c)] = 1.0 / len(nbrs)
    return T


FREE = (GRID.flatten() == 0)
TRUE_BITS = np.array([true_bits(*rc(i)) for i in range(N)])
T = build_T()


def build_O(obs, eps):
    """Diagonal observation matrix; likelihood = (1-eps)^(4-dH) * eps^dH, 0 on walls."""
    dH = (TRUE_BITS != obs).sum(axis=1)
    like = (1 - eps) ** (4 - dH) * eps ** dH
    like[~FREE] = 0.0
    return np.diag(like)


def noisy_obs(r, c, eps):
    flips = (np.random.rand(4) < eps).astype(int)
    return np.bitwise_xor(true_bits(r, c), flips)


# ----------------------------------------------------------------------------
# 3. Simulation state
# ----------------------------------------------------------------------------
def reset():
    s = st.session_state
    movable = [i for i in range(N) if FREE[i] and T[:, i].sum() > 0]  # skip isolated cells
    s.true = int(np.random.choice(movable))
    s.f = FREE / FREE.sum()                    # f_0: uniform over free cells
    s.t = 0
    s.errors = []
    s.table = None
    s.obs = None


def do_step(eps):
    s = st.session_state
    s.true = int(np.random.choice(np.flatnonzero(T[:, s.true])))   # random walk
    r, c = rc(s.true)
    s.obs = noisy_obs(r, c, eps)
    f_bar = build_O(s.obs, eps) @ T @ s.f                          # O_t T f_{t-1}
    total = f_bar.sum()
    s.f = f_bar / total if total > 0 else FREE / FREE.sum()        # alpha = 1/sum
    s.t += 1

    samples = np.random.choice(N, size=K, p=s.f)
    sr, sc = np.divmod(samples, COLS)
    err = np.abs(sr - r) + np.abs(sc - c)
    s.errors.append(float(err.mean()))
    s.table = pd.DataFrame({
        "Sample Fit (r, c)": [f"({a}, {b})" for a, b in zip(sr, sc)],
        "Actual Location (r, c)": f"({r}, {c})",
        "Localization Error": err,
    })


if "f" not in st.session_state:
    reset()

# ----------------------------------------------------------------------------
# 4. GUI
# ----------------------------------------------------------------------------
st.set_page_config(page_title="HMM Robot Localization", layout="wide")
st.title("HMM Grid Localization: Noisy IR Sensors")

with st.sidebar:
    st.header("Controls")
    eps = st.slider("Sensor noise ε", 0.10, 0.30, 0.20, 0.01)
    if st.button("Step Forward", use_container_width=True):
        do_step(eps)
    if st.button("Auto-Run (20 Steps)", use_container_width=True):
        for _ in range(20):
            do_step(eps)
    if st.button("Reset Simulation", use_container_width=True):
        reset()
    st.caption(f"t = {st.session_state.t} | {int(FREE.sum())} free cells | K = {K} samples/step")

s = st.session_state
col_grid, col_err = st.columns([3, 2])

with col_grid:
    st.subheader("Belief heatmap  f(r, c)")
    belief = np.ma.masked_where(GRID == 1, s.f.reshape(ROWS, COLS))
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("#4a4a4a")
    fig, ax = plt.subplots(figsize=(10, 3.2))
    im = ax.imshow(belief, cmap=cmap, vmin=0, vmax=max(float(s.f.max()), 1e-9))
    ax.set_xticks(np.arange(-.5, COLS, 1), minor=True)
    ax.set_yticks(np.arange(-.5, ROWS, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.set_xticks(range(COLS))
    ax.set_yticks(range(ROWS))
    ax.tick_params(which="minor", length=0)
    tr, tc = rc(s.true)
    ax.plot(tc, tr, "o", ms=18, mfc="none", mec="blue", mew=3)
    ax.plot(tc, tr, "o", ms=6, color="blue", label="True robot")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, -0.12))
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    st.pyplot(fig)
    plt.close(fig)

    if s.obs is not None:
        names = "ENWS"
        show = lambda b: " ".join(f"{n}={v}" for n, v in zip(names, b))
        st.markdown(f"**Observed:** `{show(s.obs)}`  |  **True:** `{show(TRUE_BITS[s.true])}`")

with col_err:
    st.subheader("Average localization error")
    fig2, ax2 = plt.subplots(figsize=(5, 3.2))
    if s.errors:
        ax2.plot(range(1, len(s.errors) + 1), s.errors, marker="o")
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.set_xlabel("Step t")
    ax2.set_ylabel("Avg Manhattan error")
    ax2.set_ylim(bottom=0)
    ax2.grid(alpha=0.3)
    st.pyplot(fig2)
    plt.close(fig2)
    if s.errors:
        st.metric("Avg error (current step)", f"{s.errors[-1]:.2f}")

st.subheader("Sample error table (first 20 of 400)")
if s.table is not None:
    st.dataframe(s.table.head(20), use_container_width=True, hide_index=True)
else:
    st.info("Press **Step Forward** or **Auto-Run** to begin.")