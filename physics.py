"""
Ecosystem AI v9.1 — physics.py
Map geometry, movement helpers, Spatial Hash Grid.

v9.1 fixes
──────────
• agent_size_visual() no longer inflates from energy — size is FIXED by base_mass.
  Energy is expressed through rendering color/brightness only (in play.py).
• Speed constants revised: K_SPEED removed (energy no longer drives base speed).
  MASS_SPEED_SCALE added — heavier body = slower base speed.
• SIZE_PER_ENERGY kept as ENERGY_GLOW_ALPHA (rendering hint only, not geometry).
"""
import math

WIDTH  = 3600
HEIGHT = 1800
CELL_SIZE = 420

# ─── Agent geometry ─────────────────────────────────────────────────────────
AGENT_BASE_SIZE  = 6
SIZE_PER_MASS    = 3.0          # pixels per unit mass — fixed at birth
ENERGY_GLOW_ALPHA = 0.06        # rendering hint ONLY — NOT added to radius
PLANT_RADIUS     = 6
SAFE_ZONE_RADIUS = 150.0

# ─── Movement ───────────────────────────────────────────────────────────────
MIN_SPEED        = 3.0
BASE_MAX_SPEED   = 14.0
MASS_SPEED_SCALE = 0.35         # v9.1: heavier mass → slower (replaces K_SPEED energy curve)
STARVATION_THRESHOLD = 8.0      # below this energy → proportional speed penalty
K_SPEED          = 0.02         # kept for backward import compat (unused in env_core v9.1)
MOMENTUM_BONUS   = 1.15
TURN_PENALTY     = 0.60
TURN_ENERGY_COST = 0.010       # [v9.2] 0.015→0.010: 방향 전환 페널티 완화
MOVE_COST        = 0.02        # [v9.2] 0.03→0.02: 이동 페널티 완화 (소형화 압력 감소)

# ─── Pure math helpers ──────────────────────────────────────────────────────
def wrap(x: float, lim: float) -> float:
    return x % lim

def tdx(x1: float, x2: float, lim: float) -> float:
    d = (x2 - x1) % lim
    return d - lim if d > lim / 2 else d

def tdsq(x1: float, y1: float, x2: float, y2: float) -> float:
    dx = tdx(x1, x2, WIDTH)
    dy = tdx(y1, y2, HEIGHT)
    return dx * dx + dy * dy

def safe_f(x) -> float:
    return float(x) if math.isfinite(float(x)) else 0.0

def agent_size(mass: float) -> float:
    """Physical collision radius — determined by base_mass (fixed at birth)."""
    return AGENT_BASE_SIZE + max(0.5, mass) * SIZE_PER_MASS

def agent_size_visual(mass: float, energy: float) -> float:
    """Visual render size — SAME as physical size. Energy affects color only.
    Energy is NOT added to the radius; call with energy for API compat but ignored.
    """
    return agent_size(mass)   # energy deliberately excluded: size is a fixed trait

def clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ─── Spatial Hash Grid ──────────────────────────────────────────────────────
class SpatialHashGrid:
    __slots__ = ("cell_size", "_grid")

    def __init__(self, cell_size: float = CELL_SIZE):
        self.cell_size = cell_size
        self._grid: dict = {}

    def _cell(self, x, y):
        return int(x // self.cell_size), int(y // self.cell_size)

    def insert(self, uid, x, y):
        c = self._cell(x, y)
        if c not in self._grid: self._grid[c] = set()
        self._grid[c].add(uid)

    def remove(self, uid, x, y):
        c = self._cell(x, y)
        b = self._grid.get(c)
        if b: b.discard(uid)

    def update(self, uid, ox, oy, nx, ny):
        oc = self._cell(ox, oy); nc = self._cell(nx, ny)
        if oc == nc: return
        ob = self._grid.get(oc)
        if ob: ob.discard(uid)
        if nc not in self._grid: self._grid[nc] = set()
        self._grid[nc].add(uid)

    def neighbours(self, x, y):
        cx, cy = self._cell(x, y)
        result = set()
        for ddx in (-1, 0, 1):
            for ddy in (-1, 0, 1):
                b = self._grid.get((cx + ddx, cy + ddy))
                if b: result |= b
        return result

    def rebuild(self, agents_by_id):
        self._grid.clear()
        for uid, a in agents_by_id.items():
            if a["alive"]: self.insert(uid, a["x"], a["y"])

    def clear(self):
        self._grid.clear()
