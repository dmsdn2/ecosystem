"""
Ecosystem AI v12.0 — env_core.py

v12 변경점 (v11 기반)
──────────────────────
[문제 ① carn 사실상 멸종 → 포식자 라인 유지]
• CARN_MIN_POP=5 이하로 떨어지면 _check_carn_emergency() 자동 발동
  - 생존 carn 유전자 변이 기반 스폰 (없으면 preset)
  - CARN_INJECT_COOLDOWN=2000f 간격, 1회 CARN_INJECT_COUNT=3마리
• Founder Protocol도 랜덤→생존자 유전자 변이 기반으로 교체
  - 환경에 적응된 유전자를 물려받아 즉사율 대폭 감소

[문제 ② mass 극단 소형화]
• BASE_DRAIN 계산에 MASS_DRAIN_EXP=0.75 지수 적용
  - 기존: BASE_DRAIN × mass (선형)
  - 변경: BASE_DRAIN × mass^0.75 (대형일수록 드레인 할인)
  - mass=0.5: +24% 드레인  mass=2.0: -19% 할인  mass=3.0: -28% 할인
  - 소형화 일변도 진화 압력 완화 → 체형 다양성 유지

[문제 ③ MER 지속 음수]
• R_DEATH -8.0 → -3.0
  - 초기 단명 에이전트(lifespan~47f) 에피소드 보상: -6.6 → -1.6
  - 현재 lifespan(797f)에서 MER: ~15.9 (변화 없음)
  - EV가 0에서 탈출할 여지 확보
"""
import random, math
from collections import deque, defaultdict

from physics import (
    WIDTH, HEIGHT, CELL_SIZE,
    wrap, tdx, tdsq, safe_f, agent_size, agent_size_visual, clamp,
    SpatialHashGrid, PLANT_RADIUS,
    MIN_SPEED, BASE_MAX_SPEED, MASS_SPEED_SCALE, STARVATION_THRESHOLD,
    MOMENTUM_BONUS, TURN_PENALTY, TURN_ENERGY_COST, MOVE_COST,
)
from biology import (
    GENOME_DEFAULTS, GENOME_RANGES,
    HERB_THRESHOLD, CARN_THRESHOLD,
    make_genome, make_genome_random, mutate_genome, crossover_genome,
    genome_preset_herb, genome_preset_carn, genome_preset_omni,
    species_label, species_name,
    genome_distance, versatility_bonus,
    genome_obs_vector, GENOME_OBS_DIM,
    population_entropy,
)

# ─── Actions ────────────────────────────────────────────────────────────────
NUM_ACTIONS = 13
MAX_AGENTS  = 800

# ─── Unified observation ───────────────────────────────────────────────────
_SELF_DIM       = 7
MAX_PLANT_SLOTS = 3
MAX_AGENT_SLOTS = 15
_AGENT_OBS_DIM  = 10
STATE_DIM = _SELF_DIM + GENOME_OBS_DIM + MAX_PLANT_SLOTS * 3 + MAX_AGENT_SLOTS * _AGENT_OBS_DIM
# = 7 + 8 + 9 + 150 = 174

SPECIES_STATE_DIM = {0: STATE_DIM, 1: STATE_DIM, 2: STATE_DIM}

# ─── Intel gating ─────────────────────────────────────────────────────────
INTEL_PLANT_SLOTS      = {1: 1, 2: 2, 3: 2, 4: 3, 5: 3}
INTEL_AGENT_SLOTS      = {1: 3, 2: 5, 3: 8, 4: 11, 5: 15}
INTEL_MATE_SCORE_SLOTS = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
ACTION_MIN_INTEL       = {10: 2, 11: 3, 12: 4}

# ─── Energy  (v11: 조기사멸 수정) ────────────────────────────────────────
TOTAL_ENERGY    = 30000
PLANT_ENERGY    = 25.0
INIT_ENERGY     = 60.0          # v11: 35 → 60  (+71%)
BASE_DRAIN      = 0.018         # v11: 0.03 → 0.018  (-40%)
VISION_DRAIN_K  = 0.00015
PROC_DRAIN_K    = 0.005 / 3.5
INTEL_DRAIN_K   = 0.003
DEF_DRAIN_K     = 0.004
IDLE_PENALTY_RATE = 0.004       # v11: 0.015 → 0.004  (-73%, 학습 초기 보호)
IDLE_GRACE      = 30            # v11: 이 프레임 이하 idle은 패널티 없음

# ─── Reproduction (v11: 번식 문턱 완화) ──────────────────────────────────
REPRO_COST           = 35.0     # v11: 40 → 35 (INIT_ENERGY와 동등 수준)
REPRO_CHILD_FRAC     = 0.40
REPRO_LOSS           = 4.0
MIN_CHILD_ENERGY     = 15.0
REPRO_COOLDOWN_MIN   = 40
REPRO_COOLDOWN_MAX   = 120
REPRO_DENSITY_LIMIT  = 7
REPRO_DENSITY_RADIUS = 180.0
CROSSOVER_GENOME_DIST = 0.35
REPRO_PARTNER_COST   = 0.55

# v11: 번식 타이머 완화
PROXIMITY_RADIUS_FACTOR = 3.0   # v11: 1.5 → 3.0  (더 넓은 구애 반경)
PROXIMITY_TIMER_REQ     = 12    # v11: 30 → 12  (더 빠른 번식 발동)
REPRO_ENERGY_THRESHOLD  = 0.50  # v11: 0.6 → 0.5

R_REPRODUCE_BASE = 1.5

# ─── Predation ──────────────────────────────────────────────────────────────
PREDATION_MIN_E    = 5.0
BASE_TRANSFER      = 0.80
COUNTER_ENERGY_FRAC = 0.08
COUNTER_DEF_CAP    = 1.5

# ─── Rewards ────────────────────────────────────────────────────────────────
R_ALIVE        = 0.03
R_DEATH        = -3.0   # v12: -8.0 → -3.0 (초기 단명 에이전트 MER 음수 완화)
R_ENERGY_SCALE = 0.5
R_EAT_PLANT    = 1.0
R_KILL_BASE    = 2.0

# ─── [v12] Mass 소형화 압력 완화 ────────────────────────────────────────────
MASS_DRAIN_EXP = 0.75   # BASE_DRAIN × mass^EXP (1.0=선형, <1.0=대형 할인)

# ─── Plants ─────────────────────────────────────────────────────────────────
PLANT_TYPES = {
    "normal": {"energy": 25.0, "weight": 0.6},
    "rich":   {"energy": 45.0, "weight": 0.2},
    "toxic":  {"energy": 12.0, "weight": 0.2, "toxic_dmg": 8.0},
}

# ─── Season ─────────────────────────────────────────────────────────────────
SEASON_PERIOD        = 20000
WINTER_PLANT_MULT    = 0.20

# ─── Terrain ────────────────────────────────────────────────────────────────
NUM_HUBS = 8
HUB_SIGMA = 200.0
_HUB_CANDIDATES = [
    (WIDTH*0.12, HEIGHT*0.18), (WIDTH*0.38, HEIGHT*0.12),
    (WIDTH*0.62, HEIGHT*0.12), (WIDTH*0.88, HEIGHT*0.18),
    (WIDTH*0.15, HEIGHT*0.82), (WIDTH*0.42, HEIGHT*0.88),
    (WIDTH*0.68, HEIGHT*0.88), (WIDTH*0.85, HEIGHT*0.75),
]
SAFE_ZONE_RADIUS = 32
SAFE_SIZE_LIMIT  = 25.0
SAFE_ATK_MULT    = 0.3

# ─── Founder Protocol ───────────────────────────────────────────────────────
FOUNDER_THRESHOLD = 10
FOUNDER_COUNT     = 30

# ─── [v12] Carn 보호 — 포식자 라인 유지 ────────────────────────────────────
CARN_MIN_POP         = 5       # 이 이하면 긴급 보충
CARN_INJECT_COUNT    = 3       # 1회 보충 수
CARN_INJECT_COOLDOWN = 2000    # 보충 최소 간격 (프레임)

# ─── [v11 A] 집단 방어 보너스 ────────────────────────────────────────────
GROUP_RADIUS     = 120.0        # 동종 탐지 반경 (px)
GROUP_MIN        = 3            # 최소 동종 수
GROUP_DEF_BONUS  = 1.35         # 집단 방어 배율
GROUP_MAX_BONUS  = 1.80         # 최대 배율 (n마리 증가할수록 로그 스케일)
R_GROUP_ALIVE    = 0.008        # 무리 안에 있을 때 추가 생존 보상

# ─── [v11 C] 국소 식물 고갈 ─────────────────────────────────────────────
DEPLETION_CELL_SIZE  = 300      # 고갈 추적 셀 크기 (px) — 허브보다 촘촘
DEPLETION_PER_EAT    = 0.25     # 식물 1개 섭취 시 고갈도 증가량
DEPLETION_MAX        = 2.0      # 최대 고갈도
DEPLETION_RECOVERY   = 0.002    # 프레임당 자연 회복량
DEPLETION_SPAWN_MULT = 0.25     # 고갈도=MAX 시 식물 스폰 배율 하한

# ─── Direction table ─────────────────────────────────────────────────────────
_DIRS = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,-1),(-1,1),(1,1),(0,0)]


def _pick_plant_type() -> str:
    r = random.random(); cum = 0.0
    for pt, info in PLANT_TYPES.items():
        cum += info["weight"]
        if r <= cum: return pt
    return "normal"

def _gen_safe_zones() -> list:
    positions = [
        (WIDTH*0.04, HEIGHT*0.06), (WIDTH*0.96, HEIGHT*0.06),
        (WIDTH*0.04, HEIGHT*0.94), (WIDTH*0.96, HEIGHT*0.94),
        (WIDTH*0.50, HEIGHT*0.08), (WIDTH*0.08, HEIGHT*0.50),
        (WIDTH*0.92, HEIGHT*0.50), (WIDTH*0.30, HEIGHT*0.50),
        (WIDTH*0.70, HEIGHT*0.50), (WIDTH*0.50, HEIGHT*0.35),
        (WIDTH*0.50, HEIGHT*0.65),
    ]
    return [{"x": x, "y": y, "r": SAFE_ZONE_RADIUS} for x, y in positions]


def _fertility_mult(f: float) -> float:
    mult = 1.0 - 0.7 * (f - 0.5) / 1.5
    return max(0.3, min(1.0, mult))


# ════════════════════════════════════════════════════════════════════════════
class EcosystemCore:

    def __init__(self, init_herbs=400, init_carns=60, init_omnis=80):
        # v11: carn 초기값 160 → 60 (초기 포식 압력 완화)
        self.init_herbs = init_herbs
        self.init_carns = init_carns
        self.init_omnis = init_omnis
        self._agent_grid = SpatialHashGrid(CELL_SIZE)
        self._plant_grid = SpatialHashGrid(CELL_SIZE)
        self.reset()

    # ── Properties ────────────────────────────────────────────────────────
    @property
    def alive_agents(self):
        return [a for a in self.agents_by_id.values() if a["alive"]]
    @property
    def herb_count(self):
        return sum(1 for a in self.alive_agents if species_label(a) == 0)
    @property
    def carn_count(self):
        return sum(1 for a in self.alive_agents if species_label(a) == 1)
    @property
    def omni_count(self):
        return sum(1 for a in self.alive_agents if species_label(a) == 2)
    @property
    def plant_count(self): return len(self.plants)
    @property
    def agent_energy(self):
        return sum(a["energy"] for a in self.alive_agents)
    @property
    def plant_energy(self):
        return sum(p["energy"] for p in self.plants.values())
    def avg_lifespan(self, sp):
        return self.life_sum[sp] / max(1, self.life_count[sp])

    @property
    def season_phase(self) -> float:
        return (self.frame_count % SEASON_PERIOD) / SEASON_PERIOD
    @property
    def is_winter(self) -> bool:
        return self.season_phase >= 0.5
    @property
    def season_name(self) -> str:
        return "winter" if self.is_winter else "summer"

    def _season_plant_mult(self) -> float:
        if self.is_winter: return WINTER_PLANT_MULT
        return 1.0

    # ── [v11 B] 계통 추적 헬퍼 ────────────────────────────────────────────
    def _lineage_birth(self, agent):
        lid = agent["lineage_id"]
        if lid not in self.lineage_stats:
            self.lineage_stats[lid] = {"births": 0, "deaths": 0,
                                        "max_gen": 0, "first_frame": self.frame_count}
        self.lineage_stats[lid]["births"] += 1
        self.lineage_stats[lid]["max_gen"] = max(
            self.lineage_stats[lid]["max_gen"], agent["generation"])

    def _lineage_death(self, agent):
        lid = agent["lineage_id"]
        if lid not in self.lineage_stats:
            self.lineage_stats[lid] = {"births": 0, "deaths": 0,
                                        "max_gen": 0, "first_frame": self.frame_count}
        self.lineage_stats[lid]["deaths"] += 1

    # ── [v11 C] 고갈 맵 헬퍼 ──────────────────────────────────────────────
    def _depletion_cell(self, x, y):
        return int(x // DEPLETION_CELL_SIZE), int(y // DEPLETION_CELL_SIZE)

    def _get_depletion(self, x, y) -> float:
        return self.cell_depletion.get(self._depletion_cell(x, y), 0.0)

    def _add_depletion(self, x, y, amount=DEPLETION_PER_EAT):
        c = self._depletion_cell(x, y)
        cur = self.cell_depletion.get(c, 0.0)
        self.cell_depletion[c] = min(DEPLETION_MAX, cur + amount)

    def _recover_depletion(self):
        """프레임당 전체 셀 자연 회복. 0이 된 셀은 딕셔너리에서 제거."""
        to_del = []
        for c, v in self.cell_depletion.items():
            nv = v - DEPLETION_RECOVERY
            if nv <= 0: to_del.append(c)
            else: self.cell_depletion[c] = nv
        for c in to_del: del self.cell_depletion[c]

    def _depletion_spawn_mult(self, x, y) -> float:
        dep = self._get_depletion(x, y)
        # dep=0 → 1.0, dep=MAX → DEPLETION_SPAWN_MULT
        return 1.0 - (1.0 - DEPLETION_SPAWN_MULT) * (dep / DEPLETION_MAX)

    # ── Agent factory ─────────────────────────────────────────────────────
    def _make(self, x, y, genome, energy=None, parent_id=None,
              lineage_id=None, generation=0) -> dict:
        if energy is None:
            energy = INIT_ENERGY
        energy = max(MIN_CHILD_ENERGY, energy)
        pid = self._nid; self._nid += 1
        genome.setdefault("fertility", 1.0)
        a = {
            "id": pid, "genome": genome,
            "x": float(x), "y": float(y),
            "prev_x": float(x), "prev_y": float(y),
            "alive": True,
            "energy": float(energy), "age": 0,
            "kills": 0, "children": 0,
            "idle_frames": 0, "last_dir": None,
            "parent_id": parent_id,
            "repro_cooldown": 0, "momentum": 0,
            "lineage_id": lineage_id if lineage_id is not None else pid,
            "generation": generation,
            "_atk_mod": 1.0, "_def_mod": 1.0,
            "proximity_timer": 0,
            "proximity_partner_id": None,
            # v11: 집단 방어 캐시 (매 프레임 갱신)
            "group_size": 0,
        }
        self._lineage_birth(a)
        return a

    def _make_plant(self, x, y, ptype):
        pid = self._plant_nid; self._plant_nid += 1
        return {"id": pid, "x": float(x), "y": float(y),
                "energy": PLANT_TYPES[ptype]["energy"], "type": ptype}

    # ── Terrain & season ──────────────────────────────────────────────────
    def _seasonal_mult(self, hub_idx):
        phase = hub_idx * (2 * math.pi / max(len(self.hubs), 1))
        base = 0.3 + 1.2 * (0.5 + 0.5 * math.sin(
            2 * math.pi * self.frame_count / SEASON_PERIOD + phase))
        return base * self._season_plant_mult()

    def _fertility_at(self, x, y):
        best = 0.0
        for hx, hy in self.hubs:
            dx = tdx(x, hx, WIDTH); dy = tdx(y, hy, HEIGHT)
            f = math.exp(-(dx*dx + dy*dy) / (2 * HUB_SIGMA * HUB_SIGMA))
            if f > best: best = f
        return min(1.0, best * 1.5)

    def _terrain_speed(self, x, y):
        return 0.7 + 0.3 * self._fertility_at(x, y)

    # ── Plant spawning (v11: 고갈도 반영) ────────────────────────────────
    def _spawn_plant(self):
        weights = [max(0.05, self._seasonal_mult(i)) for i in range(len(self.hubs))]
        total = sum(weights); r = random.random() * total; cum = 0.0
        hub = self.hubs[0]
        for i, w in enumerate(weights):
            cum += w
            if r <= cum: hub = self.hubs[i]; break
        x = wrap(hub[0] + random.gauss(0, HUB_SIGMA), WIDTH)
        y = wrap(hub[1] + random.gauss(0, HUB_SIGMA), HEIGHT)
        # v11: 고갈된 셀은 스폰 확률 감소
        dep_mult = self._depletion_spawn_mult(x, y)
        if random.random() > dep_mult:
            # 다른 허브로 재시도 (1회)
            hub2 = random.choice(self.hubs)
            x = wrap(hub2[0] + random.gauss(0, HUB_SIGMA), WIDTH)
            y = wrap(hub2[1] + random.gauss(0, HUB_SIGMA), HEIGHT)
        return self._make_plant(x, y, _pick_plant_type())

    def _add_plant(self, p):
        self.plants[p["id"]] = p
        self._plant_grid.insert(p["id"], p["x"], p["y"])

    def _remove_plant(self, pid):
        p = self.plants.pop(pid, None)
        if p: self._plant_grid.remove(pid, p["x"], p["y"])

    # ── Reset ─────────────────────────────────────────────────────────────
    def reset(self):
        self.agents_by_id = {}
        self.plants = {}
        self._pending = []
        self._nid = 0; self._plant_nid = 0
        self.frame_count = 0
        self._energy_pool = 0.0
        self.total_births  = [0, 0, 0]
        self.total_deaths  = [0, 0, 0]
        self.life_sum = [0, 0, 0]; self.life_count = [0, 0, 0]
        self.total_kills = 0
        self.recent_kills = deque(maxlen=400)
        self.period_births = [0, 0, 0]
        self.period_deaths = [0, 0, 0]
        self.period_kills = 0
        self.founder_events = 0
        self.lineage_log = deque(maxlen=20000)
        # v11 B: 계통 생존 통계
        self.lineage_stats: dict = {}
        self.action_counts = [0] * NUM_ACTIONS
        self.perceived_map = {}
        self.hubs = list(_HUB_CANDIDATES[:NUM_HUBS])
        self.safe_zones = _gen_safe_zones()
        # v11 C: 고갈 맵
        self.cell_depletion: dict = {}
        # v12: carn 긴급 보충 타이머
        self._last_carn_inject = 0
        self._agent_grid.clear(); self._plant_grid.clear()

        # v11: herb는 허브 근처에 클러스터 스폰 (초기 먹이 접근성 향상)
        for i in range(self.init_herbs):
            hub = self.hubs[i % len(self.hubs)]
            x = wrap(hub[0] + random.gauss(0, HUB_SIGMA * 0.8), WIDTH)
            y = wrap(hub[1] + random.gauss(0, HUB_SIGMA * 0.8), HEIGHT)
            a = self._make(x, y, genome_preset_herb(), energy=INIT_ENERGY)
            self.agents_by_id[a["id"]] = a
            self._agent_grid.insert(a["id"], a["x"], a["y"])

        # v11: carn은 herb와 거리를 두고 스폰 (초기 대학살 방지)
        for _ in range(self.init_carns):
            x = random.uniform(0, WIDTH); y = random.uniform(0, HEIGHT)
            a = self._make(x, y, genome_preset_carn(), energy=INIT_ENERGY)
            self.agents_by_id[a["id"]] = a
            self._agent_grid.insert(a["id"], a["x"], a["y"])

        for _ in range(self.init_omnis):
            x = random.uniform(0, WIDTH); y = random.uniform(0, HEIGHT)
            a = self._make(x, y, genome_preset_omni(), energy=INIT_ENERGY)
            self.agents_by_id[a["id"]] = a
            self._agent_grid.insert(a["id"], a["x"], a["y"])

        used = sum(a["energy"] for a in self.agents_by_id.values())
        for _ in range(int(max(0, TOTAL_ENERGY - used) / PLANT_ENERGY)):
            self._add_plant(self._spawn_plant())
        return self.get_universal_states()

    def _return_energy(self, energy):
        if energy <= 0: return
        self._energy_pool += energy
        n = int(self._energy_pool / PLANT_ENERGY)
        for _ in range(n): self._add_plant(self._spawn_plant())
        self._energy_pool -= n * PLANT_ENERGY

    # ── Safe-zone ─────────────────────────────────────────────────────────
    def _in_safe_zone(self, a):
        if a["genome"]["base_mass"] > SAFE_SIZE_LIMIT / 5.0: return False
        ax, ay = a["x"], a["y"]
        for z in self.safe_zones:
            if tdsq(ax, ay, z["x"], z["y"]) < z["r"]**2: return True
        return False

    def _nearest_sz_dist(self, x, y):
        best = float("inf")
        for z in self.safe_zones:
            d = math.sqrt(tdsq(x, y, z["x"], z["y"]))
            if d < best: best = d
        return min(best / 600.0, 1.0)

    # ── [v11 A] 집단 방어 계산 ────────────────────────────────────────────
    def _calc_group_defense(self, agent) -> float:
        """주변 GROUP_RADIUS 내 동종 수를 세어 방어 배율 반환.
        배율 = min(GROUP_MAX_BONUS, 1.0 + (GROUP_DEF_BONUS-1)*log(n/GROUP_MIN+1))
        """
        ax, ay = agent["x"], agent["y"]
        my_sp = species_label(agent)
        rsq = GROUP_RADIUS ** 2
        count = 0
        for uid in self._agent_grid.neighbours(ax, ay):
            o = self.agents_by_id.get(uid)
            if not o or not o["alive"] or o["id"] == agent["id"]: continue
            if species_label(o) != my_sp: continue
            if tdsq(ax, ay, o["x"], o["y"]) < rsq:
                count += 1
        agent["group_size"] = count
        if count < GROUP_MIN: return 1.0
        return min(GROUP_MAX_BONUS,
                   1.0 + (GROUP_DEF_BONUS - 1.0) * math.log(count / GROUP_MIN + 1))

    # ── Target finders ────────────────────────────────────────────────────
    def _find_prey(self, a):
        ax, ay = a["x"], a["y"]; vsq = a["genome"]["vision"]**2
        best_d, best = float("inf"), None
        for uid in self._agent_grid.neighbours(ax, ay):
            o = self.agents_by_id.get(uid)
            if not o or not o["alive"] or o["id"] == a["id"]: continue
            if o["genome"]["base_mass"] >= a["genome"]["base_mass"] * 2.5: continue
            d = tdsq(ax, ay, o["x"], o["y"])
            if d < vsq and d < best_d: best_d = d; best = o
        return best

    def _find_threat(self, a):
        ax, ay = a["x"], a["y"]; vsq = a["genome"]["vision"]**2
        my_def_power = a["genome"]["defense"] * a["genome"]["base_mass"]
        best_d, best = float("inf"), None
        for uid in self._agent_grid.neighbours(ax, ay):
            o = self.agents_by_id.get(uid)
            if not o or not o["alive"] or o["id"] == a["id"]: continue
            if o["genome"]["meat_eff"] < 0.2: continue
            their_atk_power = o["genome"]["atk"] * o["genome"]["base_mass"]
            if their_atk_power < my_def_power * 0.4: continue
            d = tdsq(ax, ay, o["x"], o["y"])
            if d < vsq and d < best_d: best_d = d; best = o
        return best

    def _find_nearest_plant(self, a):
        ax, ay = a["x"], a["y"]; vsq = a["genome"]["vision"]**2
        best_d, best = float("inf"), None
        for pid in self._plant_grid.neighbours(ax, ay):
            p = self.plants.get(pid)
            if not p: continue
            d = tdsq(ax, ay, p["x"], p["y"])
            if d < vsq and d < best_d: best_d = d; best = p
        return best

    # ── Unified observation ────────────────────────────────────────────────
    def _get_state(self, agent, sp=None) -> list:
        ax, ay = agent["x"], agent["y"]
        g = agent["genome"]
        vsq = g["vision"] ** 2
        intel = int(g["intel"])
        processing = int(g["processing"])

        n_plant = min(INTEL_PLANT_SLOTS.get(intel, 1), MAX_PLANT_SLOTS)
        n_agent = min(INTEL_AGENT_SLOTS.get(intel, 3),
                      min(MAX_AGENT_SLOTS, processing))
        n_mate  = INTEL_MATE_SCORE_SLOTS.get(intel, 0)

        vx = safe_f((agent["x"] - agent["prev_x"]) / WIDTH)
        vy = safe_f((agent["y"] - agent["prev_y"]) / HEIGHT)

        state = [
            ax / WIDTH, ay / HEIGHT,
            min(1.0, agent["energy"] / 100.0),
            self._nearest_sz_dist(ax, ay),
            vx, vy,
            self.season_phase,
        ]
        state += genome_obs_vector(g)

        # Plant slots
        nearby_p = []
        for pid in self._plant_grid.neighbours(ax, ay):
            p = self.plants.get(pid)
            if not p: continue
            d = tdsq(ax, ay, p["x"], p["y"])
            if d < vsq: nearby_p.append((d, p))
        nearby_p.sort(key=lambda t: t[0])
        tmap = {"normal": 0.0, "rich": 0.5, "toxic": 1.0}
        for i in range(MAX_PLANT_SLOTS):
            if i < n_plant and i < len(nearby_p):
                _, p = nearby_p[i]
                pt = tmap.get(p.get("type", "normal"), 0.0) if intel >= 3 else 0.0
                state += [tdx(ax, p["x"], WIDTH)/WIDTH,
                          tdx(ay, p["y"], HEIGHT)/HEIGHT, pt]
            else:
                state += [0.0, 0.0, 0.0]

        # Agent slots
        nearby_a = []
        for uid in self._agent_grid.neighbours(ax, ay):
            o = self.agents_by_id.get(uid)
            if not o or not o["alive"] or o["id"] == agent["id"]: continue
            d = tdsq(ax, ay, o["x"], o["y"])
            if d < vsq: nearby_a.append((d, o))
        nearby_a.sort(key=lambda t: t[0])
        selected = nearby_a[:n_agent]
        self.perceived_map[agent["id"]] = [o["id"] for _, o in selected]

        repro_ready_threshold = REPRO_COST * REPRO_ENERGY_THRESHOLD
        for i in range(MAX_AGENT_SLOTS):
            if i < len(selected):
                _, o = selected[i]
                og = o["genome"]
                ovx = safe_f((o["x"] - o["prev_x"]) / WIDTH)
                ovy = safe_f((o["y"] - o["prev_y"]) / HEIGHT)
                if i < n_mate:
                    dist = genome_distance(g, og)
                    energy_ready = 1.0 if o["energy"] > repro_ready_threshold else 0.0
                    mate_score = (1.0 - dist) * energy_ready
                else:
                    mate_score = 0.0
                state += [
                    tdx(ax, o["x"], WIDTH)/WIDTH,
                    tdx(ay, o["y"], HEIGHT)/HEIGHT,
                    (o["energy"] - agent["energy"]) / 100.0,
                    og["atk"] / 3.0,
                    og["defense"] / 3.0,
                    (og["base_mass"] - 0.5) / 4.5,
                    ovx, ovy,
                    og["plant_eff"],
                    mate_score,
                ]
            else:
                state += [0.0] * _AGENT_OBS_DIM

        return [safe_f(v) for v in state]

    # ── State access ──────────────────────────────────────────────────────
    def get_universal_states(self):
        states, ids = [], []
        for a in self.agents_by_id.values():
            if not a["alive"]: continue
            states.append(self._get_state(a))
            ids.append(a["id"])
        return states, ids

    def get_all_states(self):
        return self.get_universal_states()

    def get_states_by_species(self):
        states = {0: [], 1: [], 2: []}
        ids = {0: [], 1: [], 2: []}
        for a in self.agents_by_id.values():
            if not a["alive"]: continue
            sp = species_label(a)
            states[sp].append(self._get_state(a))
            ids[sp].append(a["id"])
        return states, ids

    # ── Collision ─────────────────────────────────────────────────────────
    def _resolve_collisions(self):
        alive = self.alive_agents
        for a1 in alive:
            s1 = agent_size(a1["genome"]["base_mass"])
            for uid in self._agent_grid.neighbours(a1["x"], a1["y"]):
                a2 = self.agents_by_id.get(uid)
                if not a2 or not a2["alive"] or a2["id"] <= a1["id"]: continue
                if genome_distance(a1["genome"], a2["genome"]) > 0.5: continue
                s2 = agent_size(a2["genome"]["base_mass"])
                dx = tdx(a1["x"], a2["x"], WIDTH)
                dy = tdx(a1["y"], a2["y"], HEIGHT)
                dsq = dx*dx + dy*dy; md = s1 + s2
                if dsq >= md*md: continue
                dist = math.sqrt(dsq) if dsq > 0 else 0.1
                push = (md - dist) / 2 + 1
                nx, ny = dx/dist, dy/dist
                a1["x"] = wrap(a1["x"] - nx*push, WIDTH)
                a1["y"] = wrap(a1["y"] - ny*push, HEIGHT)
                a2["x"] = wrap(a2["x"] + nx*push, WIDTH)
                a2["y"] = wrap(a2["y"] + ny*push, HEIGHT)

    # ── Reproduction ──────────────────────────────────────────────────────
    def _try_reproduce(self, agent, partner, rewards=None):
        if partner is None or not partner["alive"] or not agent["alive"]:
            return False
        if agent["repro_cooldown"] > 0 or partner["repro_cooldown"] > 0:
            return False
        if len(self.alive_agents) + len(self._pending) >= MAX_AGENTS:
            return False

        f_a = agent["genome"].get("fertility", 1.0)
        f_p = partner["genome"].get("fertility", 1.0)
        mult_a = _fertility_mult(f_a)
        mult_p = _fertility_mult(f_p)

        cost_a = REPRO_COST * mult_a
        cost_p = REPRO_COST * REPRO_PARTNER_COST * mult_p

        if agent["energy"]   < cost_a + MIN_CHILD_ENERGY: return False
        if partner["energy"] < cost_p + MIN_CHILD_ENERGY * 0.5: return False

        ax, ay = agent["x"], agent["y"]
        rsq = REPRO_DENSITY_RADIUS ** 2
        nearby_count = sum(
            1 for uid in self._agent_grid.neighbours(ax, ay)
            if (o := self.agents_by_id.get(uid)) is not None
               and o["alive"] and o["id"] != agent["id"]
               and tdsq(ax, ay, o["x"], o["y"]) < rsq)
        if nearby_count > REPRO_DENSITY_LIMIT: return False

        cg = crossover_genome(agent["genome"], partner["genome"])
        lid = random.choice([agent["lineage_id"], partner["lineage_id"]])
        gen = max(agent["generation"], partner["generation"]) + 1
        ce = max(MIN_CHILD_ENERGY,
                 (agent["energy"] + partner["energy"]) * REPRO_CHILD_FRAC * 0.5)

        agent["energy"]   -= (cost_a + REPRO_LOSS)
        partner["energy"] -= cost_p

        ang = random.uniform(0, 2*math.pi)
        cx = wrap(ax + math.cos(ang) * 40, WIDTH)
        cy = wrap(ay + math.sin(ang) * 40, HEIGHT)
        child = self._make(cx, cy, cg, ce, parent_id=agent["id"],
                           lineage_id=lid, generation=gen)
        self._pending.append(child)
        agent["children"]   += 1
        partner["children"] += 1

        cd_base_a = random.randint(REPRO_COOLDOWN_MIN, REPRO_COOLDOWN_MAX)
        cd_base_p = random.randint(REPRO_COOLDOWN_MIN, REPRO_COOLDOWN_MAX)
        agent["repro_cooldown"]   = max(10, int(cd_base_a * mult_a))
        partner["repro_cooldown"] = max(10, int(cd_base_p * mult_p))

        agent["proximity_timer"] = 0
        partner["proximity_timer"] = 0
        agent["proximity_partner_id"] = None
        partner["proximity_partner_id"] = None

        if rewards is not None:
            rewards[agent["id"]]   = rewards.get(agent["id"], 0)   + R_REPRODUCE_BASE * mult_a
            rewards[partner["id"]] = rewards.get(partner["id"], 0) + R_REPRODUCE_BASE * mult_p * 0.5

        sp = species_label(agent)
        self.total_births[sp] += 1; self.period_births[sp] += 1
        self.lineage_log.append({"frame": self.frame_count, "type": "birth",
                                  "id": child["id"], "lineage": lid, "gen": gen,
                                  "parents": [agent["id"], partner["id"]]})
        return True

    # ── Proximity mating ──────────────────────────────────────────────────
    def _update_proximity_mating(self, action_dict, rewards):
        repro_ready = REPRO_COST * REPRO_ENERGY_THRESHOLD
        agent_list = [a for a in self.agents_by_id.values() if a["alive"]]
        random.shuffle(agent_list)

        for a in agent_list:
            if not a["alive"]: continue
            if a["repro_cooldown"] > 0:
                a["proximity_timer"] = 0; a["proximity_partner_id"] = None; continue
            if a["energy"] < repro_ready:
                a["proximity_timer"] = 0; a["proximity_partner_id"] = None; continue

            ax, ay = a["x"], a["y"]
            sz_a = agent_size(a["genome"]["base_mass"])
            best_partner = None; best_d = float("inf")

            for uid in self._agent_grid.neighbours(ax, ay):
                o = self.agents_by_id.get(uid)
                if not o or not o["alive"] or o["id"] == a["id"]: continue
                if o["repro_cooldown"] > 0: continue
                if o["energy"] < repro_ready: continue
                if genome_distance(a["genome"], o["genome"]) > CROSSOVER_GENOME_DIST: continue
                sz_o = agent_size(o["genome"]["base_mass"])
                prox_r = PROXIMITY_RADIUS_FACTOR * (sz_a + sz_o)
                d = tdsq(ax, ay, o["x"], o["y"])
                if d < prox_r * prox_r and d < best_d:
                    best_d = d; best_partner = o

            if best_partner is None:
                a["proximity_timer"] = 0; a["proximity_partner_id"] = None; continue

            if a["proximity_partner_id"] != best_partner["id"]:
                a["proximity_timer"] = max(0, a["proximity_timer"] // 2)
                a["proximity_partner_id"] = best_partner["id"]

            inc = 2 if action_dict.get(a["id"]) == 9 else 1
            a["proximity_timer"] += inc

            if a["proximity_timer"] >= PROXIMITY_TIMER_REQ:
                ok = self._try_reproduce(a, best_partner, rewards=rewards)
                if not ok:
                    a["proximity_timer"] = max(0, a["proximity_timer"] - 5)

    # ── Founder Protocol ──────────────────────────────────────────────────
    def _check_founder(self):
        alive_count = len(self.alive_agents)
        if alive_count >= FOUNDER_THRESHOLD: return
        to_spawn = FOUNDER_COUNT - alive_count

        # v12: 생존자 유전자 변이 기반 스폰 (랜덤 대신)
        survivors = self.alive_agents
        survivor_genomes = [a["genome"] for a in survivors] if survivors else []

        for _ in range(max(0, to_spawn)):
            if len(self.alive_agents) + len(self._pending) >= MAX_AGENTS: break
            if survivor_genomes:
                g = mutate_genome(random.choice(survivor_genomes))
            else:
                g = make_genome_random()
            x, y = random.uniform(0, WIDTH), random.uniform(0, HEIGHT)
            na = self._make(x, y, g, energy=INIT_ENERGY)
            self.agents_by_id[na["id"]] = na
            self._agent_grid.insert(na["id"], na["x"], na["y"])
        self.founder_events += 1

    # ── Carn Emergency Injection (v12) ────────────────────────────────────
    def _check_carn_emergency(self):
        """carn이 CARN_MIN_POP 미만이면 일정 간격으로 소수 보충.
        생존 carn 유전자 기반 변이 → 환경에 맞는 carn 유지."""
        if self.carn_count >= CARN_MIN_POP: return
        if self.frame_count - self._last_carn_inject < CARN_INJECT_COOLDOWN: return
        if len(self.alive_agents) + len(self._pending) >= MAX_AGENTS: return

        carn_agents = [a for a in self.alive_agents if species_label(a) == 1]
        for _ in range(CARN_INJECT_COUNT):
            if len(self.alive_agents) + len(self._pending) >= MAX_AGENTS: break
            if carn_agents:
                g = mutate_genome(random.choice(carn_agents)["genome"])
            else:
                g = genome_preset_carn()
            x, y = random.uniform(0, WIDTH), random.uniform(0, HEIGHT)
            na = self._make(x, y, g, energy=INIT_ENERGY)
            self.agents_by_id[na["id"]] = na
            self._agent_grid.insert(na["id"], na["x"], na["y"])
        self._last_carn_inject = self.frame_count

    # ── Main step ─────────────────────────────────────────────────────────
    def step(self, actions, agent_ids):
        obs, rew, _, _, _ = self.step_parallel(
            {aid: act for aid, act in zip(agent_ids, actions)})
        return self.get_universal_states(), rew

    def step_parallel(self, action_dict):
        for ch in self._pending:
            self.agents_by_id[ch["id"]] = ch
            self._agent_grid.insert(ch["id"], ch["x"], ch["y"])
        self._pending.clear()
        self.recent_kills.clear()
        self.frame_count += 1
        rewards = {}
        ebefore = {a["id"]: a["energy"] for a in self.agents_by_id.values() if a["alive"]}

        # v11 C: 고갈도 자연 회복
        if self.frame_count % 10 == 0:
            self._recover_depletion()

        # ── Per-agent physics + actions ────────────────────────────────
        for a in list(self.agents_by_id.values()):
            if not a["alive"]: continue
            aid = a["id"]; act = action_dict.get(aid, 8)
            a["age"] += 1; g = a["genome"]
            intel = int(g["intel"]); mass = g["base_mass"]
            if a["repro_cooldown"] > 0: a["repro_cooldown"] -= 1
            if ACTION_MIN_INTEL.get(act, 0) > intel: act = 8
            if 0 <= act < NUM_ACTIONS: self.action_counts[act] += 1
            a["prev_x"], a["prev_y"] = a["x"], a["y"]

            # v11: idle 패널티 완화 — IDLE_GRACE 이하는 패널티 없음
            if act in (8, 9, 11):
                a["idle_frames"] += 1
            else:
                a["idle_frames"] = 0

            if a["idle_frames"] > IDLE_GRACE * 3:
                idle_d = (a["idle_frames"] - IDLE_GRACE * 3) * IDLE_PENALTY_RATE
            elif a["idle_frames"] > IDLE_GRACE:
                idle_d = (a["idle_frames"] - IDLE_GRACE) * IDLE_PENALTY_RATE * 0.3
            else:
                idle_d = 0.0

            drain = (BASE_DRAIN * (mass ** MASS_DRAIN_EXP)  # v12: 대형 드레인 할인
                     + g["vision"] * VISION_DRAIN_K
                     + g["processing"] * PROC_DRAIN_K
                     + g["intel"] * INTEL_DRAIN_K
                     + g["defense"] * DEF_DRAIN_K
                     + idle_d)
            a["energy"] -= drain

            atk_m = def_m = 1.0
            tmult = self._terrain_speed(a["x"], a["y"])
            bs = BASE_MAX_SPEED / (1.0 + MASS_SPEED_SCALE * mass)
            if a["energy"] < STARVATION_THRESHOLD:
                starvation_mult = max(0.3, a["energy"] / STARVATION_THRESHOLD)
                bs *= starvation_mult
            spm = (1.0 + 0.8 * g["meat_eff"])
            old_x, old_y = a["x"], a["y"]
            mc = MOVE_COST * mass

            if act < 8:
                dx, dy = _DIRS[act]
                m = 0.707 if (dx and dy) else 1.0
                if a["last_dir"] is not None and a["last_dir"] == act:
                    a["momentum"] = min(a["momentum"] + 1, 10)
                    bs *= MOMENTUM_BONUS
                else:
                    bs *= TURN_PENALTY
                    a["energy"] -= TURN_ENERGY_COST * mass
                    a["momentum"] = 0
                a["last_dir"] = act
                speed = bs * m * spm * tmult
                a["x"] = wrap(a["x"] + dx * speed, WIDTH)
                a["y"] = wrap(a["y"] + dy * speed, HEIGHT)
                a["energy"] -= mc
            elif act == 10:
                atk_m = 1.3; def_m = 0.85
                tgt = self._find_prey(a)
                if tgt:
                    dx2 = tdx(a["x"], tgt["x"], WIDTH)
                    dy2 = tdx(a["y"], tgt["y"], HEIGHT)
                    d2 = math.sqrt(dx2*dx2 + dy2*dy2)
                    if d2 > 0.1:
                        speed = bs * spm * tmult
                        a["x"] = wrap(a["x"] + (dx2/d2)*speed, WIDTH)
                        a["y"] = wrap(a["y"] + (dy2/d2)*speed, HEIGHT)
                        a["energy"] -= mc * 1.1
            elif act == 11:
                def_m = 1.5
            elif act == 12:
                thr = self._find_threat(a)
                if thr:
                    dx2 = tdx(a["x"], thr["x"], WIDTH)
                    dy2 = tdx(a["y"], thr["y"], HEIGHT)
                    d2 = math.sqrt(dx2*dx2 + dy2*dy2)
                    if d2 > 0.1:
                        speed = bs * spm * tmult * 1.8
                        a["x"] = wrap(a["x"] - (dx2/d2)*speed, WIDTH)
                        a["y"] = wrap(a["y"] - (dy2/d2)*speed, HEIGHT)
                        a["energy"] -= mc * 1.5
                else:
                    plant = self._find_nearest_plant(a)
                    if plant:
                        dx2 = tdx(a["x"], plant["x"], WIDTH)
                        dy2 = tdx(a["y"], plant["y"], HEIGHT)
                        d2 = math.sqrt(dx2*dx2 + dy2*dy2)
                        if d2 > 0.1:
                            speed = bs * spm * tmult * 1.2
                            a["x"] = wrap(a["x"] + (dx2/d2)*speed, WIDTH)
                            a["y"] = wrap(a["y"] + (dy2/d2)*speed, HEIGHT)
                            a["energy"] -= mc

            a["_atk_mod"] = atk_m; a["_def_mod"] = def_m
            if a["x"] != old_x or a["y"] != old_y:
                self._agent_grid.update(a["id"], old_x, old_y, a["x"], a["y"])

        self._resolve_collisions()

        # ── Plant eating (v11 C: 고갈도 기록) ──────────────────────────
        for a in list(self.agents_by_id.values()):
            if not a["alive"] or a["genome"]["plant_eff"] < 0.1: continue
            sz = agent_size(a["genome"]["base_mass"])
            best_d2, best_pid = float("inf"), None
            for pid in self._plant_grid.neighbours(a["x"], a["y"]):
                p = self.plants.get(pid)
                if not p: continue
                d2 = tdsq(a["x"], a["y"], p["x"], p["y"])
                if d2 < best_d2: best_d2 = d2; best_pid = pid
            if best_pid is not None and best_d2 < (sz + PLANT_RADIUS)**2:
                pl = self.plants[best_pid]
                pe = a["genome"]["plant_eff"]
                synergy = versatility_bonus(pe)
                eff = min(0.95, pe + synergy)
                gained = pl["energy"] * eff
                wasted = pl["energy"] - gained
                a["energy"] += gained
                if pl.get("type") == "toxic":
                    td = PLANT_TYPES["toxic"]["toxic_dmg"]
                    a["energy"] -= td; wasted += td
                # v11 C: 섭취 위치 고갈도 증가
                self._add_depletion(pl["x"], pl["y"])
                self._remove_plant(best_pid)
                self._return_energy(wasted)
                rewards[a["id"]] = rewards.get(a["id"], 0) + R_EAT_PLANT * pe

        # ── Predation (v11 A: 집단 방어 적용) ─────────────────────────
        preds = [a for a in self.agents_by_id.values()
                 if a["alive"] and a["genome"]["meat_eff"] >= 0.1
                 and a["energy"] >= PREDATION_MIN_E]
        random.shuffle(preds)
        for a in preds:
            if not a["alive"]: continue
            g = a["genome"]; mass = g["base_mass"]
            sz = agent_size(mass); ax, ay = a["x"], a["y"]
            cands = []
            for uid in self._agent_grid.neighbours(ax, ay):
                prey = self.agents_by_id.get(uid)
                if not prey or not prey["alive"] or prey["id"] == a["id"]: continue
                if a.get("parent_id") and a["parent_id"] == prey.get("parent_id"): continue
                if self._in_safe_zone(prey): continue
                psz = agent_size(prey["genome"]["base_mass"])
                d = tdsq(ax, ay, prey["x"], prey["y"])
                if d < (sz + psz)**2: cands.append((d, prey))
            cands.sort(key=lambda t: t[0])

            for _, prey in cands:
                if not prey["alive"]: continue
                am = a.get("_atk_mod", 1.0)
                if self._in_safe_zone(a): am *= SAFE_ATK_MULT

                # v11 A: 피식자 집단 방어 배율 계산
                group_def_mult = self._calc_group_defense(prey)

                pm = prey["genome"]["base_mass"]
                eff_atk = g["atk"] * mass * am * a.get("_def_mod", 1.0)
                eff_def = prey["genome"]["defense"] * pm * prey.get("_def_mod", 1.0) * group_def_mult
                if eff_atk <= eff_def * 0.6:
                    cd = min(a["energy"] * COUNTER_ENERGY_FRAC,
                             prey["genome"]["defense"] * COUNTER_DEF_CAP)
                    a["energy"] -= cd; self._return_energy(cd); continue
                diff = (eff_atk - eff_def) / max(eff_atk + eff_def, 1.0)
                sp_prob = 1.0 / (1.0 + math.exp(-8 * diff))
                if random.random() > sp_prob:
                    cd = min(a["energy"]*COUNTER_ENERGY_FRAC*0.5,
                             prey["genome"]["defense"]*COUNTER_DEF_CAP*0.5)
                    a["energy"] -= cd; self._return_energy(cd); continue
                gained = prey["energy"] * BASE_TRANSFER * g["meat_eff"]
                lost = prey["energy"] - gained
                a["energy"] += gained; a["kills"] += 1
                self.total_kills += 1; self.period_kills += 1
                self.recent_kills.append((prey["x"], prey["y"]))
                rewards[a["id"]] = rewards.get(a["id"], 0) + R_KILL_BASE * g["meat_eff"]
                prey["alive"] = False
                spp = species_label(prey)
                self.total_deaths[spp] += 1; self.period_deaths[spp] += 1
                self.life_sum[spp] += prey["age"]; self.life_count[spp] += 1
                self._lineage_death(prey)
                self._agent_grid.remove(prey["id"], prey["x"], prey["y"])
                self._return_energy(lost)
                self.lineage_log.append({"frame": self.frame_count, "type": "kill",
                                          "killer": a["id"], "victim": prey["id"]})
                break

        # ── Proximity mating ──────────────────────────────────────────
        self._update_proximity_mating(action_dict, rewards)

        # ── Starvation ────────────────────────────────────────────────
        for a in list(self.agents_by_id.values()):
            if a["alive"] and a["energy"] <= 0:
                a["alive"] = False
                sp = species_label(a)
                self.total_deaths[sp] += 1; self.period_deaths[sp] += 1
                self.life_sum[sp] += a["age"]; self.life_count[sp] += 1
                self._lineage_death(a)
                self._agent_grid.remove(a["id"], a["x"], a["y"])
                self._return_energy(max(0, a["energy"]) + INIT_ENERGY * 0.2)
                self.lineage_log.append({"frame": self.frame_count, "type": "death",
                                          "id": a["id"], "lineage": a["lineage_id"],
                                          "gen": a["generation"], "age": a["age"]})

        # ── Rewards ────────────────────────────────────────────────────
        terminations = {}
        for a in self.agents_by_id.values():
            aid = a["id"]
            if a["alive"]:
                eb = ebefore.get(aid, a["energy"])
                r = R_ALIVE + (a["energy"] - eb) * R_ENERGY_SCALE
                # v11 A: 무리 안에 있으면 추가 보상
                if a.get("group_size", 0) >= GROUP_MIN:
                    r += R_GROUP_ALIVE
                rewards[aid] = rewards.get(aid, 0) + r
                terminations[aid] = False
            elif aid in ebefore:
                rewards[aid] = rewards.get(aid, 0) + R_DEATH
                terminations[aid] = True

        # ── Founder Protocol ──────────────────────────────────────────
        self._check_founder()

        # ── Carn Emergency Injection (v12) ────────────────────────────
        self._check_carn_emergency()

        # ── Cleanup ───────────────────────────────────────────────────
        if self.frame_count % 200 == 0:
            dead = [k for k, a in self.agents_by_id.items() if not a["alive"]]
            for d in dead: del self.agents_by_id[d]

        cur = self.agent_energy + self.plant_energy + self._energy_pool
        deficit = TOTAL_ENERGY - cur
        if deficit > PLANT_ENERGY:
            for _ in range(int(deficit / PLANT_ENERGY)):
                self._add_plant(self._spawn_plant())

        obs_dict = {a["id"]: self._get_state(a)
                    for a in self.agents_by_id.values() if a["alive"]}
        return obs_dict, rewards, terminations, {aid: False for aid in obs_dict}, {}

    # ── Statistics ────────────────────────────────────────────────────────
    def get_snapshot(self) -> dict:
        alive = self.alive_agents
        herbs = [a for a in alive if species_label(a) == 0]
        carns = [a for a in alive if species_label(a) == 1]
        omnis = [a for a in alive if species_label(a) == 2]

        def ag(ags, k):
            if not ags: return 0.0
            return sum(a["genome"].get(k, GENOME_DEFAULTS.get(k, 0.0)) for a in ags)/len(ags)

        def hi(ags, k, lo, hi_, n=6):
            bins = [0]*n
            if not ags: return bins
            st = (hi_-lo)/n
            for a in ags:
                v = a["genome"].get(k, GENOME_DEFAULTS.get(k, lo))
                i = min(int((v-lo)/max(st,1e-9)), n-1)
                bins[max(0,i)] += 1
            return bins

        lc = {}
        for a in alive: lc[a["lineage_id"]] = lc.get(a["lineage_id"], 0)+1
        top_lin = sorted([{"id":k,"count":v} for k,v in lc.items()],
                         key=lambda x:x["count"], reverse=True)[:5]

        intel_dist = [0]*5
        for a in alive:
            il = int(a["genome"]["intel"])-1
            if 0 <= il < 5: intel_dist[il] += 1

        avg_mom = sum(a.get("momentum",0) for a in alive)/max(1,len(alive))
        courting = sum(1 for a in alive if a.get("proximity_timer", 0) > 0)

        # v11 A: 집단 방어 통계
        avg_group = sum(a.get("group_size",0) for a in alive)/max(1,len(alive))
        grouped_count = sum(1 for a in alive if a.get("group_size",0) >= GROUP_MIN)

        # v11 B: 계통 생존 통계
        alive_lineages = set(a["lineage_id"] for a in alive)
        lineage_diversity = len(alive_lineages)
        # 살아남은 계통 중 births 기준 상위 계통
        surviving_stats = [
            {"id": lid, "births": self.lineage_stats[lid]["births"],
             "deaths": self.lineage_stats[lid]["deaths"],
             "max_gen": self.lineage_stats[lid]["max_gen"],
             "alive": lc.get(lid, 0)}
            for lid in alive_lineages
            if lid in self.lineage_stats
        ]
        top_lineage_survival = sorted(surviving_stats,
                                       key=lambda x: x["alive"], reverse=True)[:5]

        # v11 C: 고갈 맵 통계
        avg_depletion = (sum(self.cell_depletion.values()) /
                         max(1, len(self.cell_depletion)))
        depleted_cells = sum(1 for v in self.cell_depletion.values()
                             if v > DEPLETION_MAX * 0.7)

        snap = {
            "frame": self.frame_count,
            "herb_pop": len(herbs), "carn_pop": len(carns), "omni_pop": len(omnis),
            "total_pop": len(alive),
            "plant_count": self.plant_count,
            "total_energy": round(self.agent_energy+self.plant_energy+self._energy_pool, 1),
            "herb_births": self.total_births[0], "carn_births": self.total_births[1],
            "omni_births": self.total_births[2],
            "herb_deaths": self.total_deaths[0], "carn_deaths": self.total_deaths[1],
            "omni_deaths": self.total_deaths[2],
            "herb_lifespan": round(self.avg_lifespan(0),1),
            "carn_lifespan": round(self.avg_lifespan(1),1),
            "omni_lifespan": round(self.avg_lifespan(2),1),
            "carn_kills": self.total_kills,
            "kills_per_life": round(self.total_kills/max(1,self.total_deaths[1]),2)
                             if self.total_deaths[1] else 0,
            "period_births": sum(self.period_births),
            "period_deaths": sum(self.period_deaths),
            "period_kills": self.period_kills,
            "carn_ratio": round(len(carns)/max(1,len(alive)),3),
            "omni_ratio": round(len(omnis)/max(1,len(alive)),3),
            "season_phase": round(self.season_phase, 2),
            "season_name": self.season_name,
            "founder_events": self.founder_events,
            "action_dist": list(self.action_counts),
            "avg_generation": round(sum(a["generation"] for a in alive)/max(1,len(alive)),1),
            "top_lineages": top_lin,
            "intel_dist": intel_dist,
            "avg_momentum": round(avg_mom, 2),
            "courting_count": courting,
            # v11 A: 집단 방어
            "avg_group_size": round(avg_group, 2),
            "grouped_count": grouped_count,
            # v11 B: 계통 다양성
            "lineage_diversity": lineage_diversity,
            "top_lineage_survival": top_lineage_survival,
            # v11 C: 고갈
            "avg_depletion": round(avg_depletion, 3),
            "depleted_cells": depleted_cells,
            # ── trait averages ──
            "avg_vision_all":    round(ag(alive, "vision"), 1),
            "avg_atk_all":       round(ag(alive, "atk"), 2),
            "avg_def_all":       round(ag(alive, "defense"), 2),
            "avg_planteff_all":  round(ag(alive, "plant_eff"), 3),
            "avg_mass_all":      round(ag(alive, "base_mass"), 2),
            "avg_intel_all":     round(ag(alive, "intel"), 2),
            "avg_proc_all":      round(ag(alive, "processing"), 1),
            "avg_fertility_all": round(ag(alive, "fertility"), 2),
            # ── entropy ──
            "entropy_planteff":  population_entropy(alive, "plant_eff"),
            "entropy_mass":      population_entropy(alive, "base_mass"),
            "entropy_atk":       population_entropy(alive, "atk"),
            "entropy_fertility": population_entropy(alive, "fertility"),
            # ── histograms ──
            "hist_vision":    hi(alive, "vision", 50, 400, 6),
            "hist_atk":       hi(alive, "atk", 0.3, 3.0, 6),
            "hist_def":       hi(alive, "defense", 0.3, 3.0, 6),
            "hist_planteff":  hi(alive, "plant_eff", 0.0, 1.0, 6),
            "hist_intel":     hi(alive, "intel", 1.0, 6.0, 5),
            "hist_mass":      hi(alive, "base_mass", 0.5, 5.0, 6),
            "hist_proc":      hi(alive, "processing", 2.0, 15.0, 6),
            "hist_fertility": hi(alive, "fertility", 0.5, 2.0, 6),
            # ── per-species ──
            "avg_vision_herb":    round(ag(herbs,"vision"),1),
            "avg_vision_carn":    round(ag(carns,"vision"),1),
            "avg_atk_herb":       round(ag(herbs,"atk"),2),
            "avg_atk_carn":       round(ag(carns,"atk"),2),
            "avg_mass_herb":      round(ag(herbs,"base_mass"),2),
            "avg_mass_carn":      round(ag(carns,"base_mass"),2),
            "avg_fertility_herb": round(ag(herbs,"fertility"),2),
            "avg_fertility_carn": round(ag(carns,"fertility"),2),
            "avg_fertility_omni": round(ag(omnis,"fertility"),2),
            # ── radar ──
            "radar_herb": [round(ag(herbs,"vision")/400,3), round(ag(herbs,"atk")/3,3),
                           round(ag(herbs,"defense")/3,3), round(ag(herbs,"plant_eff"),3),
                           round((ag(herbs,"processing")-2)/13,3),
                           round((ag(herbs,"base_mass")-0.5)/4.5,3),
                           round((ag(herbs,"fertility")-0.5)/1.5,3)],
            "radar_carn": [round(ag(carns,"vision")/400,3), round(ag(carns,"atk")/3,3),
                           round(ag(carns,"defense")/3,3), round(ag(carns,"plant_eff"),3),
                           round((ag(carns,"processing")-2)/13,3),
                           round((ag(carns,"base_mass")-0.5)/4.5,3),
                           round((ag(carns,"fertility")-0.5)/1.5,3)],
            "radar_omni": [round(ag(omnis,"vision")/400,3), round(ag(omnis,"atk")/3,3),
                           round(ag(omnis,"defense")/3,3), round(ag(omnis,"plant_eff"),3),
                           round((ag(omnis,"processing")-2)/13,3),
                           round((ag(omnis,"base_mass")-0.5)/4.5,3),
                           round((ag(omnis,"fertility")-0.5)/1.5,3)],
        }
        self.period_births = [0,0,0]; self.period_deaths = [0,0,0]
        self.period_kills = 0; self.action_counts = [0]*NUM_ACTIONS
        return snap
