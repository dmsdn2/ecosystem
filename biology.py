"""
Ecosystem AI v10.0 — biology.py
Universal Evolution: Trait-based genome with base_mass + fertility.

v10 changes (Selective Social)
──────────────────────────────
• fertility (0.5–2.0) 신규 추가 — 1.0이 기준, 0.5=빠른 번식/고비용, 2.0=느린 번식/저비용
• _BUDGET_KEYS에 fertility 포함 + fertility는 가중치 2.0 (다른 스탯보다 포인트 소모 2배)
• processing 상한 10 → 15 (감각 특화 허용)
• GENOME_OBS_KEYS에 fertility 추가 → obs 벡터 차원 8 → 9
• genome_distance 계산에 fertility 포함

v9 baseline
───────────
• base_mass (0.5–5.0) 추가 — 체형이 클수록 대사/전투 비용 상승
• _BUDGET_KEYS에 base_mass 포함
• make_genome_random() Dirichlet 기반 Founder Protocol
• species_label는 분류/대시보드 용도 (모델 라우팅엔 사용되지 않음)
"""
import random, math

# ─── Genome defaults & ranges ───────────────────────────────────────────────
GENOME_DEFAULTS: dict = {
    "vision": 150.0, "processing": 5, "intel": 1,
    "plant_eff": 0.7, "atk": 1.0, "defense": 1.0,
    "base_mass": 1.5, "fertility": 1.0,
}
GENOME_RANGES: dict = {
    "vision":     (50.0, 400.0),
    "processing": (2, 15),          # v10: 10 → 15 (감각 레벨 상한 확장)
    "intel":      (1, 5),
    "plant_eff":  (0.05, 0.95),
    "atk":        (0.3, 3.0),
    "defense":    (0.3, 3.0),
    "base_mass":  (0.5, 5.0),
    "fertility":  (0.5, 2.0),       # v10: 신규
}

MUTATION_RATE      = 0.70
MUTATION_STRENGTH  = 0.10
MAX_STAT_SUM       = 4.0

DIRICHLET_ALPHA         = 1.5
MUTATION_CONCENTRATION  = 10.0

# v10: _BUDGET_KEYS에 fertility 포함. fertility는 포인트 소모 2배.
# (기존 코드와의 호환을 위해 튜플 형태는 유지하고, 별도 가중치 맵을 둔다)
_BUDGET_KEYS = ("vision", "atk", "defense", "base_mass", "fertility")
_BUDGET_WEIGHTS = {
    "vision":    1.0,
    "atk":       1.0,
    "defense":   1.0,
    "base_mass": 1.0,
    "fertility": 2.0,   # v10: 번식력은 2배 비용
}

HERB_THRESHOLD = 0.65
CARN_THRESHOLD = 0.35

OMNI_SYNERGY_PEAK = 0.18

# ─── Genome key list for observation vector (normalised) ─────────────────────
# v10: fertility 추가
GENOME_OBS_KEYS = ["vision", "plant_eff", "atk", "defense",
                   "processing", "intel", "base_mass", "fertility"]


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _sample_dirichlet(alphas: list) -> list:
    samples = [random.gammavariate(max(a, 0.01), 1.0) for a in alphas]
    total = sum(samples)
    if total < 1e-10:
        return [1.0 / len(samples)] * len(samples)
    return [s / total for s in samples]


def genome_distance(g1: dict, g2: dict) -> float:
    """
    v10: fertility 포함. fertility 키가 없는 (구형) 유전자는 기본값 1.0으로 간주.
    """
    keys_ranges = [
        ("vision",     50.0, 400.0),
        ("atk",        0.3,  3.0),
        ("defense",    0.3,  3.0),
        ("plant_eff",  0.05, 0.95),
        ("processing", 2.0,  15.0),     # v10: 10 → 15
        ("intel",      1.0,  5.0),
        ("base_mass",  0.5,  5.0),
        ("fertility",  0.5,  2.0),      # v10: 신규
    ]
    ssq = 0.0
    for k, lo, hi in keys_ranges:
        span = hi - lo
        if span < 1e-9: continue
        v1 = g1.get(k, 1.0 if k == "fertility" else (lo + hi) / 2.0)
        v2 = g2.get(k, 1.0 if k == "fertility" else (lo + hi) / 2.0)
        d = (v1 - v2) / span
        ssq += d * d
    return math.sqrt(ssq / len(keys_ranges))


def versatility_bonus(plant_eff: float) -> float:
    dist = abs(plant_eff - 0.5) * 2.0
    return OMNI_SYNERGY_PEAK * max(0.0, 1.0 - dist * dist)


def genome_obs_vector(g: dict) -> list:
    """
    Normalised genome vector for observation space concatenation.
    v10: fertility 추가 → 길이 8 → 9.
    """
    return [
        g["vision"]     / 400.0,
        g["plant_eff"],
        1.0 - g["plant_eff"],               # meat_eff
        g["atk"]        / 3.0,
        g["defense"]    / 3.0,
        (g["processing"] - 2) / 13.0,       # v10: 분모 8 → 13 (상한 15 반영)
        (g["intel"] - 1) / 4.0,
        (g["base_mass"] - 0.5) / 4.5,
        (g.get("fertility", 1.0) - 0.5) / 1.5,   # v10: fertility 정규화 [0,1]
    ]

GENOME_OBS_DIM = 9   # v10: 8 → 9


# ─── Genome construction ────────────────────────────────────────────────────
def make_genome(**overrides) -> dict:
    g = dict(GENOME_DEFAULTS)
    g.update(overrides)
    g["meat_eff"] = 1.0 - g["plant_eff"]
    # v10: fertility 기본값 보장 (구형 호출 호환)
    g.setdefault("fertility", 1.0)
    return g


def make_genome_random(budget: float = -1.0) -> dict:
    """
    Create a fully random genome via Dirichlet budget allocation.
    Used by Founder Protocol to inject diversity.
    v10: _BUDGET_KEYS에 fertility 포함. fertility는 가중치 2.0이므로 실제 소모량은 2배.
    """
    g = dict(GENOME_DEFAULTS)
    # Random plant_eff
    g["plant_eff"] = random.uniform(0.05, 0.95)
    g["meat_eff"] = 1.0 - g["plant_eff"]
    # Random integer stats
    g["processing"] = random.randint(2, 15)   # v10: 10 → 15
    g["intel"] = random.randint(1, 5)
    # Dirichlet for continuous stats (fertility 포함)
    alphas = [DIRICHLET_ALPHA] * len(_BUDGET_KEYS)
    props = _sample_dirichlet(alphas)
    int_budget = (g["processing"] - 2) / 13.0 + (g["intel"] - 1) / 4.0
    if budget < 0:
        budget = random.uniform(1.5, MAX_STAT_SUM)
    cont_budget = max(0.3, min(budget, MAX_STAT_SUM - int_budget))
    # v10: 가중치 반영 — fertility 슬롯은 실제 할당량을 가중치로 나누어
    # '같은 정규값을 받으려면 2배의 예산을 써야 한다'는 의미를 맞춰준다.
    # 다만 초기 스폰에서는 분포 다양성이 더 중요하므로, 기본 할당 후 fertility는
    # 별도로 샘플링해 범위 내 무작위로 둔다.
    for i, k in enumerate(_BUDGET_KEYS):
        lo, hi = GENOME_RANGES[k]
        w = _BUDGET_WEIGHTS.get(k, 1.0)
        # 할당 비율을 그대로 쓰되, 가중치 스탯은 절반만 투입되는 것처럼 보이게 한다
        frac = props[i] / w
        g[k] = _clamp(lo + frac * cont_budget * (hi - lo), lo, hi)
    g["meat_eff"] = 1.0 - g["plant_eff"]
    g.setdefault("fertility", 1.0)
    return g


# ─── Budget helpers ──────────────────────────────────────────────────────────
def _get_budget_proportions(g: dict) -> list:
    """
    가중치를 반영한 정규화된 예산 비율.
    fertility 슬롯에서 (g - lo)/(hi - lo)에 가중치를 곱해 '더 많이 소모한' 것처럼 취급.
    """
    normed = []
    for k in _BUDGET_KEYS:
        lo, hi = GENOME_RANGES[k]
        v = g.get(k, 1.0 if k == "fertility" else (lo + hi) / 2.0)
        w = _BUDGET_WEIGHTS.get(k, 1.0)
        normed.append(max(0.01, (v - lo) / (hi - lo)) * w)
    total = sum(normed)
    if total < 1e-9:
        return [1.0 / len(_BUDGET_KEYS)] * len(_BUDGET_KEYS)
    return [n / total for n in normed]


def _int_stat_budget(g: dict) -> float:
    # v10: processing 분모 8 → 13
    return (g["processing"] - 2) / 13.0 + (g["intel"] - 1) / 4.0


def _current_cont_budget(g: dict) -> float:
    """가중치 반영 총 예산."""
    total = 0.0
    for k in _BUDGET_KEYS:
        lo, hi = GENOME_RANGES[k]
        v = g.get(k, 1.0 if k == "fertility" else (lo + hi) / 2.0)
        w = _BUDGET_WEIGHTS.get(k, 1.0)
        total += ((v - lo) / (hi - lo)) * w
    return total


def _apply_budget_proportions(g, proportions, budget_override=-1.0):
    int_budget = _int_stat_budget(g)
    max_cont = max(0.3, MAX_STAT_SUM - int_budget)
    cont_budget = min(budget_override if budget_override >= 0
                      else _current_cont_budget(g), max_cont)
    for i, k in enumerate(_BUDGET_KEYS):
        lo, hi = GENOME_RANGES[k]
        w = _BUDGET_WEIGHTS.get(k, 1.0)
        # 분배된 비율을 가중치로 나눠 실제 값으로 환산
        frac = proportions[i] / w
        g[k] = _clamp(lo + frac * cont_budget * (hi - lo), lo, hi)
    g["meat_eff"] = 1.0 - g["plant_eff"]
    g.setdefault("fertility", 1.0)
    return g


def _normalize_genome(c: dict) -> dict:
    """
    전체 스탯 합이 MAX_STAT_SUM을 넘지 않도록 재정규화.
    fertility는 가중치 2를 반영해 더 많이 깎이게 한다.
    """
    normed = {}
    for k in _BUDGET_KEYS:
        lo, hi = GENOME_RANGES[k]
        v = c.get(k, 1.0 if k == "fertility" else (lo + hi) / 2.0)
        normed[k] = (v - lo) / (hi - lo)
    # v10: processing 분모 13
    np_ = (c["processing"] - 2) / 13
    ni  = (c["intel"] - 1) / 4

    # 가중치 반영 합
    weighted_cont = sum(normed[k] * _BUDGET_WEIGHTS.get(k, 1.0) for k in _BUDGET_KEYS)
    ts = weighted_cont + np_ + ni
    if ts > MAX_STAT_SUM:
        excess = ts - MAX_STAT_SUM
        if weighted_cont > 1e-9:
            scale = max(0.0, weighted_cont - excess) / weighted_cont
            for k in _BUDGET_KEYS:
                lo, hi = GENOME_RANGES[k]
                c[k] = lo + normed[k] * scale * (hi - lo)
    c["meat_eff"] = 1.0 - c["plant_eff"]
    c.setdefault("fertility", 1.0)
    return c


# ─── Mutation ────────────────────────────────────────────────────────────────
def mutate_genome(parent: dict) -> dict:
    c = dict(parent)
    c.setdefault("fertility", 1.0)      # v10: 구형 유전자 호환
    if random.random() < MUTATION_RATE:
        parent_props = _get_budget_proportions(c)
        alphas = [p * MUTATION_CONCENTRATION for p in parent_props]
        new_props = _sample_dirichlet(alphas)
        parent_budget = _current_cont_budget(c)
        new_budget = max(0.3, parent_budget + random.gauss(0, 0.15))
        _apply_budget_proportions(c, new_props, budget_override=new_budget)
    if random.random() < MUTATION_RATE:
        lo, hi = GENOME_RANGES["plant_eff"]
        c["plant_eff"] = _clamp(
            c["plant_eff"] + c["plant_eff"] * random.uniform(
                -MUTATION_STRENGTH, MUTATION_STRENGTH), lo, hi)
    if random.random() < MUTATION_RATE:
        lo, hi = GENOME_RANGES["processing"]
        c["processing"] = _clamp(c["processing"] + random.choice((-1, 0, 1)), lo, hi)
    if random.random() < MUTATION_RATE:
        lo, hi = GENOME_RANGES["intel"]
        c["intel"] = _clamp(c["intel"] + random.choice((-1, 0, 1)), lo, hi)
    # v10: fertility는 budget 기반 돌연변이로 이미 다뤄지지만,
    # 독립적 미세 변이도 둔다 (budget 기반만으로는 느리게 변하기 때문).
    if random.random() < MUTATION_RATE * 0.5:
        lo, hi = GENOME_RANGES["fertility"]
        c["fertility"] = _clamp(
            c["fertility"] + random.gauss(0, 0.08), lo, hi)
    c["meat_eff"] = 1.0 - c["plant_eff"]
    return _normalize_genome(c)


def crossover_genome(g1: dict, g2: dict) -> dict:
    # v10: GENOME_DEFAULTS 전체 키(fertility 포함)를 섞는다
    c = {k: (g1.get(k, GENOME_DEFAULTS[k]) if random.random() < 0.5
             else g2.get(k, GENOME_DEFAULTS[k])) for k in GENOME_DEFAULTS}
    c["meat_eff"] = 1.0 - c["plant_eff"]
    return mutate_genome(c)


# ─── Presets (used for initial spawn & backward compat) ──────────────────────
def genome_preset_herb() -> dict:
    return make_genome(vision=120, processing=4, intel=2,
                       plant_eff=0.85, atk=0.5, defense=1.2, base_mass=1.0,
                       fertility=1.0)

def genome_preset_carn() -> dict:
    return make_genome(vision=200, processing=6, intel=3,
                       plant_eff=0.15, atk=2.0, defense=0.8, base_mass=2.5,
                       fertility=1.0)

def genome_preset_omni() -> dict:
    return make_genome(vision=160, processing=5, intel=3,
                       plant_eff=0.50, atk=1.2, defense=1.0, base_mass=1.5,
                       fertility=1.0)


# ─── Classification ─────────────────────────────────────────────────────────
def species_label(agent: dict) -> int:
    g = agent.get("genome", agent)
    pe = g["plant_eff"]
    if pe >= HERB_THRESHOLD: return 0
    if pe <  CARN_THRESHOLD: return 1
    return 2

def species_name(sp: int) -> str:
    return ("herb", "carn", "omni")[sp]


# ─── Diversity entropy ──────────────────────────────────────────────────────
def population_entropy(agents: list, key: str = "plant_eff", n_bins: int = 10) -> float:
    """Shannon entropy of a trait distribution. Higher = more diverse."""
    if not agents: return 0.0
    lo, hi = GENOME_RANGES.get(key, (0, 1))
    step = (hi - lo) / n_bins
    bins = [0] * n_bins
    for a in agents:
        g = a.get("genome", a)
        # v10: fertility 등 누락 키는 기본값 처리
        v = g.get(key, 1.0 if key == "fertility" else (lo + hi) / 2.0)
        idx = min(int((v - lo) / max(step, 1e-9)), n_bins - 1)
        bins[max(0, idx)] += 1
    total = sum(bins)
    if total == 0: return 0.0
    ent = 0.0
    for b in bins:
        if b > 0:
            p = b / total
            ent -= p * math.log2(p)
    return round(ent, 3)
