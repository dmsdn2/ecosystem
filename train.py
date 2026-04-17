"""
Ecosystem AI v12.0 — train.py

v12 changes (v11 기반)
──────────────────────
• _SELF_DIM 15→16 버그 수정 (GENOME_OBS_DIM 8→9 반영, fertility 추가)
• ENT_COEF 0.03 유지
• 10000프레임 로그에 CarnInject 카운터 추가
• env_core v12 호환 (R_DEATH -3.0, MASS_DRAIN_EXP, carn 긴급 보충)
"""
import sys, os, time, random, threading, argparse
import torch, torch.nn as nn, torch.optim as optim
from env_core import EcosystemCore, NUM_ACTIONS, STATE_DIM
from biology import species_label, species_name

GAMMA = 0.99; GAE_LAMBDA = 0.95; PPO_CLIP = 0.20; PPO_EPOCHS = 6
BATCH_SIZE = 4096; LR = 2e-4
ENT_COEF = 0.03   # v11: 0.01 → 0.03 (초기 탐색 강화)
VAL_COEF = 0.50
MAX_GRAD = 0.50; ROLLOUT_LEN = 256; STATS_EVERY = 100

MODEL_FILE = "universal_model.pth"

SPECIES_STATE_DIM = {0: STATE_DIM, 1: STATE_DIM, 2: STATE_DIM}

# ─── GRU 설정 ────────────────────────────────────────────────────────────────
GRU_HIDDEN_DIM = 64     # GRU hidden 크기
GRU_INPUT_DIM  = 128    # self_enc 출력 크기와 동일
INTEL_GRU_MIN  = 4      # intel 이 이상이면 GRU 활성화


def _select_device(force_cpu: bool = False) -> torch.device:
    if force_cpu:
        print("🖥  CPU mode forced.")
        return torch.device("cpu")
    if torch.cuda.is_available():
        ans = input("GPU (CUDA) detected. Use GPU for training? [y/n]: ").strip().lower()
        if ans == "y":
            dev = torch.device("cuda")
            print(f"✅ GPU 학습 모드: {torch.cuda.get_device_name(0)}")
            torch.backends.cudnn.benchmark = True
            return dev
    print("🖥  CPU 모드로 실행합니다.")
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    return torch.device("cpu")


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.05):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim),
        )
    def forward(self, x): return x + self.net(x)


# ─── v11 ActorCritic (GRU 브랜치 포함) ──────────────────────────────────────
class ActorCritic(nn.Module):
    """
    v11 Architecture:
    ┌─ Self stream (15+9=24 → 128) ─────────────────────────────────┐
    │   ↓ [intel >= 4 에이전트에 한해 GRU(64) 통과 후 128로 project] │
    │                                                                 ├→ trunk(512→256→128) → actor/critic
    └─ Other stream (15×10=150 → 64, mean-pooled) ───────────────────┘

    GRU는 배치 내에서 intel에 따라 선택적으로 적용.
    hidden state는 외부(train loop)에서 agent_id별로 보관.
    """
    _SELF_DIM  = 16   # v11+: 7 self + 9 genome_obs (fertility 추가로 8→9)
    _PLANT_DIM = 9
    _N_AGENTS  = 15
    _AGENT_DIM = 10

    def __init__(self, state_dim: int = STATE_DIM, num_actions: int = NUM_ACTIONS):
        super().__init__()
        self.state_dim = state_dim
        self_in = self._SELF_DIM + self._PLANT_DIM  # 25 (16+9)

        self.self_enc = nn.Sequential(
            nn.Linear(self_in, 128), nn.LayerNorm(128), nn.GELU(),
            ResBlock(128), ResBlock(128),
        )

        # v11: GRU 브랜치 (intel >= 4 전용)
        self.gru = nn.GRUCell(GRU_INPUT_DIM, GRU_HIDDEN_DIM)
        self.gru_proj = nn.Sequential(
            nn.Linear(GRU_HIDDEN_DIM, 128), nn.LayerNorm(128), nn.GELU(),
        )

        self.agent_enc = nn.Sequential(
            nn.Linear(self._AGENT_DIM, 64), nn.LayerNorm(64), nn.GELU(),
            nn.Linear(64, 64), nn.GELU(),
        )

        self.trunk = nn.Sequential(
            nn.Linear(128 + 64, 512), nn.LayerNorm(512), nn.GELU(),
            ResBlock(512), ResBlock(512),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(),
            ResBlock(256),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(),
        )

        self.actor  = nn.Linear(128, num_actions)
        self.critic = nn.Linear(128, 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight,
                                    gain=0.01 if m is self.actor else 1.0)
                nn.init.zeros_(m.bias)

    def _split(self, x: torch.Tensor):
        s  = x[:, :self._SELF_DIM]
        pl = x[:, self._SELF_DIM:self._SELF_DIM+self._PLANT_DIM]
        ot = x[:, self._SELF_DIM+self._PLANT_DIM:]
        return s, pl, ot

    def _encode(self, x: torch.Tensor,
                intel_flags: torch.Tensor | None = None,
                hidden: torch.Tensor | None = None):
        """
        Args:
            x: (B, STATE_DIM)
            intel_flags: (B,) bool — intel >= 4 여부. None이면 전부 False.
            hidden: (B, GRU_HIDDEN_DIM) — GRU hidden state. None이면 zeros.
        Returns:
            h_out: (B, 128)
            new_hidden: (B, GRU_HIDDEN_DIM)
        """
        s, pl, ot = self._split(x)
        B = x.shape[0]

        h_self_base = self.self_enc(torch.cat([s, pl], dim=-1))  # (B, 128)

        # GRU 처리
        if hidden is None:
            hidden = torch.zeros(B, GRU_HIDDEN_DIM, device=x.device)
        new_hidden = hidden.clone()

        if intel_flags is not None and intel_flags.any():
            mask = intel_flags  # (B,) bool
            h_gru = self.gru(h_self_base[mask], hidden[mask])  # (n_high, 64)
            new_hidden[mask] = h_gru
            h_gru_proj = self.gru_proj(h_gru)  # (n_high, 128)
            h_self = h_self_base.clone()
            h_self[mask] = h_gru_proj          # high-intel 에이전트만 GRU 출력으로 대체
        else:
            h_self = h_self_base

        ot_r = ot.view(B, self._N_AGENTS, self._AGENT_DIM)
        ot_enc = self.agent_enc(ot_r)
        mask_ot = (ot_r.abs().sum(dim=-1, keepdim=True) > 1e-6).float()
        h_other = (ot_enc * mask_ot).sum(dim=1) / mask_ot.sum(dim=1).clamp(min=1)

        h = torch.cat([h_self, h_other], dim=-1)
        return self.trunk(h), new_hidden

    def forward(self, x: torch.Tensor,
                intel_flags=None, hidden=None):
        h, new_hidden = self._encode(x, intel_flags, hidden)
        return self.actor(h), self.critic(h).squeeze(-1), new_hidden

    def act(self, states, intel_flags=None, hidden=None, device=None):
        if not states: return [], [], [], None
        dev = device or next(self.parameters()).device
        with torch.no_grad():
            x = torch.tensor(states, dtype=torch.float32, device=dev)
            if intel_flags is not None:
                ifl = torch.tensor(intel_flags, dtype=torch.bool, device=dev)
            else:
                ifl = None
            if hidden is not None:
                hid = hidden.to(dev)
            else:
                hid = None
            lg, v, new_hid = self(x, ifl, hid)
            dist = torch.distributions.Categorical(logits=lg)
            a = dist.sample()
            return a.tolist(), dist.log_prob(a).tolist(), v.tolist(), new_hid

    def evaluate(self, s, a, intel_flags=None, hidden=None):
        lg, v, _ = self(s, intel_flags, hidden)
        dist = torch.distributions.Categorical(logits=lg)
        return dist.log_prob(a), v, dist.entropy()


# ─── GRU Hidden State 관리자 ──────────────────────────────────────────────
class HiddenStateManager:
    """에이전트 ID → GRU hidden state 텐서 관리.
    intel >= INTEL_GRU_MIN 에이전트만 실제 GRU를 사용.
    """
    def __init__(self, device):
        self.device = device
        self._store: dict = {}  # agent_id → (GRU_HIDDEN_DIM,) tensor

    def get_batch(self, agent_ids: list, states: list) -> tuple:
        """배치용 hidden 텐서와 intel_flags 반환."""
        B = len(agent_ids)
        hidden = torch.zeros(B, GRU_HIDDEN_DIM, device=self.device)
        intel_flags = []
        for i, (aid, st) in enumerate(zip(agent_ids, states)):
            # state의 intel 위치: self(7) + genome_obs에서 intel 위치 (index 13)
            # genome_obs_vector: [vision/400, plant_eff, 1-plant_eff, atk/3,
            #                     defense/3, (proc-2)/13, (intel-1)/4, (mass-0.5)/4.5]
            # intel_norm = state[7+6] = state[13]
            intel_norm = st[13] if len(st) > 13 else 0.0
            intel_val = round(intel_norm * 4 + 1)  # 역정규화
            use_gru = intel_val >= INTEL_GRU_MIN
            intel_flags.append(use_gru)
            if aid in self._store:
                hidden[i] = self._store[aid]
        return hidden, intel_flags

    def update(self, agent_ids: list, new_hidden: torch.Tensor, intel_flags: list):
        """새 hidden state를 저장 (intel >= GRU_MIN 에이전트만)."""
        for i, (aid, flag) in enumerate(zip(agent_ids, intel_flags)):
            if flag:
                self._store[aid] = new_hidden[i].detach().cpu()

    def remove(self, agent_ids):
        """사망한 에이전트 hidden state 제거."""
        for aid in agent_ids:
            self._store.pop(aid, None)

    def prune(self, alive_ids: set):
        """살아있지 않은 에이전트 일괄 제거."""
        dead = [aid for aid in self._store if aid not in alive_ids]
        for aid in dead: del self._store[aid]


class RolloutBuffer:
    def __init__(self):
        self.s=[]; self.a=[]; self.lp=[]; self.r=[]; self.v=[]; self.d=[]
    @property
    def size(self): return len(self.s)
    def add(self, s, a, lp, r, v, done):
        self.s.append(s); self.a.append(a); self.lp.append(lp)
        self.r.append(r); self.v.append(v); self.d.append(done)
    def get_tensors(self, device):
        n = self.size
        if n == 0: return None
        ret=[0.0]*n; adv=[0.0]*n; g=0.0
        for t in reversed(range(n)):
            nv = self.v[t+1] if t+1<n else 0.0
            delta = self.r[t]+GAMMA*nv*(1-self.d[t])-self.v[t]
            g = delta+GAMMA*GAE_LAMBDA*(1-self.d[t])*g
            adv[t]=g; ret[t]=g+self.v[t]
        s=torch.tensor(self.s,dtype=torch.float32,device=device)
        a=torch.tensor(self.a,dtype=torch.long,device=device)
        lp=torch.tensor(self.lp,dtype=torch.float32,device=device)
        r=torch.tensor(ret,dtype=torch.float32,device=device)
        ad=torch.tensor(adv,dtype=torch.float32,device=device)
        if ad.numel()>1: ad=(ad-ad.mean())/(ad.std()+1e-8)
        return s,a,lp,r,ad
    def clear(self):
        self.s.clear();self.a.clear();self.lp.clear()
        self.r.clear();self.v.clear();self.d.clear()


def ppo_update(model, optimizer, buf, device):
    data = buf.get_tensors(device); buf.clear()
    if data is None:
        return {"policy_loss":0,"value_loss":0,"entropy":0,"explained_variance":0}
    s,a,old_lp,ret,adv = data; n = s.size(0)
    pl_s=vl_s=ent_s=0.0; cnt=0; last_v=last_ret=None
    idx = list(range(n))
    for _ in range(PPO_EPOCHS):
        random.shuffle(idx)
        for i in range(0, n, BATCH_SIZE):
            j = idx[i:i+BATCH_SIZE]
            # GRU hidden 없이 배치 업데이트 (rollout 순서가 뒤섞이므로 stateless)
            nlp, v, ent = model.evaluate(s[j], a[j])
            ratio = torch.exp(nlp - old_lp[j])
            s1 = ratio*adv[j]; s2 = torch.clamp(ratio,1-PPO_CLIP,1+PPO_CLIP)*adv[j]
            pl = -torch.min(s1,s2).mean()
            vl = nn.functional.mse_loss(v, ret[j])
            e = ent.mean(); loss = pl + VAL_COEF*vl - ENT_COEF*e
            optimizer.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD)
            optimizer.step()
            pl_s+=pl.item(); vl_s+=vl.item(); ent_s+=e.item()
            cnt+=1; last_v=v.detach(); last_ret=ret[j]
    ev = 0.0
    if last_v is not None:
        vr = last_ret.var()
        if vr > 1e-8:
            ev = max(-1.0, min(1.0, (1.0-(last_ret-last_v).var()/vr).item()))
    c = max(cnt, 1)
    return {"policy_loss":round(pl_s/c,6), "value_loss":round(vl_s/c,6),
            "entropy":round(ent_s/c,4), "explained_variance":round(ev,4)}


def _try_load(path, model, device):
    if not os.path.exists(path): return (False, 0, 0)
    model_sd = model.state_dict()
    total = len(model_sd)
    for kw in ({"weights_only":True},{"weights_only":False},{}):
        try:
            sd = torch.load(path, map_location=device, **kw)
            compatible = {k: v for k,v in sd.items()
                          if k in model_sd and v.shape == model_sd[k].shape}
            if len(compatible) == 0: return (False, 0, total)
            model.load_state_dict(compatible, strict=False)
            return (True, len(compatible), total)
        except Exception:
            continue
    return (False, 0, total)


def main(run_dashboard_thread=True, port=5000, force_cpu=False):
    device = _select_device(force_cpu)

    stats_store = {"latest":{}, "history":[]}
    ctrl_store  = {"run":True, "save":False}
    lock = threading.Lock()

    if run_dashboard_thread:
        from dashboard import run_dashboard
        t = threading.Thread(target=run_dashboard,
                             args=(stats_store, ctrl_store, lock, port), daemon=True)
        t.start()

    # v11: carn 초기 60으로 줄임
    env = EcosystemCore(init_herbs=400, init_carns=60, init_omnis=80)

    model = ActorCritic(STATE_DIM).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR, eps=1e-5)
    buf = RolloutBuffer()

    # v11: GRU hidden state 관리자
    hsm = HiddenStateManager(device)

    param_count = sum(p.numel() for p in model.parameters())
    loaded, n_matched, n_total = _try_load(MODEL_FILE, model, device)
    if loaded:
        if n_matched == n_total:
            print(f"✅ 전체 로드 {MODEL_FILE}  |  params: {param_count:,}")
        else:
            print(f"⚠️  부분 로드 {MODEL_FILE}  |  {n_matched}/{n_total}  |  params: {param_count:,}")
    else:
        print(f"🔀 새로 시작 (v11 STATE_DIM={STATE_DIM})  |  params: {param_count:,}")
    model.train()

    rs=0; tm={}; ep_rewards={}; completed_eps=[]
    fps_time=time.time(); fps_count=0; fps=0

    print(f"Training v11 (GRU + GroupDef + Depletion · {str(device).upper()})",
          f"\nDashboard → http://localhost:{port}" if run_dashboard_thread else "")

    while True:
        with lock:
            should_run = ctrl_store.get("run", True)
            should_save = ctrl_store.get("save", False)
        if not should_run: time.sleep(0.1); continue
        if should_save:
            torch.save(model.state_dict(), MODEL_FILE)
            with lock: ctrl_store["save"] = False
            print(f"💾 Manual save F{env.frame_count}")

        fps_count += 1
        states, ids = env.get_universal_states()

        acts, lps, vals, new_hid = [], [], [], None
        if states:
            # v11: GRU hidden state 로드
            hidden_batch, intel_flags = hsm.get_batch(ids, states)
            with torch.no_grad():
                acts, lps, vals, new_hid = model.act(
                    states, intel_flags=intel_flags,
                    hidden=hidden_batch, device=device)
            # hidden state 업데이트
            if new_hid is not None:
                hsm.update(ids, new_hid, intel_flags)

        action_dict = {aid: act for aid, act in zip(ids, acts)}
        _, rews, terms, _, _ = env.step_parallel(action_dict)

        # 사망 에이전트 hidden 제거
        dead_ids = [aid for aid, done in terms.items() if done]
        if dead_ids: hsm.remove(dead_ids)

        # 주기적 prune (메모리 관리)
        if env.frame_count % 500 == 0:
            alive_ids = {a["id"] for a in env.agents_by_id.values() if a["alive"]}
            hsm.prune(alive_ids)

        for k, (sid, act, lp, v) in enumerate(zip(ids, acts, lps, vals)):
            r = rews.get(sid, 0.0); done = terms.get(sid, False)
            buf.add(states[k], act, lp, r, v, float(done))
            ep_rewards[sid] = ep_rewards.get(sid, 0.0) + r
            if done: completed_eps.append(ep_rewards.pop(sid, 0.0))

        rs += 1
        if rs >= ROLLOUT_LEN and buf.size > 0:
            tm = ppo_update(model, optimizer, buf, device); rs = 0

        if len(completed_eps) > 500: completed_eps = completed_eps[-500:]
        alive_ids_set = {a["id"] for a in env.agents_by_id.values() if a["alive"]}
        for aid in [x for x in list(ep_rewards) if x not in alive_ids_set]:
            completed_eps.append(ep_rewards.pop(aid, 0.0))

        now = time.time()
        if now - fps_time >= 1.0: fps = fps_count; fps_count = 0; fps_time = now

        if env.frame_count % STATS_EVERY == 0 and env.frame_count > 0:
            snap = env.get_snapshot(); snap["fps"] = fps
            mer = round(sum(completed_eps[-100:])/max(1,len(completed_eps[-100:])),4) \
                  if completed_eps else 0.0
            snap["training"] = {
                "policy_loss": tm.get("policy_loss",0),
                "value_loss":  tm.get("value_loss",0),
                "entropy":     tm.get("entropy",0),
                "explained_variance": tm.get("explained_variance",0),
                "mean_episode_reward": mer,
            }
            snap.update(snap["training"]); snap["mean_episode_reward"] = mer
            with lock:
                stats_store["latest"] = snap
                hist = stats_store.setdefault("history", [])
                hist.append(snap)
                if len(hist) > 5000: stats_store["history"] = hist[-5000:]

        if env.frame_count % 10_000 == 0 and env.frame_count > 0:
            torch.save(model.state_dict(), MODEL_FILE)
            courting = sum(1 for a in env.alive_agents if a.get("proximity_timer",0)>0)
            grouped  = sum(1 for a in env.alive_agents if a.get("group_size",0)>=3)
            last_inject = getattr(env, '_last_carn_inject', 0)
            print(f"💾 F{env.frame_count} Pop:{len(env.alive_agents)} "
                  f"H:{env.herb_count} C:{env.carn_count} O:{env.omni_count} "
                  f"K:{env.total_kills} Courting:{courting} Grouped:{grouped} "
                  f"LinDiv:{len(set(a['lineage_id'] for a in env.alive_agents))} "
                  f"Depl:{len(env.cell_depletion)} CarnInj:{last_inject} "
                  f"Season:{env.season_name} FPS:{fps}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-dash", action="store_true")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    main(run_dashboard_thread=not args.no_dash, port=args.port, force_cpu=args.cpu)
