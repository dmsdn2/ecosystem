"""
Ecosystem AI v9.1 — play.py  Universal Evolution Visualiser
Single model, mass-based rendering, season display.
v9.1: energy no longer inflates size; expressed through brightness only.
"""
import torch, pygame, math, warnings, random, os
warnings.filterwarnings("ignore", category=FutureWarning)
from env_core import EcosystemCore, NUM_ACTIONS, STATE_DIM
from physics import (WIDTH, HEIGHT, PLANT_RADIUS, agent_size, agent_size_visual,
                     tdsq as _tdsq, SAFE_ZONE_RADIUS)
from biology import species_label, versatility_bonus

SCREEN_W, SCREEN_H = 1600, 900

class ResBlock(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.LayerNorm(dim), torch.nn.Linear(dim, dim),
            torch.nn.GELU(), torch.nn.Linear(dim, dim),
        )
    def forward(self, x): return x + self.net(x)

# v12: train.py ActorCritic과 구조 동일하게 맞춤
# _SELF_DIM=16 (7 self + 9 genome_obs, fertility 포함)
# _N_AGENTS=15, _AGENT_DIM=10 (v11 확장)
# GRU는 play.py에서는 stateless로 처리 (hidden=None → zeros)
GRU_HIDDEN_DIM = 64

class ActorCritic(torch.nn.Module):
    _SELF_DIM  = 16   # v12: 15→16 (genome_obs fertility 추가)
    _PLANT_DIM = 9
    _N_AGENTS  = 15   # v11: 6→15
    _AGENT_DIM = 10   # v11: 8→10

    def __init__(self, state_dim=STATE_DIM):
        super().__init__()
        self_in = self._SELF_DIM + self._PLANT_DIM  # 25
        self.self_enc = torch.nn.Sequential(
            torch.nn.Linear(self_in, 128),
            torch.nn.LayerNorm(128), torch.nn.GELU(),
            ResBlock(128), ResBlock(128),
        )
        # GRU 브랜치 (play에서는 hidden=zeros로 stateless 실행)
        self.gru = torch.nn.GRUCell(128, GRU_HIDDEN_DIM)
        self.gru_proj = torch.nn.Sequential(
            torch.nn.Linear(GRU_HIDDEN_DIM, 128),
            torch.nn.LayerNorm(128), torch.nn.GELU(),
        )
        self.agent_enc = torch.nn.Sequential(
            torch.nn.Linear(self._AGENT_DIM, 64), torch.nn.LayerNorm(64),
            torch.nn.GELU(), torch.nn.Linear(64, 64), torch.nn.GELU(),
        )
        self.trunk = torch.nn.Sequential(
            torch.nn.Linear(128+64, 512), torch.nn.LayerNorm(512), torch.nn.GELU(),
            ResBlock(512), ResBlock(512),
            torch.nn.Linear(512, 256), torch.nn.LayerNorm(256), torch.nn.GELU(),
            ResBlock(256), torch.nn.Linear(256, 128), torch.nn.LayerNorm(128), torch.nn.GELU(),
        )
        self.actor = torch.nn.Linear(128, NUM_ACTIONS)
        self.critic = torch.nn.Linear(128, 1)

    def _encode(self, x):
        B = x.shape[0]
        s  = x[:, :self._SELF_DIM]
        pl = x[:, self._SELF_DIM:self._SELF_DIM+self._PLANT_DIM]
        ot = x[:, self._SELF_DIM+self._PLANT_DIM:].view(B, self._N_AGENTS, self._AGENT_DIM)
        h_self = self.self_enc(torch.cat([s, pl], dim=-1))
        # play에서는 GRU를 stateless(zeros)로 실행 — train과 가중치 호환 유지
        # intel 게이팅 없이 전체 통과 (시각화 목적이므로 단순화)
        h_ot = self.agent_enc(ot)
        mask = (ot.abs().sum(-1, keepdim=True) > 1e-6).float()
        h_other = (h_ot * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.trunk(torch.cat([h_self, h_other], dim=-1))

    def forward(self, x):
        h = self._encode(x)
        return self.actor(h), self.critic(h).squeeze(-1)

    def act(self, states, temperature=1.0):
        if not states: return []
        with torch.no_grad():
            x = torch.tensor(states, dtype=torch.float32)
            lg, _ = self(x)
            return torch.distributions.Categorical(logits=lg/temperature).sample().tolist()

def _load_model(path, state_dim):
    model = ActorCritic(state_dim)
    if not os.path.exists(path): return model
    for kw in ({"weights_only":True},{"weights_only":False},{}):
        try:
            sd = torch.load(path, map_location="cpu", **kw)
            model.load_state_dict(sd, strict=False)
            print(f"✅ Loaded {path}")
            return model
        except: continue
    print(f"⚠️ Could not load {path}"); return model

# v9: single model
uni_model = _load_model("universal_model.pth", STATE_DIM)
uni_model.eval()
env = EcosystemCore(init_herbs=50, init_carns=20, init_omnis=10)

# backward compat aliases for old code
SPECIES_STATE_DIM = {0: STATE_DIM, 1: STATE_DIM, 2: STATE_DIM}

pygame.init()
screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
pygame.display.set_caption("Ecosystem AI v12.0 — Selective Social")
font=pygame.font.SysFont(None,26); small=pygame.font.SysFont(None,15)
tiny=pygame.font.SysFont(None,12); tipfont=pygame.font.SysFont(None,17)
clk=pygame.time.Clock(); BG=(8,12,20)
PCOL={"normal":(200,210,60),"rich":(100,255,100),"toxic":(180,80,180)}
cam_x=cam_y=0.0; zoom=0.42; SIM_SPEED=1.0; paused=False
particles=[]; selected_id=None; show_minimap=True; follow_mode=False; accumulator=0.0

def clamp_cam():
    global cam_x,cam_y
    vw=SCREEN_W/zoom;vh=SCREEN_H/zoom
    cam_x=max(0.0,min(WIDTH-vw,cam_x));cam_y=max(0.0,min(HEIGHT-vh,cam_y))
def w2s(wx,wy): return int((wx-cam_x)*zoom),int((wy-cam_y)*zoom)
def on_screen(wx,wy,margin=50):
    sx,sy=w2s(wx,wy); return -margin<sx<SCREEN_W+margin and -margin<sy<SCREEN_H+margin
def agent_color(g):
    ep=g["plant_eff"]; return (int((1.0-ep)*255),int(ep*255),100)

def draw_tooltip(surf, a, sx, sy):
    g=a["genome"]; syn=versatility_bonus(g["plant_eff"])
    syn_str=f" Syn:{syn:.2f}" if syn>0.01 else ""
    lines=[
        f"ID:{a['id']} Gen:{a['generation']} Lin:{a['lineage_id']} Age:{a['age']}",
        f"E:{a['energy']:.1f} Mass:{g['base_mass']:.1f} Vis:{g['vision']:.0f} Int:{int(g['intel'])}",
        f"PE:{g['plant_eff']:.2f} ME:{g['meat_eff']:.2f} Atk:{g['atk']:.2f} Def:{g['defense']:.2f}{syn_str}",
        f"Kills:{a['kills']} Children:{a['children']} CD:{a.get('repro_cooldown',0)}",
    ]
    pad,lh=5,16; w2=max(tipfont.size(l)[0] for l in lines)+pad*2; h2=lh*len(lines)+pad*2
    tx=min(sx+12,SCREEN_W-w2-5); ty=max(sy-h2-5,5)
    s2=pygame.Surface((w2,h2),pygame.SRCALPHA); s2.fill((15,25,45,220))
    pygame.draw.rect(s2,(100,140,200),(0,0,w2,h2),1)
    for i,l in enumerate(lines):
        s2.blit(tipfont.render(l,True,(220,230,245)),(pad,pad+i*lh))
    surf.blit(s2,(tx,ty))

def draw_minimap(surf):
    mw,mh=260,120; mx,my=SCREEN_W-mw-10,10
    ms=pygame.Surface((mw,mh),pygame.SRCALPHA); ms.fill((0,0,0,160))
    sx_r,sy_r=mw/WIDTH,mh/HEIGHT
    for p in list(env.plants.values())[::3]:
        c=PCOL.get(p.get("type","normal"),(200,210,60))
        px=int(p["x"]*sx_r);py_=int(p["y"]*sy_r)
        ms.set_at((max(0,min(mw-1,px)),max(0,min(mh-1,py_))),c)
    for a in env.agents_by_id.values():
        if not a["alive"]: continue
        c=agent_color(a["genome"]); px=int(a["x"]*sx_r);py_=int(a["y"]*sy_r)
        pygame.draw.circle(ms,c,(max(1,min(mw-2,px)),max(1,min(mh-2,py_))),2)
    vw=SCREEN_W/zoom;vh=SCREEN_H/zoom
    rx=int(cam_x*sx_r);ry=int(cam_y*sy_r);rw=max(1,int(vw*sx_r));rh=max(1,int(vh*sy_r))
    pygame.draw.rect(ms,(255,255,255,180),(rx,ry,rw,rh),1)
    pygame.draw.rect(ms,(255,255,255,100),(0,0,mw,mh),1)
    surf.blit(ms,(mx,my))

def render():
    global selected_id
    screen.fill(BG)
    # Season tint
    if env.is_winter:
        ov=pygame.Surface((SCREEN_W,SCREEN_H),pygame.SRCALPHA)
        ov.fill((30,40,80,25)); screen.blit(ov,(0,0))
    for hx,hy in env.hubs:
        if not on_screen(hx,hy,300): continue
        sx,sy=w2s(hx,hy);r=int(160*zoom)
        if r>4:
            s2=pygame.Surface((r*2,r*2),pygame.SRCALPHA)
            pygame.draw.circle(s2,(40,60,20,20),(r,r),r); screen.blit(s2,(sx-r,sy-r))
    for z in env.safe_zones:
        if not on_screen(z["x"],z["y"],60): continue
        sx,sy=w2s(z["x"],z["y"]);r=max(2,int(z["r"]*zoom))
        s2=pygame.Surface((r*2+4,r*2+4),pygame.SRCALPHA)
        pygame.draw.circle(s2,(120,100,80,50),(r+2,r+2),r)
        pygame.draw.circle(s2,(160,140,110,100),(r+2,r+2),r,2)
        screen.blit(s2,(sx-r-2,sy-r-2))
    pr=max(2,int(PLANT_RADIUS*zoom))
    for p in env.plants.values():
        if not on_screen(p["x"],p["y"]): continue
        sx,sy=w2s(p["x"],p["y"]); c=PCOL.get(p.get("type","normal"),(200,210,60))
        pygame.draw.circle(screen,c,(sx,sy),pr)
    if selected_id and selected_id in env.agents_by_id:
        sa=env.agents_by_id[selected_id]
        if sa["alive"] and on_screen(sa["x"],sa["y"],600):
            sx,sy=w2s(sa["x"],sa["y"]); vr=int(sa["genome"]["vision"]*zoom)
            ov=pygame.Surface((SCREEN_W,SCREEN_H),pygame.SRCALPHA)
            bc=agent_color(sa["genome"])
            pygame.draw.circle(ov,(*bc,25),(sx,sy),vr)
            pygame.draw.circle(ov,(*bc,60),(sx,sy),vr,1); screen.blit(ov,(0,0))
    for a in env.agents_by_id.values():
        if not a["alive"]: continue
        sp=species_label(a)
        if not on_screen(a["x"],a["y"],30): continue
        sx,sy=w2s(a["x"],a["y"])
        # v9.1: mass-only size (agent_size_visual now ignores energy — see physics.py)
        sz=max(2,int(agent_size_visual(a["genome"]["base_mass"],a["energy"])*zoom))
        base=agent_color(a["genome"])
        # Energy → brightness only (subtle: 0.5 starving → 1.1 well-fed, NOT 1.6)
        energy_ratio = max(0.0, min(1.0, a["energy"] / 80.0))
        bright = 0.5 + 0.6 * energy_ratio   # range [0.5, 1.1] — never over-blooms
        col=tuple(min(255,int(c*bright)) for c in base)
        pygame.draw.circle(screen,col,(sx,sy),sz)
        bw=max(1,min(3,int((0.5+a["genome"]["base_mass"]*0.5)*zoom)))
        pygame.draw.circle(screen,(255,255,255),(sx,sy),sz,bw)
        if env._in_safe_zone(a):
            sh=pygame.Surface((sz*2+6,sz*2+6),pygame.SRCALPHA)
            pygame.draw.circle(sh,(120,100,80,80),(sz+3,sz+3),sz+3,2)
            screen.blit(sh,(sx-sz-3,sy-sz-3))
        if a["energy"]<10 and env.frame_count%20<10:
            pygame.draw.circle(screen,(255,80,80),(sx,sy),sz+2,1)
        if zoom>0.38:
            lbl=f"M{a['genome']['base_mass']:.1f}"
            if a["kills"]>0: lbl+=f"K{a['kills']}"
            tc=(200,220,100) if sp==0 else (255,150,150) if sp==1 else (200,200,255)
            txt=tiny.render(lbl,True,tc)
            screen.blit(txt,(sx-txt.get_width()//2,sy-sz-8))
    for p in particles[:]:
        p[0]+=p[2];p[1]+=p[3];p[4]-=12
        if p[4]<=0: particles.remove(p)
        elif on_screen(p[0],p[1]):
            sx2,sy2=w2s(p[0],p[1])
            s2=pygame.Surface((6,6),pygame.SRCALPHA)
            pygame.draw.circle(s2,(255,50,50,int(p[4])),(3,3),3)
            screen.blit(s2,(sx2-3,sy2-3))
    if selected_id and selected_id in env.agents_by_id:
        sa=env.agents_by_id[selected_id]
        if sa["alive"]: draw_tooltip(screen,sa,*w2s(sa["x"],sa["y"]))
        else: selected_id=None
    hc=env.herb_count;cc=env.carn_count;oc=env.omni_count
    te=env.agent_energy+env.plant_energy+env._energy_pool
    # v9: season in HUD
    scol=(255,200,100) if not env.is_winter else (120,160,255)
    screen.blit(font.render(
        f"H:{hc} C:{cc} O:{oc} P:{len(env.plants)} E:{te:.0f} F:{env.frame_count}  {env.season_name.upper()}",
        True,scol),(14,10))
    screen.blit(small.render(
        f"B H:{env.total_births[0]} C:{env.total_births[1]} O:{env.total_births[2]}"
        f" | D H:{env.total_deaths[0]} C:{env.total_deaths[1]} O:{env.total_deaths[2]}"
        f" | K:{env.total_kills} | Founders:{env.founder_events}",True,(150,150,150)),(14,38))
    spd_txt=f"Speed:{SIM_SPEED:.1f}x Zoom:{zoom:.2f}x"+("  [PAUSED]" if paused else "")
    screen.blit(small.render(
        f"{spd_txt} | WASD:Pan Scroll:Zoom Space:Pause ↑↓:Speed F:Follow Tab:Map R:Reset",
        True,(90,90,120)),(14,54))
    if show_minimap: draw_minimap(screen)
    pygame.display.flip()

while True:
    dt=clk.tick(60)/1000.0; keys=pygame.key.get_pressed(); cs=700*dt/zoom
    if keys[pygame.K_a] or keys[pygame.K_LEFT]: cam_x-=cs
    if keys[pygame.K_d] or keys[pygame.K_RIGHT]: cam_x+=cs
    if keys[pygame.K_w] or keys[pygame.K_UP]: cam_y-=cs
    if keys[pygame.K_s] or keys[pygame.K_DOWN]: cam_y+=cs
    for ev in pygame.event.get():
        if ev.type==pygame.QUIT: pygame.quit();exit()
        if ev.type==pygame.KEYDOWN:
            if ev.key==pygame.K_r: env.reset();accumulator=0;particles.clear();selected_id=None
            elif ev.key==pygame.K_SPACE: paused=not paused
            elif ev.key==pygame.K_UP: SIM_SPEED=min(20.0,SIM_SPEED*1.5)
            elif ev.key==pygame.K_DOWN: SIM_SPEED=max(0.1,SIM_SPEED/1.5)
            elif ev.key==pygame.K_TAB: show_minimap=not show_minimap
            elif ev.key==pygame.K_f: follow_mode=not follow_mode
        if ev.type==pygame.MOUSEBUTTONDOWN:
            if ev.button==1:
                mx,my=ev.pos; wx=mx/zoom+cam_x;wy=my/zoom+cam_y
                best_id,best_d=None,float("inf")
                for a in env.agents_by_id.values():
                    if not a["alive"]: continue
                    dsq=(a["x"]-wx)**2+(a["y"]-wy)**2
                    sz2=agent_size(a["genome"]["base_mass"])
                    if dsq<(sz2+12)**2 and dsq<best_d: best_d=dsq;best_id=a["id"]
                selected_id=best_id
            elif ev.button==4: zoom=min(3.0,zoom*1.12)
            elif ev.button==5: zoom=max(0.20,zoom/1.12)
    if follow_mode and selected_id and selected_id in env.agents_by_id:
        sa=env.agents_by_id[selected_id]
        if sa["alive"]: cam_x=sa["x"]-SCREEN_W/(2*zoom);cam_y=sa["y"]-SCREEN_H/(2*zoom)
    clamp_cam()
    if not paused:
        accumulator+=SIM_SPEED
        while accumulator>=1.0:
            # v9: single model for all agents
            states,ids=env.get_universal_states()
            action_dict={}
            if states:
                acts=uni_model.act(states)
                for aid,act in zip(ids,acts): action_dict[aid]=act
            env.step_parallel(action_dict)
            accumulator-=1.0
            for kx,ky in env.recent_kills:
                for _ in range(20):
                    particles.append([kx,ky,random.uniform(-4,4),random.uniform(-4,4),255])
    if len(particles)>1200: particles=particles[-1200:]
    render()