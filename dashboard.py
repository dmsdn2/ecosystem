"""
Ecosystem AI v11.0 — dashboard.py  Selective Social Monitor

v11 변경점
──────────
• HUD 배지: 🛡 Grouped(집단방어 에이전트 수), 🌿 Depl(고갈 셀 수) 추가
• 팝 카드: Courting → Grouped로 교체 (Courting은 배지로 유지)
• 새 섹션: 🧬 Lineage Survival — 계통 생존 테이블 (max_gen / alive / births / deaths)
• 새 시계열: Group Size, Lineage Diversity, Depleted Cells
• 기존 v10 모든 차트 유지
"""
from flask import Flask, render_template_string, request
import json, threading

_HTML = r"""
<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8"><meta http-equiv="refresh" content="3">
<title>Ecosystem AI v11.0 — Selective Social Monitor</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{--bg:#070b14;--card:#0d1525;--herb:#22c55e;--carn:#ef4444;--omni:#a78bfa;
--plant:#eab308;--text:#e2e8f0;--dim:#64748b;--border:#1e293b;--intel:#f59e0b;
--mass:#06b6d4;--fertility:#ec4899;--proc:#14b8a6;--group:#34d399;--depl:#fb923c;
--summer:#f59e0b;--winter:#60a5fa}
*{margin:0;padding:0;box-sizing:border-box}
body{background:var(--bg);color:var(--text);font-family:'JetBrains Mono',monospace;padding:14px 20px;font-size:13px}
.hdr{display:flex;align-items:center;justify-content:space-between;margin-bottom:10px;padding-bottom:8px;border-bottom:1px solid var(--border)}
.hdr h1{font-family:'Orbitron';font-size:1.15em;background:linear-gradient(90deg,var(--herb),var(--fertility),var(--carn));-webkit-background-clip:text;-webkit-text-fill-color:transparent}
button{padding:5px 12px;border:none;border-radius:6px;cursor:pointer;font-size:.75em;font-weight:700}
.badge{padding:3px 10px;border-radius:14px;font-size:.65em;font-weight:600}
.pop{display:grid;grid-template-columns:repeat(6,1fr);gap:6px;margin-bottom:8px}
.pop-card{background:var(--card);border-radius:8px;padding:10px;text-align:center}
.pop-num{font-size:1.5em;font-weight:700;margin:2px 0}
.pop-label{font-size:.6em;color:var(--dim);text-transform:uppercase}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:8px;margin-bottom:8px}
.cb{background:var(--card);border-radius:8px;padding:10px}
.ct{font-size:.68em;color:var(--dim);margin-bottom:4px;text-transform:uppercase;letter-spacing:.5px}
.stit{font-size:.75em;color:var(--dim);margin:10px 0 5px;text-transform:uppercase;letter-spacing:1px;border-bottom:1px solid var(--border);padding-bottom:3px}
.gt{width:100%;border-collapse:collapse;font-size:.7em}
.gt th{padding:3px 6px;text-align:left;color:var(--dim);border-bottom:1px solid var(--border)}
.gt td{padding:3px 6px;border-bottom:1px solid #111827}
.season-bar{height:6px;border-radius:3px;margin:6px 0;position:relative}
.season-marker{position:absolute;top:-3px;width:12px;height:12px;border-radius:50%;border:2px solid #fff;transform:translateX(-50%)}
</style>
</head>
<body>
<div class="hdr">
  <h1>ECOSYSTEM AI v11.0 — Selective Social</h1>
  <div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap">
    <span class="badge" style="background:{{('#f59e0b22' if sn=='summer' else '#60a5fa22')}};color:{{('#f59e0b' if sn=='summer' else '#60a5fa')}};border:1px solid {{('#f59e0b44' if sn=='summer' else '#60a5fa44')}}">{{sn|upper}} {{'{:.0f}'.format(d.get('season_phase',0)*100)}}%</span>
    <span class="badge" style="background:#a78bfa22;color:#a78bfa;border:1px solid #a78bfa44">Gen {{d.get('avg_generation',0)}} | F#{{d.get('founder_events',0)}}</span>
    <span class="badge" style="background:#ec489922;color:#ec4899;border:1px solid #ec489944">💕 {{d.get('courting_count',0)}}</span>
    <span class="badge" style="background:#34d39922;color:#34d399;border:1px solid #34d39944">🛡 Grp {{d.get('grouped_count',0)}} (avg {{d.get('avg_group_size',0)}})</span>
    <span class="badge" style="background:#fb923c22;color:#fb923c;border:1px solid #fb923c44">🌿 Depl {{d.get('depleted_cells',0)}}</span>
    <span class="badge" style="background:#60a5fa22;color:#60a5fa;border:1px solid #60a5fa44">🧬 Lin {{d.get('lineage_diversity',0)}}</span>
    <span class="badge" style="background:{{('#22c55e22' if running else '#f9731622')}};color:{{('#22c55e' if running else '#f97316')}}">{{('RUN' if running else 'STOP')}}</span>
    <form method="post" style="display:flex;gap:4px">
      <button name="action" value="toggle" style="background:{{'#22c55e' if running else '#f97316'}};color:#fff">{{('Stop' if running else 'Go')}}</button>
      <button name="action" value="save" style="background:#3b82f6;color:#fff">Save</button>
    </form>
  </div>
</div>

<div class="season-bar" style="background:linear-gradient(90deg, #f59e0b44 0%, #f59e0b44 50%, #60a5fa44 50%, #60a5fa44 100%)">
  <div class="season-marker" style="left:{{d.get('season_phase',0)*100}}%;background:{{('#f59e0b' if sn=='summer' else '#60a5fa')}}"></div>
</div>

<div class="pop">
  <div class="pop-card" style="border-top:3px solid var(--herb)"><div class="pop-label">Herbivore</div><div class="pop-num" style="color:var(--herb)">{{d.get('herb_pop',0)}}</div></div>
  <div class="pop-card" style="border-top:3px solid var(--carn)"><div class="pop-label">Carnivore</div><div class="pop-num" style="color:var(--carn)">{{d.get('carn_pop',0)}}</div></div>
  <div class="pop-card" style="border-top:3px solid var(--omni)"><div class="pop-label">Omnivore</div><div class="pop-num" style="color:var(--omni)">{{d.get('omni_pop',0)}}</div></div>
  <div class="pop-card" style="border-top:3px solid var(--plant)"><div class="pop-label">Plants</div><div class="pop-num" style="color:var(--plant)">{{d.get('plant_count',0)}}</div></div>
  <div class="pop-card" style="border-top:3px solid var(--group)"><div class="pop-label">Grouped</div><div class="pop-num" style="color:var(--group)">{{d.get('grouped_count',0)}}</div></div>
  <div class="pop-card" style="border-top:3px solid var(--dim)"><div class="pop-label">FPS</div><div class="pop-num">{{d.get('fps',0)}}</div></div>
</div>

<div class="stit">🧬 Genetic Evolution Monitor — Trait Drift Over Time</div>
<div class="charts">
  <div class="cb"><div class="ct">Avg Vision (all pop)</div><canvas id="cTrVis"></canvas></div>
  <div class="cb"><div class="ct">Avg Attack (all pop)</div><canvas id="cTrAtk"></canvas></div>
  <div class="cb"><div class="ct">Avg Defense (all pop)</div><canvas id="cTrDef"></canvas></div>
  <div class="cb"><div class="ct">Avg PlantEff (diet spectrum)</div><canvas id="cTrPE"></canvas></div>
  <div class="cb"><div class="ct">Avg Base Mass (body size)</div><canvas id="cTrMass"></canvas></div>
  <div class="cb"><div class="ct">Avg Intel (all pop)</div><canvas id="cTrInt"></canvas></div>
  <div class="cb"><div class="ct">💕 Avg Fertility (r/K spectrum)</div><canvas id="cTrFert"></canvas></div>
  <div class="cb"><div class="ct">Avg Processing (sensory depth)</div><canvas id="cTrProc"></canvas></div>
</div>

<div class="stit">📊 Diversity & Entropy</div>
<div class="charts">
  <div class="cb"><div class="ct">Shannon Entropy (diet / mass / atk / fert)</div><canvas id="cEntropy"></canvas></div>
  <div class="cb"><div class="ct">Species Population</div><canvas id="cPop"></canvas></div>
  <div class="cb"><div class="ct">Avg Lifespan</div><canvas id="cLf"></canvas></div>
  <div class="cb"><div class="ct">Kills / Births / Deaths per Period</div><canvas id="cKP"></canvas></div>
</div>

<div class="stit">🛡 Social Dynamics — Group Defense & Depletion</div>
<div class="charts">
  <div class="cb"><div class="ct">Avg Group Size / Grouped Count</div><canvas id="cGrp"></canvas></div>
  <div class="cb"><div class="ct">Lineage Diversity (# alive lineages)</div><canvas id="cLin"></canvas></div>
  <div class="cb"><div class="ct">Depleted Cells</div><canvas id="cDepl"></canvas></div>
  <div class="cb"><div class="ct">Avg Depletion Level</div><canvas id="cDeplAvg"></canvas></div>
</div>

<div class="stit">🧬 Current Gene Distribution</div>
<div class="charts">
  <div class="cb"><div class="ct">Vision (50~400)</div><canvas id="hV"></canvas></div>
  <div class="cb"><div class="ct">Attack (0.3~3.0)</div><canvas id="hA"></canvas></div>
  <div class="cb"><div class="ct">Defense (0.3~3.0)</div><canvas id="hD"></canvas></div>
  <div class="cb"><div class="ct">PlantEff (0~1)</div><canvas id="hE"></canvas></div>
  <div class="cb"><div class="ct">Base Mass (0.5~5.0)</div><canvas id="hM"></canvas></div>
  <div class="cb"><div class="ct">Intel (1~5)</div><canvas id="hI"></canvas></div>
  <div class="cb"><div class="ct">💕 Fertility (0.5~2.0)</div><canvas id="hF"></canvas></div>
  <div class="cb"><div class="ct">Processing (2~15)</div><canvas id="hP"></canvas></div>
</div>

<div class="stit">🧠 Training Monitor</div>
<div class="charts">
  <div class="cb"><div class="ct">Policy / Value Loss / Entropy</div><canvas id="cTr"></canvas></div>
  <div class="cb"><div class="ct">Explained Variance</div><canvas id="cEV"></canvas></div>
  <div class="cb"><div class="ct">Mean Episode Reward</div><canvas id="cER"></canvas></div>
  <div class="cb"><div class="ct">Total Energy</div><canvas id="cEn"></canvas></div>
</div>

<div class="stit">🔍 Speciation Radar & Lineage</div>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:10px">
  <div class="cb"><div class="ct">Gene Radar (H / C / O) — 7 axes</div><canvas id="cRd" style="max-height:280px"></canvas></div>
  <div class="cb">
    <div class="ct">Top Lineages (Alive)</div>
    <table class="gt">
      <tr><th>ID</th><th>Alive</th><th>MaxGen</th><th>Births</th></tr>
      {% for lin in d.get('top_lineage_survival',[]) %}
      <tr>
        <td>#{{lin.id}}</td>
        <td style="font-weight:700;color:#60a5fa">{{lin.alive}}</td>
        <td style="color:#a78bfa">G{{lin.max_gen}}</td>
        <td style="color:#94a3b8">{{lin.births}}</td>
      </tr>
      {% endfor %}
      {% if not d.get('top_lineage_survival') %}
      <!-- fallback to old format -->
      {% for lin in d.get('top_lineages',[]) %}
      <tr><td>#{{lin.id}}</td><td style="font-weight:700;color:#60a5fa">{{lin.count}}</td><td>-</td><td>-</td></tr>
      {% endfor %}
      {% endif %}
      {% if not d.get('top_lineage_survival') and not d.get('top_lineages') %}
      <tr><td colspan="4" style="color:var(--dim)">-</td></tr>
      {% endif %}
    </table>
    <div class="ct" style="margin-top:8px">Action Distribution</div>
    <canvas id="cAct" style="max-height:120px"></canvas>
  </div>
</div>

<script>
const H={{h|safe}},GS={{gs|safe}};
Chart.defaults.color='#64748b';Chart.defaults.borderColor='#1e293b';
const lo={animation:false,responsive:true,plugins:{legend:{labels:{color:'#94a3b8',boxWidth:8,padding:5,font:{size:9}}}},scales:{x:{ticks:{maxTicksLimit:8},grid:{color:'#1e293b33'}},y:{beginAtZero:true,grid:{color:'#1e293b33'}}}};
const L=H.map(x=>x.frame);
function ml(id,ds){new Chart(document.getElementById(id),{type:'line',data:{labels:L,datasets:ds},options:lo})}
function ds(l,k,c,dt){return{label:l,data:H.map(x=>{let v=x[k];if(v===undefined&&x.training)v=x.training[k];return v||0}),borderColor:c,backgroundColor:c+'22',borderWidth:1.5,pointRadius:0,tension:.3,borderDash:dt?[4,4]:[]}}
const bo={animation:false,responsive:true,plugins:{legend:{display:false}},scales:{x:{grid:{color:'#1e293b33'}},y:{beginAtZero:true,grid:{color:'#1e293b33'}}}};
function mb(id,lb,d,c){new Chart(document.getElementById(id),{type:'bar',data:{labels:lb,datasets:[{data:d,backgroundColor:c+'88',borderColor:c,borderWidth:1}]},options:bo})}

// ── Genetic Evolution ──
ml('cTrVis',[ds('All','avg_vision_all','#a78bfa'),ds('H','avg_vision_herb','#22c55e',1),ds('C','avg_vision_carn','#ef4444',1)]);
ml('cTrAtk',[ds('All','avg_atk_all','#ef4444'),ds('H','avg_atk_herb','#22c55e',1),ds('C','avg_atk_carn','#ef4444',1)]);
ml('cTrDef',[ds('All','avg_def_all','#3b82f6')]);
ml('cTrPE',[ds('All','avg_planteff_all','#22c55e')]);
ml('cTrMass',[ds('All','avg_mass_all','#06b6d4'),ds('H','avg_mass_herb','#22c55e',1),ds('C','avg_mass_carn','#ef4444',1)]);
ml('cTrInt',[ds('All','avg_intel_all','#f59e0b')]);
ml('cTrFert',[ds('All','avg_fertility_all','#ec4899'),ds('H','avg_fertility_herb','#22c55e',1),ds('C','avg_fertility_carn','#ef4444',1),ds('O','avg_fertility_omni','#a78bfa',1)]);
ml('cTrProc',[ds('All','avg_proc_all','#14b8a6')]);

// ── Diversity ──
ml('cEntropy',[ds('Diet','entropy_planteff','#22c55e'),ds('Mass','entropy_mass','#06b6d4'),ds('Atk','entropy_atk','#ef4444'),ds('Fert','entropy_fertility','#ec4899')]);
ml('cPop',[ds('H','herb_pop','#22c55e'),ds('C','carn_pop','#ef4444'),ds('O','omni_pop','#a78bfa'),ds('P','plant_count','#eab308',1)]);
ml('cLf',[ds('H','herb_lifespan','#22c55e'),ds('C','carn_lifespan','#ef4444'),ds('O','omni_lifespan','#a78bfa')]);
ml('cKP',[ds('Kills','period_kills','#ef4444'),ds('Births','period_births','#22c55e'),ds('Deaths','period_deaths','#94a3b8',1)]);

// ── v11: Social Dynamics ──
ml('cGrp',[ds('AvgGrp','avg_group_size','#34d399'),ds('Grouped','grouped_count','#34d39988',1)]);
ml('cLin',[ds('LinDiv','lineage_diversity','#60a5fa')]);
ml('cDepl',[ds('DeplCells','depleted_cells','#fb923c')]);
ml('cDeplAvg',[ds('AvgDepl','avg_depletion','#fb923c88')]);

// ── Histograms ──
mb('hV',['50','108','167','225','283','342'],GS.hist_vision||[0,0,0,0,0,0],'#a78bfa');
mb('hA',['0.3','0.8','1.2','1.7','2.1','2.6'],GS.hist_atk||[0,0,0,0,0,0],'#ef4444');
mb('hD',['0.3','0.8','1.2','1.7','2.1','2.6'],GS.hist_def||[0,0,0,0,0,0],'#3b82f6');
mb('hE',['0','0.17','0.33','0.5','0.67','0.83'],GS.hist_planteff||[0,0,0,0,0,0],'#22c55e');
mb('hM',['0.5','1.3','2.0','2.8','3.5','4.3'],GS.hist_mass||[0,0,0,0,0,0],'#06b6d4');
mb('hI',['Lv1','Lv2','Lv3','Lv4','Lv5'],GS.hist_intel||[0,0,0,0,0],'#f59e0b');
mb('hF',['0.5','0.75','1.0','1.25','1.5','1.75'],GS.hist_fertility||[0,0,0,0,0,0],'#ec4899');
mb('hP',['2','4.2','6.3','8.5','10.7','12.8'],GS.hist_proc||[0,0,0,0,0,0],'#14b8a6');

// ── Training ──
ml('cTr',[ds('PL','policy_loss','#ef4444'),ds('VL','value_loss','#3b82f6'),ds('Ent','entropy','#22c55e')]);
ml('cEV',[ds('EV','explained_variance','#f59e0b')]);
ml('cER',[ds('Rwd','mean_episode_reward','#a78bfa')]);
ml('cEn',[ds('E','total_energy','#f59e0b')]);

// ── Radar ──
new Chart(document.getElementById('cRd'),{type:'radar',data:{labels:['Vis','Atk','Def','PE','Prc','Mass','Fert'],datasets:[
  {label:'H',data:GS.radar_herb||[0,0,0,0,0,0,0],borderColor:'#22c55e',backgroundColor:'#22c55e22',borderWidth:2,pointBackgroundColor:'#22c55e'},
  {label:'C',data:GS.radar_carn||[0,0,0,0,0,0,0],borderColor:'#ef4444',backgroundColor:'#ef444422',borderWidth:2,pointBackgroundColor:'#ef4444'},
  {label:'O',data:GS.radar_omni||[0,0,0,0,0,0,0],borderColor:'#a78bfa',backgroundColor:'#a78bfa22',borderWidth:2,pointBackgroundColor:'#a78bfa'}
]},options:{animation:false,responsive:true,plugins:{legend:{labels:{color:'#94a3b8',boxWidth:8}}},scales:{r:{min:0,max:1,grid:{color:'#1e293b66'},angleLines:{color:'#1e293b66'},pointLabels:{color:'#94a3b8',font:{size:10}},ticks:{display:false}}}}});

// ── Action dist ──
const aL=['→','←','↑','↓','↗','↖','↙','↘','Idle','💕','⚔','🛡','💨'];
const actC=['#60a5fa','#60a5fa','#60a5fa','#60a5fa','#60a5fa','#60a5fa','#60a5fa','#60a5fa','#94a3b8','#ec4899','#ef4444','#3b82f6','#f59e0b'];
new Chart(document.getElementById('cAct'),{type:'bar',data:{labels:aL,datasets:[{data:GS.action_dist||new Array(13).fill(0),backgroundColor:actC.map(c=>c+'88'),borderColor:actC,borderWidth:1}]},options:{animation:false,responsive:true,plugins:{legend:{display:false}},scales:{x:{grid:{color:'#1e293b33'}},y:{beginAtZero:true,grid:{color:'#1e293b33'}}}}});
</script>
</body></html>
"""

def create_app(stats_store, ctrl_store, lock):
    app = Flask(__name__)
    app.config["PROPAGATE_EXCEPTIONS"] = True

    @app.route("/", methods=["GET", "POST"])
    def home():
        if request.method == "POST":
            with lock:
                action = request.form.get("action")
                if action == "toggle": ctrl_store["run"] = not ctrl_store.get("run", True)
                elif action == "save": ctrl_store["save"] = True
        with lock:
            d = dict(stats_store.get("latest", {}))
            h = list(stats_store.get("history", []))
        running = ctrl_store.get("run", True)
        sn = d.get("season_name", "summer")
        gs = {k: v for k, v in d.items()
              if k.startswith("hist_") or k.startswith("radar_")
              or k in ("action_dist", "intel_dist")}
        return render_template_string(_HTML, d=d, h=json.dumps(h[-500:]),
                                      gs=json.dumps(gs), running=running, sn=sn)
    return app

def run_dashboard(stats_store, ctrl_store, lock, port=5000):
    print(f"Dashboard → http://localhost:{port}")
    app = create_app(stats_store, ctrl_store, lock)
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)

if __name__ == "__main__":
    _store = {"latest": {}, "history": []}
    _ctrl = {"run": True, "save": False}
    _lock = threading.Lock()
    run_dashboard(_store, _ctrl, _lock)
