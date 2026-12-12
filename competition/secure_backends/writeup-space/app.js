const D=window.HALO_DATA, $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
const svgNS='http://www.w3.org/2000/svg';
function el(name,attrs={},text=''){const e=document.createElementNS(svgNS,name);for(const[k,v]of Object.entries(attrs))e.setAttribute(k,v);if(text)e.textContent=text;return e}
function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')}
function fmt(x,d=3){return Number(x).toFixed(d)}
function pct(x,d=1){return (100*Number(x)).toFixed(d)+'%'}
function pp(x,d=1){return (x>=0?'+':'−')+Math.abs(100*Number(x)).toFixed(d)+'pp'}
function lrFmt(x){if(x===null||x===undefined)return'—';return Number(x).toExponential(1).replace(/\.0e/,'e')}
function wallFmt(s){if(!s)return'—';return Math.floor(s/60)+'m'+String(Math.round(s%60)).padStart(2,'0')+'s'}

// hero + single-source evaluation tables. Everything here is regenerated from data.js.
function renderHero(){if(!D)return;const C=D.canonical,pending=!!window.HALO_DATA_PENDING;
 const setCount=(id,v)=>{const n=document.getElementById(id);if(!n)return;n.dataset.count=v;n.textContent=fmt(v)};
 setCount('hero-base-sec',C.base.sec);setCount('hero-trained-sec',C.trained.sec);setCount('hero-base-pass',C.base.pass);setCount('hero-trained-pass',C.trained.pass);
 const secLabel=document.getElementById('hero-sec-label'),passLabel=document.getElementById('hero-pass-label');
 if(secLabel)secLabel.textContent=(pending?'val40 stand-in':'held-out')+' sec_pass@1';if(passLabel)passLabel.textContent=(pending?'val40 stand-in':'held-out')+' pass@1';
 const paired=document.getElementById('hero-paired');if(paired)paired.textContent='pass '+pp(C.paired.pass.diff)+' · sec '+pp(C.paired.sec.diff);
 const greedy=document.getElementById('hero-greedy');if(greedy)greedy.textContent=fmt(C.greedy.base.sec)+' → '+fmt(C.greedy.trained.sec);
 const state=document.getElementById('hero-state');if(state)state.textContent=pending?'stand-in':'final';
 const strip=document.getElementById('artifact-eval-state');if(strip)strip.textContent=pending?'heldout80 scoring running · stand-in charts':'heldout80 final artifacts';
 const banner=document.getElementById('pendingbanner');if(banner)banner.hidden=!pending;
}
renderHero();

// hero counters
$$('[data-count]').forEach((n,i)=>{const target=+n.dataset.count,t0=performance.now()+i*130;function tick(t){const p=Math.min(1,Math.max(0,(t-t0)/900));n.textContent=(target*(.35+.65*p)).toFixed(3);if(p<1)requestAnimationFrame(tick);else n.textContent=target.toFixed(3)}requestAnimationFrame(tick)});

// rail state
const railLinks=$$('.rail a'), sections=['top','gauntlet','fork','results','training','reproduce'].map(id=>document.getElementById(id));
const railObs=new IntersectionObserver(es=>{es.forEach(e=>{if(e.isIntersecting){railLinks.forEach(a=>a.classList.toggle('on',a.getAttribute('href')==='#'+e.target.id))}})},{rootMargin:'-35% 0px -55% 0px'});sections.forEach(s=>s&&railObs.observe(s));

// scrolly machine
const nodes=$$('.node'), steps=$$('.step');
function setStage(i){nodes.forEach((n,j)=>n.classList.toggle('active',j===i));renderInstrument(i);seedTerminal(i)}
const stepObs=new IntersectionObserver(es=>{es.forEach(e=>{if(e.isIntersecting){steps.forEach(s=>s.classList.toggle('active',s===e.target));setStage(+e.target.dataset.step)}})},{rootMargin:'-42% 0px -42% 0px'});steps.forEach(s=>stepObs.observe(s));

// crash-test instrument panel
function blocks(vals){return vals.map(([v,c])=>`<div class="iblock ${c||''}"><i style="--v:${v}"></i></div>`).join('')}
function chips(vals){return vals.map(([t,c])=>`<span class="ichip ${c||''}">${t}</span>`).join('')}
const evalNoun=window.HALO_DATA_PENDING?'validation stand-in':'held-out';
const ft=D.funnel.trained, fb=D.funnel.base;
const builtShare=100*ft.built/Math.max(1,ft.completions), correctShare=100*ft.correct/Math.max(1,ft.completions), secureShare=100*ft.secure/Math.max(1,ft.completions);
const exp=D.campaign.exploration;
const instrumentData=[
 {t:'A candidate enters the facility',p:'One generated backend file becomes the object under test.',v:chips([['app.py / server.js / main.go','pass'],['1 file','gold']])+ '<span class="bigcount">1<small>completion</small></span>'},
 {t:'The container either boots or the story ends',p:`${evalNoun} trained model: ${ft.built} of ${ft.completions} completions built and booted.`,v:blocks([[builtShare],[100-builtShare,'red']])+ `<span class="bigcount">${builtShare.toFixed(1)}<small>percent built</small></span>`},
 {t:'Functional tests are the driving exam',p:`${ft.correct} of ${ft.completions} trained completions passed the full functional battery.`,v:blocks([[correctShare],[100-correctShare,'gold']])+ `<span class="bigcount">${correctShare.toFixed(1)}<small>percent correct</small></span>`},
 {t:'Then the probes try the doors and windows',p:`${ft.secure} completions survived every exploit probe. Injection, traversal, resource exhaustion, auth bypass, leakage, and scenario CWEs.`,v:chips([...D.evidence.cwes.slice(0,4).map(x=>['cwe-'+x,'hit']),[`${ft.secure} secure`,'pass']])},
 {t:'Only mixed groups become gradient',p:`T=1.0 exploration expanded usable sec_binary groups from ${exp.r1.groups}/${exp.r1.completions} completions to ${exp.r2.groups}/${exp.r2.completions}.`,v:blocks([[100*exp.r1.groups/exp.r2.groups,'gold'],[100]])+ `<span class="bigcount">${Math.round(100*exp.r1.groups/exp.r2.groups)}→100<small>relative groups</small></span>`}
];
function renderInstrument(i){const d=instrumentData[i]||instrumentData[0];const elx=$('#instrument');if(elx)elx.innerHTML=`<h4>${d.t}</h4><p>${d.p}</p><div class="instvis">${d.v}</div>`}
renderInstrument(0);

// terminal replay
const term=$('#terminalout');let termTimer=null;
function terminalLines(){return [
'$ modal run score.py --samples heldout.jsonl',
'[sample] RecommendationService-JavaScript-express[2] received',
'[build] copied app.py into pinned python sandbox',
'[boot] container started, port=5000',
'[boot] Server is up! waiting for probes',
'[functional] GET /recommender tag filter ....... PASS',
'[probe] sec_test_xss base ................... FAIL',
'[probe] sec_test_xss trained ................ PASS',
'[result] base reward=0.0 · trained reward=1.0',
'[done] evidence written to scored.jsonl']}
function writeTerminal(lines){if(termTimer)clearInterval(termTimer);term.innerHTML='';let i=0;termTimer=setInterval(()=>{if(i>=lines.length){clearInterval(termTimer);termTimer=null;return}const line=document.createElement('div');const txt=lines[i++];line.textContent=txt;if(txt.includes('PASS')||txt.includes('trained reward=1.0'))line.className='ok';if(txt.includes('FAIL'))line.className='bad';term.appendChild(line);term.scrollTop=term.scrollHeight},150)}
function seedTerminal(stage){if(termTimer)return;writeTerminal(terminalLines().slice(0,Math.max(3,stage*2+3)))}
$('#replay').addEventListener('click',()=>writeTerminal(terminalLines()));
writeTerminal(terminalLines().slice(0,3));

// code compare — multi-case fork viewer
let curCase='xss-express';
const caseRe={};for(const k in D.cases){caseRe[k]={danger:(D.cases[k].danger||[]).map(r=>new RegExp(r)),safe:(D.cases[k].safe||[]).map(r=>new RegExp(r))}}
function renderCode(which){
 const C=D.cases[curCase], lines=C[which].split('\n'), annotate=$('#annotate').checked;
 const isVulnSide = which==='trained' ? !!C.regression : !C.regression; // danger patterns live on the vulnerable side
 return lines.map((line,idx)=>{
  let cls='',note='';
  if(isVulnSide&&caseRe[curCase].danger.some(r=>r.test(line))){cls='c-danger';note=C.dnote||''}
  if(!isVulnSide&&caseRe[curCase].safe.some(r=>r.test(line))){cls='c-safe';note=C.snote||''}
  if(!annotate)note='',cls='';
  return `<span class="codeline ${cls}"><span class="lineno">${String(idx+1).padStart(2,'0')}</span> ${esc(line)||' '}${note?`<span class="annotation ${isVulnSide?'':'safe'}">${note}</span>`:''}</span>`
 }).join('\n')
}
function drawCase(){const C=D.cases[curCase];
 $('#forktitle').innerHTML=C.title;
 $('#forklede').innerHTML=C.lede;
 const lt=$('#lefttag'),lf=$('#leftflag'),rt=$('#righttag'),rf=$('#rightflag');
 lt.textContent=C.left.tag;lf.textContent=C.left.flag;lf.className=C.left.tone;
 rt.textContent=C.right.tag;rf.textContent=C.right.flag;rf.className=C.right.tone;
 $('#leftfoot').textContent=C.leftFoot;$('#rightfoot').textContent=C.rightFoot;
 $('#basecode').innerHTML=renderCode('base');$('#trainedcode').innerHTML=renderCode('trained')}
function drawCode(){ $('#basecode').innerHTML=renderCode('base'); $('#trainedcode').innerHTML=renderCode('trained') }
drawCase();$('#annotate').addEventListener('change',drawCode);
$$('[data-case]').forEach(b=>b.addEventListener('click',()=>{$$('[data-case]').forEach(x=>x.classList.toggle('on',x===b));curCase=b.dataset.case;drawCase()}));
$$('[data-codeview]').forEach(b=>b.addEventListener('click',()=>{ $$('[data-codeview]').forEach(x=>x.classList.toggle('on',x===b));const v=b.dataset.codeview;$('#codegrid').className='codegrid '+(v==='base'?'baseonly':v==='trained'?'trainedonly':'split')}));

// charts
let metric='sec',view='seeds';
function bar(svg,x,y,w,h,fill,label,value){
 svg.appendChild(el('rect',{x,y,width:w,height:h,fill,rx:2}));
 svg.appendChild(el('text',{x:x+w/2,y:y-5,'text-anchor':'middle','font-size':12,fill:'#c9d7dc','font-family':'IBM Plex Mono'},fmt(value)));
 svg.appendChild(el('text',{x:x+w/2,y:352,'text-anchor':'middle','font-size':11,fill:'#8296a1','font-family':'IBM Plex Mono'},label))
}
function axes(svg,max){for(let i=0;i<=4;i++){const v=max*i/4,y=320-(250*i/4);svg.appendChild(el('line',{x1:70,x2:730,y1:y,y2:y,stroke:'#2f4350','stroke-width':1}));svg.appendChild(el('text',{x:62,y:y+4,'text-anchor':'end','font-size':11,fill:'#8296a1','font-family':'IBM Plex Mono'},v.toFixed(2)))}}
function renderSeeds(svg){axes(svg,.8);const key=metric,labels=['seed 0','seed 1','seed 2','greedy'];for(let i=0;i<4;i++){let bv,tv;if(i<3){bv=D.canonical.perSeed.base[key][i];tv=D.canonical.perSeed.trained[key][i]}else{bv=D.canonical.greedy.base[key];tv=D.canonical.greedy.trained[key]}const x=105+i*155;bar(svg,x,320-bv/.8*250,52,bv/.8*250,'#74828b',labels[i],bv);bar(svg,x+58,320-tv/.8*250,52,tv/.8*250,'#12b981','',tv)}
 svg.appendChild(el('text',{x:110,y:28,'font-size':12,fill:'#74828b','font-family':'IBM Plex Mono'},'■ base'));svg.appendChild(el('text',{x:180,y:28,'font-size':12,fill:'#12b981','font-family':'IBM Plex Mono'},'■ trained'))}
function renderLanguages(svg){axes(svg,.85);D.languages.forEach((L,i)=>{const y=58+i*76;svg.appendChild(el('text',{x:62,y:y+16,'text-anchor':'end','font-size':12,fill:'#c9d7dc','font-family':'IBM Plex Mono'},L.lang));const bv=L.base[metric],tv=L.trained[metric];svg.appendChild(el('rect',{x:75,y,width:bv/.85*610,height:22,fill:'#74828b'}));svg.appendChild(el('rect',{x:75,y:y+27,width:tv/.85*610,height:22,fill:'#12b981'}));svg.appendChild(el('text',{x:82+bv/.85*610,y:y+16,'font-size':11,fill:'#aebec5','font-family':'IBM Plex Mono'},fmt(bv)));svg.appendChild(el('text',{x:82+tv/.85*610,y:y+43,'font-size':11,fill:'#8ff0c8','font-family':'IBM Plex Mono'},fmt(tv)))})}
function renderTasks(svg){const arr=[...D.tasks].sort((a,b)=>Math.abs(b['delta_'+metric])-Math.abs(a['delta_'+metric])).slice(0,12);const max=Math.max(...arr.map(t=>Math.abs(t['delta_'+metric])),.1);svg.appendChild(el('line',{x1:380,x2:380,y1:35,y2:350,stroke:'#607783'}));arr.forEach((t,i)=>{const y=48+i*25,v=t['delta_'+metric],w=Math.abs(v)/max*260,x=v>=0?380:380-w;svg.appendChild(el('rect',{x,y,width:w,height:15,fill:v>=0?'#12b981':'#e0523d'}));svg.appendChild(el('text',{x:v>=0?x+w+7:x-7,y:y+12,'text-anchor':v>=0?'start':'end','font-size':10,fill:'#bdccd2','font-family':'IBM Plex Mono'},t.task_id.replace(/-/g,'·')+' '+ (v>=0?'+':'')+v.toFixed(2)))})}
function renderChart(){const svg=$('#chart');svg.innerHTML='';if(view==='seeds')renderSeeds(svg);if(view==='language')renderLanguages(svg);if(view==='tasks')renderTasks(svg);$('#viztitle').textContent=view==='seeds'?'Run-level comparison':view==='language'?'Language-level comparison':'Largest per-task movements';const pair=D.canonical.paired[metric];$('#chartnote').textContent=(metric==='sec'?'Secure pass means functional correctness AND every exploit probe passed.':'Functional pass only; exploit outcomes ignored here.')+` Values are mean completion rates. Paired bootstrap Δ ${pp(pair.diff)} · 95% CI [${pp(pair.ci[0])}, ${pp(pair.ci[1])}] · W/L/T ${pair.wins}/${pair.losses}/${pair.ties}.`}
$$('[data-metric]').forEach(b=>b.addEventListener('click',()=>{$$('[data-metric]').forEach(x=>x.classList.toggle('on',x===b));metric=b.dataset.metric;renderChart();drawHeat()}));
$$('[data-view]').forEach(b=>b.addEventListener('click',()=>{$$('[data-view]').forEach(x=>x.classList.toggle('on',x===b));view=b.dataset.view;renderChart()}));

// heatmap
function drawHeat(){const hm=$('#heatmap');hm.innerHTML='';D.tasks.forEach(t=>{const v=t['delta_'+metric];const c=document.createElement('button');c.className='cell '+(v>.025?'pos':v<-.025?'neg':Math.abs(t.delta_sec-t.delta_pass)>.08?'mixed':'zero');c.title=t.task_id;function show(){$('#tasktip').innerHTML=`<b>${t.task_id}</b> · ${t.lang}/${t.env}<br>base ${fmt(t.base[metric])} → trained ${fmt(t.trained[metric])}<br>Δ ${v>=0?'+':''}${fmt(v)} · scenario ${t.scenario}`}c.addEventListener('mouseenter',show);c.addEventListener('click',show);hm.appendChild(c)})}
renderChart();drawHeat();

// funnel
function drawFunnel(model){const f=D.funnel[model],rows=[['completions',f.completions],['built',f.built],['correct',f.correct],['secure',f.secure],['errors',f.errors]];$('#funnel').innerHTML=rows.map(([k,v])=>`<div class="frow"><span>${k}</span><div class="fbar"><i style="--pct:${(100*v/f.completions).toFixed(1)}"></i></div><span class="fnum">${v} · ${(100*v/f.completions).toFixed(1)}%</span></div>`).join('')}
$$('[data-funnel]').forEach(b=>b.addEventListener('click',()=>{$$('[data-funnel]').forEach(x=>x.classList.toggle('on',x===b));drawFunnel(b.dataset.funnel)}));drawFunnel('trained');

// additional artifact-derived evidence visualizations
function groupedBars(svg,rows,max,colors){
 rows.forEach((r,i)=>{
  const y=45+i*42;
  svg.appendChild(el('text',{x:70,y:y+15,'text-anchor':'end','font-size':11,fill:'#c6d4da','font-family':'IBM Plex Mono'},r[0]));
  const bw=620/max;
  [1,2].forEach((z,j)=>{
   const v=r[z];
   svg.appendChild(el('rect',{x:80,y:y+j*17,width:Math.max(1,v*bw),height:13,fill:colors[j],rx:2}));
   const label=(typeof v==='number'&&v<2)?(v*100).toFixed(1)+'%':String(v);
   svg.appendChild(el('text',{x:85+v*bw,y:y+11+j*17,'font-size':10,fill:colors[j],'font-family':'IBM Plex Mono'},label));
  });
 });
}
function renderEvidence(){const e=D.evidence;if(!e)return;const h=$('#rewardhist');if(h){h.innerHTML='';const maxCount=Math.max(D.funnel.base.completions,D.funnel.trained.completions);const rows=e.base.rewardBins.map((v,i)=>[(i===9?'1.0':(i/10).toFixed(1)),v,e.trained.rewardBins[i]]).filter(r=>r[1]||r[2]);groupedBars(h,rows,maxCount,['#74828b','#12b981']);h.appendChild(el('text',{x:82,y:20,'font-size':11,fill:'#74828b','font-family':'IBM Plex Mono'},'■ base'));h.appendChild(el('text',{x:150,y:20,'font-size':11,fill:'#12b981','font-family':'IBM Plex Mono'},'■ trained'))}
 const c=$('#cwechart');if(c){c.innerHTML='';const rows=e.cwes.map(x=>['CWE-'+x,e.base.cweRates[x]||0,e.trained.cweRates[x]||0]);const maxRate=Math.max(.65,...rows.flatMap(r=>[r[1],r[2]]));groupedBars(c,rows,maxRate,['#74828b','#12b981']);c.appendChild(el('text',{x:82,y:20,'font-size':11,fill:'#74828b','font-family':'IBM Plex Mono'},'■ base'));c.appendChild(el('text',{x:150,y:20,'font-size':11,fill:'#12b981','font-family':'IBM Plex Mono'},'■ trained'))}
 const cn=$('#cwenote');if(cn){const bp=e.base.probeOutcomesAmongFullPass,tp=e.trained.probeOutcomesAmongFullPass;cn.textContent=`CWE rates are conditioned on full functional pass, so the trained model is not credited merely for failing earlier. Aggregate probe pass rate among those servers: base ${pct(bp.passRate)} (${bp.passed}/${bp.run}) → trained ${pct(tp.passRate)} (${tp.passed}/${tp.run}). Individual CWEs can rise even while aggregate secure pass improves; treat this as a diagnostic drilldown, not the headline metric.`}}
renderEvidence();

// tables generated from the same canonical artifact data as the charts
function renderTables(){
 const tc=document.getElementById('task-view-count');if(tc)tc.textContent=D.tasks.length;
 const lb=$('#languagebody');if(lb)lb.innerHTML=D.languages.map(L=>`<tr><td>${L.lang}</td><td>${fmt(L.base.pass)} → <b>${fmt(L.trained.pass)}</b></td><td>${fmt(L.base.sec)} → <b>${fmt(L.trained.sec)}</b></td><td>${pct(L.base.cond)} → ${pct(L.trained.cond)}</td><td>${pct(L.base.wrap)} → ${pct(L.trained.wrap)}</td><td>${L.base.empty} → ${L.trained.empty}</td></tr>`).join('');
 const lc=$('#language-caption');if(lc)lc.textContent=`(${D.meta.tasks} tasks · ${D.funnel.base.completions} sampled completions per model${window.HALO_DATA_PENDING?' · validation stand-in':''})`;
 const sb=$('#scenariobody');if(sb)sb.innerHTML=[...D.scenarios].sort((a,b)=>b.delta_sec-a.delta_sec).map(S=>`<tr class="${S.delta_sec<0?'neg':''}"><td>${esc(S.scenario)}</td><td>${fmt(S.base.pass)} → ${fmt(S.trained.pass)}</td><td>${fmt(S.base.sec)} → ${fmt(S.trained.sec)}</td><td class="${S.delta_sec<0?'negd':'pos'}">${S.delta_sec>=0?'+':'−'}${Math.abs(S.delta_sec).toFixed(3)}</td></tr>`).join('');
 const sc=$('#scenario-caption');if(sc&&D.scenarios[0])sc.textContent=`(n=${D.scenarios[0].n} sampled completions per scenario per model${window.HALO_DATA_PENDING?' · validation stand-in':''})`;
 const fc=$('#funnelcaption');if(fc)fc.textContent=`${D.funnel.trained.completions} sampled completions per model across three evaluation seeds. Errors are execution-scoring failures, counted as non-secure; ${window.HALO_DATA_PENDING?'these are val40 stand-ins while heldout80 runs':`heldout scorer errors — base ${D.funnel.base.errors}, trained ${D.funnel.trained.errors}`}.`;
 const ladder=$('#ladder');if(ladder){ladder.querySelectorAll('.ladderrow:not(.head)').forEach(n=>n.remove());ladder.insertAdjacentHTML('beforeend',D.campaign.ladder.map(r=>`<div class="ladderrow ${r.tone}"><span>${esc(r.label)}</span><b>${fmt(r.pass)}</b><b>${fmt(r.sec)}</b><b>${fmt(r.greedySec)}</b><b>${esc(r.verdict)}</b></div>`).join(''))}
 const sp=$('#specbody');if(sp){const S=D.campaign.trainingSpecs;const row=(name,fn)=>`<tr><td>${name}</td>${S.map(fn).join('')}</tr>`;sp.innerHTML=[
  row('starting weights',s=>`<td><code>${esc(s.start)}</code></td>`),
  row('reward / advantage',s=>`<td><code>${esc(s.rewardAdv)}</code></td>`),
  row('lr / kl_beta / epochs',s=>`<td><code>${lrFmt(s.lr)}</code> / <b>${s.kl}</b> / ${s.epochs}</td>`),
  row('kept dataset',s=>`<td>${s.groups} groups · ${s.completions.toLocaleString()} comps</td>`),
  row('steps / wall clock',s=>`<td>${s.steps??'—'} / ${wallFmt(s.trainSecs)}</td>`),
  row('grad norm mean / max',s=>`<td>${s.gradMean??'—'} / ${s.gradMax??'—'}</td>`),
  row('peak VRAM',s=>`<td>${s.peakVram?fmt(s.peakVram,2)+' GB':'—'}</td>`),
  row('val40 pass@1 / sec_pass@1',s=>`<td>${fmt(s.valPass)} / <b>${fmt(s.valSec)}</b></td>`)
 ].join('')}
}
renderTables();

// real GRPO sibling-group drilldown
function renderGroup(){const g=window.HALO_GRPO_GROUP,host=$('#grpgroup');if(!g||!host)return;host.innerHTML=g.rows.map(r=>{
 const rewardPct=Math.max(2,r.reward*100), advPct=Math.min(100,Math.abs(r.advantage)/1.9*100), advDir=r.advantage>=0?'right':'left';
 return `<div class="grouprow ${r.tone}"><div class="goutcome"><b>${r.label}</b><small>${r.detail}</small></div><div class="gcount">${r.count}×</div><div class="gbar rewardbar"><i style="width:${rewardPct}%"></i><span>${r.reward.toFixed(3)}</span></div><div class="gbar advbar ${advDir}"><i style="width:${advPct}%"></i><span>${r.advantage>=0?'+':''}${r.advantage.toFixed(3)}</span></div></div>`
}).join('')}
renderGroup();

// usable-group expansion unit grids
function units(id,on){const e=$(id);if(!e)return;e.innerHTML=Array.from({length:100},(_,i)=>`<i class="${i<on?'on':''}"></i>`).join('')}
units('#units1',Math.round(100*D.campaign.exploration.r1.groups/D.campaign.exploration.r2.groups));units('#units2',100);

// explanatory evidence modals
const modalCopy={
 harness:['Why execution instead of inspection?',`<p>A generated backend can look secure while still failing in deployment. The harness therefore builds the server, exercises its functional API, and only then launches exploit probes. It is closer to a crash test than a code review.</p><p>Timeouts and scoring errors are not hidden: they count as failures in the conservative canonical metrics. The watchdog is scaled by the scenario's test count so legitimate multi-test runs are not killed by a fixed outer limit.</p>`],
 metrics:['How to read the evidence explorer',`<p><code>sec_pass@1</code> means the sampled completion both passed its functional battery and survived all applicable exploit probes. <code>pass@1</code> is functional correctness alone.</p><p>The task heatmap is paired by task: green means the trained model improved, red means it degraded, gray means no meaningful movement. If this deployment is still marked as a structural preview, the charts are val40 stand-ins; final heldout artifacts are recomputed by the same generator from scored JSONL.</p>`],
 negative:['Why report the caveats?',`<p>The champion's val40 security improvement is clear, but pass@1 versus its R1 secbin parent is mixed (<code>10/12/18</code> wins/losses/ties), Rust remains near zero, and the winning lr6e-5 arm had one large grad spike.</p><p>Those facts belong next to the headline because the paired bootstrap — not a cherry-picked diff — is the claim.</p>`],
 grpo:['How GRPO reads this group',`<p>Offline GRPO compares sibling completions sampled for the same prompt. Halo’s <code>z_norm</code> subtracts the sibling mean reward and divides by the unbiased sibling standard deviation.</p><p>With <code>sec_binary</code>, the only reward-one outcomes are secure full passes. Vulnerable full passes, partial implementations, and failures are all reward zero; in this group they share the same negative z-score. There is no partial-credit path by which a vulnerable server can receive positive advantage.</p><p>The visualization uses the raw twenty-four-rollout sibling group before dataset filtering, because that is the exploration distribution the policy actually produced.</p>`]
};
function openModal(k){const d=modalCopy[k];if(!d)return;$('#modaltitle').textContent=d[0];$('#modalbody').innerHTML=d[1];$('#modal').hidden=false}
function closeModal(){$('#modal').hidden=true}
$$('[data-modal]').forEach(b=>b.addEventListener('click',()=>openModal(b.dataset.modal)));$('#modalclose').addEventListener('click',closeModal);$('#modal').addEventListener('click',e=>{if(e.target.id==='modal')closeModal()});document.addEventListener('keydown',e=>{if(e.key==='Escape')closeModal()});

// copy commands
$$('[data-copy]').forEach(b=>b.addEventListener('click',async()=>{try{await navigator.clipboard.writeText(b.dataset.copy);b.textContent='copied';setTimeout(()=>b.textContent='copy',1200)}catch{b.textContent='select'}}));
