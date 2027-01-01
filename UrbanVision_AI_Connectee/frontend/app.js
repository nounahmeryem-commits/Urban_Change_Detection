'use strict';
const $=id=>document.getElementById(id);
const els=sel=>[...document.querySelectorAll(sel)];
const fmt=n=>Number(n).toLocaleString('fr-FR',{maximumFractionDigits:0});
const dec=(n,d=2)=>Number(n).toLocaleString('fr-FR',{maximumFractionDigits:d,minimumFractionDigits:d});
const pct=(n,d=1)=>Number.isFinite(n)?dec(n*100,d)+' %':'—';
const sceneNames={test_100:'Test 100 · Lotissement',test_10:'Test 10 · Quartier',test_1:'Test 1 · Zone résidentielle',cnn_patch:'Patch CNN · Bâtiments',custom:'Images importées'};
const shortNames=['Baseline combinée','Gradient Boosting','Siamese CNN','Siamese U-Net V2'];
const lossNames={bce:'BCE',weighted_bce:'Weighted BCE',dice:'Dice',bce_dice:'BCE + Dice'};
const asset=(s,k)=>'assets/'+s+'-'+k+'.png';
let data, state={scene:'test_100',method:'archive',view:'compare',w:256,h:256,a:null,b:null,gt:null,mask:null,metrics:null,label:'',uploaded:[null,null,null],request:0,ready:false,downsampled:false,dirty:false};
const pages={explorer:'Explorer la Terre',analyse:'Laboratoire d’analyse',modeles:'Comparaison des modèles',loss:'Fonctions de perte',nlcd:'Analyse territoriale',projet:'Méthodologie'};
function navigate(){
 const p=location.hash.slice(1)||'explorer'; const key=pages[p]?p:'explorer';
 for(const k of Object.keys(pages)) $('page-'+k).hidden=k!==key;
 els('.nav-link').forEach(a=>a.classList.toggle('active',a.dataset.page===key));
 $('crumb').textContent=pages[key];document.querySelector('.sidebar').classList.remove('open');window.scrollTo(0,0);
}
window.addEventListener('hashchange',navigate);navigate();
$('mobileToggle').addEventListener('click',()=>document.querySelector('.sidebar').classList.toggle('open'));
document.addEventListener('click',e=>{if(document.querySelector('.sidebar').classList.contains('open')&&!e.target.closest('.sidebar')&&!e.target.closest('#mobileToggle'))document.querySelector('.sidebar').classList.remove('open')});
function imageLoad(src){return new Promise((resolve,reject)=>{const im=new Image();im.onload=()=>resolve(im);im.onerror=()=>reject(new Error('Impossible de charger une image.'));im.src=src})}
function pixels(im,w,h){const c=document.createElement('canvas');c.width=w;c.height=h;const cx=c.getContext('2d',{willReadFrequently:true});cx.drawImage(im,0,0,w,h);return cx.getImageData(0,0,w,h).data}
function binary(im,w,h){const raw=pixels(im,w,h),m=new Uint8Array(w*h);for(let i=0;i<m.length;i++)m[i]=raw[4*i]>127?1:0;return m}
function setStatus(msg,error=false){$('runStatus').textContent=msg;$('runStatus').style.color=error?'#f6b28e':''}
function clearResult(){state.mask=null;state.metrics=null;state.label='';state.ready=false;state.dirty=false;renderMetrics();$('downloadMask').disabled=true;$('exportReport').disabled=true}
function configure(){
 const custom=state.scene==='custom';$('uploadPanel').hidden=!custom;
 $('method').querySelector('[value="archive"]').disabled=custom;
 if(custom&&$('method').value==='archive')$('method').value='combined';
 if(!custom&&state.method==='archive')$('method').value='archive';
 state.method=$('method').value;
 const archive=state.method==='archive';
 $('params').hidden=archive; $('kernelWrap').hidden=state.method!=='combined';
 let detail='';
 if(archive)detail=state.scene==='cnn_patch'?'Siamese CNN : sortie archivée du notebook d’évaluation.':'Gradient Boosting : sortie archivée du notebook Baseline.';
 else if(state.method==='combined')detail='Normalisation de luminosité Lab, différence RGB, ouverture et fermeture morphologiques (version navigateur).';
 else detail='Moyenne des différences absolues RGB, puis seuillage binaire.';
 $('methodNote').textContent=detail;
 if(!custom){$('thumb1').src=asset(state.scene,'t1');$('thumb2').src=asset(state.scene,'t2');$('sceneNote').textContent='Extrait de figure du notebook LEVIR-CD, redimensionné à 256 × 256.'}
 else{$('sceneNote').textContent='Import local · aucune image envoyée au serveur.';$('thumb1').src=state.uploaded[0]||'assets/test_100-t1.png';$('thumb2').src=state.uploaded[1]||'assets/test_100-t2.png'}
 $('viewerSubtitle').textContent=custom?'Paire d’images importées · calcul local':'LEVIR-CD · '+sceneNames[state.scene]+' · extrait de notebook';
}
function resetDefaults(){
 const method=$('method').value; if(method==='raw')$('threshold').value=50;else if(method==='optimized')$('threshold').value=105;else if(method==='combined')$('threshold').value=55;
 $('thresholdVal').textContent=$('threshold').value;
}
$('scene').addEventListener('change',async()=>{
 state.scene=$('scene').value;state.method=state.scene==='custom'?'combined':'archive';$('method').value=state.method;resetDefaults();configure();await loadScene();
});
$('method').addEventListener('change',()=>{state.method=$('method').value;resetDefaults();configure();state.dirty=true;setStatus('Configuration modifiée. Lancez l’analyse pour actualiser.');});
$('threshold').addEventListener('input',()=>{$('thresholdVal').textContent=$('threshold').value;state.dirty=true;setStatus('Seuil modifié. Lancez l’analyse pour actualiser.')})
$('kernel').addEventListener('change',()=>{state.dirty=true;setStatus('Noyau modifié. Lancez l’analyse pour actualiser.')});
['upload1','upload2','uploadGT'].forEach((id,i)=>$(id).addEventListener('change',async e=>{
 const file=e.target.files[0];if(state.uploaded[i])URL.revokeObjectURL(state.uploaded[i]);state.uploaded[i]=file?URL.createObjectURL(file):null;
 configure();await loadScene();
}));
async function loadScene(){
 const rid=++state.request;
 clearResult();state.a=state.b=state.gt=null;$('run').disabled=true;
 const custom=state.scene==='custom';const src=custom?state.uploaded:[asset(state.scene,'t1'),asset(state.scene,'t2'),asset(state.scene,'gt')];
 if(!src[0]||!src[1]){if(src[0])$('beforeImg').src=src[0];if(src[1])$('afterImg').src=src[1];$('imageStage').classList.add('awaiting');$('imageStage').style.opacity='.4';setStatus('Importez les images T1 et T2 pour commencer.');setView('compare');return}
 try{
  const [a,b,g]=await Promise.all([imageLoad(src[0]),imageLoad(src[1]),src[2]?imageLoad(src[2]):Promise.resolve(null)]);
  if(rid!==state.request)return;
  if(a.naturalWidth!==b.naturalWidth||a.naturalHeight!==b.naturalHeight)throw new Error('T1 et T2 doivent avoir exactement les mêmes dimensions.');
  if(g&&(g.naturalWidth!==a.naturalWidth||g.naturalHeight!==a.naturalHeight))throw new Error('Le masque doit avoir les mêmes dimensions que T1 et T2.');
  const scale=Math.min(1,1024/Math.max(a.naturalWidth,a.naturalHeight));
  state.w=Math.max(1,Math.round(a.naturalWidth*scale));state.h=Math.max(1,Math.round(a.naturalHeight*scale));state.downsampled=scale<1;
  state.a=pixels(a,state.w,state.h);state.b=pixels(b,state.w,state.h);state.gt=g?binary(g,state.w,state.h):null;
  $('beforeImg').src=src[0];$('afterImg').src=src[1];$('imageStage').classList.remove('awaiting');$('imageStage').style.opacity='1';$('dimensionLabel').textContent=state.w+' × '+state.h+' px'+(state.downsampled?' · réduit':'');
  $('run').disabled=false;setView('compare');await runAnalysis();
 }catch(e){if(rid===state.request){setStatus(e.message,true);$('run').disabled=true;clearResult();$('imageStage').style.opacity='.4'}}
}
function rgbToLab(r,g,b){
 function linear(x){x/=255;return x<=.04045?x/12.92:Math.pow((x+.055)/1.055,2.4)}
 r=linear(r);g=linear(g);b=linear(b);
 let x=(.4124564*r+.3575761*g+.1804375*b)/.95047,y=.2126729*r+.7151522*g+.072175*b,z=(.0193339*r+.119192*g+.9503041*b)/1.08883;
 const f=t=>t>.00885645168?Math.cbrt(t):7.787037*t+16/116;x=f(x);y=f(y);z=f(z);
 return [116*y-16,500*(x-y),200*(y-z)];
}
function labToRGB(l,a,b){
 let y=(l+16)/116,x=a/500+y,z=y-b/200;
 const f=t=>t*t*t>.00885645168?t*t*t:(t-16/116)/7.787037;
 x=.95047*f(x);y=f(y);z=1.08883*f(z);
 const enc=t=>Math.max(0,Math.min(255,Math.round(255*(t<=.0031308?12.92*t:1.055*Math.pow(t,1/2.4)-.055))));
 return [enc(3.2404542*x-1.5371385*y-.4985314*z),enc(-.969266*x+1.8760108*y+.041556*z),enc(.0556434*x-.2040259*y+1.0572252*z)];
}
function normalizedDifference(a,b,n){
 const l1=new Float32Array(n),l2=new Float32Array(n),aa=new Float32Array(n),bb=new Float32Array(n);
 let s1=0,s2=0,q1=0,q2=0;
 for(let i=0;i<n;i++){
  const j=i*4,la=rgbToLab(a[j],a[j+1],a[j+2])[0],lb=rgbToLab(b[j],b[j+1],b[j+2]);
  l1[i]=la;l2[i]=lb[0];aa[i]=lb[1];bb[i]=lb[2];s1+=la;s2+=lb[0];q1+=la*la;q2+=lb[0]*lb[0];
 }
 let m1=s1/n,m2=s2/n,t1=Math.sqrt(Math.max(0,q1/n-m1*m1)),t2=Math.sqrt(Math.max(0,q2/n-m2*m2));
 const diff=new Float32Array(n);
 for(let i=0;i<n;i++){
  const j=i*4,l=Math.max(0,Math.min(100,(l2[i]-m2)/(t2+1e-6)*t1+m1)),rgb=labToRGB(l,aa[i],bb[i]);
  diff[i]=(Math.abs(a[j]-rgb[0])+Math.abs(a[j+1]-rgb[1])+Math.abs(a[j+2]-rgb[2]))/3;
 }return diff;
}
function morphology(src,w,h,k,dilate){
 if(k<=1)return src;const r=k>>1,mid=new Uint8Array(w*h),out=new Uint8Array(w*h);
 const target=dilate?1:0,other=1-target;
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){let v=other;for(let dx=-r;dx<=r;dx++){let xx=x+dx;if(xx>=0&&xx<w&&src[y*w+xx]===target){v=target;break}}mid[y*w+x]=v}
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){let v=other;for(let dy=-r;dy<=r;dy++){let yy=y+dy;if(yy>=0&&yy<h&&mid[yy*w+x]===target){v=target;break}}out[y*w+x]=v}
 return out;
}
function infer(mask){
 let n=mask.length,changed=0,tp=0,tn=0,fp=0,fn=0;
 for(let i=0;i<n;i++){let m=mask[i];changed+=m;if(state.gt){let g=state.gt[i];if(g&&m)tp++;else if(g&&!m)fn++;else if(!g&&m)fp++;else tn++}}
 const ratio=(a,b)=>b?a/b:0;
 return {n,changed,ratio:changed/n,precision:state.gt?ratio(tp,tp+fp):null,recall:state.gt?ratio(tp,tp+fn):null,f1:state.gt?ratio(2*tp,2*tp+fp+fn):null,iou:state.gt?ratio(tp,tp+fp+fn):null,tp,tn,fp,fn,gtAvailable:!!state.gt};
}
async function runAnalysis(){
 if(!state.a||!state.b){setStatus('Importez une paire d’images valide.',true);return}
 const req=++state.request;const method=state.method,scene=state.scene,w=state.w,h=state.h;
 $('run').disabled=true;setStatus('Analyse en cours…');await new Promise(r=>setTimeout(r,25));
 try{
  let mask;let n=w*h;
  if(method==='archive'){
   if(scene==='custom')throw new Error('L’archive concerne uniquement les scènes de démonstration.');
   mask=binary(await imageLoad(asset(scene,'pred')),w,h);state.label=scene==='cnn_patch'?'Siamese CNN · masque archivé':'Gradient Boosting · masque archivé';
  }else{
   const t=Number($('threshold').value),k=method==='combined'?Number($('kernel').value):1,a=state.a,b=state.b;
   const diff=method==='combined'?normalizedDifference(a,b,n):null;mask=new Uint8Array(n);
   for(let i=0;i<n;i++){const j=i*4,d=diff?diff[i]:(Math.abs(a[j]-b[j])+Math.abs(a[j+1]-b[j+1])+Math.abs(a[j+2]-b[j+2]))/3;mask[i]=d>t?1:0}
   if(k>1){mask=morphology(morphology(mask,w,h,k,false),w,h,k,true);mask=morphology(morphology(mask,w,h,k,true),w,h,k,false)}
   state.label=(method==='combined'?'Baseline combinée · navigateur':'Pixel Difference · navigateur')+' · seuil '+t+' · noyau '+k;
  }
  if(req!==state.request)return;
  state.mask=mask;state.metrics=infer(mask);state.ready=true;state.dirty=false;state.result={method,scene,threshold:method==='archive'?null:Number($('threshold').value),kernel:method==='combined'?Number($('kernel').value):method==='archive'?null:1,label:state.label};
  $('downloadMask').disabled=false;$('exportReport').disabled=false;renderMetrics();setView(state.view);setStatus(method==='archive'?'Masque d’archive chargé.':'Analyse locale terminée.');
 }catch(e){if(req===state.request)setStatus(e.message,true)}
 finally{if(req===state.request)$('run').disabled=false}
}
$('run').addEventListener('click',runAnalysis);
function renderMetrics(){
 const m=state.metrics;
 $('changePct').textContent=m?pct(m.ratio,1):'—';$('changeCount').textContent=m?fmt(m.changed)+' pixels':'—';
 $('f1').textContent=m?pct(m.f1,1):'—';$('iou').textContent=m?pct(m.iou,1):'—';$('prec').textContent=m?pct(m.precision,1):'—';$('recall').textContent=m?'Recall '+pct(m.recall,1):'Recall —';
 $('metricNote').textContent=m?(state.scene==='custom'?(m.gtAvailable?'Scores calculés sur le masque fourni.':'Ajoutez un masque de référence pour F1, IoU, précision et rappel.')+(state.downsampled?' Images réduites à '+state.w+' × '+state.h+' pour le traitement.':''):'Scores recalculés sur l’extrait affiché (pas les scores du test original). '+state.label+'.'):'Aucune analyse disponible.';
}
function draw(){
 const view=state.view,can=$('displayCanvas');if(!state.a)return;
 const w=state.w,h=state.h;can.width=w;can.height=h;const ctx=can.getContext('2d'),im=ctx.createImageData(w,h),out=im.data;
 const m=state.mask,g=state.gt,alpha=Number($('opacity').value)/100;
 for(let i=0;i<w*h;i++){
  const j=i*4;let rgb=[0,0,0];
  if(view==='overlay'){rgb=[state.b[j],state.b[j+1],state.b[j+2]];if(m&&m[i])rgb=rgb.map((v,c)=>v*(1-alpha)+[244,168,92][c]*alpha)}
  else if(view==='mask'||view==='gt'){const v=(view==='mask'?m&&m[i]:g&&g[i])?255:0;rgb=[v,v,v]}
  else if(view==='errors'&&m&&g){rgb=g[i]&&m[i]?[69,205,139]:!g[i]&&m[i]?[248,115,91]:g[i]&&!m[i]?[82,156,242]:[0,0,0]}
  out[j]=rgb[0];out[j+1]=rgb[1];out[j+2]=rgb[2];out[j+3]=255
 }ctx.putImageData(im,0,0)
}
function setView(view){
 if(view==='gt'&&!state.gt)view='compare';
 if(['overlay','mask','errors'].includes(view)&&!state.mask)view='compare';
 if(view==='errors'&&!state.gt)view='compare';
 state.view=view;els('#viewTabs button').forEach(b=>{b.classList.toggle('selected',b.dataset.view===view);b.setAttribute('aria-pressed',b.dataset.view===view);b.disabled=(['gt','errors'].includes(b.dataset.view)&&!state.gt)||(['overlay','mask','errors'].includes(b.dataset.view)&&!state.mask)});
 const compare=view==='compare';$('beforeImg').hidden=!compare;$('afterImg').hidden=!compare;$('displayCanvas').hidden=compare;$('splitLine').hidden=!compare;$('leftScan').hidden=!compare;$('rightScan').hidden=!compare;$('sliderRow').hidden=!compare;$('overlayRow').hidden=view!=='overlay';
 $('imageLegend').textContent={compare:'Glissez pour comparer les deux dates',overlay:'Orange : changement détecté sur l’image T2',mask:'Blanc : pixels prédits comme changés',gt:'Blanc : changement annoté',errors:'Vert : VP · Rouge : FP · Bleu : FN'}[view];
 if(!compare)draw();
}
els('#viewTabs button').forEach(b=>b.addEventListener('click',()=>setView(b.dataset.view)));
function updateSlider(){const n=$('split').value;$('afterImg').style.clipPath='inset(0 0 0 '+n+'%)';$('splitLine').style.left=n+'%'}
$('split').addEventListener('input',updateSlider);updateSlider();
let dragging=false;
const stage=$('imageStage');function drag(e){if(!dragging||state.view!=='compare')return;const r=stage.getBoundingClientRect();$('split').value=Math.max(0,Math.min(100,(e.clientX-r.left)/r.width*100));updateSlider()}
stage.addEventListener('pointerdown',e=>{if(state.view==='compare'){dragging=true;stage.setPointerCapture(e.pointerId);drag(e)}});stage.addEventListener('pointermove',drag);stage.addEventListener('pointerup',()=>dragging=false);stage.addEventListener('pointercancel',()=>dragging=false);
$('opacity').addEventListener('input',()=>{$('opacityVal').textContent=$('opacity').value+'%';draw()});
function saveBlob(blob,name){const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),3000)}
$('downloadMask').addEventListener('click',()=>{
 if(!state.mask)return;
 const c=document.createElement('canvas');c.width=state.w;c.height=state.h;const cx=c.getContext('2d'),d=cx.createImageData(c.width,c.height);
 for(let i=0;i<state.mask.length;i++){let j=i*4;d.data[j]=d.data[j+1]=d.data[j+2]=state.mask[i]*255;d.data[j+3]=255}
 cx.putImageData(d,0,0);c.toBlob(blob=>saveBlob(blob,'urbanvision-'+state.scene+'-masque.png'),'image/png')
});
$('exportReport').addEventListener('click',()=>{
 if(!state.metrics)return;
 const m=state.metrics;const content={scene:sceneNames[state.result.scene],...state.result,dimensions:[state.w,state.h],source:state.scene==='custom'?'Images importées':'Extrait de figure LEVIR-CD',metrics:m,warning:'Métriques locales, non comparables aux scores agrégés du test.'};
 saveBlob(new Blob([JSON.stringify(content,null,2)],{type:'application/json'}),'urbanvision-analyse.json')
});
function bar(name,value,max,label,highlight=false){return '<div class="bar-row"><span class="bar-name">'+name+'</span><div class="track"><div class="bar '+(highlight?'highlight':'')+'" style="width:'+Math.max(0,Math.min(100,value/max*100))+'%"></div></div><strong>'+label+'</strong></div>'}
function stat(label,value,sub){return '<div class="card stat-card"><small>'+label+'</small><b>'+value+'</b><small>'+sub+'</small></div>'}
function table(headers,rows){return '<table><thead><tr>'+headers.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody></table>'}
function renderBenchmarks(){
 const models=data.models;
 $('summaryCards').innerHTML=models.map((m,i)=>'<a href="#modeles" class="card summary-card '+(i===3?'selected-model':'')+'"><small>'+shortNames[i]+'</small><b>'+pct(m['F1-score'],2)+'</b><small>F1-score · test</small><div class="track"><div class="bar '+(i===3?'highlight':'')+'" style="width:'+(100*m['F1-score'])+'%"></div></div></a>').join('');
 $('modelKPIs').innerHTML=stat('F1 U-Net V2 · Dice',pct(models[3]['F1-score'],2),'Configuration retenue sur validation')+stat('IoU U-Net V2 · Dice',pct(models[3].IoU,2),'Intersection / union')+stat('Gain F1 vs baseline','+'+dec((models[3]['F1-score']-models[0]['F1-score'])*100,2)+' pts','Comparaison des configurations')+stat('Scènes de test','128','Images originales 1024 × 1024');
 $('modelsTable').innerHTML=table(['Modèle','Accuracy','Précision','Recall','F1','IoU'],models.map((m,i)=>'<tr class="'+(i===3?'best':'')+'"><td>'+shortNames[i]+'</td>'+['Accuracy','Precision','Recall','F1-score','IoU'].map(k=>'<td class="num">'+pct(m[k],2)+'</td>').join('')+'</tr>'));
 $('confModel').innerHTML=models.map((m,i)=>'<option value="'+i+'" '+(i===3?'selected':'')+'>'+shortNames[i]+'</option>').join('');
 $('areaBars').innerHTML=bar('Surface annotée',data.area[0].Actual_area_m2,4500000,dec(data.area[0].Actual_area_m2/1000000,3)+' km²',true)+data.area.map((m,i)=>bar(shortNames[i],m.Predicted_area_m2,4500000,dec(m.Predicted_area_m2/1000000,3)+' km²')).join('');
 $('benchmarkScene').innerHTML=[...new Set([...data.scenes,...data.perimage].map(d=>d.Image))].sort((a,b)=>Number(a.match(/\d+/)[0])-Number(b.match(/\d+/)[0])).map(n=>'<option '+(n==='test_109.png'?'selected':'')+'>'+n+'</option>').join('');
 $('homeF1').textContent=pct(models[3]['F1-score'],2);
 updateBars();updateConf();updateSceneBars();
}
function updateBars(){const k=$('modelMetric').value;$('modelBars').innerHTML=data.models.map((m,i)=>bar(shortNames[i],m[k],1,pct(m[k],2),i===3)).join('')}
function updateConf(){const m=data.confusion[Number($('confModel').value)];$('confusion').innerHTML=[['Vrais positifs (VP)',m.TP],['Faux négatifs (FN)',m.FN],['Faux positifs (FP)',m.FP],['Vrais négatifs (VN)',m.TN]].map(([k,v])=>'<div><small>'+k+'</small><b>'+fmt(v)+'</b></div>').join('')}
function updateSceneBars(){
 const key=$('sceneMetric').value,name=$('benchmarkScene').value,archive=new Map();
 for(const r of data.perimage.filter(s=>s.Image===name)){const sum=2*r.TP+r.FP+r.FN,union=r.TP+r.FP+r.FN;archive.set(r.Model,{...r,'F1-score':sum?2*r.TP/sum:0,IoU:union?r.TP/union:0})}
 for(const r of data.scenes.filter(s=>s.Image===name))archive.set(r.Model,r);
 const rows=data.models.map(m=>archive.get(m.Model)).filter(Boolean),max=key==='Predicted_area_m2'?Math.max(...rows.map(s=>s[key]),1):1;
 $('sceneBars').innerHTML=rows.map(m=>bar(shortNames[data.models.findIndex(x=>x.Model===m.Model)],m[key],max,key==='Predicted_area_m2'?fmt(m[key])+' m²':pct(m[key],2),m.Model.includes('U-Net'))).join('');
 $('sceneCoverage').textContent=rows.length===4?'Les quatre méthodes sont disponibles pour cette scène.':'Les effectifs du CNN par scène ne sont pas disponibles dans cette archive ; les trois autres méthodes sont affichées.';
}
$('modelMetric').addEventListener('change',updateBars);$('confModel').addEventListener('change',updateConf);$('benchmarkScene').addEventListener('change',updateSceneBars);$('sceneMetric').addEventListener('change',updateSceneBars);
function renderLoss(split='val'){const rows=split==='val'?data.loss_val:data.loss_test;const order=['bce','weighted_bce','dice','bce_dice'].map(k=>rows.find(r=>r.loss===k));$('lossBars').innerHTML=order.map(r=>bar(lossNames[r.loss],r.f1,1,pct(r.f1,2),r.loss==='dice')).join('');$('lossTable').innerHTML=table(['Loss','Seuil','Accuracy','Précision','Recall','F1-score','IoU'],order.map(r=>'<tr class="'+(r.loss==='dice'?'best':'')+'"><td>'+lossNames[r.loss]+(r.loss==='dice'?' · retenue':'')+'</td><td>'+dec(r.threshold,2)+'</td>'+['accuracy','precision','recall','f1','iou'].map(k=>'<td class="num">'+pct(r[k],2)+'</td>').join('')+'</tr>'))}
els('#lossSplit button').forEach(b=>b.addEventListener('click',()=>{els('#lossSplit button').forEach(x=>x.classList.toggle('selected',x===b));renderLoss(b.dataset.split)}));
function renderNLCD(){const n=data.nlcd;$('orbitChange').textContent=dec(n.change_rate_pct,2)+' %';$('orbitGain').textContent='+'+dec(n.developed_net_ha,1)+' ha';$('nlcdKPIs').innerHTML=stat('Taux de changement',dec(n.change_rate_pct)+' %','Pixels de classes différentes')+stat('Surface modifiée',dec(n.changed_ha,1)+' ha','Toutes classes confondues')+stat('Gain urbain',dec(n.developed_gain_ha,1)+' ha','Nouvelles surfaces développées')+stat('Gain net urbain','+'+dec(n.developed_net_ha,1)+' ha','Gain moins perte');
 $('nlcdArea').innerHTML=bar('2011',n.developed_t1_ha,14000,fmt(n.developed_t1_ha)+' ha')+bar('2021',n.developed_t2_ha,14000,fmt(n.developed_t2_ha)+' ha',true);$('nlcdNet').textContent='+'+dec(n.developed_net_ha)+' ha';
 $('nlcdTypes').innerHTML=[['Gain développé',n.developed_gain_pixels,true],['Perte développée',n.developed_loss_pixels,false],['Changement interne',n.developed_internal_change_pixels,false],['Autres changements',n.other_change_pixels,false]].map(([k,v,h])=>bar(k,v,n.changed_pixels,pct(v/n.changed_pixels,1),h)).join('');
}
function renderProject(){const d=data.dataset;$('datasetKPIs').innerHTML=stat('Train',fmt(d[0]['Nombre de patches']),'445 images originales')+stat('Validation',fmt(d[1]['Nombre de patches']),'64 images originales')+stat('Test',fmt(d[2]['Nombre de patches']),'128 images originales')+stat('Taille des patches','256²','Paires T1/T2 et masques');
 const stages=[['01','Prétraitement','Découpage 256 × 256, normalisation et augmentation des paires LEVIR-CD.'],['02','Baseline classique','Différence RGB, correction de lumière, seuil et morphologie.'],['03','Machine Learning','Gradient Boosting à partir de caractéristiques multi-échelles.'],['04','Siamese CNN','Encodeur partagé et fusion des différences de caractéristiques.'],['05','Siamese U-Net V2','Encodeur-décodeur avec skip connections et expériences de pertes.'],['06','Évaluation et NLCD','F1, IoU, précision, rappel, surfaces nominales et analyse indépendante du territoire.']];$('pipeline').innerHTML=stages.map(([i,t,p])=>'<article class="card"><div class="step">ÉTAPE '+i+'</div><h2>'+t+'</h2><p>'+p+'</p></article>').join('');
}
async function init(){configure();try{data=await fetch('assets/data.json').then(r=>{if(!r.ok)throw new Error('Données non disponibles');return r.json()});renderBenchmarks();renderLoss();renderNLCD();renderProject()}catch(e){console.error(e);setStatus('Les résultats archivés n’ont pas pu être chargés.',true)}await loadScene()}
init();
