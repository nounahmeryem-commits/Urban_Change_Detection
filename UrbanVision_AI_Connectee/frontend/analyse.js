"use strict";
const $=id=>document.getElementById(id);
const fmt=(n,d=0)=>n.toLocaleString("fr-FR",{minimumFractionDigits:d,maximumFractionDigits:d});
let models=[],demos=[],busy=false,connected=false,objectURLs=[];
const state=(msg,err=false)=>{$("state").textContent=msg;$("state").classList.toggle("error",err)};
function clearResult(){$("results").hidden=true;$("resultEmpty").hidden=false;}
function selectedModel(){return models.find(m=>m.id===$("model").value)}
function canRun(){const upload=$("source").value==="upload";return connected&&!busy&&selectedModel()?.available&&(upload?$("fileBefore").files.length&&$("fileAfter").files.length:!!$("demo").value)}
function updateRun(){$("run").disabled=!canRun()}
function previewSource(){
  objectURLs.forEach(URL.revokeObjectURL);objectURLs=[];
  const upload=$("source").value==="upload";$("demoPanel").hidden=upload;$("uploadPanel").hidden=!upload;
  let a,b;
  if(upload){
    for(const [id,target] of [["fileBefore","previewBefore"],["fileAfter","previewAfter"]]){
      const f=$(id).files[0];if(f){const u=URL.createObjectURL(f);objectURLs.push(u);$(target).src=u}else $(target).removeAttribute("src")
    }
    $("pairNote").textContent="Images importées · vérifier leur alignement et leurs dimensions.";
  }else{
    const d=demos.find(d=>d.id===$("demo").value);
    if(d){$("previewBefore").src=d.before;$("previewAfter").src=d.after;
      $("pairNote").textContent=d.name;$("demoNote").textContent=d.has_ground_truth?"Un masque de référence est disponible pour calculer les métriques sur cette paire.":"Pas de vérité terrain complète : aucun F1, rappel ou IoU ne sera calculé."}
  }
  clearResult();updateRun()
}
function thresholdUI(){
  const m=selectedModel();if(!m)return;
  $("threshold").min=m.min_threshold;$("threshold").max=m.max_threshold;$("threshold").step=m.step;$("threshold").value=m.default_threshold;
  $("modelInfo").textContent=m.available?"Seuil du dépôt : "+fmt(m.default_threshold,m.max_threshold===1?2:0)+" · "+m.unit:m.reason;
  $("threshold").disabled=!m.available;$("resetThreshold").disabled=!m.available;
  updateThreshold();clearResult();updateRun()
}
function updateThreshold(){const m=selectedModel();if(!m)return;$("thresholdValue").textContent=fmt(Number($("threshold").value),m.max_threshold===1?2:0)}
async function init(){
  try{
    const [mr,dr]=await Promise.all([fetch("/api/models"),fetch("/api/demos")]);
    if(!mr.ok||!dr.ok)throw Error("API non disponible");
    models=(await mr.json()).models;demos=(await dr.json()).demos;
    models.forEach(m=>{const opt=new Option(m.name+(m.available?"":" — non disponible"),m.id);opt.disabled=!m.available;$("model").add(opt)});
    if(models.find(m=>m.id==="unet"&&m.available))$("model").value="unet";
    else if(models.find(m=>m.id==="cnn"&&m.available))$("model").value="cnn";
    demos.forEach(d=>$("demo").add(new Option(d.name,d.id)));
    const ls=$("availabilityList");models.forEach(m=>{const row=document.createElement("div");row.className="model-status"+(m.available?" ready":"");const i=document.createElement("i"),t=document.createElement("span");t.textContent=m.name+" · "+(m.available?"Prêt":m.reason);row.append(i,t);ls.append(row)});
    connected=true;$("connection").textContent="Backend connecté";
    thresholdUI();previewSource();state("Choisissez les images puis lancez le calcul.");
  }catch(e){$("connection").textContent="Backend non connecté";state("Démarrez le serveur Python (voir README) et ouvrez http://127.0.0.1:8000. Le site statique seul ne peut pas exécuter les modèles.",true);}
}
$("source").addEventListener("change",previewSource);$("demo").addEventListener("change",previewSource);
["fileBefore","fileAfter","groundTruth"].forEach(id=>$(id).addEventListener("change",previewSource));
$("model").addEventListener("change",thresholdUI);$("threshold").addEventListener("input",()=>{updateThreshold();clearResult()});
$("resetThreshold").addEventListener("click",()=>{const m=selectedModel();if(m){$("threshold").value=m.default_threshold;updateThreshold();clearResult()}});
$("pixelSize").addEventListener("input",clearResult);
function render(r){
  $("resultEmpty").hidden=true;$("results").hidden=false;
  $("resultMethod").textContent=r.model+" · seuil "+fmt(r.threshold,r.threshold<=1?2:0)+" · "+r.width+" × "+r.height+" px";
  $("changedPixels").textContent=fmt(r.changed_pixels);$("changedPct").textContent=fmt(r.changed_pct,2)+" %";$("regions").textContent=fmt(r.regions);
  $("surface").textContent=r.surface_m2===null?"N/D":fmt(r.surface_m2,1)+" m²";
  $("maskImage").src=$("downloadMask").href=r.mask;$("overlayImage").src=$("downloadOverlay").href=r.overlay;
  $("timing").textContent="Calcul : "+fmt(r.elapsed_ms/1000,2)+" s (chargement du modèle inclus si nécessaire) · "+r.method;
  $("resultWarning").textContent="Une zone connexe de pixels n’est pas nécessairement un bâtiment. Les pixels détectés peuvent être des erreurs. "+(r.surface_m2===null?"Surface en m² non calculée : résolution spatiale non renseignée.":"Surface calculée à partir de la résolution déclarée par l’utilisateur.");
  const m=r.metrics;$("metricsCard").hidden=!m;
  if(m){
    const percent=x=>x===null?"N/D":fmt(x*100,2)+" %";
    $("metricPrecision").textContent=percent(m.precision);$("metricRecall").textContent=percent(m.recall);$("metricF1").textContent=percent(m.f1);$("metricIoU").textContent=percent(m.iou);
    ["tp","fn","fp","tn"].forEach(k=>$(k).textContent=fmt(m[k]));
    $("errorImage").src=r.error_map;
  }
}
$("predictionForm").addEventListener("submit",async e=>{
  e.preventDefault();if(!canRun())return;
  busy=true;updateRun();clearResult();state("Inférence en cours… Veuillez patienter.");$("run").textContent="Calcul en cours…";
  const fields=[...$("predictionForm").querySelectorAll("input,select,button")];
  const disabled=fields.map(el=>el.disabled);
  const data=new FormData();data.append("model",$("model").value);data.append("threshold",$("threshold").value);
  if($("pixelSize").value)data.append("pixel_size_m",$("pixelSize").value);
  if($("source").value==="demo")data.append("demo",$("demo").value);
  else{data.append("before",$("fileBefore").files[0]);data.append("after",$("fileAfter").files[0]);if($("groundTruth").files[0])data.append("ground_truth",$("groundTruth").files[0])}
  fields.forEach(el=>el.disabled=true);
  try{const response=await fetch("/api/predict",{method:"POST",body:data});const j=await response.json();if(!response.ok)throw Error(typeof j.detail==="string"?j.detail:"Requête invalide.");render(j);state("Analyse terminée.");$("results").scrollIntoView({behavior:"smooth",block:"nearest"})}
  catch(err){state(err.message||"Calcul impossible. Vérifiez le serveur.",true)}
  finally{busy=false;fields.forEach((el,i)=>el.disabled=disabled[i]);$("run").textContent="Calculer les changements";updateRun()}
});
init();
