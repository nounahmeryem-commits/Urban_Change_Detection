'use strict';
(() => {
  const $=id=>document.getElementById(id), canvas=$('earthCanvas'), stage=$('globeStage'), pin=$('austinPin'), ctx=canvas.getContext('2d');
  const AUSTIN={lat:30.495,lon:-97.69},R=Math.PI/180,PI=Math.PI,clamp=(x,a,b)=>Math.max(a,Math.min(b,x)),wrap=x=>((x+180)%360+360)%360-180;
  let view={lat:21,lon:-59,zoom:1},target={...view},anim=0,drag=null,loaded=false,selected=null,texture=null,tw=0,th=0,frameData=null,lastDraw=0;
  const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
  function coordLabel(lat,lon){const f=x=>Math.abs(x).toFixed(2).replace('.',',');return f(lat)+'° '+(lat>=0?'N':'S')+' · '+f(lon)+'° '+(lon>=0?'E':'O')}
  function setCoord(){$('globeCoords').textContent=coordLabel(view.lat,view.lon);$('globeScale').textContent=view.zoom<1.35?'Vue globale':'Zoom régional ×'+view.zoom.toFixed(1).replace('.',',')}
  function project(lat,lon,w,h){
    const a=lat*R,b=lon*R,c=view.lat*R,d=view.lon*R,dl=b-d;
    const x=Math.cos(a)*Math.sin(dl), y=Math.sin(a)*Math.cos(c)-Math.cos(a)*Math.sin(c)*Math.cos(dl), z=Math.sin(a)*Math.sin(c)+Math.cos(a)*Math.cos(c)*Math.cos(dl);
    const rad=Math.min(w,h)*.415*view.zoom;return {x:w*.5+x*rad,y:h*.5-y*rad,z};
  }
  function updatePin(){
    const w=canvas.clientWidth,h=canvas.clientHeight;if(!w||!h)return;
    const loc=selected||AUSTIN,p=project(loc.lat,loc.lon,w,h),visible=p.z>0&&p.x>20&&p.x<w-65&&p.y>45&&p.y<h-60;
    pin.hidden=!visible||!loaded;pin.style.left=p.x+'px';pin.style.top=p.y+'px';
    pin.querySelector('strong').textContent=selected&&!selected.known?'Position':'Austin';
    pin.setAttribute('aria-label',selected&&!selected.known?'Position sélectionnée':'Explorer le nord d’Austin');
  }
  function draw(moving=false){
    if(!ctx||!loaded)return;
    const cssW=canvas.clientWidth,cssH=canvas.clientHeight;if(!cssW||!cssH)return;
    // The orthographic sphere is calculated from the map texture on the CPU; no WebGL required.
    const sizeLimit=moving?410:760,scale=Math.min(1,sizeLimit/Math.max(cssW,cssH));
    const w=Math.max(1,Math.round(cssW*scale)),h=Math.max(1,Math.round(cssH*scale));
    if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;frameData=null}
    if(!frameData)frameData=ctx.createImageData(w,h);
    const out=frameData.data,rad=Math.min(w,h)*.415*view.zoom,lat=view.lat*R,lon=view.lon*R,cl=Math.cos(lat),sl=Math.sin(lat),cb=Math.cos(lon),sb=Math.sin(lon);
    const ex=-sb,ez=cb,nx=-sl*cb,ny=cl,nz=-sl*sb,fx=cl*cb,fy=sl,fz=cl*sb,grid=PI/12;
    for(let y=0;y<h;y++){
      const py=(h*.5-y-.5)/rad,py2=py*py;
      for(let x=0;x<w;x++){
        const px=(x+.5-w*.5)/rad,q=px*px+py2,i=(y*w+x)*4;
        if(q>1){const glow=Math.exp(-(Math.sqrt(q)-1)*23)*70;out[i]=72;out[i+1]=166;out[i+2]=157;out[i+3]=glow<1?0:glow;continue}
        const z=Math.sqrt(Math.max(0,1-q)),wx=ex*px+nx*py+fx*z,wy=ny*py+fy*z,wz=ez*px+nz*py+fz*z;
        const a=Math.atan2(wz,wx),b=Math.asin(clamp(wy,-1,1)),u=Math.min(tw-1,Math.max(0,Math.floor((a+PI)/(2*PI)*tw))),v=Math.min(th-1,Math.max(0,Math.floor((.5-b/PI)*th))),sample=texture[v*tw+u],land=sample>100?1:0,border=sample===170?1:0;
        const temper=clamp(1-Math.abs(b)*.53,0,1),light=.40+.70*Math.max(0,(-.35*px+.52*py+.79*z)),rim=(1-z)**3;
        const gy=Math.abs(b/grid-Math.round(b/grid)),gx=Math.abs(a/grid-Math.round(a/grid)),g=Math.max(0,1-Math.min(gx,gy)*54*view.zoom)*12;
        const noise=((u*17+v*31)%13)/13*7;
        out[i]=(13+5*z+(66+48*temper+noise-13-5*z)*land)*light+g*.53+rim*10;
        out[i+1]=(36+30*z+(112+38*temper+noise-36-30*z)*land)*light+g*.9+rim*44;
        out[i+2]=(46+34*z+(99-4*temper+noise-46-34*z)*land)*light+g*.8+rim*46;
        if(border){const b=.12+Math.min(.36,view.zoom*.035);out[i]*=1-b;out[i+1]*=1-b*.85;out[i+2]*=1-b*.7;}
        out[i+3]=Math.min(255,(1-q)*rad*160);
      }
    }
    ctx.putImageData(frameData,0,0);updatePin();setCoord();
  }
  function frame(t){
    if(t-lastDraw<24&&!reduced){anim=requestAnimationFrame(frame);return}
    lastDraw=t;const k=reduced?1:.16,dl=wrap(target.lon-view.lon);view.lon=wrap(view.lon+dl*k);view.lat+=(target.lat-view.lat)*k;view.zoom+=(target.zoom-view.zoom)*k;
    if(Math.abs(dl)>.03||Math.abs(target.lat-view.lat)>.03||Math.abs(target.zoom-view.zoom)>.009){draw(true);anim=requestAnimationFrame(frame)}
    else{view={...target};draw();anim=0}
  }
  function fly(lat,lon,zoom){target={lat:clamp(lat,-89.99,89.99),lon:wrap(lon),zoom:clamp(zoom,1,14)};if(anim)cancelAnimationFrame(anim);anim=requestAnimationFrame(frame)}
  function zoom(f){fly(target.lat,target.lon,target.zoom*f)}
  function setup(){
    if(!ctx){fallback();return}
    const im=new Image();im.onload=()=>{try{const c=document.createElement('canvas');tw=c.width=im.naturalWidth;th=c.height=im.naturalHeight;const mc=c.getContext('2d',{willReadFrequently:true});mc.drawImage(im,0,0);const rgba=mc.getImageData(0,0,tw,th).data;texture=new Uint8Array(tw*th);for(let i=0;i<texture.length;i++)texture[i]=rgba[4*i];loaded=true;draw()}catch(e){fallback()}};im.onerror=fallback;im.src='assets/world-land.png';
  }
  function fallback(){canvas.hidden=true;$('mapFallback').hidden=false;pin.hidden=true;$('globeIn').disabled=true;$('globeOut').disabled=true;$('globeReset').disabled=true;$('globeScale').textContent='Globe non disponible'}
  canvas.addEventListener('pointerdown',e=>{if(anim){cancelAnimationFrame(anim);anim=0;target={...view}}drag={x:e.clientX,y:e.clientY,lat:view.lat,lon:view.lon};canvas.setPointerCapture(e.pointerId)});
  canvas.addEventListener('pointermove',e=>{if(!drag)return;const scale=105/(Math.min(canvas.clientWidth,canvas.clientHeight)*view.zoom*.415);view.lon=wrap(drag.lon-(e.clientX-drag.x)*scale);view.lat=clamp(drag.lat+(e.clientY-drag.y)*scale,-89,89);target={...view};draw(true)});
  for(const e of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(e,()=>{if(drag){drag=null;draw()}});
  canvas.addEventListener('wheel',e=>{e.preventDefault();zoom(Math.exp(-e.deltaY*.0016))},{passive:false});
  canvas.addEventListener('keydown',e=>{const delta=12/view.zoom;if(['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','-','='].includes(e.key)){e.preventDefault();if(e.key==='+'||e.key==='=')zoom(1.35);else if(e.key==='-')zoom(.75);else fly(view.lat+(e.key==='ArrowUp'?delta:e.key==='ArrowDown'?-delta:0),view.lon+(e.key==='ArrowRight'?delta:e.key==='ArrowLeft'?-delta:0),view.zoom)}});
  $('globeIn').addEventListener('click',()=>zoom(1.6));$('globeOut').addEventListener('click',()=>zoom(.625));$('globeReset').addEventListener('click',()=>{selected=null;fly(21,-59,1)});
  function select(lat,lon,known){
    selected={lat,lon,known};fly(lat,lon,known?7:5);
    const inside=lat>=30.44&&lat<=30.55&&lon>=-97.76&&lon<=-97.62;
    $('geoName').textContent=known?'Nord Austin':coordLabel(lat,lon);
    $('geoEyebrow').textContent=known||inside?'ZONE D’ÉTUDE DISPONIBLE':'POSITION LOCALISÉE';
    $('geoDesc').textContent=known||inside?'Étude Annual NLCD à 30 m de résolution, du nord d’Austin (2011–2021). Le bilan concerne tout le périmètre, pas un point isolé.':'Aucune archive géoréférencée du projet à cette position. Importez deux images alignées pour l’analyser dans le laboratoire.';
    $('geoKpis').hidden=!(known||inside);
    $('geoReport').textContent=known||inside?'Voir le bilan territorial':'Importer mes images';$('geoReport').href=known||inside?'#nlcd':'#analyse';
    $('geoMap').href='https://www.openstreetmap.org/?mlat='+lat+'&mlon='+lon+'#map=14/'+lat+'/'+lon;
    $('geoStatus').textContent=known||inside?'Zone localisée. Les métriques correspondent à l’étude NLCD, pas à une inférence individuelle.':'Position localisée. Les métriques du projet ne peuvent pas être attribuées à cette zone.';
  }
  function focusAustin(){ $('geoQuery').value='Nord Austin, Texas';select(AUSTIN.lat,AUSTIN.lon,true); }
  $('austinFocus').addEventListener('click',focusAustin);pin.addEventListener('click',()=>{if(!selected||selected.known)focusAustin();else fly(selected.lat,selected.lon,5)});
  $('geoReport').addEventListener('click',()=>{if($('geoReport').href.endsWith('#analyse')){$('scene').value='custom';$('scene').dispatchEvent(new Event('change'));}});
  $('geoSearch').addEventListener('submit',e=>{
    e.preventDefault();const q=$('geoQuery').value.trim(),n=q.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g,'');
    if(/^(?:north austin|nord austin|austin|austin nord)(?:\s*,?\s*(?:texas|tx|usa|etats-unis))*$/.test(n)){focusAustin();return;}
    const m=q.match(/^\s*([+-]?\d+(?:\.\d+)?)\s*[,; ]\s*([+-]?\d+(?:\.\d+)?)\s*$/);
    if(m){const lat=Number(m[1]),lon=Number(m[2]);if(Math.abs(lat)<=90&&Math.abs(lon)<=180){select(lat,lon,false);return;}}
    $('geoStatus').textContent='Adresse indisponible dans le catalogue local. Saisissez Austin ou des coordonnées GPS au format latitude, longitude.';
  });
  new ResizeObserver(()=>draw()).observe(stage);window.addEventListener('hashchange',()=>requestAnimationFrame(()=>draw()));
  setup();
})();
