'use strict';
const $ = id => document.getElementById(id);
const form = $('detect-form');
let cameras = [];
let busy = false;
let ready = false;
const svgNS = 'http://www.w3.org/2000/svg';

function setNotice(message, error = false) {
  $('notice').textContent = message;
  $('notice').classList.toggle('error', error);
}
function option(value) {
  const el = document.createElement('option'); el.value = value; el.textContent = value; return el;
}
function updateLanes() {
  $('lane').replaceChildren(...cameras.filter(c => String(c.ic) === $('ic').value).map(c => option(c.lane)));
  updateControls();
}
function updateControls() {
  const enabled = $('use-truck-region').checked;
  $('use-truck-region').disabled = busy;
  $('ic').disabled = !enabled || !ready || busy;
  $('lane').disabled = !enabled || !ready || busy;
  $('image').disabled = busy;
  $('submit').disabled = busy || !$('image').files.length || (enabled && (!ready || !$('lane').value));
  $('submit').textContent = busy ? 'Processing…' : '탐지 및 비과적 판단';
}
async function loadCameras() {
  try {
    const res = await fetch('/cameras');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json(); cameras = data.cameras;
    $('ic').replaceChildren(...[...new Set(cameras.map(c => c.ic))].map(option));
    ready = cameras.length > 0; updateLanes();
    setNotice(ready ? 'Select an image. Enable Truck Region for optional re-detection.' : 'No masks available. Original-image detection is available.');
  } catch (err) {setNotice(`Unable to load IC-Lane list: ${err.message}`, true);} finally {updateControls();}
}
function svgNode(name, attrs) {
  const el = document.createElementNS(svgNS, name);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  return el;
}
function drawBoxes(svg, detections, width, height) {
  const stroke = Math.max(2, width / 300);
  const font = Math.max(12, width / 55);
  for (const d of detections) {
    let [x1,y1,x2,y2] = d.bbox;
    x1=Math.max(0,Math.min(width,x1)); x2=Math.max(x1,Math.min(width,x2));
    y1=Math.max(0,Math.min(height,y1)); y2=Math.max(y1,Math.min(height,y2));
    svg.append(svgNode('rect',{x:x1,y:y1,width:x2-x1,height:y2-y1,fill:'none',stroke:'#22e58d','stroke-width':stroke}));
    const text=svgNode('text',{x:Math.max(2,Math.min(x1,width-font*5)),y:Math.max(font,y1-stroke*2),fill:'#fff','font-size':font,'font-weight':700,stroke:'#152822','stroke-width':Math.max(2,font*.17),'paint-order':'stroke','stroke-linejoin':'round'});
    text.textContent=`${d.class_name} ${(d.confidence*100).toFixed(1)}%`; svg.append(text);
  }
}
function imageCard(title, subtitle, data, mime, detections, width, height) {
  const fig=document.createElement('figure'); fig.className='image-card';
  const cap=document.createElement('figcaption'); const name=document.createElement('span'); name.textContent=title;
  const sub=document.createElement('span'); sub.className='subtitle'; sub.textContent=subtitle; cap.append(name,sub);
  const frame=document.createElement('div'); frame.className='image-frame';
  const img=document.createElement('img'); img.alt=title; img.width=width; img.height=height; img.src=`data:${mime};base64,${data}`;
  frame.append(img);
  if(detections.length){const overlay=svgNode('svg',{viewBox:`0 0 ${width} ${height}`,'aria-hidden':'true'});drawBoxes(overlay,detections,width,height);frame.append(overlay);}
  fig.append(cap,frame);return fig;
}
function render(data) {
  $('non-overload-status').textContent = data.is_non_overload ? '비과적 차량 (true)' : '비과적으로 분류할 수 없음 (false)';
  $('non-overload-detail').textContent = data.is_non_overload
    ? '최종 탐지 결과가 서버의 비과적 판단 기준을 충족합니다.'
    : '과적 차량으로 확정되었다는 의미는 아닙니다.';
  const w=data.image_width,h=data.image_height;
  $('camera-info').textContent=data.ic === null ? `Original only · ${w} × ${h}` : `IC ${data.ic} · Lane ${data.lane} · ${w} × ${h}`;
  $('status').textContent=data.detected?(data.redetection_attempted?'Re-Detected':'Detected'):'Detection Failed';
  $('status').classList.toggle('failed',!data.detected);
  $('baseline-status').textContent=data.baseline.detected?'Detected':'Failed';
  $('baseline-time').textContent=`${data.baseline.inference_time_ms.toFixed(1)} ms · inference`;
  $('final-status').textContent=data.detected?'Detected':'Failed';
  $('retry-time').textContent=data.redetection_attempted?`${data.redetection.inference_time_ms.toFixed(1)} ms · re-detection`:'Re-detection not performed';
  $('total-time').textContent=`${data.processing_time_ms.toFixed(1)} ms`;
  const grid=$('result-grid');grid.replaceChildren(
    imageCard('Original Image','',data.original_image,'image/jpeg',[],w,h),
    imageCard('Baseline',data.baseline.detected?'Detected':'No Detection',data.original_image,'image/jpeg',data.baseline.detections,w,h));
  if(data.redetection_attempted){grid.append(
    imageCard('Truck Region Image','Background Subtraction',data.truck_region_image,'image/png',[],w,h),
    imageCard('Re-Detection',data.redetection.detected?'Detected':'No Detection',data.truck_region_image,'image/png',data.redetection.detections,w,h));}
  const tbody=$('detection-table');tbody.replaceChildren();
  if(!data.detections.length){const tr=document.createElement('tr'),td=document.createElement('td');td.colSpan=3;td.textContent='No detections';tr.append(td);tbody.append(tr);}
  for(const d of data.detections){const tr=document.createElement('tr');for(const value of [d.class_name,`${(d.confidence*100).toFixed(2)}%`,d.bbox.map(v=>v.toFixed(1)).join(', ')]){const td=document.createElement('td');td.textContent=value;tr.append(td);}tbody.append(tr);}
  $('results').hidden=false;
}
$('use-truck-region').addEventListener('change', updateControls);
$('ic').addEventListener('change',updateLanes);
$('lane').addEventListener('change',updateControls);
$('image').addEventListener('change',updateControls);
form.addEventListener('submit',async event=>{
  event.preventDefault();if(busy || ($('use-truck-region').checked && !ready))return;
  const payload=new FormData(form);payload.set('use_truck_region', String($('use-truck-region').checked));busy=true;updateControls();$('results').hidden=true;setNotice('Running baseline inference and selective re-detection…');
  try{
    const res=await fetch('/is_non_overload',{method:'POST',body:payload});
    if(!res.ok){let detail=`HTTP ${res.status}`;try{const body=await res.json();detail=typeof body.detail==='string'?body.detail:detail;}catch{}throw new Error(detail);}
    render(await res.json());setNotice('Completed.');
  }catch(err){setNotice(err.message,true);}finally{busy=false;updateControls();}
});
updateControls();
loadCameras();
