
(function(){
const root=document.getElementById('satellite-lens');if(!root)return;
const q=s=>root.querySelector(s), all=s=>Array.from(root.querySelectorAll(s));
const classes=['Cloudy','Desert','Green area','Water'];
const colors=['#bcd0fa','#f1bad8','#cef65b','#2b50f5'];
const models=[{name:'MobileNetV2',acc:99.28,f1:99.29,param:'2.26M',size:'9.64 MB',note:'Smallest exported model',color:'#cef65b'},{name:'EfficientNetB0',acc:99.10,f1:99.15,param:'4.05M',size:'17.06 MB',note:'Balanced model footprint',color:'#bcd0fa'},{name:'ResNet50',acc:100,f1:100,param:'23.60M',size:'95.04 MB',note:'Highest internal test accuracy',color:'#f4b4d8'}];
const classData=[{original:1500,clean:1500,train:1194,val:150,test:156,source:'256 × 256 · CMYK'},{original:1131,clean:1092,train:877,val:107,test:108,source:'256 × 256 · RGB'},{original:1500,clean:1500,train:1203,val:150,test:147,source:'64 × 64 · RGB'},{original:1500,clean:1500,train:1207,val:148,test:145,source:'64 × 64 · RGB'}];
const supplementary=[{precision:99.26,recall:99.33,base:98.56,correct:552,unfreeze:30,latency:194.09},{precision:99.17,recall:99.14,base:97.66,correct:551,unfreeze:40,latency:294.99},{precision:100,recall:100,base:100,correct:556,unfreeze:50,latency:291.92}];
const samples=[{"id": "0", "name": "train_20247.jpg", "asset": "cloudy-1.jpg", "cls": 0, "src": "/static/samples/cloudy-1.jpg"}, {"id": "1", "name": "train_32802.jpg", "asset": "cloudy-2.jpg", "cls": 0, "src": "/static/samples/cloudy-2.jpg"}, {"id": "2", "name": "desert(346).jpg", "asset": "desert-3.jpg", "cls": 1, "src": "/static/samples/desert-3.jpg"}, {"id": "3", "name": "desert(675).jpg", "asset": "desert-4.jpg", "cls": 1, "src": "/static/samples/desert-4.jpg"}, {"id": "4", "name": "Forest_2607.jpg", "asset": "green_area-5.jpg", "cls": 2, "src": "/static/samples/green_area-5.jpg"}, {"id": "5", "name": "Forest_549.jpg", "asset": "green_area-6.jpg", "cls": 2, "src": "/static/samples/green_area-6.jpg"}, {"id": "6", "name": "SeaLake_2040.jpg", "asset": "water-7.jpg", "cls": 3, "src": "/static/samples/water-7.jpg"}, {"id": "7", "name": "SeaLake_418.jpg", "asset": "water-8.jpg", "cls": 3, "src": "/static/samples/water-8.jpg"}];
const sample=(i)=>samples[i];
let currentImage=null, singleToken=0, queue=[], results=[], batchToken=0, batchBusy=false, classIndex=0, modelIndex=2;
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const icons=()=>{if(window.lucide&&window.lucide.createIcons)window.lucide.createIcons({attrs:{width:16,height:16}})};
function go(page){if(!all('[data-page]').some(el=>el.dataset.page===page))return;all('[data-page]').forEach(el=>el.hidden=el.dataset.page!==page);all('.sl-nav button').forEach(el=>{if(el.dataset.go===page)el.setAttribute('aria-current','page');else el.removeAttribute('aria-current')});}
root.addEventListener('click',e=>{const g=e.target.closest('[data-go]');if(g&&root.contains(g))go(g.dataset.go)});
q('#sl-hero-images').innerHTML=classes.map((c,i)=>'<div class="sl-tile"><img src="'+sample(i*2).src+'" alt="'+c+' satellite image"><span>'+c+'</span></div>').join('');
function modelCard(m,i,home){return '<button class="sl-model cursor-interaction" data-model="'+i+'" data-home="'+home+'"><strong><span class="dot" style="background:'+m.color+'"></span>'+m.name+'</strong><div class="score">'+m.acc.toFixed(2)+'%</div><span class="sl-small">Accuracy · '+m.size+'</span></button>'}
q('#sl-home-models').innerHTML=models.map((m,i)=>modelCard(m,i,true)).join('');
q('#sl-performance-models').innerHTML=models.map((m,i)=>modelCard(m,i,false)).join('');
const reportData=[
 [[1,.9936,.9968],[.9908,1,.9954],[1,.9864,.9932],[.9796,.9931,.9863]],
 [[.9873,1,.9936],[1,1,1],[.9865,.9932,.9898],[.993,.9724,.9826]],
 [[1,1,1],[1,1,1],[1,1,1],[1,1,1]]
];
function renderAnalysis(i){
 const m=models[i],d=supplementary[i],n=556-d.correct,asset='/static/evaluation/'+m.name.toLowerCase();
 q('#sl-analysis-name').textContent=m.name;
 q('#sl-analysis-stats').innerHTML='<div class="sl-mini"><strong>'+d.correct+' / 556</strong><span>Correct predictions</span></div><div class="sl-mini"><strong>'+n+'</strong><span>Misclassified</span></div><div class="sl-mini"><strong>'+((n/556)*100).toFixed(2)+'%</strong><span>Error rate</span></div>';
 q('#sl-analysis-matrix').src=asset+'_confusion.png';
 q('#sl-analysis-matrix').alt=m.name+' confusion matrix (actual rows, predicted columns)';
 q('#sl-analysis-report').innerHTML=reportData[i].map((row,j)=>'<tr><td><strong>'+classes[j]+'</strong></td>'+row.map(v=>'<td>'+(v*100).toFixed(2)+'%</td>').join('')+'<td>'+classData[j].test+'</td></tr>').join('');
 q('#sl-analysis-note').textContent=i===2?'Every internal test image was classified correctly. This does not imply perfect generalization.':'Water has the lowest class F1 in the internal test results. Inspect the confusion matrix and real error examples below.';
 q('#sl-analysis-errors').innerHTML=n?'<p class="sl-small">All '+n+' errors, ordered by confidence (highest first), directly from the executed notebook.</p><a href="'+asset+'_errors.png" target="_blank" rel="noopener"><img class="sl-eval-image" src="'+asset+'_errors.png" alt="'+m.name+' wrong predictions, actual labels and confidence (click to enlarge)"></a>':'<div class="sl-empty sl-no-errors"><strong>No misclassifications in this test set.</strong><span>556 of 556 correct. No error images exist to display.</span></div>';
 q('#sl-analysis-gradcam').src=asset+'_gradcam.png';
 q('#sl-analysis-gradcam').alt=m.name+' recorded Grad-CAM illustrations';
 q('#sl-analysis-live').onclick=()=>{q('#sl-single-model').value=i;modelInfo('single');resetSingleResult();q('#sl-explain-toggle').checked=true;go('single')};
}
function modelDetail(i){modelIndex=i;const m=models[i],d=supplementary[i];all('#sl-performance-models .sl-model').forEach((el,j)=>{el.style.boxShadow=j===i?'3px 3px 0 #151515':'none';el.setAttribute('aria-pressed',String(j===i))});q('#sl-model-detail').innerHTML='<span class="sl-chip lime">'+m.note+'</span><h2 class="sl-h2" style="margin-top:15px">'+m.name+'</h2><div class="big">'+m.acc.toFixed(2)+'%</div><div class="sl-small">Internal test accuracy · '+d.correct+' / 556 correct</div><div class="sl-detail-grid"><div class="sl-detail-metric"><strong>'+m.f1.toFixed(2)+'%</strong><span>Macro F1</span></div><div class="sl-detail-metric"><strong>'+d.precision.toFixed(2)+'%</strong><span>Macro precision</span></div><div class="sl-detail-metric"><strong>'+d.recall.toFixed(2)+'%</strong><span>Macro recall</span></div><div class="sl-detail-metric"><strong>'+d.unfreeze+' layers</strong><span>Fine-tune upper limit (excluding BN)</span></div></div><div style="margin-top:20px" class="sl-flex"><span class="sl-chip">'+m.param+' parameters</span><span class="sl-chip">'+m.size+'</span></div><div style="margin-top:18px"><button class="sl-btn lime cursor-interaction" id="sl-test-model">Try this model →</button></div>';q('#sl-test-model').onclick=()=>{q('#sl-single-model').value=i;modelInfo('single');resetSingleResult();go('single')};renderAnalysis(i);}
all('[data-model]').forEach(el=>el.onclick=()=>{modelDetail(+el.dataset.model);if(el.dataset.home==='true')go('models')});
q('#sl-model-bars').innerHTML=models.map(m=>'<div class="sl-bar-row"><span>'+m.name+'</span><span>'+m.acc.toFixed(2)+'% / '+m.f1.toFixed(2)+'%</span></div><div class="sl-bar" style="margin-bottom:3px"><span style="width:'+m.acc+'%"></span></div><div class="sl-bar" style="height:6px;margin-top:0"><span style="width:'+m.f1+'%;background:#99ac38"></span></div>').join('')+'<div class="sl-flex sl-small" style="margin-top:12px"><span style="color:#2b50f5">●</span> Accuracy <span style="color:#81972a">●</span> Macro F1</div>';
q('#sl-model-table').innerHTML=models.map((m,i)=>'<tr><td><strong>'+m.name+'</strong></td><td>'+m.acc.toFixed(2)+'%</td><td>'+m.f1.toFixed(2)+'%</td><td>'+supplementary[i].precision.toFixed(2)+'%</td><td>'+supplementary[i].recall.toFixed(2)+'%</td><td>'+m.param+'</td><td>'+m.size+'</td></tr>').join('');
q('#sl-baseline-table').innerHTML=models.map((m,i)=>'<tr><td>'+m.name+'</td><td>'+supplementary[i].base.toFixed(2)+'%</td><td>'+m.acc.toFixed(2)+'%</td><td>+'+(m.acc-supplementary[i].base).toFixed(2)+'</td></tr>').join('');
function modelInfo(which){const idx=+q('#sl-'+which+'-model').value,m=models[idx];q('#sl-'+which+'-model-info').innerHTML='<div class="sl-mini"><strong>'+m.acc.toFixed(2)+'%</strong><span>Internal accuracy</span></div><div class="sl-mini"><strong>'+m.param+'</strong><span>Parameters</span></div><div class="sl-mini"><strong>'+m.size+'</strong><span>Export size</span></div>'}

['#sl-single-model','#sl-batch-model'].forEach(s=>{q(s).innerHTML=models.map((m,i)=>'<option value="'+i+'">'+m.name+' · '+m.size+'</option>').join('');q(s).value='0'});
modelDetail(modelIndex);modelInfo('single');modelInfo('batch');
q('#sl-samples').innerHTML=classes.map((c,i)=>'<button class="sl-sample cursor-interaction" data-sample="'+i*2+'"><img src="'+sample(i*2).src+'" alt=""><span>'+c+'</span></button>').join('');
all('[data-sample]').forEach(b=>b.onclick=()=>setSingle(sample(+b.dataset.sample)));
let modelAvailability=null;
let singleBusy=false;
const objectUrls=new Set();
const pc=v=>(Number(v)*100).toFixed(2)+'%';
const classKeys=['cloudy','desert','green_area','water'];
function available(which){const name=models[+q('#sl-'+which+'-model').value].name;return modelAvailability===null||modelAvailability[name]?.available===true}
function updateButtons(){
 q('#sl-single-run').disabled=!currentImage||singleBusy||!available('single');
 q('#sl-batch-run').disabled=!queue.length||batchBusy||!available('batch');
}
async function refreshStatus(){
 try{
  const r=await fetch('/api/models',{cache:'no-store'});if(!r.ok)throw Error('Unable to check model files.');
  const s=await r.json();modelAvailability=s.models;
  const n=Object.values(s.models).filter(v=>v.available).length;
  q('#sl-model-status').textContent=n+'/3 model files ready';
  q('#sl-setup-message').hidden=n===3;
  q('#sl-setup-message').innerHTML='<strong>Model setup:</strong> '+esc(s.message||'')+' · '+n+'/3 exports available. Place the original .keras files and model_metadata.json into models/, then refresh this page. No predictions are simulated.';
  for(const type of ['single','batch']) {
   const select=q('#sl-'+type+'-model');
   [...select.options].forEach((opt,i)=>{const m=models[i];opt.textContent=m.name+' · '+m.size+(s.models[m.name].available?'':' (missing export)')});
  }
  updateButtons();
 }catch(e){q('#sl-model-status').textContent='Model status unavailable';q('#sl-setup-message').hidden=false;q('#sl-setup-message').textContent=e.message;}
}
async function postForm(path, form){
 const response=await fetch(path,{method:'POST',body:form});
 const payload=await response.json().catch(()=>({error:'Server returned an invalid response.'}));
 if(!response.ok)throw Error(payload.error||'Request failed.');
 return payload;
}
function resetSingleResult(){
 singleToken++;singleBusy=false;clearGradcam();
 q('#sl-single-result').className='sl-empty';
 q('#sl-single-result').innerHTML='<div class="circle"><i data-lucide="scan-line" aria-hidden="true"></i></div><strong style="color:#151515">Ready to analyze</strong><span>Actual neural-network class probabilities will appear here.</span>';
 q('#sl-single-error').textContent='';updateButtons();icons();
}
function setSingle(img){
 if(currentImage!==img)release(currentImage);currentImage=img;q('#sl-single-error').textContent='';
 q('#sl-single-drop').innerHTML='<img class="sl-preview" src="'+esc(img.src)+'" alt="Selected image"><span class="sl-small">Click to replace image</span>';
 q('#sl-single-name').textContent=img.name;q('#sl-single-clear').disabled=false;resetSingleResult();
}
function clearSingle(){
 if(currentImage?.file&&currentImage.src){URL.revokeObjectURL(currentImage.src);objectUrls.delete(currentImage.src)}
 currentImage=null;q('#sl-single-file').value='';q('#sl-single-drop').innerHTML='<span class="upload-icon"><i data-lucide="upload" aria-hidden="true"></i></span><strong>Drop an image or browse</strong><span class="sl-small">JPG, PNG, WebP</span>';
 q('#sl-single-name').textContent='No image selected';q('#sl-single-clear').disabled=true;resetSingleResult();
}
function readFile(file,allowZip=false){
 if(!file)throw Error('Choose an image.');
 const zip=allowZip&&/\.zip$/i.test(file.name);
 if(zip){if(file.size>100*1024*1024)throw Error('ZIP exceeds 100 MB.');return {file,name:file.name,zip:true}}
 if(!file.type.startsWith('image/')&&!/\.(jpe?g|png|webp|bmp|tiff?)$/i.test(file.name))throw Error('Unsupported file type.');
 if(file.size>15*1024*1024)throw Error('Image exceeds 15 MB.');
 const src=URL.createObjectURL(file);objectUrls.add(src);return {file,src,name:file.name};
}
function release(img){if(img?.file&&img.src){URL.revokeObjectURL(img.src);objectUrls.delete(img.src)}}
function dropSetup(button,input,handler){
 button.onclick=()=>input.click();
 input.onchange=()=>{handler(Array.from(input.files));input.value=''};
 ['dragover','dragenter'].forEach(t=>button.addEventListener(t,e=>{e.preventDefault();button.classList.add('drag')}));
 ['dragleave','drop'].forEach(t=>button.addEventListener(t,e=>{e.preventDefault();button.classList.remove('drag');if(t==='drop')handler(Array.from(e.dataTransfer.files))}));
}
dropSetup(q('#sl-single-drop'),q('#sl-single-file'),files=>{
 if(!files.length)return;try{const next=readFile(files[0]);release(currentImage);setSingle(next)}catch(e){q('#sl-single-error').textContent=e.message}
});
q('#sl-single-clear').onclick=clearSingle;
q('#sl-single-model').onchange=()=>{modelInfo('single');resetSingleResult()};
q('#sl-single-run').onclick=async()=>{
 if(!currentImage||singleBusy||!available('single'))return;
 const token=++singleToken,img=currentImage,mi=+q('#sl-single-model').value;
 singleBusy=true;updateButtons();clearGradcam();q('#sl-single-error').textContent='';q('#sl-single-result').className='sl-empty';
 q('#sl-single-result').innerHTML='<div class="sl-loading"></div><strong>Running '+models[mi].name+'…</strong><span>The first prediction may take longer while the model loads.</span>';
 try{
  const form=new FormData();form.append('model',models[mi].name);form.append('explain',q('#sl-explain-toggle').checked?'1':'0');
  if(img.file)form.append('image',img.file);else form.append('sample_id',img.id);
  const r=await postForm('/api/predict',form);
  if(token!==singleToken)return;
  q('#sl-single-result').className='';
  q('#sl-single-result').innerHTML='<div class="sl-result-top"><img src="'+esc(img.src)+'" alt="Analyzed image"><div><span class="sl-small">Predicted class</span><strong>'+esc(r.label)+'</strong><span>'+pc(r.confidence)+' confidence</span></div></div><div class="sl-info-line"><span>Model</span><strong>'+esc(r.model)+'</strong></div><div class="sl-info-line"><span>Original dimensions</span><strong>'+r.width+' × '+r.height+'</strong></div><h3 style="margin-top:15px">Class probabilities</h3>'+classKeys.map((key,i)=>'<div class="sl-bar-row"><span>'+classes[i]+'</span><span>'+pc(r.probabilities[key])+'</span></div><div class="sl-bar"><span style="width:'+(r.probabilities[key]*100)+'%;background:'+(i===r.class_index?'#2b50f5':'#8e8b81')+'"></span></div>').join('')+'<div class="sl-note">Actual softmax output from the selected fine-tuned model. Confidence is not guaranteed accuracy.</div>';
  if(r.gradcam||r.gradcam_error)renderGradcam(r);
 }catch(e){if(token!==singleToken)return;q('#sl-single-result').className='sl-empty';q('#sl-single-result').innerHTML='<strong style="color:#151515">Prediction unavailable</strong><span>'+esc(e.message)+'</span>';q('#sl-single-error').textContent=e.message}
 finally{if(token===singleToken){singleBusy=false;updateButtons();icons()}}
};
function clearGradcam(){
 q('#sl-gradcam-panel').hidden=true;q('#sl-gradcam-content').innerHTML='';q('#sl-gradcam-meta').textContent='';
}
function renderGradcam(r){
 q('#sl-gradcam-panel').hidden=false;
 q('#sl-gradcam-meta').textContent=r.model+' · '+r.label;
 if(!r.gradcam){q('#sl-gradcam-content').innerHTML='<div class="sl-alert" role="alert">'+esc(r.gradcam_error||'Explanation unavailable.')+'</div>';return}
 const g=r.gradcam;
 const image=(src,label,sub)=>'<figure><img src="'+esc(src)+'" alt="'+esc(label)+'"><figcaption><strong>'+label+'</strong><span>'+sub+'</span></figcaption></figure>';
 q('#sl-gradcam-meta').textContent=r.model+' · '+r.label+' · '+g.feature_width+' × '+g.feature_height+' feature map';
 q('#sl-gradcam-content').innerHTML='<div class="sl-xai-grid">'+image(g.original,'Standardized input','160 × 160 RGB')+image(g.heatmap,'Grad-CAM heatmap','Relative positive activation')+image(g.overlay,'Activation overlay','Heatmap on model input')+'</div><div class="sl-xai-scale"><span>Low</span><div></div><span>High</span></div><div class="sl-note">'+(g.active?'Warmer colors highlight positive contributions to the predicted-class logit. This is a coarse explanation, not a segmentation mask or proof that the prediction is correct.':'No positive activation was found for this explanation. The heatmap is flat; no region is highlighted. The classification result is still shown above.')+'</div>';
}
function invalidateBatch(){
 batchToken++;batchBusy=false;results=[];q('#sl-batch-table-panel').hidden=true;q('#sl-batch-summary').className='sl-empty';q('#sl-batch-summary').innerHTML='<div class="circle"><i data-lucide="chart-column" aria-hidden="true"></i></div><strong style="color:#151515">Ready for batch test</strong><span>Run the queue to generate real model predictions.</span>';q('#sl-batch-state').textContent='Waiting';updateButtons();icons();
}
function drawQueue(){
 q('#sl-batch-count').textContent=queue.length+' item'+(queue.length===1?'':'s');
 q('#sl-batch-queue').innerHTML=queue.map((img,i)=>'<div class="sl-queue-row">'+(img.zip?'<span class="sl-zip-icon">ZIP</span>':'<img src="'+esc(img.src)+'" alt="">')+'<span>'+esc(img.name)+'</span><button class="sl-x cursor-interaction" aria-label="Remove '+esc(img.name)+'" data-remove="'+i+'">×</button></div>').join('');
 all('[data-remove]').forEach(b=>b.onclick=()=>{release(queue[+b.dataset.remove]);queue.splice(+b.dataset.remove,1);invalidateBatch();drawQueue()});updateButtons();
}
dropSetup(q('#sl-batch-drop'),q('#sl-batch-file'),files=>{
 q('#sl-batch-error').textContent='';const rejected=[];
 for(const f of files.slice(0,Math.max(0,100-queue.length))){try{queue.push(readFile(f,true))}catch(e){rejected.push(f.name+': '+e.message)}}
 if(rejected.length)q('#sl-batch-error').textContent=rejected.join('; ');
 if(queue.length===100)q('#sl-batch-error').textContent+=' Maximum 100 images per batch.';
 invalidateBatch();drawQueue();
});
q('#sl-batch-demo').onclick=()=>{queue.forEach(release);queue=samples.slice();q('#sl-batch-error').textContent='';invalidateBatch();drawQueue()};
q('#sl-batch-clear').onclick=()=>{queue.forEach(release);queue=[];q('#sl-batch-error').textContent='';invalidateBatch();drawQueue()};
q('#sl-batch-model').onchange=()=>{modelInfo('batch');invalidateBatch();drawQueue()};
q('#sl-batch-filter').innerHTML+=classes.map((c,i)=>'<option value="'+i+'">'+c+'</option>').join('')+'<option value="error">Failed images</option>';
function drawTable(){
 const f=q('#sl-batch-filter').value;
 const rows=results.filter(r=>f==='all'||(f==='error'?!!r.error:!r.error&&r.class_index===+f));
 q('#sl-batch-table').innerHTML=rows.length?rows.map(r=>{
  const found=queue.find(x=>x.name===r.filename&&x.src);
  return '<tr><td>'+(found?'<img src="'+esc(found.src)+'" alt="">':'')+esc(r.filename)+'</td><td>'+(r.error?'—':'<span class="sl-chip" style="background:'+colors[r.class_index]+';color:'+(r.class_index===3?'white':'#151515')+'">'+esc(r.label)+'</span>')+'</td><td>'+(r.error?'—':pc(r.confidence))+'</td><td>'+esc(r.model)+'</td><td>'+(r.error?'<span class="sl-error-cell">'+esc(r.error)+'</span>':'<strong>Complete</strong>')+'</td></tr>'
 }).join(''):'<tr><td colspan="5">No matching images.</td></tr>';
}
q('#sl-batch-filter').onchange=drawTable;
q('#sl-batch-run').onclick=async()=>{
 if(!queue.length||batchBusy||!available('batch'))return;
 const token=++batchToken,items=queue.slice(),mi=+q('#sl-batch-model').value;
 batchBusy=true;results=[];updateButtons();q('#sl-batch-error').textContent='';
 q('#sl-batch-table-panel').hidden=true;q('#sl-batch-state').textContent='Running';q('#sl-batch-summary').className='sl-empty sl-busy';
 q('#sl-batch-summary').innerHTML='<div class="sl-loading"></div><strong>Processing batch with '+models[mi].name+'…</strong><span>The server loads the model, decodes image files, and predicts in small batches.</span>';
 try{
  const form=new FormData();form.append('model',models[mi].name);
  items.forEach(img=>{if(img.file)form.append('images',img.file);else form.append('sample_ids',img.id)});
  const r=await postForm('/api/batch',form);if(token!==batchToken)return;
  results=r.results;const good=results.filter(x=>!x.error),mean=good.length?good.reduce((a,x)=>a+x.confidence,0)/good.length:null;
  q('#sl-batch-state').textContent=r.failed?'Completed with errors':'Complete';
  q('#sl-batch-summary').className='';
  q('#sl-batch-summary').innerHTML='<div class="sl-result-top"><div><span class="sl-small">Successful predictions</span><strong>'+r.succeeded+' / '+r.total+' complete</strong><span>'+esc(r.model)+'</span></div></div><div class="sl-mini-grid" style="margin-bottom:15px"><div class="sl-mini"><strong>'+r.succeeded+'</strong><span>Successful</span></div><div class="sl-mini"><strong>'+r.failed+'</strong><span>Failed</span></div><div class="sl-mini"><strong>'+(mean===null?'—':pc(mean))+'</strong><span>Mean confidence</span></div></div><h3>Predicted class distribution</h3>'+classes.map((c,j)=>{const ct=good.filter(x=>x.class_index===j).length,p=good.length?ct/good.length*100:0;return '<div class="sl-bar-row"><span>'+c+'</span><span>'+ct+' · '+p.toFixed(1)+'%</span></div><div class="sl-bar"><span style="width:'+p+'%;background:'+colors[j]+'"></span></div>'}).join('')+'<div class="sl-note">Distribution uses successful predictions only; unlabeled files do not provide measured accuracy.</div>';
  q('#sl-batch-filter').value='all';q('#sl-batch-table-panel').hidden=false;q('#sl-export-status').textContent='';q('#sl-csv-fallback').hidden=true;drawTable();
 }catch(e){if(token!==batchToken)return;q('#sl-batch-error').textContent=e.message;q('#sl-batch-state').textContent='Failed';q('#sl-batch-summary').className='sl-empty';q('#sl-batch-summary').innerHTML='<strong style="color:#151515">Batch unavailable</strong><span>'+esc(e.message)+'</span>'}
 finally{if(token===batchToken){batchBusy=false;drawQueue();icons()}}
};
q('#sl-export').onclick=()=>{
 if(!results.length)return;
 const safe=s=>{s=String(s??'');if(/^[=+\-@\t\r]/.test(s))s="'"+s;return '"'+s.replace(/"/g,'""')+'"'};
 const headers=['filename','predicted_class','confidence','model','width','height',...classKeys.map(c=>'p_'+c),'error'];
 const rows=results.map(r=>[r.filename,r.class_name,r.confidence,r.model,r.width,r.height,...classKeys.map(c=>r.probabilities?.[c]),r.error].map(safe).join(','));
 const csv=headers.join(',')+'\r\n'+rows.join('\r\n');
 const blob=new Blob(['\uFEFF'+csv],{type:'text/csv;charset=utf-8'}),url=URL.createObjectURL(blob),a=document.createElement('a');
 a.href=url;a.download='satellitelens_batch_results.csv';root.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),2000);
 q('#sl-export-status').textContent='CSV export requested. All batch rows are included.';q('#sl-csv-text').value=csv;q('#sl-csv-fallback').hidden=false;
};
window.addEventListener('beforeunload',()=>objectUrls.forEach(url=>URL.revokeObjectURL(url)));

const desc=['Cloud cover and atmospheric patterns visible from above.','Dry regions and exposed soil with sparse vegetation.','Vegetated terrain and green land cover.','Water bodies and aquatic surfaces visible in satellite imagery.'];
q('#sl-class-list').innerHTML=classes.map((c,i)=>'<button class="sl-class-card cursor-interaction" data-class="'+i+'" aria-pressed="false"><img src="'+sample(i*2).src+'" alt=""><div><span style="color:'+ (i===3?'#2b50f5':'#727568') +'">●</span> '+c+'</div></button>').join('');
function showClass(i){classIndex=i;all('[data-class]').forEach((b,j)=>b.setAttribute('aria-pressed',String(j===i)));q('#sl-class-name').textContent=classes[i];q('#sl-class-desc').textContent=desc[i];const d=classData[i];q('#sl-class-meta').innerHTML='<strong>'+d.clean.toLocaleString()+' clean images</strong> · '+(d.clean/5592*100).toFixed(1)+'% of dataset<br>Original format: '+d.source+' · JPEG<br>Train '+d.train+' / validation '+d.val+' / test '+d.test;q('#sl-class-gallery').innerHTML=[sample(i*2),sample(i*2+1)].map(s=>'<div class="sl-tile" style="aspect-ratio:1"><img src="'+s.src+'" alt="'+classes[i]+' example"></div>').join('')}
all('[data-class]').forEach(b=>b.onclick=()=>showClass(+b.dataset.class));q('#sl-class-test').onclick=()=>{setSingle(sample(classIndex*2));go('single')};showClass(0);
q('#sl-class-dist').innerHTML=classes.map((c,i)=>'<div class="sl-bar-row"><span>'+c+'</span><span>'+classData[i].clean.toLocaleString()+' · '+(classData[i].clean/5592*100).toFixed(1)+'%</span></div><div class="sl-bar"><span style="width:'+classData[i].clean/5592*100+'%;background:'+colors[i]+'"></span></div>').join('');
q('#sl-class-split').innerHTML=classes.map((c,i)=>{const d=classData[i];return '<tr><td><strong>'+c+'</strong></td><td>'+d.train+'</td><td>'+d.val+'</td><td>'+d.test+'</td><td>'+d.clean+'</td></tr>'}).join('')+'<tr><td><strong>Total</strong></td><td>4,481</td><td>555</td><td>556</td><td>5,592</td></tr>';
icons();refreshStatus();
})();
