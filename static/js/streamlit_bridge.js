/* Streamlit component v2 transport; the UI itself is the original app.js. */
function createBridge() {
  let sender, status, statusChanged, pending = new Map();
  const read = file => new Promise((resolve,reject)=>{
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(',')[1]);
    reader.onerror = () => reject(Error('Unable to read upload.'));
    reader.readAsDataURL(file);
  });
  return {
    get status(){return status;},
    onStatus(callback){statusChanged=callback;},
    update(data, trigger){
      sender=trigger;
      const changed=JSON.stringify(status)!==JSON.stringify(data?.status);
      status=data?.status;
      if(changed && statusChanged) statusChanged();
      const reply=data?.reply, p=pending.get(reply?.id);
      if(p){
        pending.delete(reply.id);clearTimeout(p.timer);
        reply.ok?p.resolve(reply.payload):p.reject(Error(reply.payload?.error||'Request failed.'));
      }
    },
    async request(path,form){
      // Keep one inference in flight so Streamlit trigger reruns cannot overwrite it.
      if(pending.size) throw Error('Another inference is running. Please wait.');
      const id=globalThis.crypto?.randomUUID?.() || Date.now()+'-'+Math.random().toString(36).slice(2);
      return new Promise(async (resolve,reject)=>{
        const timer=setTimeout(()=>{pending.delete(id);reject(Error('Server response timed out. Try a smaller batch.'));}, 300000);
        pending.set(id,{resolve,reject,timer});
        try{
          let total=0;
          for(const [,value] of form.entries()) if(typeof value!=='string') total+=value.size;
          if(total>100*1024*1024) throw Error('Total upload exceeds 100 MB.');
          const entries=[];
          for(const [name,value] of form.entries()){
            if(typeof value==='string') entries.push({name,text:value});
            else entries.push({name,filename:value.name,base64:await read(value)});
          }
          if(!pending.has(id)) return;
          sender('request',{id,path,entries});
        }catch(e){clearTimeout(timer);pending.delete(id);reject(e);}
      });
    }
  };
}
export default function({data,parentElement,setTriggerValue}){
  let root=parentElement.querySelector('#satellite-lens');
  if(!root) return;
  // Keep DOM nodes, queued File objects and promises across component reruns.
  const previous=window.__satelliteLensTrialRoot;
  if(previous && previous!==root && previous.__slBridge){
    root.replaceWith(previous);root=previous;
  }
  window.__satelliteLensTrialRoot=root;
  if(root.__slBridge){
    root.__slBridge.update(data,setTriggerValue);return;
  }
  const bridge=createBridge();root.__slBridge=bridge;
  bridge.update(data,setTriggerValue);
  initSatellite(root,bridge);
  if(!window.lucide && !document.getElementById('sl-lucide-loader')){
    const script=document.createElement('script');script.id='sl-lucide-loader';
    script.src='https://unpkg.com/lucide@0.456.0/dist/umd/lucide.min.js';
    script.onload=()=>window.lucide?.createIcons({attrs:{width:16,height:16}});
    document.head.appendChild(script);
  }
}
