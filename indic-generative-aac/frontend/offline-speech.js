/* Explicit online/offline mode; shared preferences, profile-scoped IndexedDB speech pairs. */
(()=>{'use strict';const KEY='aac_access_v1',OWNER='aac_offline_owner_v1';let database,saves=0,generation=0;
function settings(){const base={mode:'online',history:true,vibration:false,saveSpeech:true};try{const s={...base,...JSON.parse(localStorage.getItem(KEY)||'{}')};if(s.mode!=='offline')s.mode='online';return s}catch(_){return base}}   /* only 'online' or 'offline' is a connection mode: older versions of the access settings stored 'scan' / 'dwell' under this key */
function configure(patch){const next={...settings(),...patch};localStorage.setItem(KEY,JSON.stringify(next));window.dispatchEvent(new CustomEvent('aac-connection-change',{detail:next}));return next}
function open(){return database?Promise.resolve(database):new Promise((resolve,reject)=>{const r=indexedDB.open('indic_aac_offline_v1',1);r.onupgradeneeded=()=>{for(const store of['speech','sentences','history'])r.result.createObjectStore(store,{keyPath:'id'})};r.onsuccess=()=>resolve(database=r.result);r.onerror=()=>reject(r.error)})}
async function request(store,method,value){const db=await open();return new Promise((resolve,reject)=>{const tx=db.transaction(store,method==='get'||method==='getAll'?'readonly':'readwrite'),r=tx.objectStore(store)[method](value);r.onsuccess=()=>{if(method==='get'||method==='getAll')resolve(r.result)};r.onerror=()=>reject(r.error);tx.oncomplete=()=>resolve(r.result);tx.onerror=()=>reject(tx.error)})}
const textKey=(text,language)=>language+'|'+text.normalize('NFC').trim();const scope=owner=>owner||localStorage.getItem(OWNER)||'public';
function sentenceKey(payload){return JSON.stringify([payload.language,payload.act,!!payload.negation,payload.concept_ids,payload.entities])}
async function save(text,language,data,owner){if(!data.audio_b64)return;await request('speech','put',{id:scope(owner)+'|'+textKey(text,language),owner:scope(owner),text,language,audio_b64:data.audio_b64,audio_kind:data.audio_kind||'local_recording',sample_rate:data.sample_rate||24000,voice_id:data.voice_id||language,voice_source:data.voice_source||'default',saved_at:Date.now()});if(++saves%100===0)prune().catch(()=>{})}
async function get(text,language,owner){const own=await request('speech','get',scope(owner)+'|'+textKey(text,language));return own||await request('speech','get','public|'+textKey(text,language))}
async function rememberSentence(payload,data,owner){if(data.validated!==true)return;await request('sentences','put',{id:scope(owner)+'|'+sentenceKey(payload),data,saved_at:Date.now()})}
async function sentence(payload,owner){return(await request('sentences','get',scope(owner)+'|'+sentenceKey(payload)))?.data||null}
async function stats(owner){const all=await request('speech','getAll');const visible=all.filter(x=>['public',scope(owner)].includes(x.owner));return{pairs:visible.length,bytes:visible.reduce((sum,x)=>sum+Math.floor(x.audio_b64.length*.75),0)}}
/* A saved clip may be replayed only if it is a bundled recording or was made with the voice that is active now. */
const usable=(record,source)=>!!record&&!!record.audio_b64&&(record.audio_kind==='local_recording'||(record.voice_source||'default')===source);
/* Changing or deleting the personal voice makes this language's generated clips wrong: drop them (bundled recordings stay). */
async function purge(owner,language){const all=await request('speech','getAll');for(const x of all)if(x.owner===scope(owner)&&x.language===language&&x.audio_kind!=='local_recording')await request('speech','delete',x.id)}
/* Keep the newest 4,000 generated clips (about 150 MB); the oldest go first. */
async function prune(limit=4000){const all=(await request('speech','getAll')).filter(x=>x.audio_kind!=='local_recording').sort((a,b)=>(b.saved_at||0)-(a.saved_at||0));for(const x of all.slice(limit))await request('speech','delete',x.id)}
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
/* Download the speech of words that are on screen while the user is idle, one at a time, so a tap plays from the browser at once.
   Low priority: the server answers 429 while the user is speaking, and the download then waits. A newer call replaces an older one. */
async function prefetch(texts,language,owner,source,onProgress=()=>{}){
 const run=++generation,list=[...new Set((texts||[]).map(t=>String(t||'').normalize('NFC').trim()).filter(Boolean))],state={total:list.length,done:0,downloaded:0,skipped:0};
 for(const text of list){
  let tries=0;
  while(run===generation){
   const conf=settings();
   if(conf.mode==='offline'||conf.saveSpeech===false||navigator.onLine===false||navigator.connection?.saveData)return state;
   if(document.hidden){await sleep(3000);continue}
   try{
    if(usable(await get(text,language,owner),source)){state.skipped++;break}
    const res=await fetch('/api/tts',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text,language,voice_id:language,priority:'low'})});
    if(res.status===429){await sleep(3000);continue}
    if(!res.ok)break;
    const data=await res.json();
    if(['indicf5','f5tts','local_recording'].includes(data.audio_kind)){await save(text,language,data,owner);state.downloaded++}
    break;
   }catch(_){await sleep(4000);if(++tries>3)break}
  }
  if(run!==generation)return state;
  state.done++;onProgress({...state});
 }
 return state;
}
function cancelPrefetch(){generation++}
async function install(owner,progress=()=>{}){
 if(owner)localStorage.setItem(OWNER,owner);
 await window.AACPlayback.provision();
 const bank=await fetch('/static/demo/sentences.json').then(r=>{if(!r.ok)throw Error('Recorded sentence pack missing');return r.json()}),quick=await fetch('/static/quick-pack.json').then(r=>r.json());
 const clips=[...bank.map(x=>({...x,audio:'/static/demo/'+x.audio})),...quick.phrases];let done=0;
 for(const item of clips){const r=await fetch(item.audio);if(!r.ok)throw Error('Missing recording: '+item.audio);const raw=new Uint8Array(await r.arrayBuffer());if(item.sha256){const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',raw))).map(x=>x.toString(16).padStart(2,'0')).join('');if(hash!==item.sha256)throw Error('Recording verification failed: '+item.audio)}let binary='';for(const byte of raw)binary+=String.fromCharCode(byte);await save(item.text,item.language,{audio_b64:btoa(binary),audio_kind:'local_recording'},'public');progress(++done,clips.length)}
 return stats(owner);
}
async function record(event,owner){if(!settings().history)return;const item={...event,id:crypto.randomUUID(),owner:scope(owner),created_at:Date.now()/1000};await request('history','put',item)}
async function history(owner,language){return(await request('history','getAll')).filter(x=>x.owner===scope(owner)&&x.language===language).sort((a,b)=>b.created_at-a.created_at).slice(0,50)}
window.AACOffline={settings,configure,save,get,usable,purge,prefetch,cancelPrefetch,rememberSentence,sentence,install,stats,scope,record,history,forgetOwner:()=>localStorage.removeItem(OWNER)};
})();
