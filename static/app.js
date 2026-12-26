const $=id=>document.getElementById(id);
const colors=["#b8ed78","#e8a86a","#9bbef9","#d4a6e9","#75d6bc","#eb8f92","#e0c987","#9bd0d8","#ad9ae8","#a8c6a2","#d7a3ab","#8faadc"];
const labels={low_band:"Low band",transients:"Transients",tonal:"Tonal remainder",drums:"Drums",bass:"Bass",vocals:"Vocals",piano:"Piano",ac_guitar:"Acoustic guitar",e_guitar:"Electric guitar",wind:"Wind",pitched_perc:"Pitched percussion",keys:"Keys",sitar:"Sitar",sfx:"Sound effects",strings:"Strings"};
const modelLabels={dsp:"DSP baseline",deformer_s:"DeFormer-S",deformer_m:"DeFormer-M",adaptive:"Adaptive routing",cloud_bundle:"GPU result"};
let config=null, selected=null, job=null, busy=false, ctx=null, audioBuffers=null, originalBuffer=null, sources=[], gainNodes=[], playing=false, offset=0, started=0, generation=0, solo=-1, inLoad=false;
const fmt=s=>Math.floor(s/60)+":"+String(Math.floor(s%60)).padStart(2,"0");
const safeText=(id,v)=>$(id).textContent=v;
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function json(url,options){const r=await fetch(url,options);const data=await r.json();if(!r.ok)throw Error(data.detail||"Request failed");return data;}
function fail(message){$("error").hidden=false;safeText("error",message);}
function status(message){safeText("audioStatus",message);}
const isBundle=f=>!!f&&(/\.zip$/i.test(f.name)||f.type==="application/zip");
const bundleMode=()=>$("model").value==="cloud_bundle";
function refreshButtons(){$("run").disabled=!selected||busy||isBundle(selected)!==bundleMode();}
function setFile(file){
 if(!file||busy)return;
 selected=file;
 if(isBundle(file))$("model").value="cloud_bundle";
 else if(bundleMode())$("model").value="dsp";
 safeText("fileLabel",file.name);$("error").hidden=true;refreshMode();
}
$("file").onchange=e=>setFile(e.target.files[0]);
for(const ev of ["dragover","dragenter"])$("drop").addEventListener(ev,e=>{e.preventDefault();$("drop").classList.add("drag");});
for(const ev of ["dragleave","drop"])$("drop").addEventListener(ev,e=>{e.preventDefault();$("drop").classList.remove("drag");});
$("drop").addEventListener("drop",e=>setFile(e.dataTransfer.files[0]));
const notes={dsp:"CPU baseline estimates tonal, low-band and transient components; it does not identify instruments.",deformer_s:"Official 46M-parameter DeFormer checkpoint; produces all 12 instrument-family estimates.",deformer_m:"Official 152.5M-parameter checkpoint; higher compute requirements.",adaptive:"Experimental spectral-entropy routing between S and M; not validated for separation quality.",cloud_bundle:"Open the GPU notebook, separate your recording there, and import its ZIP here. No recording is uploaded automatically."};
function refreshMode(){
 const mode=$("model").value, bundle=bundleMode();
 safeText("modelNote",notes[mode]);
 $("file").accept=bundle?".zip,application/zip":"audio/*,.wav,.mp3,.flac,.m4a,.ogg,.aiff,.zip";
 safeText("fileHint",bundle?"Audial session ZIP · 12 stems · up to 60 s":"WAV, MP3, FLAC, M4A · 100 MB · 3 min");
 $("run").textContent=bundle?"Import twelve stems ↗":"Separate audio ↗";
 if(selected&&isBundle(selected)!==bundle){selected=null;$("file").value="";safeText("fileLabel",bundle?"Choose or drop result ZIP":"Choose or drop a recording");}
 else if(!selected)safeText("fileLabel",bundle?"Choose or drop result ZIP":"Choose or drop a recording");
 refreshButtons();
}
$("model").onchange=refreshMode;
json("/api/config").then(c=>{config=c;for(const o of $("model").options)o.disabled=!c.models[o.value];
 safeText("gpuState",c.models.deformer_s||c.models.deformer_m?"Neural checkpoint configured · runtime not yet tested":"Direct neural runtime not configured · notebook import ready");
 refreshMode();
}).catch(e=>fail(e.message));
function progress(p,stage){$("progress").hidden=false;$("progressBar").style.width=Math.round(100*p)+"%";safeText("stage",stage+" · "+Math.round(100*p)+"%");}
function wave(el,peaks){el.replaceChildren();const maximum=Math.max(...peaks,0.00001);for(const val of peaks){const i=document.createElement("i");i.style.height=Math.max(2,100*val/maximum)+"%";el.append(i);}}
function clearAudio(){generation++;stopSources();playing=false;offset=0;audioBuffers=null;originalBuffer=null;gainNodes=[];solo=-1;$("play").textContent="▶";$("original").checked=false;}
$("run").onclick=async()=>{
 if(!selected||busy)return;
 busy=true;refreshButtons();$("file").disabled=true;$("model").disabled=true;$("error").hidden=true;
 let oldId=job?.id,newId=null;
 try{
  const importing=bundleMode(), limit=importing?(config?.bundle_max_bytes||277*1024*1024):100*1024*1024;
  if(isBundle(selected)!==importing)throw Error("Select the matching import mode for this file.");
  if(selected.size>limit)throw Error("Selected file exceeds the upload size limit.");
  clearAudio();job=null;$("timeline").hidden=true;$("empty").hidden=false;$("report").disabled=true;
  safeText("sessionName","Processing recording…");safeText("stemCount","PROCESSING");
  for(const id of ["entropy","centroid","rms","flux","engine","elapsed","rtf","residual"])safeText(id,"—");
  safeText("analysisTag","AWAITING RESULT");safeText("timingLabel","Processing time");safeText("rtfLabel","Real-time factor");
  safeText("provenanceNote","Residual measures mixture consistency, not stem accuracy.");
  progress(0,"Uploading");
  if(oldId)await fetch("/api/jobs/"+oldId,{method:"DELETE"}).catch(()=>{});
  let {id}=await json("/api/jobs?backend="+encodeURIComponent($("model").value)+"&filename="+encodeURIComponent(selected.name),{method:"POST",body:selected,headers:{"Content-Type":"application/octet-stream"}});
  newId=id;
  for(;;){
   const data=await json("/api/jobs/"+id);
   progress(data.progress,data.stage);
   if(data.status==="error")throw Error(data.error);
   if(data.status==="done"){job=data;showJob();break;}
   await sleep(700);
  }
 }catch(e){
  fail(e.message);safeText("sessionName","Untitled recording");safeText("stemCount","NO TRACKS");
  if(newId)await fetch("/api/jobs/"+newId,{method:"DELETE"}).catch(()=>{});
 }finally{busy=false;$("file").disabled=false;$("model").disabled=false;refreshButtons();}
};
function showJob(){
 $("empty").hidden=true;$("timeline").hidden=false;
 $("report").disabled=false;safeText("sessionName",job.filename);safeText("stemCount",job.tracks.length+(job.backend==="dsp"?" COMPONENTS":" STEMS"));
 safeText("analysisTag","MEASURED");safeText("entropy",job.features.spectral_entropy.toFixed(3));safeText("centroid",Math.round(job.features.centroid_hz)+" Hz");safeText("rms",job.features.rms_dbfs.toFixed(1)+" dB");safeText("flux",job.features.spectral_flux.toFixed(3));
 const imported=job.execution==="imported_bundle";
 safeText("engine",(modelLabels[job.backend]||job.backend)+(imported?" · imported":""));safeText("elapsed",job.elapsed.toFixed(2)+" s");safeText("rtf",job.real_time_factor.toFixed(3)+" ×");safeText("residual",job.reconstruction_error_dbfs.toFixed(1)+" dBFS");
 safeText("timingLabel",imported?"Reported inference":"Processing time");safeText("rtfLabel",imported?"Reported RTF":"Real-time factor");
 safeText("provenanceNote",imported?"Bundle integrity checked; model provenance and inference time are producer-reported. Residual is not stem accuracy.":"Residual measures mixture consistency, not stem accuracy.");
 $("seek").max=job.duration;$("seek").value=0;$("duration").textContent="/ "+fmt(job.duration);safeText("clock","0:00");
 wave($("originalWave"),job.original.peaks);
 $("tracks").replaceChildren();
 job.tracks.forEach((t,i)=>{
 t.gain=1;t.muted=false;
 const row=document.createElement("div");row.className="track";row.id="track"+i;row.style.setProperty("--track",colors[i%colors.length]);
 row.innerHTML='<div><div class="track-name"><span class="track-dot"></span><span></span></div><div class="track-controls"><button type="button" title="Solo">S</button><button type="button" title="Mute">M</button></div></div><div class="wave"></div><div class="gain"><input type="range" min="0" max="200" value="100" aria-label="Track gain"><small>100%</small></div><a class="download" title="Download this WAV" download>↓</a>';
 row.querySelector(".track-name span:last-child").textContent=labels[t.name]||t.name;
 const [s,m]=row.querySelectorAll("button");
 s.onclick=()=>{solo=solo===i?-1:i;updateGains();};
 m.onclick=()=>{t.muted=!t.muted;updateGains();};
 const slider=row.querySelector("input");slider.oninput=()=>{t.gain=Number(slider.value)/100;updateGains();};
 const a=row.querySelector("a");a.href=t.url;a.download=t.name+".wav";
 wave(row.querySelector(".wave"),t.peaks);$("tracks").append(row);
 });
 updateGains();status(job.backend==="dsp"?"DSP components are approximate signal categories, not instrument stems.":imported?"Imported twelve aligned stems. The archive reports DeFormer; listen for source bleed or absent instruments.":"Pretrained DeFormer stems. Separation quality depends on the recording.");
}
function value(i){const t=job.tracks[i];return t.muted||(solo>=0&&solo!==i)?0:t.gain;}
function updateGains(){
 if(!job)return;
 job.tracks.forEach((t,i)=>{
  const r=$("track"+i);if(!r)return;
  r.classList.toggle("off",value(i)===0);
  const [s,m]=r.querySelectorAll("button");s.classList.toggle("active",solo===i);m.classList.toggle("active",t.muted);
  r.querySelector("input").value=Math.round(t.gain*100);r.querySelector(".gain small").textContent=Math.round(t.gain*100)+"%";
  if(gainNodes[i]&&ctx)gainNodes[i].gain.setTargetAtTime(value(i),ctx.currentTime,.015);
 });
}
async function decode(url){const r=await fetch(url);if(!r.ok)throw Error("Could not load audio track");return ctx.decodeAudioData(await r.arrayBuffer());}
async function prepare(){
 if(!job)throw Error("No recording.");
 if(!ctx)ctx=new (window.AudioContext||window.webkitAudioContext)();
 await ctx.resume();
 if(audioBuffers&&originalBuffer)return;
 const current=job;
 status("Loading audio buffers…");
 const buffers=await Promise.all(current.tracks.map(t=>decode(t.url)));
 const original=await decode(current.original.url);
 if(current!==job)throw Error("Session changed.");
 audioBuffers=buffers;originalBuffer=original;
}
function stopSources(){for(const s of sources){try{s.stop();}catch{}try{s.disconnect();}catch{}}sources=[];gainNodes=[];}
function position(){return playing?Math.max(offset,Math.min(job.duration,offset+(ctx.currentTime-started))):offset;}
function halt(at=position()){stopSources();playing=false;offset=Math.max(0,Math.min(job?.duration||0,at));$("play").textContent="▶";}
function start(){
 if(!job||!audioBuffers)return;
 if(offset>=job.duration-.03)offset=0;
 stopSources();
 const when=ctx.currentTime+.04;
 if($("original").checked){const s=ctx.createBufferSource();s.buffer=originalBuffer;s.connect(ctx.destination);s.start(when,offset);sources.push(s);}
 else audioBuffers.forEach((buf,i)=>{const s=ctx.createBufferSource(),g=ctx.createGain();s.buffer=buf;g.gain.value=value(i);s.connect(g).connect(ctx.destination);s.start(when,offset);sources.push(s);gainNodes[i]=g;});
 started=when;playing=true;$("play").textContent="Ⅱ";status($("original").checked?"Playing original recording":"Playing current mix");
}
$("play").onclick=async()=>{
 if(!job||inLoad)return;
 if(playing){halt();return;}
 inLoad=true;const g=generation;
 try{await prepare();if(g===generation)start();}
 catch(e){status("Playback error: "+e.message);}
 finally{inLoad=false;}
};
$("stop").onclick=()=>{halt(0);$("seek").value=0;safeText("clock","0:00");};
$("seek").oninput=()=>{const was=playing;halt(Number($("seek").value));if(was)start();safeText("clock",fmt(offset));};
$("original").onchange=()=>{if(playing){halt();start();}};
$("reset").onclick=()=>{if(!job)return;solo=-1;job.tracks.forEach(t=>{t.gain=1;t.muted=false;});updateGains();};
function tick(){if(job&&playing){const t=position();if(t>=job.duration-.02)halt(job.duration);$("seek").value=Math.max(0,t);safeText("clock",fmt(Math.max(0,t)));}requestAnimationFrame(tick);}tick();
function downloadBlob(blob,name){const u=URL.createObjectURL(blob);const a=document.createElement("a");a.href=u;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),1000);}
$("report").onclick=()=>{if(!job)return;const report={...job,tracks:job.tracks.map(({name,rms_dbfs,gain,muted})=>({name,rms_dbfs,gain,muted})),original:undefined};downloadBlob(new Blob([JSON.stringify(report,null,2)],{type:"application/json"}),"audial-analysis.json");};
function wavBlob(channels,sr){
 const n=channels[0].length,c=channels.length;let peak=0;for(const ch of channels)for(const v of ch)peak=Math.max(peak,Math.abs(v));const scale=peak>0.98?.98/peak:1;
 const data=new ArrayBuffer(44+n*c*2),v=new DataView(data);const str=(o,s)=>{for(let i=0;i<s.length;i++)v.setUint8(o+i,s.charCodeAt(i));};
 str(0,"RIFF");v.setUint32(4,data.byteLength-8,true);str(8,"WAVE");str(12,"fmt ");v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,c,true);v.setUint32(24,sr,true);v.setUint32(28,sr*c*2,true);v.setUint16(32,c*2,true);v.setUint16(34,16,true);str(36,"data");v.setUint32(40,n*c*2,true);
 for(let i=0;i<n;i++)for(let j=0;j<c;j++)v.setInt16(44+(i*c+j)*2,Math.round(Math.max(-1,Math.min(1,channels[j][i]*scale))*32767),true);
 return {blob:new Blob([data],{type:"audio/wav"}),scale};
}
$("export").onclick=async()=>{
 if(!job||inLoad)return;inLoad=true;$("export").disabled=true;
 try{
  await prepare();const n=audioBuffers[0].length,sr=audioBuffers[0].sampleRate;
  const out=[new Float32Array(n),new Float32Array(n)];
  for(const [i,b] of audioBuffers.entries())for(let ch=0;ch<2;ch++){const source=b.getChannelData(Math.min(ch,b.numberOfChannels-1));for(let k=0;k<Math.min(n,source.length);k++)out[ch][k]+=source[k]*value(i);}
  const {blob,scale}=wavBlob(out,sr);downloadBlob(blob,"audial-mix.wav");status(scale<1?"Mix exported; peak scaled to prevent clipping.":"Mix exported. Original toggle does not affect export.");
 }catch(e){status("Export failed: "+e.message);}finally{inLoad=false;$("export").disabled=false;}
};
