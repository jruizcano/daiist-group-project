"use strict";
const $ = id => document.getElementById(id);
function node(tag, value = "", cls = "") {
  const element = document.createElement(tag);
  element.textContent = value;
  if (cls) element.className = cls;
  return element;
}
const statusNames = {ask:"Follow-up", complete:"Priced", review:"Human review", out_of_scope:"Outside scope", error:"Service error"};
const fields = {type:"Garment type",brand:"Brand",cut:"Fit",pilling:"Pilling (1–5)",holes:"Holes",stains:"Stains"};
const featureNames = {photo_count:"Photo count",mean_side_confidence:"CLIP side confidence"};
const modelNames = {gemini:"Gemini",openai:"OpenAI",clip:"Local CLIP"};
const custom = {id:"custom",title:"Your garment",note:"",photos:[],roles:{},answers:{}};
const state = {catalog:[],keys:{},item:null,photos:[],index:0,turn:null,busy:false,mode:"setup",totals:{},seen:new Set(),
  developer:false, vision:null, pricing:null, question:null, answers:[], activity:"", monitorData:null, signal:"review"};
const selected = name => document.querySelector('input[name="'+name+'"]:checked').value;
const isCustom = () => state.item?.id === "custom";
const number = v => Number(v).toLocaleString();
const clock = v => new Date(v).toLocaleTimeString([], {hour:"2-digit",minute:"2-digit"});
const stamp = v => new Date(v).toLocaleString([], {month:"short",day:"numeric",hour:"2-digit",minute:"2-digit"});
const show = (id, yes) => { $(id).hidden = !yes; };
const paging = new Map();
function paginate(container, items, size, names=null) {
  const bar=$(container), [prev,readout,next]=bar.children;
  const count=Math.ceil(items.length/size);
  const page=Math.min(paging.get(container)||0,Math.max(0,count-1));
  paging.set(container,page);
  items.forEach((item,i)=>{item.hidden=Math.floor(i/size)!==page;});
  bar.hidden=count<2;prev.disabled=page===0;next.disabled=page+1>=count;
  readout.textContent=(names?.[page] ? names[page]+" · " : "")+(page+1)+" / "+count;
  function move(delta){paging.set(container,page+delta);paginate(container,items,size,names);}
  prev.onclick=()=>move(-1);next.onclick=()=>move(1);
}
function openPage(name,focus=false){
  const tab=$("tab-"+name),group=tab.parentElement;
  if(state.developer){
    for(const id of ["assessment","history"]){
      const panel=$("page-"+id);
      panel.hidden=false;panel.setAttribute("role","region");
      panel.setAttribute("aria-label",id==="assessment"?"Garment assessment":"Conversation");
      panel.removeAttribute("aria-labelledby");
    }
    return;
  }
  for(const other of group.querySelectorAll('[role="tab"]')){
    const active=other===tab;
    other.setAttribute("aria-selected",String(active));other.tabIndex=active?0:-1;
    const panel=$(other.getAttribute("aria-controls"));
    panel.hidden=!active;panel.setAttribute("role","tabpanel");panel.removeAttribute("aria-label");
    panel.setAttribute("aria-labelledby",other.id);
  }
  if(focus)tab.focus();
}
for(const bar of document.querySelectorAll('[role="tablist"]')){
  bar.addEventListener("click",e=>{const tab=e.target.closest('[role="tab"]');if(tab)openPage(tab.dataset.page);});
  bar.addEventListener("keydown",e=>{
    const tabs=[...bar.children].filter(t=>t.checkVisibility()),i=tabs.indexOf(document.activeElement);
    if(i<0||!["ArrowLeft","ArrowRight","Home","End"].includes(e.key))return;
    e.preventDefault();const n=e.key==="Home"?0:e.key==="End"?tabs.length-1:(i+(e.key==="ArrowRight"?1:-1)+tabs.length)%tabs.length;
    openPage(tabs[n].dataset.page,true);
  });
}
function openPillingGuide(){ $("pillingGuide").showModal(); }
function guideButton(){const b=node("button","ⓘ","info-dot");b.type="button";b.setAttribute("aria-label","See pilling grade photos");b.setAttribute("aria-haspopup","dialog");b.onclick=openPillingGuide;return b;}
function smallPane(photos){
  $("page-assessment").classList.toggle("show-photos",photos);
  $("phonePhotos").setAttribute("aria-pressed",String(photos));$("phoneAssessment").setAttribute("aria-pressed",String(!photos));
}
function statePill(text, kind="") { $("runState").textContent=text; $("runState").dataset.kind=kind; }
function errorText(id, text="") { $(id).textContent=text; show(id,Boolean(text)); }
async function getJSON(path) {
  const response = await fetch(path,{cache:"no-store"});
  if (!response.ok) throw Error("The studio could not load "+path+". Refresh to retry.");
  return response.json();
}
function controls() {
  const locked=state.mode!=="setup";
  for (const input of document.querySelectorAll(".engine-grid input,#note,#auto")) input.disabled=locked||state.busy;
  $("switchCase").disabled=state.busy;
  $("answer").disabled=$("finish").disabled=state.busy;
  $("fileInput").disabled=$("viewChoice").disabled=state.busy;
  $("removePhoto").disabled=state.busy||!state.photos.length||Boolean(state.photos[state.index]?.id);
  show("viewEditor", state.photos.length>0 && (isCustom() && state.mode==="setup" || state.mode==="live" && !state.busy));
  show("customUploads",isCustom() && ["setup","live"].includes(state.mode));
  const provider=selected("provider"), classifier=selected("classifier");
  if(state.mode!=="saved"){
    $("stageVision").textContent=classifier==="clip"?"Local CLIP":"OpenAI vision";
    $("stageIntake").textContent=modelNames[provider];
  }
  $("privacy").textContent=classifier==="clip"?"Photos stay on this computer. The intake agent receives text and visual findings.":"Garment photos are sent to OpenAI for classification. CatBoost prices the garment locally.";
  show("photoNotice",!state.developer && classifier==="openai");
  const missing=[...new Set([provider,...(classifier==="openai"?["openai"]:[])])].filter(p=>!state.keys[p]);
  errorText("keyNote",missing.length?(state.developer?"Key unavailable: "+missing.map(p=>p==="gemini"?"GEMINI_API_KEY":"OPEN_AI_KEY").join(", ")+". Set it in the server environment and restart.":"The assessment service is unavailable."):"");
  $("run").disabled=locked||state.busy||!!missing.length||!state.photos.length;
  const done=["saved","done"].includes(state.mode);
  const step=done?2:state.mode==="setup"?0:1;
  document.querySelectorAll(".journey li").forEach((el,i)=>{if(i===step)el.setAttribute("aria-current","step");else el.removeAttribute("aria-current");});
  $("purpose").textContent=state.developer?(state.item?.title||"Garment assessment")+(isCustom()?" · Personal upload":" · Station 3 garment "+(state.item?.id||"")):done?"Your assessment is ready. Review the decision and the details behind it.":state.mode==="setup"?"Get a suggested asking price in SEK from two garment photos and a short seller interview.":"Answer the current question to complete your garment assessment.";
  show("runSettings",state.mode==="setup");show("setupLive",!state.busy&&state.mode!=="setup");
  if(state.developer)renderSummary();
  show("pillingHelp",state.mode==="live" && (state.question?.topic==="pilling" || /\bpill(?:ing|s)\b/i.test(state.question?.text||"")));
  const prompt=state.mode==="live" && !state.busy && state.turn?.status==="ask" &&
    state.turn.message.match(/^Is photo (\d+) the front or the back\? For a front\/back pair/);
  show("pairChoices",!!prompt);
  if(prompt)for(const button of $("pairChoices").children){
    const line="Photo "+prompt[1]+" is the "+button.dataset.side;
    button.textContent=line;
    button.onclick=()=>{$("reply").value=line+".";live(false);};
  }
}
function photoLabel(p,i) {
  const role = p.role && p.role !== "auto" ? p.role : p.hint;
  return role ? "Photo "+(i+1)+" · "+role.replaceAll("_"," ") : "Photo "+(i+1);
}
function photoDisplay() {
  const p=state.photos[state.index], has=Boolean(p);
  show("zoom",has);show("blankPhoto",!has);$("thumbs").replaceChildren();
  if(has) {
    $("hero").src=p.url;$("hero").alt=state.item.title+", "+photoLabel(p,state.index);
    $("viewName").textContent=photoLabel(p,state.index);$("photoCount").textContent=(state.index+1)+" / "+state.photos.length;
    $("viewChoice").value=p.role||"auto";
  } else { $("hero").removeAttribute("src");$("viewName").textContent="";$("photoCount").textContent=""; }
  state.photos.forEach((v,i)=>{
    const b=node("button"),img=node("img");img.src=v.url;img.alt="";
    b.setAttribute("aria-label",photoLabel(v,i));b.setAttribute("aria-pressed",String(i===state.index));b.append(img);
    b.onclick=()=>{state.index=i;photoDisplay();};$("thumbs").append(b);
  });controls();
}
function event(title, message="") {
  const li=node("li");li.append(node("strong",title),node("span",message));$("events").prepend(li);
  $("eventCount").textContent=$("events").children.length+" events";
}
function progress(stage, complete=false) {
  const steps=document.querySelectorAll(".steps>div");
  steps.forEach((element,i)=>{
    element.dataset.progress=stage<0?"":i<stage?"done":i===stage?(complete?"done":"active"):(complete?"skipped":"");
  });
}
function choose(item) {
  state.item=item;state.turn=null;state.mode="setup";state.busy=false;state.seen=new Set();state.didRoles=false;
  state.totals={tokens:0,seconds:0,cost:0,turns:0,usage:{},stage_seconds:{}};state.photos=item.photos.map(url=>({url,role:"auto"}));
  const front=Object.entries(item.roles).find(([,v])=>v==="front");
  state.index=front?Number(front[0].slice(1))-1:0;
  $("caseLabel").textContent=isCustom()?"Personal upload":"Case "+item.id;
  $("garmentTitle").textContent=item.title;$("garmentMeta").textContent=isCustom()?"JPG, PNG or WebP · up to eight photos":"Station 3 collection · "+item.photos.length+(item.photos.length===1?" photograph":" photographs");
  state.vision=null;state.pricing=null;state.question=null;state.answers=[];state.activity="";state.rawError="";
  document.querySelector(".assessment").classList.remove("priced-result","archived-result");
  $("emptyHistory").textContent="Your questions and replies will appear here when the interview starts.";
  paging.clear();openPage("assessment");smallPane(isCustom());
  $("openingHelp").textContent=isCustom()?"Add a front and back photo of one garment. Mention the brand or wear you already know about.":"This sample includes photos and a seller’s note. Select Assess garment to try the interview, or choose a garment to upload your own.";
  $("dialogue").replaceChildren();show("conversation",false);show("emptyHistory",true);
  $("visionPanel").replaceChildren(node("p","Start an assessment to see how the photos were classified.","hint"));
  $("pricePanel").replaceChildren(node("p","A priced assessment shows how each field affects the suggested band.","hint"));
  $("questionPanel").replaceChildren();
  $("note").value=item.note;$("auto").checked=false;show("autoWrap",!isCustom());show("saved",!isCustom());
  $("eventCount").textContent="";$("events").replaceChildren();
  statePill("Ready");progress(-1);show("setup",true);show("inRun",false);show("answerBox",false);show("decision",false);
  show("rating",false);show("runActions",false);show("fallback",false);
  $("like").removeAttribute("aria-pressed");$("dislike").removeAttribute("aria-pressed");$("voteStatus").textContent="";
  $("reply").value="";errorText("runError");photoDisplay();
}
function populatePicker() {
  $("choices").replaceChildren();
  for(const item of [...state.catalog,custom]){
    const btn=node("button","","choice"), labels=node("span");
    if(item.photos.length){const img=node("img");img.alt="";img.src=item.photos[item.id==="G11"?1:0];btn.append(img);}
    else btn.append(node("span","＋","choice-icon"));
    labels.append(node("strong",item.title),node("small",item.id==="custom"?"Upload your own photos":item.id+" · "+item.photos.length+(item.photos.length===1?" photo":" photos")));
    btn.append(labels);btn.onclick=()=>{
      const replay=state.developer&&state.mode==="saved"&&item.saved;
      $("picker").close();choose(item);if(replay)savedRun();
    };$("choices").append(btn);
  }
}
async function prepareFile(file) {
  if(!["image/jpeg","image/png","image/webp"].includes(file.type))throw Error("Choose a JPG, PNG or WebP photo.");
  const bitmap=await createImageBitmap(file);
  try {
    const scale=Math.min(1,1440/Math.max(bitmap.width,bitmap.height)),canvas=document.createElement("canvas");
    canvas.width=Math.max(1,Math.round(bitmap.width*scale));canvas.height=Math.max(1,Math.round(bitmap.height*scale));
    const ctx=canvas.getContext("2d");ctx.fillStyle="white";ctx.fillRect(0,0,canvas.width,canvas.height);ctx.drawImage(bitmap,0,0,canvas.width,canvas.height);
    return {url:canvas.toDataURL("image/jpeg",.88),role:"auto"};
  } finally {bitmap.close();}
}
async function uploadValue(p) {
  if(p.url.startsWith("data:"))return p.url.split(",")[1];
  const response=await fetch(p.url);if(!response.ok)throw Error("The case photograph could not be loaded.");
  const blob=await response.blob();
  return new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result.split(",")[1]);reader.onerror=()=>reject(Error("The photograph could not be read."));reader.readAsDataURL(blob);});
}
async function sendTurn(payload){
  const response=await fetch("/api/intake",{method:"POST",headers:{"Content-Type":"application/json","Accept":"application/x-ndjson"},body:JSON.stringify(payload)});
  if(!response.ok){let message="Intake service returned HTTP "+response.status;try{message=(await response.json()).error||message;}catch{}throw Error(message);}
  const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer="",result;
  function consume(line){if(!line.trim())return;const entry=JSON.parse(line);
    if(entry.kind==="error")throw Error(entry.value.error);
    if(entry.kind==="result")result=entry.value;
    if(entry.kind==="diagnostic"){
      state[entry.value.stage]=entry.value.details;
      renderInspector();
    }
    if(entry.kind==="activity"){const title=entry.value.title;event(title,entry.value.message);state.activity=entry.value.message;
      $("runDescription").textContent=state.developer?state.activity:"Checking the garment details…";
      if(["Photo check","View assessment","Model setup","Paired views"].includes(title))progress(0);
      if(["Gemini assessment","OpenAI assessment","Intake check","Waiting for you"].includes(title))progress(1);
      if(title==="Pricing")progress(2);
    }
  }
  try{while(true){const {done,value}=await reader.read();if(done)break;buffer+=value;const lines=buffer.split("\n");buffer=lines.pop();lines.forEach(consume);}consume(buffer);}
  finally{reader.releaseLock();}
  if(!result)throw Error("The connection ended before a decision arrived.");return result;
}
function addTurnMetrics(data){
  const totals=state.totals;
  totals.turns++;totals.tokens+=data.tokens;totals.seconds+=data.latency_s;totals.cost+=data.cost_eur;
  for(const field of ["usage","stage_seconds"]){
    for(const [key,value] of Object.entries(data[field]||{}))totals[field][key]=(totals[field][key]||0)+value;
  }
}
function duration(seconds){
  if(!Number.isFinite(seconds))return "—";
  if(seconds>0&&seconds<0.1)return Math.max(1,Math.round(seconds*1000))+" ms";
  return seconds.toFixed(seconds<1?2:1)+" s";
}
function renderSummary(){
  const saved=state.mode==="saved", setup=state.mode==="setup",failed=state.mode==="error";
  const data=saved?state.item.saved:state.totals, measured=Boolean(data.turns);
  const result=saved?data:state.turn;
  const provider=saved?"gemini":selected("provider"), classifier=saved?"clip":selected("classifier");
  const cost=data.cost;
  const source=saved?"Saved evaluation":setup?"Live run setup":failed?"Interrupted · completed turns":"Live assessment";
  $("summarySource").textContent=source;
  $("summaryModels").textContent=(classifier==="clip"?"Local CLIP":"OpenAI vision")+" / "+modelNames[provider]+" / CatBoost";
  const outcome=failed?"Interrupted":result?.status==="complete"?result.price.band.replace(/(\d)-(\d)/,"$1–$2")+" SEK":result?.status?statusNames[result.status]:setup?"Ready":"In progress";
  const usage=data.usage||{}, stages=data.stage_seconds||{};
  const calls=Object.entries(usage).filter(([key])=>key.endsWith("_calls"));
  const listed=[
    ["Outcome",outcome],["Elapsed time",measured?duration(data.seconds):"—"],
    ["Tokens",measured?number(data.tokens):"—"],
    ["Est. API cost",measured?"€"+(cost===0?"0.00":cost.toFixed(6)):"—"],
    ["API calls",calls.length?String(calls.reduce((sum,[,n])=>sum+n,0)):"—"]
  ];
  const cells=$("metrics");
  if(!cells.childElementCount)for(const [label] of listed){
    const cell=node("div");cell.append(node("dt",label),node("dd"));cells.append(cell);
  }
  listed.forEach(([,value],i)=>{cells.children[i].lastChild.textContent=value;});
  $("traceMode").textContent=saved?"Recorded":setup?"Awaiting run":failed?"Partial":"Live";
  const stageValues=[stages.vision_and_intake_overhead==null?null:stages.vision_and_intake_overhead+(stages.openai_vision||0),stages[provider],stages.pricing];
  const total=stageValues.reduce((sum,s)=>sum+(s||0),0);
  const outcomeSkips=["review","out_of_scope"].includes(result?.status);
  const rows=document.querySelectorAll(".stage-card .steps>div");
  stageValues.forEach((seconds,i)=>{
    const row=rows[i];
    const waitingForPrice=i===2&&result?.status==="ask"&&!failed;
    row.querySelector("b").textContent=(i===2&&outcomeSkips)?"Skipped":waitingForPrice?"Pending":duration(seconds);
    row.querySelector(".duration-track i").style.width=(total&&seconds?Math.max(.7,100*seconds/total):0)+"%";
  });
  const receipt=$("runReceipt");receipt.replaceChildren();
  if(measured){
    const items=[];
    if(Number.isFinite(usage.input_tokens)&&Number.isFinite(usage.output_tokens))items.push(["Input / output tokens",number(usage.input_tokens)+" / "+number(usage.output_tokens)]);
    if(result?.request_id)items.push(["Request ID",result.request_id.slice(0,8)]);
    for(const [label,value] of items){const row=node("div");row.append(node("dt",label),node("dd",value));receipt.append(row);}
  }
}
function fieldSource(r, key, saved) {
  const ref = r.evidence?.[key]?.evidence;
  if(saved) return r.attributes?.[key] == null ? "Not recorded" : "Saved assessment";
  if(ref === "clip") return "Photo estimate";
  if(ref?.startsWith("n")) return "Seller’s note";
  if(ref?.startsWith("a")){
    const n=Number(ref.slice(1));
    return (state.answers[n-1] || "Seller reply")+" "+n;
  }
  return "Not supplied";
}
function sellerQuestion(message){
  return message.replace(/\bCLIP suggests\b/gi,"The photos suggest");
}
function addDialogue(label, text){
  const row=node("li");row.append(node("strong",label),node("span",text));
  $("dialogue").append(row);show("conversation",true);show("emptyHistory",false);
  displayHistory();
}
function displayHistory(){
  const items=[...$("dialogue").children];
  if(state.developer){items.forEach(el=>el.hidden=false);show("historyPager",false);}
  else{paging.set("historyPager",Math.max(0,Math.floor((items.length-1)/2)));paginate("historyPager",items,2);}
}
function scoreBar(label, fraction, cutoff){
  const row=node("div","","score-row"), track=node("div","","score-track"),fill=node("i");
  fill.style.width=(100*Math.max(0,Math.min(1,fraction)))+"%";track.append(fill);
  if(Number.isFinite(cutoff)){
    const gate=node("b");gate.style.left=cutoff+"%";gate.title="Threshold "+cutoff+"%";track.append(gate);
  }
  row.append(node("span",label),track,node("strong",(fraction*100).toFixed(1)+"%"));return row;
}
function renderInspector(){
  if(state.mode==="setup")return;
  if(state.mode==="live")controls();
  if(!state.developer)return;
  const v=state.vision,box=$("visionPanel");box.replaceChildren();
  if(!v){box.append(node("p","Waiting for the photo classifier…","hint"));}
  else {
    const clip=v.classifier==="clip", cutoffs=v.thresholds||{};
    box.append(node("p",v.views.length+" photo"+(v.views.length===1?"":"s")+" → "+(clip?"local CLIP":"OpenAI vision")+
      " → view labels and garment candidates for the interview.","hint"));
    for (const [i,view] of v.views.entries()){
      const card=node("div","","vision-card");
      card.append(node("strong","Photo "+(i+1)+" · "+view.used_view.replaceAll("_"," ")),
                  node("small",view.source==="user"?"Seller identified this view":view.source==="paired"?"Opposite side inferred from the two-photo pair":"Classifier output"));
      if(view.side_scores){
        card.append(scoreBar("Front",view.side_scores.front,cutoffs.side),scoreBar("Back",view.side_scores.back,cutoffs.side));
        if(Number.isFinite(view.label_score))card.append(scoreBar("Label close-up",view.label_score,cutoffs.label));
      }else if(view.observed){
        card.append(node("p","Observed: "+Object.entries(view.observed).filter(([,x])=>x!=="unknown").map(([k,x])=>k+" · "+x).join(" / "),"hint"));
      }
      box.append(card);
    }
    if(clip && v.thresholds)box.append(node("p","Threshold markers: "+cutoffs.side+"% for front/back and "+cutoffs.label+"% for a label close-up.","hint"));
    const clues=Object.entries(v.pricing_clues||{});
    if(clues.length){
      const inputs=node("section","","evidence-page");inputs.append(node("h4","Inputs to the interview"));box.append(inputs);
      for(const [field,clue] of clues){
        const label=(fields[field]||field)+" · "+clue.candidate;
        const row=node("div","","clue-row");
        row.append(node("strong",label),node("span",clue.accepted?"Accepted from photo":"Needs seller confirmation",clue.accepted?"good-chip":"ask-chip"));
        if(Number.isFinite(clue.score))row.append(scoreBar("Confidence",clue.score,cutoffs.attribute));
        inputs.append(row);
      }
    }else box.append(node("p","Paired garment suggestions require usable front and back views.","hint"));
    const extra=Object.entries(v.attribute_heads||{}).filter(([field])=>!["type","cut","pilling","stains"].includes(field));
    if(extra.length){
      const details=node("section","","evidence-page");details.append(node("h4","Other visual findings"));
      extra.forEach(([field,c])=>details.append(scoreBar(field.replaceAll("_"," ")+" · "+[].concat(c.candidate).join(", "),c.score)));
      box.append(details);
    }
  }
  const q=$("questionPanel");q.replaceChildren();
  if(state.question){
    q.append(node("h4","Current follow-up · "+modelNames[state.question.provider]),
      node("strong",(fields[state.question.topic]||"Photo view")+" needs clarification"),
      node("p",state.question.text,"quote"));
  }
  const panel=$("pricePanel");panel.replaceChildren();
  if(state.pricing){
    const p=state.pricing;panel.append(node("h4","What influenced the price?"),
      node("p","How much each supplied field changes the model’s probability of "+p.band+" SEK when compared with leaving that field unknown. Positive values support this band.","hint"));
    for(const c of p.changes){
      const line=node("div","","impact-row");line.append(node("span",fields[c.field]),node("strong",c.supplied?((c.delta>0?"+":"")+(100*c.delta).toFixed(1)+" pp"):"Unknown"));
      const track=node("div","","impact-track"),fill=node("i");fill.className=c.delta>=0?"plus":"minus";
      const max=Math.max(.01,...p.changes.map(x=>Math.abs(x.delta)));
      fill.style.width=(49*Math.abs(c.delta)/max)+"%";track.append(fill);line.append(track);panel.append(line);
    }
    const bands=node("section","","band-list");bands.append(node("h4","Probabilities for all price bands"));
    Object.entries(p.probabilities).forEach(([band,prob])=>bands.append(scoreBar(band+" SEK",prob)));panel.append(bands);
    panel.append(node("p","pp = percentage points. Each comparison changes one field independently; contributions do not add up to a price in SEK.","hint"));
  }else if(state.mode==="saved"){
    const saved=state.item.saved,band=saved.price?.band||saved.status;
    const display=value=>value==="review"?"Human review":value==="out_of_scope"?"Outside scope":value.replace(/(\d)-(\d)/,"$1–$2")+" SEK";
    if(saved.expected&&saved.baseline){
      const comparison=node("dl","","comparison");
      for(const [label,value] of [["Recorded outcome",band],["Expected outcome",saved.expected],["Manual baseline",saved.baseline]]){
        const row=node("div");row.append(node("dt",label),node("dd",display(value)));comparison.append(row);
      }
      panel.append(comparison);
    }
    panel.append(node("p",saved.price?saved.price.rule:"The garment was sent for review before pricing.","hint"));
  }else if(state.mode==="done"){
    panel.append(node("p","Pricing was skipped for this decision.","hint"));
  }else panel.append(node("p","The price model runs once the garment details are ready.","hint"));
}
function terminal(r,saved=false){
  state.mode=saved?"saved":"done";show("answerBox",false);show("decision",true);show("setup",false);show("inRun",true);
  const priced=r.status==="complete", label=statusNames[r.status]||r.status;
  statePill(saved?"Saved run":label,saved?"saved":r.status);progress(priced?2:1,true);
  document.querySelector(".assessment").classList.toggle("priced-result",priced);
  document.querySelector(".assessment").classList.toggle("archived-result",saved);
  $("runTitle").replaceChildren();
  if(priced)$("runTitle").append(node("span","Listing estimate","seller-only"),node("span","Garment record","developer-only"));
  else $("runTitle").textContent=label;
  $("runDescription").textContent=saved?"Recorded Gemini evaluation · "+state.item.id+" · "+r.turns+" "+(r.turns===1?"turn":"turns"):(priced?"Assessment complete. The seller sets the final asking price.":r.message);
  if(saved&&!priced)$("runDescription").textContent+=". The available photos did not establish both required views.";
  show("priceBox",priced);
  $("price").textContent=priced?r.price.band.replace(/(\d)-(\d)/,"$1–$2")+" SEK":"";
  $("midpoint").replaceChildren();
  if(priced)$("midpoint").append(node("span","Suggested starting price"),node("strong",r.price.amount+" SEK"));
  if(!$("dialogue").children.length)$("emptyHistory").textContent="The intake reached a decision without a follow-up question.";
  const box=$("attributes");box.replaceChildren();for(const [key,title] of Object.entries(fields)){
    const v=r.attributes?.[key];if(!priced&&!v)continue;
    const entry=node("div"),value=node("dd",Array.isArray(v)?v.join(", "):v??"Unknown");
    const term=node("dt",title);if(key==="pilling")term.append(guideButton());
    value.append(node("small",fieldSource(r,key,saved),"fact-source"));entry.append(term,value);box.append(entry);
  }
  show("runActions",true);show("rating",!saved);show("fallback",false);controls();renderInspector();
}
function savedRun(){
  const r=state.item.saved;if(!r||state.busy)return;
  openPage("assessment");smallPane(false);
  state.vision=r.vision;state.pricing=null;state.question=null;
  r.views.forEach((v,i)=>{if(state.photos[i])Object.assign(state.photos[i],{hint:v.used_view,role:"auto"});});
  photoDisplay();
  $("dialogue").replaceChildren();show("conversation",false);show("emptyHistory",true);
  errorText("runError");$("events").replaceChildren();$("traceMode").textContent="Saved Gemini evaluation";
  $("stageVision").textContent="Local CLIP";$("stageIntake").textContent="Gemini";
  event("Saved request",r.request_id);r.questions.forEach(q=>{
    if(q.seller_text_this_turn)addDialogue("Seller",q.seller_text_this_turn);
    if(q.view_corrections&&Object.keys(q.view_corrections).length){
      addDialogue("Seller · photo views",Object.entries(q.view_corrections).map(([id,side])=>"Photo "+id.replace(/^p/,"")+" · "+side).join(", "));
    }
    event("Seller follow-up",q.question);addDialogue("Recorded question",q.question);
  });
  event("Recorded decision",statusNames[r.status]);terminal(r,true);
}
function preparedReply(r){
  if(!state.didRoles && ["front","back"].includes(r.topic)&&Object.keys(state.item.roles).length){
    state.didRoles=true;return {roles:state.item.roles};
  }
  const text=state.item.answers[r.topic];
  if(text&&!state.seen.has(r.topic)){state.seen.add(r.topic);return {text};}
  return {finish:true};
}
async function live(first,finish=false){
  if(state.busy)return;
  if(!first&&!finish&&!$("reply").value.trim()&&!state.photos.some(p=>!p.id||p.role!=="auto")){
    errorText("runError","Enter a reply, correct a photo view, or finish with the details you have.");return;
  }
  state.busy=true;state.mode="live";controls();errorText("runError");show("setup",false);show("inRun",true);show("answerBox",false);show("runActions",false);
  $("traceMode").textContent="Live run";statePill("Running","busy");$("runTitle").textContent="Assessing garment";$("runDescription").textContent="Checking the garment details…";
  renderInspector();
  try {
    const photos=state.photos.filter(p=>!p.id);
    let update={text:first?$("note").value:$("reply").value,finish,
      roles:Object.fromEntries(state.photos.filter(p=>p.id&&p.role!=="auto").map(p=>[p.id,p.role])),
      photos:await Promise.all(photos.map(async p=>({data:await uploadValue(p),role:p.role})))};
    let scripted=false;
    while(true){
      if(update.text)event(first&&!state.turn?"Seller’s note":"Seller reply",update.text);
      if(Object.keys(update.roles||{}).length)event("Seller’s view correction",Object.entries(update.roles).map(([id,v])=>id+" "+v).join(" · "));
      const previous=state.turn;
      const r=await sendTurn({...update,inspect:true,session:previous?.session,turn:previous?.turn,provider:selected("provider"),classifier:selected("classifier")});
      if(previous){
        const reply=update.text?.trim();
        if(reply||update.finish)state.answers.push(scripted?"Demo reply":"Your reply");
        const label=scripted?"Demo reply":"Your reply";
        const content=reply||(update.finish?"Finish with these details":Object.entries(update.roles||{}).map(([k,v])=>k.replace("p","Photo ")+" · "+v).join(", "));
        if(content)addDialogue(label,content);
      }
      state.turn=r;addTurnMetrics(r.metrics);
      r.views.forEach((v,i)=>Object.assign(state.photos[i],{id:v.id,hint:v.hint,role:"auto"}));photoDisplay();
      if(r.status!=="ask"){state.question=null;terminal(r);break;}
      event("Follow-up",r.message);
      state.question={text:r.message,topic:r.topic,provider:selected("provider"), attributes:r.attributes};
      addDialogue("Question",sellerQuestion(r.message));renderInspector();
      if(state.developer&&!isCustom()&&$("auto").checked){
        if(r.turn>=14)throw Error("The case reached its guided turn limit. Restart with manual replies.");
        update=preparedReply(r);scripted=true;continue;
      }
      statePill("Your turn");$("runTitle").textContent="One more detail";$("runDescription").textContent=sellerQuestion(r.message);
      $("reply").value="";show("answerBox",true);show("runActions",true);break;
    }
  }catch(error){
    state.mode="error";statePill("Interrupted","error");$("runTitle").textContent="Assessment interrupted";
    state.rawError=error.message;$("runDescription").textContent="Your garment could not be assessed this time.";errorText("runError",state.developer?error.message:"Please try again in a moment.");
    event("Interrupted",error.message);show("runActions",true);show("fallback",!isCustom());
  }finally{state.busy=false;controls();if(!$("answerBox").hidden)$("reply").focus();}
}
async function feedback(value){
  if(!state.turn||state.mode!=="done")return;
  $("like").disabled=$("dislike").disabled=true;
  try{const response=await fetch("/api/feedback",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({session:state.turn.session,value})});
    if(!response.ok)throw Error("Could not save your rating.");$("voteStatus").textContent="Rating saved.";
    $("like").setAttribute("aria-pressed",String(value===1));$("dislike").setAttribute("aria-pressed",String(value===-1));
  }catch(e){$("voteStatus").textContent=e.message;}finally{$("like").disabled=$("dislike").disabled=false;}
}
function addRow(body,values){const row=node("tr");for(const value of values)row.append(node("td",value));body.append(row);}
function drawHistory(){
  const d=state.monitorData;if(!d)return;
  const rating=state.signal==="negative", chart=$("chart");chart.replaceChildren();
  $("reviewSignal").setAttribute("aria-pressed",String(!rating));$("ratingSignal").setAttribute("aria-pressed",String(rating));
  const values=d.history.filter(h=>(rating?h.negative:h.review)!=null);
  if(!values.length){
    chart.append(node("p",rating?"No seller ratings in the displayed hours.":"No requests logged yet.","empty-chart"),
      node("p",rating?"A seller can rate the final assessment. Unrated requests are excluded from this signal.":"Complete an assessment to start tracking quality.","hint"));return;
  }
  const plot=node("div","","timeplot"), axis=node("div","","time-axis");
  ["100%","50%","0%"].forEach(x=>axis.append(node("span",x)));
  const bars=node("div","","time-bars"),detail=node("p","","chart-reading");
  const summarize=h=>stamp(h.time)+" · "+Math.round(100*h[state.signal])+"% "+
    (rating?"negative among "+h.rated+" rated requests":"flagged among "+h.requests+" logged requests");
  const chooseBar=(button,desc)=>{for(const other of bars.children)other.setAttribute("aria-pressed",String(other===button));detail.textContent=desc;};
  for(const h of d.history){
    const b=node("button"),f=h[state.signal],desc=f==null?stamp(h.time)+" · no ratings":summarize(h);
    b.title=desc;b.setAttribute("aria-label",desc);b.onclick=()=>chooseBar(b,desc);b.onfocus=b.onclick;
    const fill=node("i");fill.style.height=f==null?"0":Math.max(2,100*f)+"%";b.append(fill);bars.append(b);
  }
  const last=values.at(-1);chooseBar(bars.children[d.history.indexOf(last)],summarize(last));
  plot.append(axis,bars);chart.append(plot);
  const labels=node("div","","chart-labels");labels.append(node("span",stamp(d.history[0].time)),node("span",stamp(d.history.at(-1).time)));
  chart.append(labels,detail,node("p","One bar per hour with activity. Select a bar for its count.","hint"));
}
function drawExperiment(d){
  $("experimentContext").textContent="The reference contains "+d.reference+" garments photographed from the front and back.";
  const box=$("batchComparison");box.replaceChildren();
  for(const group of ["normal","shifted"]){
    const batch=d.demo_drift.filter(r=>r.input_group===group);if(!batch.length)continue;
    const n=batch.filter(x=>x.alert==="True").length,card=node("article","","batch "+(n?"shift":"normal"));
    card.append(node("span",group==="normal"?"Normal uploads":"Back photo removed","overline"),
      node("h3",n?"Drift detected":"Within expected range"),
      node("p",batch[0].n+" garments · "+n+" of "+batch.length+" signals crossed their threshold."));
    batch.forEach(row=>{const ratio=Number(row.psi)/Number(row.threshold);
      const line=node("div","","batch-line");line.append(node("strong",featureNames[row.feature]),
        node("span",ratio.toFixed(2)+"× threshold"));card.append(line);});box.append(card);
  }
}
async function dashboard(){
  $("refresh").disabled=true;
  try{
    const d=await getJSON("/api/monitoring");state.monitorData=d;$("monitorStatus").textContent="Updated "+clock(Date.now())+" · Local request log";
    const alertCount=d.alerts.length;
    $("healthTitle").textContent=alertCount?"Some signals need attention":d.live_drift.length?"No alert in the current window":"Collecting observations";
    $("healthReason").textContent="Monitoring the latest "+d.window+" logged requests. "+d.window_rated+" received seller feedback.";
    $("healthMark").textContent=alertCount?"!":d.live_drift.length?"✓":"…";$("healthMark").dataset.alert=String(!!alertCount);
    $("stats").replaceChildren();for(const [label,value,detail] of [
      ["Logged requests",number(d.requests),"Studio turns and replay requests"],
      ["Sent to review",d.requests?Math.round(100*d.reviews/d.requests)+"%":"—",number(d.reviews)+" flagged"],
      ["Rated thumbs-down",d.rated?Math.round(100*d.negative/d.rated)+"%":"—",number(d.rated)+" rated requests"]]){
      const card=node("div","","stat");card.append(node("span",label),node("strong",value),node("small",detail));$("stats").append(card);}
    drawHistory();drawExperiment(d);
    $("alerts").replaceChildren();if(d.alerts.length)d.alerts.forEach(a=>$("alerts").append(node("p",a.replaceAll("`",""),"alert-line")));
    $("alerts").append(node("p",d.window_rated<20?"Feedback alert waiting for "+(20-d.window_rated)+" more rated requests.":d.window_negative+" of "+d.window_rated+" rated requests were negative. The alert threshold is over 40%.","hint"));
    $("liveDrift").replaceChildren();d.live_drift.forEach(m=>{const line=node("div","","health-line");
      line.append(node("strong",featureNames[m.field]),node("span",m.alert?"Changed":"Within range",m.alert?"ask-chip":"good-chip"),
        node("small",m.n+" measurements · PSI "+m.psi.toFixed(3)+" · alert above "+m.threshold.toFixed(3)));$("liveDrift").append(line);});
    if(!d.live_drift.length)$("liveDrift").textContent="Input drift is checked after 20 measurements per feature.";
    $("driftRows").replaceChildren();d.demo_drift.forEach(r=>addRow($("driftRows"),[(r.input_group==="normal"?"Normal":"Front only")+" · "+r.n,featureNames[r.feature],Number(r.psi).toFixed(3),Number(r.threshold).toFixed(3),r.alert==="True"?"Alert":"Quiet"]));
    $("recent").replaceChildren();d.recent.forEach(r=>addRow($("recent"),[r.id,r.vision,r.provider,statusNames[r.status]||r.status,r.seconds.toFixed(1)+" s"]));
    if(!d.recent.length)addRow($("recent"),["No requests yet","—","—","—","—"]);
  }catch(e){$("monitorStatus").textContent=e.message;}finally{$("refresh").disabled=false;}
}
function navigate(){
  if(location.hash==="#developer"&&!state.developer&&state.item){$("devMode").click();return;}
  const monitor=state.developer && location.hash==="#monitoring";show("studio",!monitor);show("monitoring",monitor);window.scrollTo(0,0);
  for(const [id,active] of [["navStudio",!monitor],["navMonitor",monitor]]){if(active)$(id).setAttribute("aria-current","page");else $(id).removeAttribute("aria-current");}
  if(monitor)dashboard();}
$("devMode").onclick=()=>{
  if(!state.item)return;
  state.developer=!state.developer;document.body.classList.toggle("developer",state.developer);
  $("devMode").setAttribute("aria-pressed",String(state.developer));
  if(state.developer){
    openPage("assessment");
    if(state.mode==="setup"&&state.item?.saved&&$("note").value===state.item.note)savedRun();
  }else{
    openPage("assessment");
    $("auto").checked=false;
    if(["#developer","#monitoring"].includes(location.hash))location.hash="studio";
    if(state.mode==="saved")choose(state.item);
  }
  if(state.mode==="error")errorText("runError",state.developer?state.rawError:"Please try again in a moment.");
  if(state.mode==="live"&&state.busy)$("runDescription").textContent=state.developer?state.activity:"Checking the garment details…";
  displayHistory();controls();renderInspector();navigate();
};
$("reviewSignal").onclick=()=>{state.signal="review";drawHistory();};
$("ratingSignal").onclick=()=>{state.signal="negative";drawHistory();};
$("guide").onclick=()=>$("notes").showModal();
$("pillingHelp").onclick=openPillingGuide;
$("phonePhotos").onclick=()=>smallPane(true);$("phoneAssessment").onclick=()=>smallPane(false);
$("setupLive").onclick=()=>{$("restart").click();$("note").focus({preventScroll:true});};
$("switchCase").onclick=()=>$("picker").showModal();$("zoom").onclick=()=>{$("lightImg").src=$("hero").src;$("lightImg").alt=$("hero").alt;$("lightTitle").textContent=$("hero").alt;$("lightbox").showModal();};
document.querySelectorAll("dialog").forEach(d=>{d.querySelector(".close").onclick=()=>d.close();d.addEventListener("click",e=>{if(e.target===d&&!(e.clientX>=d.getBoundingClientRect().left&&e.clientX<=d.getBoundingClientRect().right&&e.clientY>=d.getBoundingClientRect().top&&e.clientY<=d.getBoundingClientRect().bottom))d.close();});});
document.querySelectorAll(".seg input").forEach(input=>input.onchange=()=>{try{sessionStorage.setItem("selvedge-"+input.name,input.value);}catch{}controls();});
$("fileInput").onchange=async e=>{const files=Array.from(e.target.files);e.target.value="";if(!files.length)return;
  state.busy=true;controls();try{if(state.photos.length+files.length>8)throw Error("Choose up to eight photographs.");
    state.photos.push(...await Promise.all(files.map(prepareFile)));errorText("runError");
  }catch(e){errorText("runError",e.message);}finally{state.busy=false;photoDisplay();}};
$("removePhoto").onclick=()=>{if(!state.photos[state.index]?.id)state.photos.splice(state.index,1);state.index=Math.min(state.index,Math.max(0,state.photos.length-1));photoDisplay();};
$("viewChoice").onchange=e=>{if(state.photos[state.index])state.photos[state.index].role=e.target.value;};
$("run").onclick=()=>live(true);$("answer").onclick=()=>live(false);$("finish").onclick=()=>live(false,true);
$("saved").onclick=$("fallback").onclick=savedRun;$("restart").onclick=()=>{if(isCustom()){const photos=state.photos.map(p=>({url:p.url,role:"auto"}));const text=$("note").value;choose(custom);state.photos=photos;$("note").value=text;photoDisplay();}else choose(state.item);};
$("like").onclick=()=>feedback(1);$("dislike").onclick=()=>feedback(-1);
$("refresh").onclick=dashboard;window.addEventListener("hashchange",navigate);
$("present").onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen();}catch{errorText("globalError","Use your browser’s fullscreen control to present.");}};
document.addEventListener("fullscreenchange",()=>{$("present").querySelector("span").textContent=document.fullscreenElement?"Exit fullscreen":"Present";});
(async()=>{try{const data=await getJSON("/api/catalog");state.keys=data.keys;state.catalog=data.cases;
  for(const [name,initial] of [["classifier","clip"],["provider",data.keys.openai?"openai":"gemini"]]){
    let value=initial;try{const saved=sessionStorage.getItem("selvedge-"+name);if((name==="provider"?["openai","gemini"]:["openai","clip"]).includes(saved))value=saved;}catch{}
    document.querySelector('input[name="'+name+'"][value="'+value+'"]').checked=true;
  }
  const ev=data.evaluation;
  $("decisionEvidence").textContent="Saved Gemini evaluation: "+ev.exact+" of "+ev.priced+" exact price bands, compared with "+ev.baseline+" for manual pricing. Pilot suggested bands and let the seller choose the price.";
  populatePicker();choose(state.catalog[0]);navigate();
}catch(e){errorText("globalError",e.message);$("run").disabled=$("switchCase").disabled=true;}})();
