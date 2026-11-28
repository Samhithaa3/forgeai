const el=id=>document.getElementById(id);
const make=(tag,text,cls)=>{const e=document.createElement(tag);if(text!=null)e.textContent=text;if(cls)e.className=cls;return e;};
let documents=[
 {name:'studio-handbook.md',text:'After-hours studio bookings must be approved by the facilities coordinator.\nStandard studio hours are 9 AM to 6 PM on weekdays.\nOnly trained members may operate the studio lighting desk.'},
 {name:'equipment-loans.md',text:'Camera kits can be borrowed for three working days.\nReserve a camera by emailing the equipment desk with the shoot date and project name.\nBring your campus identity card to collect a camera.'},
 {name:'weekend-access.txt',text:'Weekend access requests must be submitted at least five working days in advance.\nFor Saturday entry, collect the access badge from the north reception desk.'}
];
let editIndex=-1, worker, active, sequence=0, last=null, watchdog;
const history=[];
const sampleAsk=el('ask');
function renderDocs(){
 const items=documents.map((doc,i)=>{
   const button=make('button',null,'doc');button.disabled=!!active;
   const body=make('span');body.append(make('strong',doc.name),make('small',doc.text.split(/\r?\n/).filter(x=>x.trim()).length+' source lines','sourceMeta'));
   button.append(make('span',doc.name.split('.').pop().toUpperCase().slice(0,4),'fileicon'),body,make('span','Edit ↗','edit'));
   button.onclick=()=>{editIndex=i;el('filename').value=doc.name;el('bodytext').value=doc.text;el('editor').showModal();};return button;
 });el('docs').replaceChildren(...items);
 el('sourcecount').textContent=documents.length+' working documents · '+documents.map(d=>d.name).join(', ');
 el('run').disabled=!!active||!documents.length||!sampleAsk.value.trim();
}
function changed(){if(last){el('status').textContent='Inputs changed · rerun to update';el('runid').textContent='Earlier result · run '+last.id;}renderDocs();}
el('save').onclick=()=>{const doc={name:el('filename').value.trim(),text:el('bodytext').value.trim()};if(!doc.name||!doc.text){alert('Enter a filename and document text.');return;}documents[editIndex]=doc;el('editor').close();changed();};
el('remove').onclick=()=>{documents.splice(editIndex,1);el('editor').close();changed();};
el('add').onclick=()=>el('upload').click();
el('upload').onchange=async e=>{
 const files=[...e.target.files];if(files.length+documents.length>20||files.some(f=>f.size>80000||!(/\.(txt|md)$/i).test(f.name))){alert('Use up to 20 text or Markdown files, each under 80 KB.');e.target.value='';return;}
 try{const added=await Promise.all(files.map(async f=>({name:f.name,text:await f.text()})));documents.push(...added.filter(d=>d.text.trim()));changed();}catch{alert('The file could not be read.');}e.target.value='';
};
el('profile').onclick=()=>el('agent').showModal();el('close').onclick=()=>el('agent').close();
sampleAsk.oninput=changed;
function showEvidence(target,r){
 const box=make('div',null,'evidence');box.append(make('small',r.name+' · line '+r.line,'mono'));
 const passage=make('p');if(r.answer){passage.append(document.createTextNode(r.text.slice(0,r.start)),make('mark',r.answer),document.createTextNode(r.text.slice(r.start+r.answer.length)));}else{passage.textContent=r.text;}
 box.append(passage);target.append(box);
}
function log(message){
 const li=make('li');li.append(make('time',((performance.now()-active.start)/1000).toFixed(1)+' s'),make('span',message));el('events').append(li);
}
function unlock(status){
 active=null;clearTimeout(watchdog);el('status').textContent=status;sampleAsk.disabled=false;el('add').disabled=false;renderDocs();
}
function failed(message){
 if(!active)return;log('Run stopped.');el('result').replaceChildren(make('h3','Analysis interrupted'),make('p',message),make('small','Run analysis again to retry.','quiet'));worker?.terminate();worker=null;unlock('Run interrupted');
}
function finish(r){
 const elapsed=((performance.now()-active.start)/1000).toFixed(1)+' s';
 const label=r.answer?'Answer from the documents':'Evidence gap';
 const target=el('result');target.replaceChildren(make('small',label,'mono'),make('p',r.answer||r.reason,'answer'));
 if(r.answer)showEvidence(target,r);else if(r.candidate)showEvidence(target,r.candidate);
 el('timing').textContent=elapsed;
 if(last&&last.question===active.question){target.append(make('small',last.answer===r.answer?'The answer matches the previous run.':'Previous answer · '+(last.answer||'Evidence gap'),'quiet'));}
 history.unshift({...r,id:active.id,question:active.question,elapsed});history.splice(8);
 last=history[0];el('records').replaceChildren(...history.slice(1).map(h=>{const d=make('details');d.append(make('summary','Run '+h.id+' · '+h.question),make('p',h.answer||h.reason));if(h.answer)showEvidence(d,h);return d;}));el('previous').hidden=history.length<2;
 log(r.answer?'Returned cited answer.':'Returned evidence gap.');unlock('Analysis complete');
}
function receive({data}){
 if(!active||active.id!==data.id)return;
 if(data.kind==='event'){log(data.message);el('result').replaceChildren(make('h3','Analyzing documents'),make('p',data.message));}
 if(data.kind==='progress'){let p=el('loading');if(!p){p=make('progress');p.id='loading';p.max=100;p.setAttribute('aria-label','Loading model weights');el('result').append(p);}p.value=data.percent;}
 if(data.kind==='error')failed(data.message);
 if(data.kind==='done')finish(data);
}
el('run').onclick=()=>{
 const question=sampleAsk.value.trim();if(active||!question||!documents.length)return;
 active={id:++sequence,question,start:performance.now()};el('empty').hidden=true;el('events').replaceChildren();el('timing').textContent='';
 el('runid').textContent='Run '+String(sequence).padStart(2,'0');el('status').textContent='Analysis running';sampleAsk.disabled=true;el('add').disabled=true;renderDocs();
 el('result').replaceChildren(make('h3','Opening the source files'));log('Received question and document snapshot.');
 try{if(!worker){worker=new Worker(new URL('./model-worker.js',import.meta.url),{type:'module'});worker.onmessage=receive;worker.onerror=e=>failed(e.message||'The browser could not start the model worker.');}
 watchdog=setTimeout(()=>failed('The model exceeded the three-minute run limit.'),180000);worker.postMessage({id:sequence,question,documents});}catch(e){failed(e.message);}
};
renderDocs();
